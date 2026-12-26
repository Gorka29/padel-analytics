"""Puntos a partir de los saques en vídeo real (T-301, D5–D7): cuentas, `fit`, `measure` y `cut`.

Los datos (PT100, `research_only`) y todo lo derivado viven en `runs/`; lo que se imprime y lo versionado son sólo
recuentos, cifras agregadas y SHA-256, nunca un tiempo por punto.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from padel.bench.points_review import wilson
from padel.bench.serve_marks import PointMark

_HALF_OF = {"cercana": "near", "lejana": "far"}
_EPS = 1e-9


@dataclass(frozen=True)
class EmittedPoint:
    """Un punto emitido por el sistema: lo único que las cuentas miran."""

    start: float
    end: float
    serve_times: tuple[float, ...]
    loser_half: str | None  # "near" | "far" | None (sin ganador)


def assign_points(truth: Sequence[tuple[float, float]], emitted: Sequence[tuple[float, float]]) -> list[int | None]:
    """Cada punto real `(inicio, fin)` va al emitido con el que más solapa; empate, el primero; solape 0, ninguno."""
    out: list[int | None] = []
    for a, b in truth:
        overlaps = [min(b, d) - max(a, c) for c, d in emitted]
        best = max(range(len(emitted)), key=lambda j: (overlaps[j], -j), default=None)
        out.append(best if best is not None and overlaps[best] > 0 else None)
    return out


def _ratio(num: int, den: int) -> dict[str, Any]:
    ci = wilson(num, den)
    return {"num": num, "den": den, "value": num / den if den else None, "ci95": None if ci is None else list(ci)}


def _offsets(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median_s": None, "abs_median_s": None, "abs_p90_s": None}
    absolute = np.abs(values)
    return {"n": len(values), "median_s": float(np.median(values)), "abs_median_s": float(np.median(absolute)),
            "abs_p90_s": float(np.percentile(absolute, 90))}


def closest_serve(point: EmittedPoint, t: float) -> float:
    """El saque del punto (primero o segundo) más cercano a `t`; empate, el primero."""
    return min(point.serve_times, key=lambda s: abs(s - t))


def score_points(marks: Sequence[PointMark], points: Sequence[EmittedPoint], cut_s: float, tol_s: float,
                 fp_margin_s: float) -> dict[str, Any]:
    """Cuentas de D6. La asignación es sobre todo el vídeo; cuentan las marcas con `inicio > cut_s`.

    TP = emitidos con alguna de ellas; FP = emitidos sin ninguna marca y con algún saque en
    `(cut_s, T_fin + fp_margin_s]`; FN = marcas sin emitido + (n − 1) por cada emitido con n marcas."""
    assign = assign_points([(m.inicio, m.fin) for m in marks], [(p.start, p.end) for p in points])
    counted = [i for i, m in enumerate(marks) if m.inicio > cut_s]
    of_point: dict[int, list[int]] = {}
    for i in counted:
        if assign[i] is not None:
            of_point.setdefault(assign[i], []).append(i)
    last = max((m.fin for m in marks), default=cut_s) + fp_margin_s
    used = {j for j in assign if j is not None}
    false = [j for j, p in enumerate(points) if j not in used and any(cut_s < t <= last for t in p.serve_times)]

    start_off, end_off = [], []
    ok = {"start": 0, "end": 0, "both": 0}
    unknown = with_winner = correct = 0
    for j, idx in of_point.items():
        point = points[j]
        idx.sort(key=lambda i: marks[i].inicio)
        first, final = marks[idx[0]], marks[idx[-1]]
        ds = closest_serve(point, first.inicio) - first.inicio
        de = point.end - final.fin
        start_off.append(ds)
        end_off.append(de)
        start_ok, end_ok = abs(ds) <= tol_s + _EPS, abs(de) <= tol_s + _EPS
        ok["start"] += start_ok
        ok["end"] += end_ok
        ok["both"] += len(idx) == 1 and start_ok and end_ok
        if point.loser_half is None:
            unknown += 1
        else:
            with_winner += 1
            winner = "far" if point.loser_half == "near" else "near"
            correct += len(idx) == 1 and winner == _HALF_OF[first.ganador]

    tp, fp = len(of_point), len(false)
    fn = sum(assign[i] is None for i in counted) + sum(len(idx) - 1 for idx in of_point.values())
    emitted = len(set(of_point) | set(false))
    if tp + fn != len(counted) or tp + fp != emitted:
        raise RuntimeError(f"cuentas incoherentes: TP {tp}, FP {fp}, FN {fn}, marcas {len(counted)}, {emitted}")
    n = len(counted)
    return {
        "marks": n, "emitted": emitted, "tp": tp, "fp": fp, "fn": fn,
        "recall": _ratio(tp, n), "precision": _ratio(tp, tp + fp),
        "start_offset": _offsets(start_off), "end_offset": _offsets(end_off),
        "within_tol": {k: _ratio(v, n) for k, v in ok.items()},
        "winner": {"unknown": _ratio(unknown, tp), "correct": _ratio(correct, with_winner)},
        "emitted_two_serves": sum(len(points[j].serve_times) > 1 for j in [*of_point, *false]),
    }


def verdict(row: dict[str, Any], rule: dict[str, float], min_marks: int) -> str:
    """Regla (c) del ROADMAP, sólo con al menos `min_marks` marcas en el tramo de medir."""
    if row["marks"] < min_marks:
        return f"provisional (menos de {min_marks} marcas): la regla no se aplica"
    figures = (row["recall"]["value"], row["precision"]["value"], row["within_tol"]["start"]["value"],
               row["end_offset"]["abs_median_s"])
    if any(v is None for v in figures):
        return "no se cumple"
    recall, precision, start, end = figures
    ok = (recall >= rule["recall"] and precision >= rule["precision"] and start >= rule["start_within_tol"]
          and end <= rule["end_abs_median_s"])
    return "se cumple" if ok else "no se cumple"
