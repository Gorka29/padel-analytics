"""Calibración y medida del detector del gesto de brazos en V (T-279), sobre `padel.sim`.

- `tune`: sólo partidos 10–19, `rep` 0–9. Recorre la rejilla y elige con la regla fijada antes de correrla.
- `eval`: partidos 0–9 (`rep` 0) con los valores por defecto del código. Se corre una vez.
- `angles`: recall con la V a distintos ángulos en 10–19; dato del límite, sin umbral.

El escenario es el de `tests/gesture_scenarios.py`. No escribe ficheros; imprime JSON.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import gesture_scenarios as gs
import numpy as np
from rally_scenarios import degrade

from padel.analytics.gestures import GestureParams, find_gestures, link_people, measure_arms

TUNE_MATCHES = tuple(range(10, 20))
EVAL_MATCHES = tuple(range(10))
REPS = tuple(range(10))
OCCLUDED_S = 0.5
GRID = {
    "mean_up": (0.3, 0.4, 0.5, 0.6),
    "min_up": (0.0, 0.15, 0.3),
    "spread": (1.4, 1.6, 1.8, 2.0, 2.2),
    "min_duration_s": (1.2, 1.4, 1.6, 1.8, 2.0),
}
ANGLES = (20.0, 25.0, 30.0, 35.0, 45.0, 55.0)
MAX_PROCS = 4


def combos() -> list[tuple[int, ...]]:
    """Índices de la rejilla, en su orden."""
    return list(itertools.product(*(range(len(v)) for v in GRID.values())))


def choose(totals: list[dict]) -> tuple[int, list[int], int]:
    """Regla de elección. `totals[i]` son las cifras de la combinación `i` de `combos()`, sumando el caso normal y el
    de 0,5 s tapados. Válidas: sin marcas falsas y con el mayor `min(cerca, lejos)`. Se elige la válida más cercana
    (distancia euclídea en pasos de rejilla) a la media de las válidas; empate, la primera. Devuelve
    `(elegida, válidas, puntuación)`."""
    clean = [i for i, x in enumerate(totals) if x["false_marks"] == 0]
    if not clean:
        raise SystemExit("tune: ninguna combinación sin marcas falsas")
    best = max(min(totals[i]["near"], totals[i]["far"]) for i in clean)
    valid = [i for i in clean if min(totals[i]["near"], totals[i]["far"]) == best]
    grid = np.array(combos(), float)
    mean = grid[valid].mean(axis=0)
    return min(valid, key=lambda i: (round(float(((grid[i] - mean) ** 2).sum()), 9), i)), valid, best


def _cases(sc: gs.Scene, occlusions: dict[str, float | None], v_angle: float = 35.0):
    """`(nombre, People)` del caso normal y de cada oclusión de `occlusions`."""
    clean, names = gs.clean_people(sc, v_angle)
    people = gs.noisy(sc, clean)
    yield "normal", people
    for name, seconds in occlusions.items():
        yield name, gs.occlude(sc, people, names, seconds)


def tune_match(m: int) -> list[dict]:
    """Cifras de cada combinación en el partido `m`, sumando repeticiones, caso normal y 0,5 s tapados."""
    base = gs.base_match(m)
    points, calib = gs.points_of(base), gs.calibration(base.cam)
    grid = list(itertools.product(*GRID.values()))
    totals: list[dict] = [{} for _ in grid]
    n_dur = len(GRID["min_duration_s"])
    for rep in REPS:
        sc = gs.scene(m, rep)
        positions: dict = {}  # ni el punto de apoyo ni el enlace dependen de las muñecas: valen para los dos casos
        links = None
        for _, people in _cases(sc, {"occluded": OCCLUDED_S}):
            links = link_people(people) if links is None else links
            arms = measure_arms(people, links=links)
            for first in range(0, len(grid), n_dur):  # las rachas se filtran después por duración
                mean_up, min_up, spread, _ = grid[first]
                params = GestureParams(mean_up=mean_up, min_up=min_up, spread=spread,
                                       min_duration_s=min(GRID["min_duration_s"]))
                res = find_gestures(people, arms, calib, params, positions=positions)
                for k in range(n_dur):
                    dur = grid[first + k][3]
                    kept = [g for g in res.gestures if g.end - g.start >= dur - 1e-6]
                    gs.add_scores(totals[first + k], gs.score(sc, kept, points))
    return totals


def eval_match(m: int) -> dict:
    """Todas las cifras de la medida en un partido (rep 0, valores por defecto)."""
    base = gs.base_match(m)
    points, calib = gs.points_of(base), gs.calibration(base.cam)
    sc = gs.scene(m, 0)
    out: dict = {}
    positions: dict = {}
    links = None
    for name, people in _cases(sc, {"occluded_0.5s": 0.5, "occluded_1s": 1.0, "occluded_2s": 2.0,
                                    "occluded_all": None}):
        links = link_people(people) if links is None else links
        res = find_gestures(people, measure_arms(people, links=links), calib, positions=positions)
        out[name] = gs.score(sc, res.gestures, points)
        if name == "normal":
            out["outside"] = {"n_outside": res.n_outside, "n_no_position": res.n_no_position}
            for rep in range(5):
                degraded = gs.points_of(base, degrade(base, rep)[0])
                out[f"degraded_{rep}"] = gs.score(sc, res.gestures, degraded)
    frame = 1.0 / base.fps
    start_errors, end_errors = [], []
    for r in base.truth:
        found = [p for p in points if gs.overlaps(p, r)]
        if len(found) == 1:
            start_errors.append(abs(found[0].start - r.t0))
            end_errors.append(abs(found[0].end - r.t_end))
    out["t022"] = {"rallies": len(base.truth), "with_one_point": len(end_errors),
                   "start_over_1_frame": sum(e > frame + 1e-9 for e in start_errors),
                   "end_over_1_frame": sum(e > frame + 1e-9 for e in end_errors),
                   "max_start_s": max(start_errors), "max_end_s": max(end_errors)}
    return out


def angles_match(m: int) -> dict:
    base = gs.base_match(m)
    points, calib = gs.points_of(base), gs.calibration(base.cam)
    out: dict = {}
    for rep in REPS:
        sc = gs.scene(m, rep)
        for angle in ANGLES:
            (_, people), = _cases(sc, {}, angle)
            res = find_gestures(people, measure_arms(people), calib)
            gs.add_scores(out.setdefault(str(angle), {}), gs.score(sc, res.gestures, points))
    return out


def _map(fn, matches, procs: int) -> list:
    """`fn` por partido, en orden; el resultado no depende del número de procesos."""
    procs = max(1, min(procs, len(matches), MAX_PROCS, os.cpu_count() or 1))
    if procs == 1:
        return [fn(m) for m in matches]
    with ProcessPoolExecutor(procs) as pool:
        return list(pool.map(fn, matches))


def run_tune(matches, procs: int) -> dict:
    per_match = _map(tune_match, matches, procs)
    grid = list(itertools.product(*GRID.values()))
    totals: list[dict] = [{} for _ in grid]
    for part in per_match:
        for i, x in enumerate(part):
            gs.add_scores(totals[i], x)
    chosen, valid, best = choose(totals)

    def row(i: int) -> dict:
        return {**dict(zip(GRID, grid[i])), "near": totals[i]["near"], "far": totals[i]["far"],
                "false_marks": totals[i]["false_marks"], "of_per_half": totals[i]["n"] // 2}

    default = {k: getattr(GestureParams(), k) for k in GRID}
    default_i = grid.index(tuple(default.values()))
    return {"matches": list(matches), "reps": list(REPS), "combos": len(grid), "best_worst_half": best,
            "n_valid": len(valid),
            "valid_values": {k: sorted({grid[i][n] for i in valid}) for n, k in enumerate(GRID)},
            "n_without_false_marks": sum(x["false_marks"] == 0 for x in totals),
            "chosen": row(chosen), "code_default": row(default_i),
            "default_is_chosen": default_i == chosen}


def run_eval(matches, procs: int) -> dict:
    total: dict = {}
    t022 = []
    for part in _map(eval_match, matches, procs):
        t022.append(part.pop("t022"))
        gs.add_scores(total, part)
    total["t022"] = {k: (max if k.startswith("max") else sum)(x[k] for x in t022) for k in t022[0]}
    fractions = [total[f"degraded_{r}"]["good_marks"] / total[f"degraded_{r}"]["marks"] for r in range(5)]
    total["degraded_good_fraction"] = {"per_rep": fractions, "mean": sum(fractions) / len(fractions)}
    return {"matches": list(matches), "params": asdict(replace(GestureParams())), **total}


def run_angles(matches, procs: int) -> dict:
    total: dict = {}
    for part in _map(angles_match, matches, procs):
        gs.add_scores(total, part)
    return {"matches": list(matches), "reps": list(REPS),
            "recall": {a: {"near": x["near"] / (x["n"] / 2), "far": x["far"] / (x["n"] / 2),
                           "false_marks": x["false_marks"]} for a, x in total.items()}}


def _matches(text: str) -> tuple[int, ...]:
    """`"10-19"`, `"10,12"` o `"9"`."""
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("tune", "eval", "angles"))
    ap.add_argument("--matches", type=_matches, help="por defecto 10-19 (tune, angles) o 0-9 (eval)")
    ap.add_argument("--procs", type=int, default=MAX_PROCS)
    args = ap.parse_args(argv)
    matches = args.matches or (EVAL_MATCHES if args.command == "eval" else TUNE_MATCHES)
    if args.command != "eval" and not set(matches) <= set(TUNE_MATCHES):
        print(f"error: {args.command} sólo admite los partidos 10-19, no {matches}", file=sys.stderr)
        return 2
    run = {"tune": run_tune, "eval": run_eval, "angles": run_angles}[args.command]
    print(json.dumps(run(matches, args.procs), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
