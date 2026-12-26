"""Medida del detector de saques en vídeo real (T-300 (f), diseño D9): `prepare`, `fit` y `measure`.

Los datos (PT100, `research_only`) y todo lo derivado viven en `runs/`; lo que se imprime y lo que se escribe en
`measure.json` son sólo recuentos, cifras agregadas y SHA-256, nunca un tiempo por punto ni por saque.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from padel.analytics.serves import (
    PlayerTracks,
    ServeParams,
    ServeResult,
    detect_serves,
    feet_from_frames,
    player_tracks,
    serves_from_tracks,
)
from padel.analyze import default_params, run_chain
from padel.bench.b03_range import sha256_file
from padel.bench.points_real import report_points
from padel.bench.points_review import wilson
from padel.bench.result import git_info
from padel.bench.serve_marks import PointMark, read_marks
from padel.court import CourtCalibration
from padel.detections_io import read_detection_columns
from padel.tracking.ball import BallEvent
from padel.tracking.lens_input import prepare as prepare_lens

SCHEMA = "padel.serves_real/1"


class RealError(RuntimeError):
    """Negativa de una orden de la medida real (entrada que no es la fijada, orden repetida…)."""


@dataclass
class Inputs:
    t: np.ndarray
    frame_idx: np.ndarray
    feet: np.ndarray
    events: list[BallEvent] | None
    ball_seen: np.ndarray | None


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != SCHEMA:
        raise RealError(f"configuración no válida: se esperaba el esquema {SCHEMA}")
    return cfg


def check_input(cfg: dict[str, Any], root: Path, name: str) -> Path:
    """Ruta de la entrada `name` si su SHA-256 es el fijado en la configuración."""
    entry = cfg["inputs"][name]
    path = Path(root) / entry["path"]
    if not path.is_file():
        raise RealError(f"falta la entrada {name}: {entry['path']}")
    got = sha256_file(path)
    if got != entry["sha256"]:
        raise RealError(f"SHA-256 de {name} distinto del fijado: {got}")
    return path


def prepare(config_path: str | Path, root: str | Path) -> dict[str, Any]:
    """Entradas del detector: pies (`feet_from_frames`), eventos y pelota vista como los de `padel analyze`
    (`run_chain` con `default_params()`). Escribe la caché `cfg["cache"]` y devuelve sólo recuentos y SHA-256."""
    cfg, root = load_config(config_path), Path(root)
    det = check_input(cfg, root, "detections")
    calib_path = check_input(cfg, root, "calib")
    cols = read_detection_columns(det, embeddings=False)
    calib = CourtCalibration.load(calib_path)
    prep = prepare_lens(cols.to_frames(), calib, cols.header.image_size)
    feet = feet_from_frames(prep.frames, prep.calib)
    seen = np.array([f.ball is not None for f in prep.frames], bool)
    del prep
    events = run_chain(cols, calib, default_params()).events
    out = root / cfg["cache"]
    save_inputs(out, Inputs(np.asarray(cols.t, float), np.asarray(cols.frames, np.int64), feet, events, seen))
    return {"n_frames": len(cols), "n_events": len(events or []), "n_ball_frames": int(seen.sum()),
            "cache_sha256": sha256_file(out)}


def save_inputs(path: str | Path, data: Inputs) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = data.events or []
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, t=data.t, frame_idx=data.frame_idx, feet=data.feet,
        ball_seen=np.zeros(len(data.t), bool) if data.ball_seen is None else data.ball_seen,
        has_events=np.array(data.events is not None),
        event_t=np.array([e.t for e in ev], float), event_kind=np.array([e.kind for e in ev], dtype="U8"),
        event_xy=np.array([(np.nan, np.nan) if e.court_xy is None else e.court_xy for e in ev],
                          float).reshape(-1, 2))
    tmp.replace(path)


def load_inputs(path: str | Path) -> Inputs:
    with np.load(path, allow_pickle=False) as z:
        events = None
        ball_seen = None
        if bool(z["has_events"]):
            events = [BallEvent(frame_idx=0, t=float(t), kind=str(k), uv=(float("nan"),) * 2,
                                court_xy=None if np.isnan(xy).any() else (float(xy[0]), float(xy[1])))
                      for t, k, xy in zip(z["event_t"], z["event_kind"], z["event_xy"])]
            ball_seen = z["ball_seen"]
        return Inputs(t=z["t"], frame_idx=z["frame_idx"], feet=z["feet"], events=events, ball_seen=ball_seen)


# ------------------------------------------------------------------------------------------------- puntuación
def emissions_of(result: ServeResult) -> list[list[float]]:
    """Una emisión por punto: los instantes de sus saques (dos como mucho)."""
    by_point: dict[int, list[float]] = {}
    for s in result.serves:
        by_point.setdefault(s.point, []).append(s.t)
    return [by_point[k] for k in sorted(by_point)]


def _ratio(num: int, den: int) -> dict[str, Any]:
    ci = wilson(num, den)
    return {"num": num, "den": den, "value": num / den if den else None, "ci95": None if ci is None else list(ci)}


def score_points(marks: list[PointMark], emissions: list[list[float]], cut_s: float, tol_s: float,
                 tol_info_s: float, fp_margin_s: float, tramo: str) -> dict[str, Any]:
    """Puntuación por punto (D9): una marca por punto, una emisión por punto, uno a uno el saque más cercano a
    ≤ `tol_s`.

    `tramo="fit"`: marcas con `inicio ≤ cut_s` contra las emisiones con todos sus saques ≤ `cut_s` (lo posterior al
    corte no interviene). `tramo="measure"`: el emparejado es sobre todo el vídeo y se cuentan las marcas con
    `inicio > cut_s`; FP = emisiones sin marca con algún saque en `(cut_s, T_fin + fp_margin_s]`."""
    if tramo == "fit":
        marks = [m for m in marks if m.inicio <= cut_s]
        emissions = [e for e in emissions if max(e) <= cut_s]
    elif tramo != "measure":
        raise ValueError(f"tramo desconocido: {tramo!r}")
    pairs = sorted((min(abs(t - m.inicio) for t in e), i, j)
                   for i, m in enumerate(marks) for j, e in enumerate(emissions)
                   if min(abs(t - m.inicio) for t in e) <= tol_s)
    match: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in pairs:
        if i not in match and j not in used:
            match[i] = j
            used.add(j)
    counted = [i for i, m in enumerate(marks) if tramo == "fit" or m.inicio > cut_s]
    if tramo == "fit":
        false_pos = [j for j in range(len(emissions)) if j not in used]
    else:
        end = max((m.fin for m in marks), default=cut_s) + fp_margin_s
        false_pos = [j for j, e in enumerate(emissions) if j not in used and any(cut_s < t <= end for t in e)]
    offsets, by_order = [], [0, 0]
    for i in counted:
        if i not in match:
            continue
        times = sorted(emissions[match[i]])
        k = min(range(len(times)), key=lambda n: (abs(times[n] - marks[i].inicio), n))
        offsets.append(times[k] - marks[i].inicio)
        if len(times) > 1:
            by_order[k] += 1
    tp, fp, fn = len(offsets), len(false_pos), len(counted) - len(offsets)
    two = sum(len(emissions[match[i]]) > 1 for i in counted if i in match)
    two += sum(len(emissions[j]) > 1 for j in false_pos)
    recall, precision = _ratio(tp, tp + fn), _ratio(tp, tp + fp)
    absolute = np.abs(offsets)
    return {
        "marks": len(counted), "emissions": tp + fp, "tp": tp, "fp": fp, "fn": fn, "recall": recall,
        "precision": precision,
        "f1": None if not (counted or fp) else 2 * tp / (2 * tp + fp + fn),
        "offset_median_s": float(np.median(offsets)) if offsets else None,
        "abs_offset_median_s": float(np.median(absolute)) if offsets else None,
        "abs_offset_p90_s": float(np.percentile(absolute, 90)) if offsets else None,
        "within_tol": _ratio(tp, tp + fn),  # con la tolerancia del emparejado coincide con el recall (D8)
        "tp_within_info": _ratio(int(np.sum(absolute <= tol_info_s + 1e-9)), tp),
        "emissions_two_serves": two, "matched_by_first": by_order[0], "matched_by_second": by_order[1],
    }


def verdict(row: dict[str, Any], rule: dict[str, float], min_marks: int) -> str:
    """Regla fijada en el ROADMAP, sólo con al menos `min_marks` marcas en el tramo de medir."""
    if row["marks"] < min_marks:
        return f"provisional (menos de {min_marks} marcas): la regla no se aplica"
    ok = all(row[k]["value"] is not None and row[k]["value"] >= v for k, v in rule.items())
    return "usable" if ok else "no usable"


# ------------------------------------------------------------------------------------------------ fit y measure
def _params_for(values: dict[str, float]) -> ServeParams:
    base = ServeParams()
    return replace(base, break_delay_s=values["break_delay_s"],
                   still_speed_ms=base.still_speed_ms * values["still_scale"],
                   calm_speed_ms=values["calm_speed_ms"],
                   second_max_gap_s=values["second_max_gap_s"])


def _score(cfg: dict[str, Any], marks, emissions, tramo: str) -> dict[str, Any]:
    return score_points(marks, emissions, cfg["cut_s"], cfg["tol_s"], cfg["tol_info_s"], cfg["fp_margin_s"], tramo)


def _detect(data: Inputs, params: ServeParams, ball: bool) -> ServeResult:
    return detect_serves(data.t, data.feet, events=data.events if ball else None,
                         ball_seen=data.ball_seen if ball else None, params=params, frame_idx=data.frame_idx)


_FIT: tuple[dict, list, Inputs, PlayerTracks] | None = None


def _fit_init(cfg: dict, marks: list, cache: str) -> None:
    global _FIT
    data = load_inputs(cache)
    _FIT = (cfg, marks, data, player_tracks(data.t, data.feet))  # la rejilla no cambia limpieza, filas ni suavizado


def _fit_one(values: dict[str, float]) -> dict[str, Any]:
    cfg, marks, data, tracks = _FIT
    result = serves_from_tracks(data.t, tracks, params=_params_for(values), frame_idx=data.frame_idx)
    return _score(cfg, marks, emissions_of(result), "fit")


def _marks(cfg: dict[str, Any], root: Path) -> tuple[list[PointMark], str]:
    path = root / cfg["inputs"]["marks"]["path"]
    if not path.is_file():
        raise RealError(f"falta la entrada marks: {cfg['inputs']['marks']['path']}")
    return read_marks(path), sha256_file(path)


def fit(config_path: str | Path, root: str | Path, workers: int | None = None) -> dict[str, Any]:
    """Elige el perfil en el tramo de ajuste (rejilla de la configuración, sólo jugadores: mayor F1, menor mediana
    de |desfase|, orden de la rejilla) y lo escribe en la configuración. No mide."""
    cfg, root = load_config(config_path), Path(root)
    if (root / cfg["measure"]).exists():
        raise RealError(f"{cfg['measure']} ya existe: después de medir no se ajusta")
    check_input(cfg, root, "detections")
    check_input(cfg, root, "calib")
    cache = root / cfg["cache"]
    if not cache.is_file():
        raise RealError(f"falta {cfg['cache']}: ejecuta prepare")
    marks, marks_sha = _marks(cfg, root)
    grid = [dict(zip(cfg["grid"], values)) for values in product(*cfg["grid"].values())]
    workers = workers or min(os.cpu_count() or 1, 9)  # con el padre, no más de 10 procesos
    if workers == 1:
        _fit_init(cfg, marks, str(cache))
        scores = [_fit_one(v) for v in grid]
    else:
        with ProcessPoolExecutor(workers, initializer=_fit_init, initargs=(cfg, marks, str(cache))) as pool:
            scores = list(pool.map(_fit_one, grid))

    def key(i: int) -> tuple:
        off = scores[i]["abs_offset_median_s"]
        return (-(scores[i]["f1"] or 0.0), float("inf") if off is None else off, i)

    best = min(range(len(grid)), key=key)
    params = asdict(_params_for(grid[best]))
    params["bounce_before_s"] = list(params["bounce_before_s"])
    cfg["profile"] = {"params": grid[best], "serve_params": params, "fit": scores[best], "n_grid": len(grid),
                      "marks_sha256": marks_sha, "cache_sha256": sha256_file(cache)}
    Path(config_path).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"params": grid[best], "fit": scores[best], "n_grid": len(grid), "marks_fit": scores[best]["marks"],
            "marks_total": len(marks), "marks_sha256": marks_sha, "cache_sha256": cfg["profile"]["cache_sha256"]}


def measure(config_path: str | Path, root: str | Path) -> dict[str, Any]:
    """La única medida en el tramo de medir. Se niega (sin escribir nada) si ya se midió, si no hay perfil, si hay
    cambios sin commit o si alguna entrada no es la fijada."""
    cfg, root = load_config(config_path), Path(root)
    out = root / cfg["measure"]
    if out.exists():
        raise RealError(f"{cfg['measure']} ya existe: la medida se hace una sola vez")
    profile = cfg.get("profile")
    if not profile:
        raise RealError("la configuración no tiene el perfil ajustado: ejecuta fit y haz commit")
    git = git_info(root)
    if git["sha"] is None or git["dirty"]:
        raise RealError("hay cambios sin commit (o no hay git): la medida necesita el perfil y el código fijados")
    for name in ("detections", "calib", "report"):
        check_input(cfg, root, name)
    marks_path = root / cfg["inputs"]["marks"]["path"]
    if not marks_path.is_file() or sha256_file(marks_path) != profile["marks_sha256"]:
        raise RealError("SHA-256 de marks distinto del fijado en el perfil")
    cache = root / cfg["cache"]
    if not cache.is_file() or sha256_file(cache) != profile["cache_sha256"]:
        raise RealError("SHA-256 de la caché de entradas distinto del fijado en el perfil")
    marks, marks_sha = _marks(cfg, root)
    data = load_inputs(cache)
    tuned = ServeParams(**{**profile["serve_params"],
                           "bounce_before_s": tuple(profile["serve_params"]["bounce_before_s"])})
    players, ball = cfg["labels"]["players"], cfg["labels"]["ball"]
    t294 = [[float(p["start"])] for p in report_points((root / cfg["inputs"]["report"]["path"]).read_bytes())]
    variants = {
        "i": (f"jugadores + pelota, {ball}; {players}", emissions_of(_detect(data, tuned, True))),
        "ii": (f"sólo jugadores; {players}", emissions_of(_detect(data, tuned, False))),
        "iii": (f"inicios de los puntos de T-294, {ball}; {players}", t294),
        "iv": (f"informativa: sólo jugadores con los parámetros de simulación; {players}",
               emissions_of(_detect(data, ServeParams(), False))),
    }
    rows = {}
    for key, (label, emissions) in variants.items():
        rows[key] = {"label": label, **_score(cfg, marks, emissions, "measure")}
        if key in ("i", "ii"):
            rows[key]["verdict"] = verdict(rows[key], cfg["rule"], cfg["min_marks_rule"])
    doc = {"schema": "padel.serves_measure/1", "commit": git["sha"], "cut_s": cfg["cut_s"], "tol_s": cfg["tol_s"],
           "tol_info_s": cfg["tol_info_s"], "marks_total": len(marks), "rows": rows,
           "sha256": {"marks": marks_sha, "cache": profile["cache_sha256"],
                      **{n: cfg["inputs"][n]["sha256"] for n in ("detections", "calib", "report")}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return doc
