"""Puntos a partir de los saques en vídeo real (T-301, D5–D7): cuentas, `fit`, `measure` y `cut`.

Los datos (PT100, `research_only`) y todo lo derivado viven en `runs/`; lo que se imprime y lo versionado son sólo
recuentos, cifras agregadas y SHA-256, nunca un tiempo por punto.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import numpy as np

from padel.analytics.serve_points import ServePoint, ServePointParams, points_from_serves
from padel.analytics.serves import (
    PlayerTracks,
    Serve,
    ServeParams,
    ServeResult,
    player_tracks,
    serves_from_tracks,
)
from padel.analyze import default_params, sides_from_track
from padel.bench.b03_range import sha256_file
from padel.bench.points_real import InputError, check_pts, report_points
from padel.bench.points_review import wilson
from padel.bench.result import git_info
from padel.bench.serve_marks import PointMark, read_marks
from padel.bench.serves_real import Inputs, RealError, check_input, load_inputs, profile_params
from padel.clips import ClipError, cut_clips, plan_clips, video_facts
from padel.court import CourtCalibration
from padel.detections_io import read_detection_columns
from padel.tracking.lens_input import prepare as prepare_lens
from padel.tracking.players import track_players

SCHEMA = "padel.serve_points_real/1"
MEASURE_SCHEMA = "padel.serve_points_measure/1"
POINTS_FILE = "measured_points.json"  # los de la fila (i), sólo en `runs/`: de aquí salen los cortes
_STAGING = ".clips.partial"
_HALF_OF = {"cercana": "near", "lejana": "far"}
_EPS = 1e-9
_FIT_TAIL_S = 1.0  # datos que se miran tras el corte al ajustar (media ventana de «conocido» de sobra)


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


# ------------------------------------------------------------------------------------------------- entradas
def load_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != SCHEMA:
        raise RealError(f"configuración no válida: se esperaba el esquema {SCHEMA}")
    return cfg


def _dumps(doc: Any) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _serve_params(cfg: dict[str, Any], root: Path) -> ServeParams:
    """El perfil de saques de T-300, tal cual (D5: el detector no se reajusta)."""
    path = check_input(cfg, root, "serves_config")
    return profile_params(json.loads(path.read_text(encoding="utf-8")))


def _marks(cfg: dict[str, Any], root: Path) -> list[PointMark]:
    marks = read_marks(check_input(cfg, root, "marks"))
    if any(b.inicio <= a.inicio for a, b in pairwise(marks)):
        raise RealError("las marcas no están en orden de inicio")
    return marks


def _cache(cfg: dict[str, Any], root: Path) -> Inputs:
    return load_inputs(check_input(cfg, root, "cache"))


def _serves_at(times: Sequence[float], params: ServeParams) -> ServeResult:
    """Saques dados a mano: un primer saque por instante, un punto cada uno."""
    serves = [Serve(t=float(x), frame=0, half="near", side="left", kind="first", point=k, evidence="players",
                    confidence=1.0, server_xy=(0.0, 0.0)) for k, x in enumerate(times)]
    return ServeResult("ok", None, serves, params=params)


def _emitted(points: Sequence[ServePoint]) -> list[EmittedPoint]:
    return [EmittedPoint(p.point.start, p.point.end, tuple(p.serve_times), p.point.loser_half) for p in points]


# ------------------------------------------------------------------------------------------------- ajuste
def fit_offsets(marks: Sequence[PointMark], data: Inputs, tracks: PlayerTracks, serve_params: ServeParams,
                params: ServePointParams) -> list[float]:
    """Desfase de fin de cada evaluación (D5): con `play_start = inicio`, ventana hasta la marca siguiente y hasta la
    de dos después (imita un saque no detectado). El último saque de cada pasada queda abierto y no cuenta."""
    out: list[float] = []
    for first, step in ((0, 1), (0, 2), (1, 2)):
        chosen = marks[first::step]
        serves = _serves_at([m.inicio for m in chosen], serve_params)
        points = points_from_serves(serves, data.t, tracks, data.events, data.ball_seen, None, params).points
        out += [p.point.end - m.fin for p, m in zip(points[:-1], chosen[:-1])]
    return out


def _until(data: Inputs, limit: float) -> Inputs:
    n = int(np.searchsorted(data.t, limit, side="right"))
    events = None if data.events is None else [e for e in data.events if e.t <= data.t[n - 1]]
    seen = None if data.ball_seen is None else data.ball_seen[:n]
    return Inputs(data.t[:n], data.frame_idx[:n], data.feet[:n], events, seen)


def fit(config_path: str | Path, root: str | Path) -> dict[str, Any]:
    """Elige la parada con las marcas de ajuste (más fines a ≤ `tol_s`; desempate menor mediana de |desfase| y
    orden de la rejilla) y escribe el perfil en la configuración. No mide."""
    cfg, root = load_config(config_path), Path(root)
    for name in (cfg["measure"], cfg["aggregate"]):
        if (root / name).exists():
            raise RealError(f"{name} ya existe: después de medir no se ajusta")
    serve_params = _serve_params(cfg, root)
    marks = [m for m in _marks(cfg, root) if m.inicio <= cfg["cut_s"]]
    if len(marks) < 3:
        raise RealError(f"hay {len(marks)} marcas de ajuste y hacen falta al menos 3")
    data = _until(_cache(cfg, root), cfg["cut_s"] + _FIT_TAIL_S)
    tracks = player_tracks(data.t, data.feet, serve_params)
    grid = [dict(zip(cfg["grid"], values)) for values in product(*cfg["grid"].values())]
    scores = []
    for values in grid:
        off = np.abs(fit_offsets(marks, data, tracks, serve_params, ServePointParams(**values)))
        scores.append({"evaluations": len(off), "within_tol": int(np.sum(off <= cfg["tol_s"] + _EPS)),
                       "abs_median_s": float(np.median(off))})
    best = min(range(len(grid)), key=lambda i: (-scores[i]["within_tol"], scores[i]["abs_median_s"], i))
    edge = [k for k, v in grid[best].items() if v in (cfg["grid"][k][0], cfg["grid"][k][-1])]
    cfg["profile"] = {"params": grid[best], "fit": scores[best], "n_grid": len(grid), "marks_fit": len(marks),
                      "on_edge": edge}
    Path(config_path).write_text(_dumps(cfg), encoding="utf-8")
    return {**cfg["profile"], "grid": [{**g, **s} for g, s in zip(grid, scores)]}


# ------------------------------------------------------------------------------------------------- medida
def _sides(cfg: dict[str, Any], root: Path) -> list[tuple[float, str]] | None:
    """Qué pareja ocupa la mitad cercana (para el ganador): el seguimiento de `padel analyze`, sin pelota."""
    cols = read_detection_columns(check_input(cfg, root, "detections"), embeddings=False)
    calib = CourtCalibration.load(check_input(cfg, root, "calib"))
    prep = prepare_lens(cols.to_frames(), calib, cols.header.image_size)
    return sides_from_track(track_players(prep.calib, list(prep.frames), **default_params()["tracker"]))


def _mark_row(marks: Sequence[PointMark], points: Sequence[ServePoint], cut_s: float, tol_s: float) -> dict[str, Any]:
    """Fila (iv): el punto k es el de la marca k; sólo fin y ganador."""
    pairs = [(m, p.point) for m, p in zip(marks, points) if m.inicio > cut_s]
    off = [p.end - m.fin for m, p in pairs]
    known = [(m, p) for m, p in pairs if p.loser_half is not None]
    correct = sum(("far" if p.loser_half == "near" else "near") == _HALF_OF[m.ganador] for m, p in known)
    return {"marks": len(pairs), "end_offset": _offsets(off),
            "within_tol": {"end": _ratio(sum(abs(x) <= tol_s + _EPS for x in off), len(off))},
            "winner": {"unknown": _ratio(len(pairs) - len(known), len(pairs)),
                       "correct": _ratio(correct, len(known))}}


def measure(config_path: str | Path, root: str | Path) -> dict[str, Any]:
    """La única medida en el tramo de medir (D6). Se niega, sin escribir nada, si ya se midió, si no hay perfil, si
    hay cambios sin commit o si alguna entrada no es la fijada."""
    cfg, root = load_config(config_path), Path(root)
    out, aggregate = root / cfg["measure"], root / cfg["aggregate"]
    for name, path in ((cfg["measure"], out), (cfg["aggregate"], aggregate)):
        if path.exists():
            raise RealError(f"{name} ya existe: la medida se hace una sola vez")
    profile = cfg.get("profile")
    if not profile:
        raise RealError("la configuración no tiene el perfil ajustado: ejecuta fit y haz commit")
    git = git_info(root)
    if git["sha"] is None or git["dirty"]:
        raise RealError("hay cambios sin commit (o no hay git): la medida necesita el perfil y el código fijados")
    for name in cfg["inputs"]:
        check_input(cfg, root, name)
    serve_params = _serve_params(cfg, root)
    marks = _marks(cfg, root)
    data = _cache(cfg, root)
    point_params = ServePointParams(**profile["params"])
    report = report_points(check_input(cfg, root, "report").read_bytes())
    sides = _sides(cfg, root)
    tracks = player_tracks(data.t, data.feet, serve_params)

    def points_of(serves: ServeResult) -> list[ServePoint]:
        result = points_from_serves(serves, data.t, tracks, data.events, data.ball_seen, sides, point_params)
        if result.points is None:
            raise RealError(f"sin datos de saques ({result.reason})")
        return result.points

    with_ball = points_of(serves_from_tracks(data.t, tracks, data.events, data.ball_seen, serve_params,
                                             data.frame_idx))
    players_only = points_of(serves_from_tracks(data.t, tracks, params=serve_params, frame_idx=data.frame_idx))
    t294 = [EmittedPoint(float(p["start"]), float(p["end"]), (float(p["start"]),), p["loser_half"]) for p in report]
    players, ball = cfg["labels"]["players"], cfg["labels"]["ball"]
    variants = {"i": ("saques con jugadores y pelota", _emitted(with_ball)),
                "ii": ("saques sólo con jugadores; fin con pelota y parada", _emitted(players_only)),
                "iii": ("puntos de T-294", t294)}
    rows = {}
    for key, (label, emitted) in variants.items():
        rows[key] = {"label": f"{label}; {players}; {ball}",
                     **score_points(marks, emitted, cfg["cut_s"], cfg["tol_s"], cfg["fp_margin_s"])}
    rows["i"]["verdict"] = verdict(rows["i"], cfg["rule"], cfg["min_marks_rule"])
    per_mark = points_of(_serves_at([m.inicio for m in marks], serve_params))
    rows["iv"] = {"label": f"informativa: saques = cada marca (no es una cifra del sistema); {players}; {ball}",
                  **_mark_row(marks, per_mark, cfg["cut_s"], cfg["tol_s"])}

    points_path = out.parent / POINTS_FILE
    points_path.parent.mkdir(parents=True, exist_ok=True)
    points_path.write_text(_dumps({"points": [p.to_dict() for p in with_ball]}), encoding="utf-8")
    hashes = {name: entry["sha256"] for name, entry in cfg["inputs"].items()}
    doc = {"schema": MEASURE_SCHEMA, "commit": git["sha"], "cut_s": cfg["cut_s"], "tol_s": cfg["tol_s"],
           "fp_margin_s": cfg["fp_margin_s"], "marks_total": len(marks), "params": asdict(point_params),
           "emitted_total": len(with_ball), "rows": rows,
           "sha256": {**hashes, "measured_points": sha256_file(points_path)}}
    text = _dumps(doc)
    aggregate.parent.mkdir(parents=True, exist_ok=True)
    aggregate.write_text(text, encoding="utf-8")
    out.write_text(text, encoding="utf-8")
    return doc


# ------------------------------------------------------------------------------------------------- cortes
def cut(config_path: str | Path, root: str | Path, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Un clip por punto de la fila (i) en `<work>/clips/`, con `points.json` y `clips.sha256` (D7). Se preparan en
    una carpeta temporal y sólo se mueven si todo ha ido bien. No escribe hoja de revisión."""
    cfg, root = load_config(config_path), Path(root)
    work = root / cfg["work"]
    finals = [work / name for name in ("clips", "points.json", "clips.sha256")]
    for path in finals:
        if path.exists():
            raise RealError(f"{path.name} ya existe en {cfg['work']}: muévelo antes de cortar")
    out = root / cfg["measure"]
    if not out.is_file():
        raise RealError(f"falta {cfg['measure']}: los cortes van después de medir")
    measured = json.loads(out.read_text(encoding="utf-8"))
    if not cfg.get("profile") or measured["params"] != asdict(ServePointParams(**cfg["profile"]["params"])):
        raise RealError("el perfil de la configuración no es el perfil medido")
    points_path = out.parent / POINTS_FILE
    if not points_path.is_file() or sha256_file(points_path) != measured["sha256"]["measured_points"]:
        raise RealError("SHA-256 de los puntos distinto del de la medida")
    video = check_input(cfg, root, "video")
    entry, margins = cfg["inputs"]["video"], cfg["clips"]
    try:
        check_pts(video, entry["frames"], entry["fps"], ffprobe)
        fps, n_frames, avg_fps, _ = video_facts(video, None, ffprobe=ffprobe)
    except (InputError, ValueError) as e:
        raise RealError(str(e)) from e
    if fps != entry["fps"] or n_frames != entry["frames"]:
        raise RealError(f"el vídeo tiene {n_frames} fotogramas a {fps} fps y se esperaban {entry['frames']}")
    free = shutil.disk_usage(work).free / 1e9
    if free < margins["min_free_gb"]:
        raise RealError(f"hay {free:.1f} GB libres y hacen falta {margins['min_free_gb']:g}")
    points = json.loads(points_path.read_text(encoding="utf-8"))["points"]
    try:
        plan = plan_clips([p["point"] for p in points], fps, n_frames, margins["before_s"], margins["after_s"], video,
                          avg_fps=avg_fps)
    except ValueError as e:
        raise RealError("plan de cortes no válido: algún punto queda fuera del vídeo") from e
    staging = work / _STAGING
    shutil.rmtree(staging, ignore_errors=True)  # de una pasada cortada: esa carpeta sólo la escribe esta orden
    staging.mkdir(parents=True)
    try:
        try:
            cut_clips(plan, staging / "clips", ffmpeg=ffmpeg, ffprobe=ffprobe)
        except ClipError as e:
            raise RealError(f"no se pudo cortar el {str(e).split(':')[0]}") from e
        hashes = "".join(f"{sha256_file(staging / 'clips' / c['file'])}  clips/{c['file']}\n" for c in plan["clips"])
        (staging / "clips.sha256").write_text(hashes, encoding="utf-8")
        shutil.copyfile(points_path, staging / "points.json")
        for path in finals:
            (staging / path.name).rename(path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"clips": len(plan["clips"]), "clips_sha256": sha256_file(work / "clips.sha256"),
            "points_sha256": sha256_file(work / "points.json")}
