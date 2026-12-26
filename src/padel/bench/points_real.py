"""Puntos en vídeo real con un detector provisional (T-294, D2-D5): `detections.jsonl`, `calib.json` y cortes.

Lado export/detect, fuera de `analytics`/`tracking`: abre vídeo y predicciones guardadas. Los valores de la tarea salen
de `benchmarks/points/t294.json`. Con datos `research_only`, lo que se escribe vive en `runs/` y lo que se imprime son
sólo recuentos, SHA-256 y errores agregados.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates, median_filter

from padel.analytics.points import PointRules, points_to_dict
from padel.analytics.rallies import RallyRules, rallies_to_dict
from padel.analytics.report import validate_report
from padel.analyze import default_params
from padel.bench import points_review, pt100
from padel.bench.b03_range import sha256_file
from padel.bench.b03_result import read_candidates
from padel.bench.pt100 import N_KEYPOINTS, frame_index
from padel.bench.result import git_info
from padel.clips import ClipError, cut_clips, plan_clips, video_facts
from padel.court import SERVICE_Y_FAR, SERVICE_Y_NEAR, CourtCalibration
from padel.detection.ball_select import select_raw
from padel.detection.detect import detect_video
from padel.detections_io import iter_detections, read_detections
from padel.types import BallDetection, PlayerDetection
from padel.video import VideoReader

CONFIG_SCHEMA = "padel.points_config/1"
DETECTIONS_NAME = "detections.jsonl"
CALIB_NAME, CALIB_REPORT_NAME = "calib.json", "calib_report.json"
ALIGN_NAME = "align_report.json"
REPORT_PATH = "analysis/report.json"  # `padel analyze --out <work>/analysis`
PARAMS_PATH = "analysis/analyze_params.json"
STAGING_DIR, CUT_ERROR_NAME = ".review.partial", "cut_error.txt"
PTS_TOL_FRAMES = 0.25  # D3: `cut_clips` busca a medio fotograma, así que por debajo el corte empieza donde toca
CALIB_SOURCES = ("pt100", "pt100_aligned", "padel_calib")
REVIEW_DIR, CLIPS_DIR, HASHES_NAME = "review", "clips", "clips.sha256"
PLAYERS_NOTE = "etiquetas de pose de PT100 (verdad, no detección)"
GROUPS = ("service_near", "service_far", "center_near", "center_far")
ALONG_STEP_M = 0.02  # muestreo a lo largo de cada tramo para su perfil medio


class InputError(RuntimeError):
    """Una entrada no es la fijada o la salida no la cumple: código 2 y no se escribe nada."""


class CalibRejected(RuntimeError):
    """La calibración no cumple la regla de D4: código 3 y no se escribe `calib.json`."""


class PoseMisaligned(RuntimeError):
    """Las etiquetas de pose no casan con los fotogramas del vídeo (D2): código 3 y no hay `detections.jsonl`."""


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("schema") != CONFIG_SCHEMA:
        raise InputError(f"{path}: se esperaba un fichero {CONFIG_SCHEMA}")
    return cfg


def check_sha(path: str | Path, expected: str, what: str) -> str:
    if not Path(path).is_file():
        raise InputError(f"falta {what}: {path}")
    got = sha256_file(Path(path))
    if got != expected:
        raise InputError(f"SHA-256 de {what} distinto del fijado ({got} en vez de {expected})")
    return got


# ------------------------------------------------------------------------------------------ detecciones (D2, D3)
def load_pose_players(path: str | Path) -> dict[int, list[PlayerDetection]]:
    """`{fotograma: jugadores}` de `*_pose.json` (COCO): todas las anotaciones, en orden de `id`."""
    pose = json.loads(Path(path).read_text(encoding="utf-8"))
    index = {int(im["id"]): frame_index(im.get("file_name", ""), int(im["id"])) for im in pose["images"]}
    out: dict[int, list[PlayerDetection]] = {}
    for a in sorted(pose["annotations"], key=lambda a: int(a["id"])):
        x, y, w, h = (float(v) for v in a["bbox"])
        flat = [float(v) for v in a["keypoints"]]
        if len(flat) != 3 * N_KEYPOINTS:
            raise InputError(f"anotación {a['id']}: {len(flat) // 3} keypoints en vez de {N_KEYPOINTS}")
        kps = [(u, v, 1.0 if vis > 0 else 0.0) for u, v, vis in zip(flat[::3], flat[1::3], flat[2::3], strict=True)]
        out.setdefault(index[int(a["image_id"])], []).append(PlayerDetection((x, y, x + w, y + h), 1.0, kps))
    return out


class LabelPlayers:
    """Detector de jugadores que no mira la imagen: sirve la etiqueta de `frame.index`."""

    pixel_format = "rgb24"

    def __init__(self, by_frame: dict[int, list[PlayerDetection]]):
        self.by_frame = by_frame

    def detect(self, frames: Sequence) -> list[list[PlayerDetection]]:
        return [list(self.by_frame.get(f.index, ())) for f in frames]


class CandidateBall:
    """Detector de pelota que sirve el candidato elegido (`select_raw`) de `frame.index`; la confianza es su score."""

    pixel_format = "rgb24"
    window = 1

    def __init__(self, cands: dict[int, list | None], threshold: float):
        self.cands, self.threshold = cands, threshold

    def detect(self, windows: Sequence[tuple]) -> list[BallDetection | None]:
        picks = select_raw([self.cands.get(w[0].index) for w in windows], self.threshold)
        return [None if c is None else BallDetection(c[0], c[1], c[2]) for c in picks]


def check_pts(video: str | Path, n_frames: int, fps: float, ffprobe: str = "ffprobe") -> None:
    """Fps constante o `InputError`: los PTS de los paquetes (sin decodificar), ordenados, van a `i/fps` del primero."""
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
           "-i", str(Path(video).resolve())]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise InputError(f"no se pudieron leer los PTS del vídeo con {ffprobe}") from e
    if res.returncode != 0:
        raise InputError(f"ffprobe falló leyendo los PTS: {res.stderr.strip()[-200:]}")
    try:
        pts = np.sort(np.array([float(ln.split(",")[0]) for ln in res.stdout.split()], float))
    except ValueError as e:
        raise InputError("hay paquetes de vídeo sin PTS") from e
    if len(pts) != n_frames:
        raise InputError(f"el vídeo tiene {len(pts)} paquetes de vídeo y se esperaban {n_frames} fotogramas")
    worst = float(np.abs((pts - pts[0]) - np.arange(n_frames) / fps).max()) * fps
    if not worst <= PTS_TOL_FRAMES:
        raise InputError(f"fps no constante: un PTS se aparta {worst:.2f} fotogramas de i/{fps:g} (máximo "
                         f"{PTS_TOL_FRAMES:g})")


def measure_pose_lag(grays: Sequence[np.ndarray], indices: Sequence[int], players: dict[int, list[PlayerDetection]],
                     c: dict[str, Any]) -> dict[str, Any]:
    """Desfase de las etiquetas de pose con el vídeo, por tercio (D2). `grays` = fotogramas `indices` a mitad de
    resolución.

    El desfase es el `k` con el que las cajas etiquetadas en `t + k` contienen más diferencia con el fondo (mediana de
    uno de cada tres fotogramas). El informe no lleva nada por fotograma."""
    max_lag = c["max_lag"]
    lags = range(-max_lag, max_lag + 1)
    background = np.median(np.stack(grays[::3]), axis=0).astype(np.float32)
    h, w = background.shape
    boxes: dict[int, np.ndarray] = {}

    def boxes_at(frame: int) -> np.ndarray:
        if frame not in boxes:
            b = np.array([p.bbox for p in players.get(frame, ())], float).reshape(-1, 4)
            b = np.clip(np.rint(b / 2.0).astype(int), 0, [w, h, w, h])
            boxes[frame] = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]
        return boxes[frame]

    scores = np.full((len(indices), len(lags)), np.nan)
    for i, (gray, t) in enumerate(zip(grays, indices, strict=True)):
        per_lag = [boxes_at(t + k) for k in lags]
        if not all(len(b) for b in per_lag):
            continue
        area = np.zeros((h + 1, w + 1))
        area[1:, 1:] = np.minimum(np.abs(gray - background), c["diff_cap"]).cumsum(0, dtype=np.float64).cumsum(1)
        for j, b in enumerate(per_lag):
            x1, y1, x2, y2 = b.T
            total = area[y2, x2] - area[y1, x2] - area[y2, x1] + area[y1, x1]
            scores[i, j] = float(np.mean(total / ((x2 - x1) * (y2 - y1))))
    thirds = []
    for part in np.array_split(np.arange(len(indices)), 3):
        used = scores[part][~np.isnan(scores[part, 0])]
        mean = used.mean(axis=0) if len(used) else None
        thirds.append({"n_frames": len(part), "n_used": len(used),
                       "lag": None if mean is None else int(np.argmax(mean)) - max_lag,
                       "scores": None if mean is None else [round(float(v), 4) for v in mean]})
    reason = None
    if any(t["n_used"] < c["min_used_fraction"] * t["n_frames"] for t in thirds):
        reason = "menos fotogramas con caja en todos los desfases de los necesarios en algún tercio"
    elif any(t["lag"] is None or abs(t["lag"]) > c["tolerance_frames"] for t in thirds):
        reason = (f"desfase de {', '.join(str(t['lag']) for t in thirds)} fotogramas por tercio; máximo "
                  f"±{c['tolerance_frames']}")
    return {"ok": reason is None, "reason": reason, "tolerance_frames": c["tolerance_frames"],
            "k_range": [-max_lag, max_lag], "thirds": thirds}


def run_pose_align(cfg: dict[str, Any], work: Path, players: dict[int, list[PlayerDetection]]) -> dict[str, Any]:
    """Escribe `work/align_report.json`; `PoseMisaligned` si algún tercio no cumple D2."""
    c, video = cfg["pose_align"], cfg["video"]
    indices = [int(i) for i in np.rint(np.linspace(c["first_frame"], video["frames"] - 1, c["n_frames"]))]
    report = measure_pose_lag(read_gray_frames(work / video["file"], indices, step=2), indices, players, c)
    (work / ALIGN_NAME).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if not report["ok"]:
        raise PoseMisaligned(report["reason"])
    return report


def expected_meta(cfg: dict[str, Any]) -> dict[str, Any]:
    """`meta` de `detections.jsonl` que corresponde a la configuración (sin `detector`, sin pelota: T-303)."""
    det = cfg.get("detector")
    shas = {"video": cfg["video"]["sha256"], "pose": cfg["pose"]["sha256"]}
    if det is not None:
        shas = {"video": shas["video"], "candidates": det["candidates_sha256"], "pose": shas["pose"],
                "weights": det["weights_sha256"]}
    return {
        "label": cfg["label"], "players": PLAYERS_NOTE, "sha256": shas,
        "detector": None if det is None else {k: det[k] for k in ("model", "seed", "selection", "threshold", "commit",
                                                                   "mlflow_run")},
    }


def _read_ball(det: dict[str, Any], video: dict[str, Any]) -> CandidateBall:
    """Detector de pelota a partir de las predicciones guardadas, comprobadas contra la configuración."""
    header, cands, _ = read_candidates(det["candidates"])
    for key, want, what in (("model", det["model"], "el modelo"),
                            ("weights_sha256", det["weights_sha256"], "el SHA-256 de los pesos"),
                            ("video_sha256", video["sha256"], "el SHA-256 del vídeo")):
        if header.get(key) != want:
            raise InputError(f"la cabecera de las predicciones no casa con la configuración en {what}")
    if set(cands) != set(range(video["frames"])):
        raise InputError(f"las predicciones no cubren los {video['frames']} fotogramas del vídeo ({len(cands)})")
    return CandidateBall(cands, det["threshold"])


def run_detections(cfg: dict[str, Any], work: str | Path, *, ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Escribe `work/detections.jsonl` por la ruta de T-030, lo relee y exige la forma fijada.

    Sin `cfg["detector"]` (T-303) no se lee ningún candidato, no hay pelota y el fichero sólo vale si tiene los
    recuentos de `cfg["expected"]`."""
    work = Path(work)
    video, det = cfg["video"], cfg.get("detector")
    if det is not None and det["selection"] != "raw":
        raise InputError(f"selección no admitida: {det['selection']!r} (sólo raw)")
    check_sha(work / video["file"], video["sha256"], "el vídeo")
    if det is not None:
        check_sha(det["candidates"], det["candidates_sha256"], "las predicciones")
    check_sha(cfg["pose"]["path"], cfg["pose"]["sha256"], "las etiquetas de pose")
    n = video["frames"]
    ball = None if det is None else _read_ball(det, video)
    check_pts(work / video["file"], n, video["fps"], ffprobe)
    players = load_pose_players(cfg["pose"]["path"])
    try:
        align = run_pose_align(cfg, work, players)
    except PoseMisaligned:
        (work / DETECTIONS_NAME).unlink(missing_ok=True)  # de una pasada anterior
        raise
    meta = expected_meta(cfg)
    out, tmp = work / DETECTIONS_NAME, work / f".checking-{DETECTIONS_NAME}"
    try:
        detect_video(work / video["file"], tmp, LabelPlayers(players), ball, meta=meta)
        header, frames = read_detections(tmp)
        if len(frames) != n or any(f.frame != i for i, f in enumerate(frames)):
            wanted = f"se esperaban {n}" if det is None else f"las predicciones son de {n}"
            raise InputError(f"el vídeo da {len(frames)} fotogramas y {wanted}: ffmpeg y OpenCV no numeran igual (no "
                             f"se desplazan índices)")
        if header.fps != video["fps"] or list(header.image_size) != video["image_size"]:
            raise InputError(f"vídeo a {header.fps} fps y {list(header.image_size)}: se esperaba {video['fps']} fps y "
                             f"{video['image_size']}")
        stats = {"records": len(frames), "players": sum(len(f.players) for f in frames),
                 "frames_without_players": sum(not f.players for f in frames),
                 "frames_with_ball": sum(f.ball is not None for f in frames),
                 "pose_lags": [t["lag"] for t in align["thirds"]]}
        if det is None:
            got = {k: stats[k] for k in ("records", "players", "frames_with_ball")}
            want = {**cfg["expected"], "frames_with_ball": 0}
            if got != want:
                raise InputError(f"recuentos distintos de los esperados: {got} en vez de {want}")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return stats


# ------------------------------------------------------------------------------------------ calibración (D4)
def painted_segments(c: dict[str, Any]) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]]:
    """`(grupo, p0, p1, normal, alcance)` en metros: las dos líneas de saque y la central, en tramos."""
    step = c["segment_m"]

    def cut(lo: float, hi: float) -> list[tuple[float, float]]:
        return [(lo + k * step, lo + (k + 1) * step) for k in range(round((hi - lo) / step))]

    out = []
    for group, y in (("service_near", SERVICE_Y_NEAR), ("service_far", SERVICE_Y_FAR)):
        for lo, hi in c["service_x_ranges"]:
            out += [(group, np.array([a, y]), np.array([b, y]), np.array([0.0, 1.0]), c["service_reach_m"])
                    for a, b in cut(lo, hi)]
    for group in ("center_near", "center_far"):
        lo, hi = c[f"{group}_y_range"]
        out += [(group, np.array([5.0, a]), np.array([5.0, b]), np.array([1.0, 0.0]), c["center_reach_m"])
                for a, b in cut(lo, hi)]
    return out


def _measure_segment(gray: np.ndarray, calib: CourtCalibration, p0: np.ndarray, p1: np.ndarray, normal: np.ndarray,
                     reach: float, c: dict[str, Any]) -> tuple[float, float] | None:
    """`(error con signo en m, error en px)` del tramo, o `None` si su perfil no da una línea clara."""
    step = c["profile_step_m"]
    k = round(reach / step)
    offsets = np.arange(-k, k + 1) * step
    length = float(np.linalg.norm(p1 - p0))
    n_along = max(round(length / ALONG_STEP_M), 1)
    along = p0 + ((np.arange(n_along) + 0.5) / n_along)[:, None] * (p1 - p0)
    uv = calib.to_image((along[None] + offsets[:, None, None] * normal).reshape(-1, 2))
    h, w = gray.shape
    if not (np.isfinite(uv).all() and (uv >= 0).all() and (uv <= [w - 1, h - 1]).all()):
        return None
    values = map_coordinates(gray, [uv[:, 1], uv[:, 0]], order=1, output=np.float64)
    profile = values.reshape(len(offsets), n_along).mean(axis=1)
    size = 2 * round(c["background_window_m"] / step / 2) + 1
    rest = profile - median_filter(profile, size=size)
    mad = float(np.median(np.abs(rest - np.median(rest))))
    peak = int(np.argmax(rest))
    if rest[peak] <= max(c["min_contrast"], c["mad_factor"] * 1.4826 * mad):
        return None
    away = np.abs(offsets - offsets[peak]) > c["second_peak_dist_m"]
    if (rest[away] > c["second_peak_ratio"] * rest[peak]).any():
        return None
    mid = (p0 + p1) / 2.0
    at_peak = calib.to_image(np.array([mid + offsets[peak] * normal, mid + (offsets[peak] + step) * normal]))
    px_per_m = float(np.linalg.norm(at_peak[1] - at_peak[0])) / step
    near = np.abs(offsets - offsets[peak]) <= max(c["centroid_window_m"], c["centroid_window_px"] / px_per_m)
    weights = np.clip(rest[near], 0.0, None)
    error = float((weights * offsets[near]).sum() / weights.sum())
    ends = calib.to_image(np.array([mid, mid + error * normal]))
    return error, float(np.linalg.norm(ends[1] - ends[0]))


def _measure_segments(gray: np.ndarray, calib: CourtCalibration,
                      c: dict[str, Any]) -> list[tuple[str, np.ndarray, tuple[float, float] | None]]:
    """`(grupo, centro nominal del tramo, medida o None)` de todos los tramos."""
    return [(group, (p0 + p1) / 2.0, _measure_segment(gray, calib, p0, p1, normal, reach, c))
            for group, p0, p1, normal, reach in painted_segments(c)]


def _group_stats(segments: list, c: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Por grupo (mitad y línea): tramos, mediana con signo y mediana, p90 y máximo del error en cm y en px."""
    out = {}
    for group in GROUPS:
        mine = [got for g, _, got in segments if g == group]
        errors = np.array([got for got in mine if got is not None]).reshape(-1, 2)
        stats: dict[str, Any] = {"n_segments": len(mine), "n_measured": len(errors),
                                 "valid": len(errors) >= c["min_segment_fraction"] * len(mine)}
        for unit, values in (("cm", 100.0 * np.abs(errors[:, 0])), ("px", errors[:, 1])):
            for name, fn in (("median", np.median), ("p90", lambda v: np.percentile(v, 90)), ("max", np.max)):
                stats[f"{name}_{unit}"] = float(fn(values)) if len(values) else None
        stats["signed_median_m"] = float(np.median(errors[:, 0])) if len(errors) else None
        out[group] = stats
    return out


def measure_painted_lines(gray: np.ndarray, calib: CourtCalibration, c: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Estadísticas por grupo de las líneas pintadas vistas en `gray` con `calib`."""
    return _group_stats(_measure_segments(gray, calib, c), c)


def _corner_error(segments: list, c: dict[str, Any]) -> tuple[float | None, str | None]:
    """`(mayor error extrapolado en las esquinas y el centro en m, None)` o `(None, mitad sin medida)`.

    Error en `y`: recta en `x` por las medianas de las dos mitades de cada línea de saque y recta en `y` entre las dos
    líneas. Error en `x`: recta en `y` por las medianas de los dos grupos de la central."""
    cells: dict[tuple[str, str], list] = {}
    for group, mid, got in segments:
        side = ("izquierda" if mid[0] < 5.0 else "derecha") if group.startswith("service") else ""
        cells.setdefault((group, side), []).append(None if got is None else (mid[0], mid[1], got[0]))
    med = {}
    for (group, side), rows in cells.items():
        found = [r for r in rows if r is not None]
        if not found or len(found) < c["min_segment_fraction"] * len(rows):
            return None, f"{group} {side}".strip()
        med[group, side] = np.median(np.array(found), axis=0)  # (x, y, error)

    def line(a: float, b: float, at_a: float, at_b: float, at: float) -> float:
        return a + (b - a) * (at - at_a) / (at_b - at_a)

    worst = 0.0
    for x, y in ((0.0, 0.0), (10.0, 0.0), (10.0, 20.0), (0.0, 20.0), (5.0, 10.0)):
        near, far = (line(med[g, "izquierda"][2], med[g, "derecha"][2], med[g, "izquierda"][0],
                          med[g, "derecha"][0], x) for g in ("service_near", "service_far"))
        cn, cf = med["center_near", ""], med["center_far", ""]
        ex, ey = line(cn[2], cf[2], cn[1], cf[1], y), line(near, far, SERVICE_Y_NEAR, SERVICE_Y_FAR, y)
        worst = max(worst, float(np.hypot(ex, ey)))
    return worst, None


def _median_image(images: Sequence[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(images), axis=0).astype(np.float32)


def _failing(stats: dict[str, dict], tolerance: float) -> list[str]:
    """Grupos sin medida válida o con |mediana| sobre la tolerancia."""
    return [g for g in GROUPS if not stats[g]["valid"] or abs(stats[g]["signed_median_m"]) > tolerance]


def _align(start: CourtCalibration, fit: dict[str, dict]) -> tuple[CourtCalibration, dict[str, float]]:
    """`x' = x + tx`, `y' = s·y + b` para que las dos líneas de saque medidas caigan en su sitio."""
    near, far = (fit[g]["signed_median_m"] for g in ("service_near", "service_far"))
    s = (SERVICE_Y_FAR - SERVICE_Y_NEAR) / (SERVICE_Y_FAR - SERVICE_Y_NEAR + far - near)
    b = SERVICE_Y_NEAR - s * (SERVICE_Y_NEAR + near)
    tx = -(fit["center_near"]["signed_median_m"] + fit["center_far"]["signed_median_m"]) / 2.0
    A = np.array([[1.0, 0.0, tx], [0.0, s, b], [0.0, 0.0, 1.0]])
    aligned = CourtCalibration(A @ start.H_img2court, image_size=start.image_size, k1=start.k1)
    return aligned, {"s": s, "b": b, "tx": tx}


def calibrate(images: Sequence[np.ndarray], start: CourtCalibration, c: dict[str, Any],
              *, align: bool = True) -> tuple[CourtCalibration | None, dict[str, Any]]:
    """Regla de D4 sobre los fotogramas en gris (en orden): los pares ajustan y los impares comprueban.

    Devuelve `(calibración, informe)`; `None` si se rechaza, con el motivo en `informe["reason"]`. Con `align=False`
    (clics de `padel calib`) la de entrada sólo se mide."""
    tol, corner_tol = c["tolerance_m"], c["corner_tolerance_m"]
    fit_images, check_images = images[0::2], images[1::2]
    check = _median_image(check_images)
    report: dict[str, Any] = {"decision": "rejected", "reason": None, "tolerance_m": tol,
                              "corner_tolerance_m": corner_tol, "width_checked": False, "before": None,
                              "after": None, "extrapolated_m": {"before": None, "after": None}, "thirds": None,
                              "correction": None}

    def reject(reason: str) -> tuple[None, dict[str, Any]]:
        report["reason"] = reason
        return None, report

    def measure(when: str, calib: CourtCalibration) -> list[str]:
        """Mide en los fotogramas de comprobación y devuelve lo que incumple la regla."""
        segments = _measure_segments(check, calib, c)
        stats = report[when] = _group_stats(segments, c)
        invalid = [g for g in GROUPS if not stats[g]["valid"]]
        if invalid:
            return [f"menos tramos medidos de los necesarios en {', '.join(invalid)}"]
        corner, missing = _corner_error(segments, c)
        if missing:
            return [f"mitad de línea sin medida suficiente: {missing}"]
        report["extrapolated_m"][when] = corner
        bad = []
        if _failing(stats, tol):
            bad.append(f"sobre {tol} m en {', '.join(_failing(stats, tol))}")
        if corner > corner_tol:
            bad.append(f"error extrapolado a las esquinas {corner:.3f} m, sobre {corner_tol} m")
        return bad

    bad = measure("before", start)
    if report["extrapolated_m"]["before"] is None:  # sin medida suficiente: no hay nada que ajustar
        return reject("; ".join(bad))
    final, decision = start, "pt100" if align else "padel_calib"
    if bad:
        if not align:
            return reject("; ".join(bad))
        fit = measure_painted_lines(_median_image(fit_images), start, c)
        invalid = [g for g in GROUPS if not fit[g]["valid"]]
        if invalid:
            return reject(f"menos tramos medidos de los necesarios al ajustar en {', '.join(invalid)}")
        final, report["correction"] = _align(start, fit)
        lo, hi = c["scale_range"]
        if not lo <= report["correction"]["s"] <= hi:
            return reject(f"escala {report['correction']['s']:.4f} fuera de [{lo}, {hi}]")
        decision = "pt100_aligned"
        bad = measure("after", final)
        if bad:
            return reject(f"tras corregir: {'; '.join(bad)}")
    else:
        report["after"] = report["before"]
        report["extrapolated_m"]["after"] = report["extrapolated_m"]["before"]
    thirds = [measure_painted_lines(_median_image([check_images[i] for i in part]), final, c)
              for part in np.array_split(np.arange(len(check_images)), 3)]
    report["thirds"] = {g: [t[g]["signed_median_m"] for t in thirds] for g in GROUPS}
    moved = [g for g in GROUPS
             if not all(t[g]["valid"] for t in thirds) or np.ptp(report["thirds"][g]) > c["thirds_tolerance_m"]]
    if moved:
        return reject(f"la medida cambia entre tercios del partido (¿la cámara se movió?): {', '.join(moved)}")
    report["decision"] = decision
    return final, report


def read_gray_frames(video: str | Path, indices: Sequence[int], step: int = 1) -> list[np.ndarray]:
    """Los fotogramas `indices` (crecientes) en gris uint8, en una sola pasada; uno de cada `step` píxeles por eje."""
    wanted = set(indices)
    out: list[np.ndarray] = []
    with VideoReader(video) as reader:
        for frame in reader:
            if frame.index in wanted:
                rgb = frame.image[::step, ::step].astype(np.float32)
                out.append(np.rint(rgb @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.uint8))
                if len(out) == len(wanted):
                    break
    if len(out) != len(wanted):
        raise InputError(f"el vídeo no tiene todos los fotogramas pedidos ({len(out)} de {len(wanted)})")
    return out


def run_calib(cfg: dict[str, Any], work: str | Path, start_path: str | Path | None = None) -> dict[str, Any]:
    """Escribe `work/calib_report.json` siempre y `work/calib.json` sólo si cumple D4 (`CalibRejected` si no)."""
    work = Path(work)
    c, video = cfg["calib"], cfg["video"]
    check_sha(work / video["file"], video["sha256"], "el vídeo")
    if start_path is None:
        for key, what in (("homography", "la homografía"), ("pose", "las etiquetas de pose")):
            check_sha(cfg[key]["path"], cfg[key]["sha256"], what)
        clip = pt100.load_clip(cfg["homography"]["path"], cfg["pose"]["path"], cfg["video"]["file"])
        start = pt100.calibration(clip, b_y=c["b_y"])
    else:
        start = CourtCalibration.load(start_path)
    if list(start.image_size or ()) != video["image_size"]:
        raise InputError(f"la calibración es de {start.image_size} y el vídeo de {video['image_size']}")
    indices = [int(i) for i in np.rint(np.linspace(c["first_frame"], video["frames"] - 1, c["n_frames"]))]
    final, report = calibrate(read_gray_frames(work / video["file"], indices), start, c, align=start_path is None)
    (work / CALIB_REPORT_NAME).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    out = work / CALIB_NAME
    out.unlink(missing_ok=True)
    if final is None:
        raise CalibRejected(report["reason"])
    tmp = out.with_suffix(".tmp")
    final.save(tmp)
    doc = {**json.loads(tmp.read_text()), "source": report["decision"]}
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return report


# ------------------------------------------------------------------------------------------ cortes y hoja (D5, D6)
def report_points(raw: bytes) -> list[dict]:
    """`start`, `end`, causa, regla y ganador de `report["points"]["points"]` (no de `ball.rallies`)."""
    try:
        report = json.loads(raw.decode("utf-8"))
        validate_report(report)
    except ValueError as e:  # sólo el puntero: el resto del mensaje puede llevar valores del informe
        raise InputError(f"report.json no válido en {str(e).split(':')[0][:80]}") from e
    section = report.get("points")
    if section is None:
        raise InputError("report.json no tiene la sección de puntos (es nula)")
    if not section["points"]:
        raise InputError("report.json no tiene ningún punto")
    return [entry["point"] for entry in section["points"]]


def _winner_half(point: dict) -> str:
    """La mitad ganadora es la contraria a la que pierde."""
    if point["winner"] == "unknown" or point["loser_half"] is None:
        return points_review.UNKNOWN
    return points_review.FAR if point["loser_half"] == "near" else points_review.NEAR


def check_chain(cfg: dict[str, Any], work: Path, report_raw: bytes) -> tuple[str, dict[str, str]]:
    """Informe, detecciones y calibración son de la misma cadena y con los parámetros por defecto (D5), y la pose de
    las detecciones pasó la alineación (D2).

    Devuelve `(source de la calibración, SHA-256 de cada fichero de la cadena)`."""
    paths = {"detections": work / DETECTIONS_NAME, "calib": work / CALIB_NAME, "analyze_params": work / PARAMS_PATH}
    calib_report = work / CALIB_REPORT_NAME
    align_report = work / ALIGN_NAME
    for path in (*paths.values(), calib_report, align_report):
        if not path.is_file():
            raise InputError(f"falta {path}: la cadena no está completa")
    shas = {name: sha256_file(path) for name, path in paths.items()}

    def get(doc: Any, *keys: str) -> Any:
        for key in keys:
            doc = doc.get(key) if isinstance(doc, dict) else None
        return doc

    def load(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    if get(load(align_report), "ok") is not True:
        raise InputError(f"{ALIGN_NAME} no dice `ok`: la pose no está comprobada, repite `points detections`")
    params = load(paths["analyze_params"])
    if isinstance(params, dict) and params.get("points_from", "rallies") != "rallies":  # T-301
        raise InputError("analyze_params.json: points_from no es `rallies` (el informe no es el de por defecto): "
                         "repite `padel analyze` sin --points-from")
    for name in ("detections", "calib"):
        if get(params, "inputs", name, "sha256") != shas[name]:
            raise InputError(f"analyze_params.json es de otro {paths[name].name}: repite `padel analyze`")
    header, stream = iter_detections(paths["detections"])
    with stream:
        meta = header.meta
    want = expected_meta(cfg)
    for key in ("label", "detector", "sha256"):
        if get(meta, key) != want[key]:
            raise InputError(f"la cabecera de {DETECTIONS_NAME} no casa con la configuración en meta.{key}")
    source = get(load(paths["calib"]), "source")
    if source not in CALIB_SOURCES or source != get(load(calib_report), "decision"):
        raise InputError(f"el `source` de {CALIB_NAME} no es la decisión de {CALIB_REPORT_NAME}: pasa por "
                         f"`points calib`")
    for section, values in json.loads(json.dumps(default_params())).items():
        if get(params, section) != values:
            raise InputError(f"analyze_params.json: la sección {section} no tiene los parámetros por defecto")
    report = json.loads(report_raw.decode("utf-8"))
    for section, rules in (("points", points_to_dict([], PointRules())["rules"]),
                           ("rallies", rallies_to_dict([], RallyRules())["rules"])):
        if get(report, "meta", "params", section, "rules") != rules:
            raise InputError(f"report.json: las reglas de {section} no son las de por defecto")
    return source, shas


def run_cut(cfg: dict[str, Any], work: str | Path, *, config_path: str | Path, ffmpeg: str = "ffmpeg",
            ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Corta un clip por punto en `work/review/` y escribe la hoja. Con una hoja ya escrita no toca nada.

    Todo se prepara en `work/.review.partial/` y se renombra al final: `review/` sale entera o no sale."""
    if cfg.get("detector") is None:  # T-303: la configuración sin pelota no tiene informe ni hoja
        raise InputError("la configuración no tiene `detector`: no hay puntos que cortar")
    work = Path(work)
    review = work / REVIEW_DIR
    points_review.refuse_existing(review)
    if review.exists() and any(review.iterdir()):
        raise InputError(f"{review} ya existe con contenido y sin hoja: muévela antes de cortar")
    video = cfg["video"]
    report_path = work / REPORT_PATH
    if not report_path.is_file():
        raise InputError(f"falta {report_path}: ejecuta antes `padel analyze`")
    raw = report_path.read_bytes()
    points = report_points(raw)
    source = work / video["file"]
    video_sha = check_sha(source, video["sha256"], "el vídeo")
    calib_source, chain = check_chain(cfg, work, raw)
    check_pts(source, video["frames"], video["fps"], ffprobe)
    fps, n_frames, avg_fps, _ = video_facts(source, None, ffprobe=ffprobe)
    if fps != video["fps"] or n_frames != video["frames"]:
        raise InputError(f"el vídeo tiene {n_frames} fotogramas a {fps} fps y se esperaban {video['frames']} a "
                         f"{video['fps']}")
    margins = cfg["clips"]
    free = shutil.disk_usage(work).free / 1e9
    if free < margins["min_free_gb"]:
        raise InputError(f"hay {free:.1f} GB libres y hacen falta {margins['min_free_gb']:g}")
    try:
        plan = plan_clips(points, fps, n_frames, margins["before_s"], margins["after_s"], source, avg_fps=avg_fps)
    except ValueError as e:
        raise InputError("plan de cortes no válido: algún punto queda fuera del vídeo o sin tiempos") from e
    staging = work / STAGING_DIR
    shutil.rmtree(staging, ignore_errors=True)  # de una pasada cortada: esa carpeta sólo la escribe esta orden
    staging.mkdir()
    try:
        clips_dir = staging / CLIPS_DIR
        try:
            cut_clips(plan, clips_dir, ffmpeg=ffmpeg, ffprobe=ffprobe)
        except ClipError as e:
            (work / CUT_ERROR_NAME).write_text(f"{e}\n", encoding="utf-8")
            raise InputError(
                f"no se pudo cortar el {str(e).split(':')[0]}; detalle en {work / CUT_ERROR_NAME}") from e
        (staging / HASHES_NAME).write_text(
            "".join(f"{sha256_file(clips_dir / c['file'])}  {CLIPS_DIR}/{c['file']}\n" for c in plan["clips"]),
            encoding="utf-8")
        git = git_info(Path(__file__).resolve().parent)
        report_sha = hashlib.sha256(raw).hexdigest()
        provenance = {
            "commit": git["sha"], "dirty": git["dirty"], "calib_source": calib_source,
            "sha256": {"config": sha256_file(Path(config_path)), "video": video_sha,
                       "candidates": cfg["detector"]["candidates_sha256"],
                       "weights": cfg["detector"]["weights_sha256"], "pose": cfg["pose"]["sha256"], **chain,
                       "report": report_sha, "clips": sha256_file(staging / HASHES_NAME)},
        }
        sheet = cfg["sheet"]
        width = max(3, len(str(len(plan["clips"]))))
        doc = {
            "schema": points_review.POINTS_SCHEMA, "label": cfg["label"],
            "video": {"duration_s": float(Fraction(n_frames) / fps)},
            "tolerances": {"start_s": sheet["tolerance_start_s"], "end_s": sheet["tolerance_end_s"]},
            "margins": {"before_s": margins["before_s"], "after_s": margins["after_s"]},
            "report_sha256": report_sha, "provenance": provenance,
            "points": [{"id": f"p{c['clip']:0{width}d}", "clip": c["file"], "start_s": c["rally"]["start"],
                        "end_s": c["rally"]["end"], "clip_t_first_s": c["t_first_s"], "cause": c["rally"]["cause"],
                        "rule": c["rally"]["rule"], "winner_half": _winner_half(c["rally"])} for c in plan["clips"]],
        }
        points_review.write_sheet(staging, doc)
        os.replace(staging, review)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    names = (HASHES_NAME, points_review.POINTS_NAME, points_review.SHEET_NAME, points_review.MISSED_NAME)
    return {"points": len(points), "clips": len(plan["clips"]),
            "sha256": {name: sha256_file(review / name) for name in names}}
