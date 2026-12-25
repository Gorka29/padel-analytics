"""Puntos en vídeo real con un detector provisional (T-294, D2-D5): `detections.jsonl`, `calib.json` y cortes.

Lado export/detect, fuera de `analytics`/`tracking`: abre vídeo y predicciones guardadas. Todos los valores salen de
`benchmarks/points/t294.json`; aquí no hay ninguno. Con datos `research_only`, lo que se escribe vive en `runs/` y lo
que se imprime son sólo recuentos, SHA-256 y errores agregados.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates, median_filter

from padel.analytics.report import validate_report
from padel.bench import points_review, pt100
from padel.bench.b03_range import sha256_file
from padel.bench.b03_result import read_candidates
from padel.bench.pt100 import N_KEYPOINTS, frame_index
from padel.clips import INDEX_NAME, ClipError, cut_clips, plan_clips, video_facts
from padel.court import SERVICE_Y_FAR, SERVICE_Y_NEAR, CourtCalibration
from padel.detection.ball_select import select_raw
from padel.detection.detect import detect_video
from padel.detections_io import read_detections
from padel.types import BallDetection, PlayerDetection
from padel.video import VideoReader

CONFIG_SCHEMA = "padel.points_config/1"
DETECTIONS_NAME = "detections.jsonl"
CALIB_NAME, CALIB_REPORT_NAME = "calib.json", "calib_report.json"
REPORT_PATH = "analysis/report.json"  # `padel analyze --out <work>/analysis`
REVIEW_DIR, CLIPS_DIR, HASHES_NAME = "review", "clips", "clips.sha256"
PLAYERS_NOTE = "etiquetas de pose de PT100 (verdad, no detección)"
GROUPS = ("service_near", "service_far", "center_near", "center_far")
ALONG_STEP_M = 0.02  # muestreo a lo largo de cada tramo para su perfil medio


class InputError(RuntimeError):
    """Una entrada no es la fijada o la salida no la cumple: código 2 y no se escribe nada."""


class CalibRejected(RuntimeError):
    """La calibración no cumple la regla de D4: código 3 y no se escribe `calib.json`."""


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


def run_detections(cfg: dict[str, Any], work: str | Path) -> dict[str, int]:
    """Escribe `work/detections.jsonl` por la ruta de T-030, lo relee y exige la forma fijada."""
    work = Path(work)
    video, det = cfg["video"], cfg["detector"]
    if det["selection"] != "raw":
        raise InputError(f"selección no admitida: {det['selection']!r} (sólo raw)")
    shas = {
        "video": check_sha(work / video["file"], video["sha256"], "el vídeo"),
        "candidates": check_sha(det["candidates"], det["candidates_sha256"], "las predicciones"),
        "pose": check_sha(cfg["pose"]["path"], cfg["pose"]["sha256"], "las etiquetas de pose"),
        "weights": det["weights_sha256"],
    }
    n = video["frames"]
    _, cands, _ = read_candidates(det["candidates"])
    if set(cands) != set(range(n)):
        raise InputError(f"las predicciones no cubren los {n} fotogramas del vídeo ({len(cands)})")
    meta = {"label": cfg["label"], "players": PLAYERS_NOTE, "sha256": shas,
            "detector": {k: det[k] for k in ("model", "seed", "selection", "threshold", "commit", "mlflow_run")}}
    out, tmp = work / DETECTIONS_NAME, work / f".checking-{DETECTIONS_NAME}"
    try:
        detect_video(work / video["file"], tmp, LabelPlayers(load_pose_players(cfg["pose"]["path"])),
                     CandidateBall(cands, det["threshold"]), meta=meta)
        header, frames = read_detections(tmp)
        if len(frames) != n or any(f.frame != i for i, f in enumerate(frames)):
            raise InputError(f"el vídeo da {len(frames)} fotogramas y las predicciones son de {n}: ffmpeg y OpenCV "
                             f"no numeran igual (no se desplazan índices)")
        if header.fps != video["fps"] or list(header.image_size) != video["image_size"]:
            raise InputError(f"vídeo a {header.fps} fps y {list(header.image_size)}: se esperaba {video['fps']} fps y "
                             f"{video['image_size']}")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return {"records": len(frames), "players": sum(len(f.players) for f in frames),
            "frames_without_players": sum(not f.players for f in frames),
            "frames_with_ball": sum(f.ball is not None for f in frames)}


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


def measure_painted_lines(gray: np.ndarray, calib: CourtCalibration, c: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Por grupo (mitad y línea): tramos, mediana con signo y mediana, p90 y máximo del error en cm y en px."""
    segments = painted_segments(c)
    found: dict[str, list[tuple[float, float]]] = {g: [] for g in GROUPS}
    total = dict.fromkeys(GROUPS, 0)
    for group, p0, p1, normal, reach in segments:
        total[group] += 1
        got = _measure_segment(gray, calib, p0, p1, normal, reach, c)
        if got is not None:
            found[group].append(got)
    out = {}
    for group in GROUPS:
        errors = np.array(found[group]).reshape(-1, 2)
        stats: dict[str, Any] = {"n_segments": total[group], "n_measured": len(errors),
                                 "valid": len(errors) >= c["min_segment_fraction"] * total[group]}
        for unit, values in (("cm", 100.0 * np.abs(errors[:, 0])), ("px", errors[:, 1])):
            for name, fn in (("median", np.median), ("p90", lambda v: np.percentile(v, 90)), ("max", np.max)):
                stats[f"{name}_{unit}"] = float(fn(values)) if len(values) else None
        stats["signed_median_m"] = float(np.median(errors[:, 0])) if len(errors) else None
        out[group] = stats
    return out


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
    tol = c["tolerance_m"]
    fit_images, check_images = images[0::2], images[1::2]
    check = _median_image(check_images)
    before = measure_painted_lines(check, start, c)
    report: dict[str, Any] = {"decision": "rejected", "reason": None, "tolerance_m": tol, "before": before,
                              "after": None, "thirds": None, "correction": None}

    def reject(reason: str) -> tuple[None, dict[str, Any]]:
        report["reason"] = reason
        return None, report

    invalid = [g for g in GROUPS if not before[g]["valid"]]
    if invalid:
        return reject(f"menos tramos medidos de los necesarios en {', '.join(invalid)}")
    final, decision, after = start, "pt100" if align else "padel_calib", before
    if _failing(before, tol):
        if not align:
            return reject(f"sobre {tol} m en {', '.join(_failing(before, tol))}")
        fit = measure_painted_lines(_median_image(fit_images), start, c)
        invalid = [g for g in GROUPS if not fit[g]["valid"]]
        if invalid:
            return reject(f"menos tramos medidos de los necesarios al ajustar en {', '.join(invalid)}")
        final, report["correction"] = _align(start, fit)
        lo, hi = c["scale_range"]
        if not lo <= report["correction"]["s"] <= hi:
            return reject(f"escala {report['correction']['s']:.4f} fuera de [{lo}, {hi}]")
        decision, after = "pt100_aligned", measure_painted_lines(check, final, c)
        report["after"] = after
        if _failing(after, tol):
            return reject(f"tras corregir siguen sobre {tol} m: {', '.join(_failing(after, tol))}")
    report["after"] = after
    thirds = [measure_painted_lines(_median_image([check_images[i] for i in part]), final, c)
              for part in np.array_split(np.arange(len(check_images)), 3)]
    report["thirds"] = {g: [t[g]["signed_median_m"] for t in thirds] for g in GROUPS}
    moved = [g for g in GROUPS
             if not all(t[g]["valid"] for t in thirds) or np.ptp(report["thirds"][g]) > c["thirds_tolerance_m"]]
    if moved:
        return reject(f"la medida cambia entre tercios del partido (¿la cámara se movió?): {', '.join(moved)}")
    report["decision"] = decision
    return final, report


def read_gray_frames(video: str | Path, indices: Sequence[int]) -> list[np.ndarray]:
    """Los fotogramas `indices` (crecientes) en gris uint8, en una sola pasada."""
    wanted = set(indices)
    out: list[np.ndarray] = []
    with VideoReader(video) as reader:
        for frame in reader:
            if frame.index in wanted:
                rgb = frame.image.astype(np.float32)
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


def run_cut(cfg: dict[str, Any], work: str | Path, *, ffmpeg: str = "ffmpeg",
            ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Corta un clip por punto en `work/review/` y escribe la hoja. Con una hoja ya escrita no toca nada."""
    work = Path(work)
    review = work / REVIEW_DIR
    points_review.refuse_existing(review)
    video = cfg["video"]
    report_path = work / REPORT_PATH
    if not report_path.is_file():
        raise InputError(f"falta {report_path}: ejecuta antes `padel analyze`")
    raw = report_path.read_bytes()
    points = report_points(raw)
    source = work / video["file"]
    check_sha(source, video["sha256"], "el vídeo")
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
    clips_dir = review / CLIPS_DIR
    for stale in (*clips_dir.glob("rally_*.mp4"), clips_dir / INDEX_NAME):  # de una pasada cortada
        stale.unlink(missing_ok=True)
    review.mkdir(parents=True, exist_ok=True)
    try:
        cut_clips(plan, clips_dir, ffmpeg=ffmpeg, ffprobe=ffprobe)
    except ClipError as e:
        (review / "cut_error.txt").write_text(f"{e}\n", encoding="utf-8")
        raise InputError(f"no se pudo cortar el {str(e).split(':')[0]}; detalle en {review / 'cut_error.txt'}") from e
    (review / HASHES_NAME).write_text(
        "".join(f"{sha256_file(clips_dir / c['file'])}  {CLIPS_DIR}/{c['file']}\n" for c in plan["clips"]),
        encoding="utf-8")
    sheet = cfg["sheet"]
    width = max(3, len(str(len(plan["clips"]))))
    doc = {
        "schema": points_review.POINTS_SCHEMA, "label": cfg["label"],
        "video": {"duration_s": float(Fraction(n_frames) / fps)},
        "tolerances": {"start_s": sheet["tolerance_start_s"], "end_s": sheet["tolerance_end_s"]},
        "margins": {"before_s": margins["before_s"], "after_s": margins["after_s"]},
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "points": [{"id": f"p{c['clip']:0{width}d}", "clip": c["file"], "start_s": c["rally"]["start"],
                    "end_s": c["rally"]["end"], "clip_t_first_s": c["t_first_s"], "cause": c["rally"]["cause"],
                    "rule": c["rally"]["rule"], "winner_half": _winner_half(c["rally"])} for c in plan["clips"]],
    }
    points_review.write_sheet(review, doc)
    names = (HASHES_NAME, points_review.POINTS_NAME, points_review.SHEET_NAME, points_review.MISSED_NAME)
    return {"points": len(points), "clips": len(plan["clips"]),
            "sha256": {name: sha256_file(review / name) for name in names}}
