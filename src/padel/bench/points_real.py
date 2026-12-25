"""Puntos en vídeo real con un detector provisional (T-294, D2-D5): `detections.jsonl`, `calib.json` y cortes.

Lado export/detect, fuera de `analytics`/`tracking`: abre vídeo y predicciones guardadas. Todos los valores salen de
`benchmarks/points/t294.json`; aquí no hay ninguno. Con datos `research_only`, lo que se escribe vive en `runs/` y lo
que se imprime son sólo recuentos, SHA-256 y errores agregados.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from padel.bench.b03_range import sha256_file
from padel.bench.b03_result import read_candidates
from padel.bench.pt100 import N_KEYPOINTS, frame_index
from padel.detection.ball_select import select_raw
from padel.detection.detect import detect_video
from padel.detections_io import read_detections
from padel.types import BallDetection, PlayerDetection

CONFIG_SCHEMA = "padel.points_config/1"
DETECTIONS_NAME = "detections.jsonl"
PLAYERS_NOTE = "etiquetas de pose de PT100 (verdad, no detección)"


class InputError(RuntimeError):
    """Una entrada no es la fijada o la salida no la cumple: código 2 y no se escribe nada."""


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
