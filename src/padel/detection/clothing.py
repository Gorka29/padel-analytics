"""Descriptor de color de la ropa (T-307, ADR-043): sin modelo, sin pesos, sólo numpy.

Seis números: el color (mediana por canal, RGB, en logaritmo) del torso menos el del suelo de al lado, y lo mismo del
pantalón. Referirlo al suelo quita la luz de la zona. Si no se puede medir, `None`: nunca ceros ni NaN.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from padel.detections_io import _r, frame_from_dict, iter_detections
from padel.types import PlayerDetection
from padel.video import Frame, VideoReader

# regiones en fracción de la caja: (x desde, x hasta, y desde, y hasta)
TORSO = (0.35, 0.65, 0.20, 0.45)
PANTS = (0.35, 0.65, 0.54, 0.70)
FLOOR_GAP = 0.10  # anchos de caja entre la caja y cada franja de suelo
FLOOR_REACH = 0.50  # anchos de caja hasta el borde exterior de la franja
FLOOR_TOP = 0.88  # fracción del alto en la que empiezan las franjas
EDGE_PX = 1.0  # caja a ≤ esto del borde de la imagen: cortada
MIN_PIXELS = 12
LOG_OFFSET = 8.0
FLOOR_IQR_MAX = 0.35  # rango intercuartil del log del suelo, por canal


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _pixels(image: np.ndarray, rect: tuple[float, float, float, float]) -> np.ndarray:
    """`(n, 3)` píxeles cuyo centro cae en `rect` (x1, y1, x2, y2), recortado a la imagen."""
    h, w = image.shape[:2]
    a, b = max(math.ceil(rect[0]), 0), min(math.floor(rect[2]) + 1, w)
    c, d = max(math.ceil(rect[1]), 0), min(math.floor(rect[3]) + 1, h)
    if a >= b or c >= d:
        return np.empty((0, 3), image.dtype)
    return image[c:d, a:b].reshape(-1, 3)


def describe(image: np.ndarray, boxes: Sequence[Sequence[float]], i: int) -> tuple[float, ...] | None:
    """Descriptor de la persona de `boxes[i]` en `image` (H, W, 3, RGB). `boxes` son todas las del fotograma y se
    redondean como en `detections.jsonl`."""
    boxes = [tuple(_r(v) for v in box) for box in boxes]
    x1, y1, x2, y2 = boxes[i]
    h, w = image.shape[:2]
    if not all(map(math.isfinite, boxes[i])) or x2 <= x1 or y2 <= y1:
        return None
    if x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= w - EDGE_PX or y2 >= h - EDGE_PX:
        return None
    bw, bh = x2 - x1, y2 - y1
    others = [b for k, b in enumerate(boxes) if k != i]
    medians = []
    for fx1, fx2, fy1, fy2 in (TORSO, PANTS):
        rect = (x1 + fx1 * bw, y1 + fy1 * bh, x1 + fx2 * bw, y1 + fy2 * bh)
        if any(_overlap(rect, b) for b in others):
            return None
        pix = _pixels(image, rect)
        if len(pix) < MIN_PIXELS:
            return None
        medians.append(np.log(np.median(pix, axis=0) + LOG_OFFSET))
    strips = ((x1 - FLOOR_REACH * bw, y1 + FLOOR_TOP * bh, x1 - FLOOR_GAP * bw, y2),
              (x2 + FLOOR_GAP * bw, y1 + FLOOR_TOP * bh, x2 + FLOOR_REACH * bw, y2))
    free = [_pixels(image, s) for s in strips if not any(_overlap(s, b) for b in others)]
    floor = np.concatenate(free) if free else np.empty((0, 3))
    if len(floor) < MIN_PIXELS:
        return None
    logs = np.log(floor.astype(float) + LOG_OFFSET)
    q25, q75 = np.percentile(logs, (25, 75), axis=0)
    if np.any(q75 - q25 > FLOOR_IQR_MAX):
        return None
    ground = np.log(np.median(floor, axis=0) + LOG_OFFSET)
    return tuple(float(v) for m in medians for v in m - ground)


def _rgb(image: np.ndarray, pixel_format: str) -> np.ndarray:
    return image[..., ::-1] if pixel_format == "bgr24" else image


class ClothingDetector:
    """`PlayerDetector` que envuelve a otro y rellena `embedding` con `describe`."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.pixel_format = inner.pixel_format

    def detect(self, frames: Sequence[Frame]) -> list[list[PlayerDetection]]:
        out = []
        for frame, people in zip(frames, self.inner.detect(frames), strict=True):
            people = list(people)
            if any(p.embedding is not None for p in people):
                raise ValueError("el detector ya trae embedding: no se pisa")
            image = _rgb(frame.image, self.pixel_format)
            boxes = [p.bbox for p in people]
            found = [describe(image, boxes, i) for i in range(len(people))]
            out.append([dataclasses.replace(p, embedding=None if d is None else list(d))
                        for p, d in zip(people, found, strict=True)])
        return out


def _text(path: Path, mode: str):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode, encoding="utf-8")


def _raw_frame(d) -> tuple[int, dict]:
    return frame_from_dict(d).frame, d  # valida como el lector y conserva el objeto tal cual


def add_clothing(detections: str | Path, video: str | Path, out: str | Path) -> int:
    """Añade el descriptor a unas detecciones ya hechas, en CPU; devuelve los fotogramas escritos.

    Sólo cambia `embedding` en cada línea: lo demás se conserva, también los campos desconocidos y la cabecera.
    Escritura atómica. `ValueError`, sin salida, si la resolución o los fps no casan con el vídeo, si falta algún
    `frame` del fichero, si ya hay descriptores o si `out` es la entrada o el vídeo."""
    detections, video, out = Path(detections), Path(video), Path(out)
    if out.exists():
        if any(p.exists() and os.path.samefile(p, out) for p in (detections, video)):
            raise ValueError(f"la salida es una de las entradas: {out}")
        if not out.is_file():
            raise ValueError(f"la salida existe y no es un fichero normal: {out}")
    header, stream = iter_detections(detections, _interpret=_raw_frame)
    tmp = out.with_name(f".tmp-{os.getpid()}-{out.name}")  # el sufijo decide el gzip
    count = 0
    with stream, VideoReader(video) as reader:
        info = reader.info
        if (info.width, info.height) != header.image_size:
            raise ValueError(f"el vídeo es de {info.width}x{info.height} y las detecciones de "
                             f"{header.image_size[0]}x{header.image_size[1]}")
        if not math.isclose(float(info.fps), header.fps, rel_tol=1e-6):
            raise ValueError(f"el vídeo va a {float(info.fps)} fps y las detecciones a {header.fps}")
        with _text(detections, "rt") as fh:
            head = fh.readline()
        frames = iter(reader)
        frame = next(frames, None)
        try:
            with _text(tmp, "wt") as sink:
                sink.write(head)
                for row in stream:
                    while frame is not None and frame.index < row["frame"]:
                        frame = next(frames, None)
                    if frame is None or frame.index != row["frame"]:
                        raise ValueError(f"el fotograma {row['frame']} de las detecciones no está en el vídeo")
                    people = row.get("players") or []
                    if any(p.get("embedding") is not None for p in people):
                        raise ValueError("las detecciones ya traen descriptores")
                    boxes = [p["bbox"] for p in people]
                    for i, p in enumerate(people):
                        d = describe(frame.image, boxes, i)
                        p["embedding"] = None if d is None else [round(v, 5) for v in d]
                    sink.write(json.dumps(row, separators=(",", ":")) + "\n")
                    count += 1
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return count
