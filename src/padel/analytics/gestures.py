"""Jugadas destacadas por gesto: brazos en V sostenidos (T-279).

Entrada en columnas (`People`): una fila por persona y fotograma, sin identidad. Sólo `numpy` y módulos del núcleo.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from padel.types import FrameDetections

N_KEYPOINTS = 17


@dataclass
class People:
    """Personas de todos los fotogramas en columnas."""

    t: np.ndarray  # (N,) instante de cada fotograma (s), estrictamente creciente
    frame: np.ndarray  # (M,) índice del fotograma de cada fila (posición en `t`), no decreciente
    bbox: np.ndarray  # (M, 4) x1, y1, x2, y2
    keypoints: np.ndarray  # (M, 17, 3) u, v, conf; NaN si la persona no trae 17 keypoints


def people_from_frames(frames: Sequence[FrameDetections]) -> People:
    """`People` desde los `FrameDetections` que devuelve `lens_input.prepare`."""
    t = np.array([fd.t for fd in frames], float)
    frame, boxes, kps = [], [], []
    empty = [(np.nan,) * 3] * N_KEYPOINTS
    for i, fd in enumerate(frames):
        for det in fd.players:
            frame.append(i)
            boxes.append(det.bbox)
            kp = det.keypoints
            kps.append(kp if kp is not None and len(kp) == N_KEYPOINTS else empty)
    return People(t, np.array(frame, int), np.array(boxes, float).reshape(-1, 4),
                  np.array(kps, float).reshape(-1, N_KEYPOINTS, 3))
