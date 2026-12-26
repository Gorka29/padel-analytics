"""Detector de saques a partir de la colocación y el movimiento de los jugadores (T-300)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from padel.court import CourtCalibration
from padel.tracking.players import ground_position
from padel.types import FrameDetections


def feet_from_frames(frames: Sequence[FrameDetections], calib: CourtCalibration) -> np.ndarray:
    """Pies en pista (n, K, 2) de todas las personas de cada fotograma, NaN en los huecos y sin identidad.

    K = máximo de personas en un fotograma (≥ 4). `calib` es la vista de `prepare` (con `k1 ≠ 0`,
    `ground_position` la rechaza). Un jugador sin apoyo fiable (pies fuera de la imagen) queda NaN."""
    cam = calib.camera() if calib.image_size is not None else None
    k = max(4, max((len(f.players) for f in frames), default=0))
    feet = np.full((len(frames), k, 2), np.nan)
    for i, fd in enumerate(frames):
        for j, det in enumerate(fd.players):
            xy = ground_position(det, calib, cam)
            if xy is not None:
                feet[i, j] = xy
    return feet
