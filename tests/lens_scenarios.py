"""Ayudantes de los tests de T-270 (análisis con lente): cámaras y calibraciones con y sin `k1`, pelota <-> detecciones.

`cam0`/`calib0` son la escena sin distorsión; `cam_k`/`calib_k` la misma escena con la lente `K1` (misma homografía
`H`: así los tests miden sólo el tratamiento de la lente). No toca ningún ayudante existente.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.types import BallDetection, FrameDetections

K1 = -0.45
SIZE = (1280, 720)


def cameras(k1: float = K1) -> tuple[Camera, Camera]:
    cam0 = Camera.default()
    return cam0, dataclasses.replace(cam0, k1=k1)


def calibrations(k1: float = K1) -> tuple[CourtCalibration, CourtCalibration]:
    cam0 = Camera.default()
    calib0 = CourtCalibration.from_points(cam0.reference_image_points(), SIZE)
    return calib0, dataclasses.replace(calib0, k1=k1)


def look_cam(C, target, f=640.0, cx=640.0, cy=360.0) -> Camera:
    """Cámara que mira de `C` a `target` (copia de `_look_cam` de `test_ground_position.py`)."""
    C = np.array(C, float)
    fw = np.array(target, float) - C
    fw /= np.linalg.norm(fw)
    r = np.cross(fw, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return Camera(K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R=np.vstack([r, np.cross(fw, r), fw]), C=C)


def frames_with_ball(t, uv, players=None) -> list[FrameDetections]:
    """Un `FrameDetections` por muestra; `NaN` en `uv` = sin pelota. `players[k]` = personas del fotograma k."""
    out = []
    for k, (tk, p) in enumerate(zip(t, np.asarray(uv, float))):
        ball = None if np.isnan(p).any() else BallDetection(float(p[0]), float(p[1]), 0.9)
        out.append(FrameDetections(frame=k, t=float(tk), players=list(players[k]) if players else [], ball=ball))
    return out


def ball_arrays(frames) -> tuple[np.ndarray, np.ndarray]:
    """Vuelta a arrays `(t, uv)` con `None` -> NaN."""
    t = np.array([fd.t for fd in frames], float)
    uv = np.array([(fd.ball.u, fd.ball.v) if fd.ball is not None else (np.nan, np.nan) for fd in frames], float)
    return t, uv
