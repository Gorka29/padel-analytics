"""Escena de los tests de T-271: cámara de `padel.sim` con `k1 ≠ 0`, clics con ruido y fotogramas curvos.

Reutiliza `NAMES`, `COURT_PTS`, `GRID`, `FPS` de `line_scene` (T-111) sin editarlo. Escenarios en
`docs/designs/T-271.md`.
"""

from __future__ import annotations

import dataclasses
import warnings
from functools import lru_cache

import numpy as np
from line_scene import COURT_PTS, FPS, GRID, IMAGE_SIZE, NAMES  # noqa: F401

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.sim_image import (
    GLASS_REFLECTION,
    court_frame,
    floor_line_coverage,
    floor_lines,
    mirrored_lines,
    shifted_lines,
)

K_TRUE = -0.45
CAM_K = dataclasses.replace(Camera.default(), k1=K_TRUE)
CAM_97 = dataclasses.replace(Camera.default(), k1=-0.97)

_INNER = ("service_near", "service_far", "center")
_H4C = ("back_near", "service_near", "service_far", "center")


def clicks_k(seed: int, sigma: float = 3.0, cam: Camera = CAM_K) -> CourtCalibration:
    """Calibración de partida con distorsión: los 12 puntos con error gaussiano de `sigma` px."""
    pts = cam.project(COURT_PTS) + np.random.default_rng(seed).normal(0.0, sigma, (12, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return CourtCalibration.from_points(dict(zip(NAMES, map(tuple, pts), strict=True)),
                                            image_size=IMAGE_SIZE, distortion=True)


def ground_error_k(calib: CourtCalibration, cam: Camera = CAM_K) -> float:
    """Máximo (m) sobre la rejilla de 0,5 m de los puntos visibles; un NaN de `to_court` hace fallar."""
    g3 = np.c_[GRID, np.zeros(len(GRID))]
    uv = cam.project(g3)
    vis = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] <= cam.width)
           & (uv[:, 1] >= 0) & (uv[:, 1] <= cam.height))
    err = np.linalg.norm(calib.to_court(uv[vis]) - GRID[vis], axis=1)
    assert np.isfinite(err).all(), "to_court da NaN en un punto visible"
    return float(err.max())


@lru_cache(maxsize=32)
def coverage_k(pan: float = 0.0, tilt: float = 0.0, kind: str = "all", k1: float = K_TRUE) -> np.ndarray:
    """Cobertura curva de la pose (cacheada por pose, tipo y `k1`)."""
    cam = dataclasses.replace(Camera.default(), k1=k1).rotated(pan, tilt)
    if kind == "all":
        return floor_line_coverage(cam)
    lines = floor_lines()
    if kind == "inner":
        return floor_line_coverage(cam, {n: lines[n] for n in _INNER})
    if kind == "h4c":
        return floor_line_coverage(cam, {n: lines[n] for n in _H4C})
    if kind == "none":
        return np.zeros((cam.height, cam.width), np.float32)
    if kind == "mirror":
        return floor_line_coverage(cam, mirrored_lines())
    if kind == "neighbor":
        return floor_line_coverage(cam, shifted_lines())
    raise ValueError(kind)


def frame_k(seed: int, k: int, *, pan: float = 0.0, tilt: float = 0.0, kind: str = "all",
            decoys: bool = False, cam: Camera = CAM_K, **kw) -> np.ndarray:
    """Fotograma `k` de la semilla `seed` con la cámara con lente girada `pan`/`tilt` grados."""
    extra = None
    if decoys:
        extra = [(coverage_k(pan, tilt, "mirror", cam.k1), GLASS_REFLECTION),
                 (coverage_k(pan, tilt, "neighbor", cam.k1), 1.0)]
    return court_frame(coverage_k(pan, tilt, kind, cam.k1), np.random.default_rng([seed, k]),
                       cam.rotated(pan, tilt), decoys=extra, **kw)
