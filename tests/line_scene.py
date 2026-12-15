"""Escena común de los tests de T-111: cámara de `padel.sim`, clics con ruido y fotogramas sintéticos.

Los escenarios están definidos en `docs/designs/T-111.md` (comunes de la tabla de aceptación).
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from padel.court import REFERENCE_POINTS, CourtCalibration
from padel.sim import Camera
from padel.sim_image import (
    GLASS_REFLECTION,
    court_frame,
    floor_line_coverage,
    floor_lines,
    mirrored_lines,
    shifted_lines,
)

CAM = Camera.default()
IMAGE_SIZE = (1280, 720)  # (ancho, alto)
NAMES = list(REFERENCE_POINTS)
COURT_PTS = np.array([REFERENCE_POINTS[n] for n in NAMES], float)
IMG_TRUE = CAM.project(COURT_PTS)
GRID = np.array([(x, y) for x in np.arange(0, 10.01, 0.5) for y in np.arange(0, 20.01, 0.5)])
FPS = 25.0

_INNER = ("service_near", "service_far", "center")
_H4 = ("back_near", "back_far", "service_near", "service_far")


def clicks_calibration(seed: int, sigma: float = 3.0) -> CourtCalibration:
    """Calibración de partida: los 12 puntos de referencia con error gaussiano de `sigma` px."""
    pts = IMG_TRUE + np.random.default_rng(seed).normal(0.0, sigma, (12, 2))
    with warnings.catch_warnings():  # con σ grande `from_points` avisa de clics que no encajan
        warnings.simplefilter("ignore", UserWarning)
        return CourtCalibration.from_points(dict(zip(NAMES, map(tuple, pts), strict=True)),
                                            image_size=IMAGE_SIZE)


def ground_error(calib: CourtCalibration, cam: Camera = CAM) -> float:
    """Máximo (m) sobre la rejilla de 0,5 m de la distancia entre el punto proyectado y el verdadero."""
    return float(np.linalg.norm(calib.to_court(cam.project(GRID)) - GRID, axis=1).max())


@lru_cache(maxsize=32)
def coverage(pan: float = 0.0, tilt: float = 0.0, kind: str = "all") -> np.ndarray:
    """Cobertura de la pose (cacheada por pose y tipo: `all`, `inner`, `none`, `mirror`, `neighbor`)."""
    cam = CAM.rotated(pan, tilt)
    if kind == "all":
        return floor_line_coverage(cam)
    if kind == "inner":
        lines = floor_lines()
        return floor_line_coverage(cam, {n: lines[n] for n in _INNER})
    if kind == "h4c":  # 4 horizontales (paralelas a x) + la central: configuración degenerada
        lines = floor_lines()
        return floor_line_coverage(cam, {n: lines[n] for n in (*_H4, "center")})
    if kind == "none":
        return np.zeros((cam.height, cam.width), np.float32)
    if kind == "mirror":
        return floor_line_coverage(cam, mirrored_lines())
    if kind == "neighbor":
        return floor_line_coverage(cam, shifted_lines())
    raise ValueError(kind)


def frame(seed: int, k: int, *, pan: float = 0.0, tilt: float = 0.0, kind: str = "all",
          decoys: bool = False, **kw) -> np.ndarray:
    """Fotograma `k` de la semilla `seed` con la cámara girada `pan`/`tilt` grados."""
    cam = CAM.rotated(pan, tilt)
    extra = None
    if decoys:
        extra = [(coverage(pan, tilt, "mirror"), GLASS_REFLECTION), (coverage(pan, tilt, "neighbor"), 1.0)]
    return court_frame(coverage(pan, tilt, kind), np.random.default_rng([seed, k]), cam,
                       decoys=extra, **kw)
