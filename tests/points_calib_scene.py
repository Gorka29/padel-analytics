"""Escena de SC8 (T-294): suelo con sólo las 3 líneas pintadas, ruido y un jugador que tapa un tramo."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from padel.court import REFERENCE_POINTS, CourtCalibration, fit_homography
from padel.sim import Camera, player_bbox
from padel.sim_image import court_frame, floor_line_coverage, floor_lines

CAM = Camera.default()
PAINTED = ("service_near", "service_far", "center")
CORNERS_AND_CENTRE = np.array([(0, 0), (10, 0), (10, 20), (0, 20), (5, 10)], float)


@lru_cache(maxsize=8)
def coverage(names: tuple[str, ...], tilt: float) -> np.ndarray:
    lines = floor_lines()
    return floor_line_coverage(CAM.rotated(0.0, tilt), {n: lines[n] for n in names})


def images(names: tuple[str, ...] = PAINTED, moved_tilt: float = 0.0, n: int = 48) -> list[np.ndarray]:
    """`n` fotogramas en orden; con `moved_tilt`, el último tercio con la cámara inclinada."""
    out = []
    x1, y1, x2, y2 = (round(float(v)) for v in player_bbox(CAM, (2.0, 3.05)))
    for k in range(n):
        tilt = moved_tilt if k >= 2 * n // 3 else 0.0
        img = court_frame(coverage(names, tilt), np.random.default_rng([294, k]), CAM.rotated(0.0, tilt),
                          players=False)
        img[y1:y2, x1:x2] = 200.0
        out.append(img)
    return out


def true_calibration() -> CourtCalibration:
    ref = np.array(list(REFERENCE_POINTS.values()), float)
    H = fit_homography(CAM.project(np.c_[ref, np.zeros(len(ref))]), ref)
    return CourtCalibration(H, image_size=(CAM.width, CAM.height))


def displaced(calib: CourtCalibration, s: float = 0.98, b: float = 0.55) -> CourtCalibration:
    """`y` de la calibración = `s·y + b`."""
    A = np.array([[1.0, 0, 0], [0, s, b], [0, 0, 1.0]])
    return CourtCalibration(A @ calib.H_img2court, image_size=calib.image_size)


def ground_error(calib: CourtCalibration) -> float:
    uv = CAM.project(np.c_[CORNERS_AND_CENTRE, np.zeros(len(CORNERS_AND_CENTRE))])
    return float(np.linalg.norm(calib.to_court(uv) - CORNERS_AND_CENTRE, axis=1).max())
