"""T-271 §2.10: el refinado por líneas y el monitor rechazan la vista sin distorsión de T-270 (ADR-033)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from padel.court import CourtCalibration
from padel.court_lines import CameraMotionMonitor, refine_calibration
from padel.sim import Camera

SIZE = (1280, 720)
MSG = "vista sin distorsión: pasa la calibración original"


@pytest.fixture(scope="module")
def view_and_original():
    calib0 = CourtCalibration.from_points(Camera.default().reference_image_points(), SIZE)
    calib_k = dataclasses.replace(calib0, k1=-0.45)
    view = calib_k.undistorted()
    assert view.lens is not None
    return view, calib_k


def test_refine_calibration_rechaza_la_vista(view_and_original):
    view, _ = view_and_original
    with pytest.raises(ValueError, match=MSG):
        refine_calibration(np.zeros((SIZE[1], SIZE[0])), view)


def test_monitor_reset_rechaza_la_vista(view_and_original):
    view, calib_k = view_and_original
    with pytest.raises(ValueError, match=MSG):
        CameraMotionMonitor(view)
    mon = CameraMotionMonitor(calib_k)
    with pytest.raises(ValueError, match=MSG):
        mon.reset(view)


def test_la_calibracion_original_no_se_rechaza(view_and_original):
    _, calib_k = view_and_original
    assert calib_k.lens is None
    CameraMotionMonitor(calib_k)
