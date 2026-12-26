"""T-300: detector de saques (`padel.analytics.serves`): entrada, salida, «sin datos» y apoyo de la pelota."""

from __future__ import annotations

import numpy as np

from padel.analytics.serves import feet_from_frames
from padel.court import CourtCalibration
from padel.sim import Camera, make_frames

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


def test_feet_from_frames_da_los_pies_en_pista_con_huecos_nan():
    xy = {"P1": np.array([[2.0, 1.5], [2.0, 1.5]]), "P2": np.array([[7.5, 7.0], [np.nan, np.nan]]),
          "P3": np.array([[2.5, 18.0], [2.5, 18.0]]), "P4": np.array([[7.5, 18.0], [7.5, 18.0]])}
    frames = make_frames(CAM, np.array([0.0, 0.04]), xy, keypoints=True)
    feet = feet_from_frames(frames, CALIB)
    assert feet.shape == (2, 4, 2)
    got = feet[0][np.argsort(feet[0, :, 1] * 100 + feet[0, :, 0])]
    want = np.array([[2.0, 1.5], [7.5, 7.0], [2.5, 18.0], [7.5, 18.0]])
    np.testing.assert_allclose(got, want, atol=0.02)
    assert np.isfinite(feet[1]).all(axis=1).sum() == 3 and np.isnan(feet[1]).all(axis=1).sum() == 1


def test_feet_from_frames_con_quinta_persona_amplia_k():
    xy = {f"P{i}": np.array([[2.0 + i, 3.0 * i]]) for i in range(1, 5)}
    frames = make_frames(CAM, np.array([0.0]), xy, extra_people=[(9.0, 12.0)])
    assert feet_from_frames(frames, CALIB).shape == (1, 5, 2)
