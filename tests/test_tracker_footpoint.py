"""El tracker usa el punto de apoyo corregido (T-006) y degrada con elegancia sin él."""

import numpy as np
import pytest

from padel.court import CourtCalibration
from padel.sim import Camera, make_frames
from padel.tracking.players import track_players

POS = {"A": (3.0, 4.0), "B": (7.0, 5.0), "C": (2.5, 15.0), "D": (7.5, 16.5)}


def run(calib, with_keypoints):
    cam = Camera.default()
    times = np.arange(5) / 30
    players = {k: np.tile([v], (5, 1)) for k, v in POS.items()}
    frames = make_frames(cam, times, players, with_keypoints=with_keypoints)
    tr = track_players(calib, frames)
    return {p: tr.positions[p][-1] for p in ("P1", "P2", "P3", "P4")}


def test_tracker_positions_with_camera_model():
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), (cam.width, cam.height))
    for kp in (False, True):
        got = run(calib, kp)
        expected = [
            POS["A"],
            POS["B"],
            POS["C"],
            POS["D"],
        ]  # P1,P2 cerca (x creciente); P3,P4 lejos
        err = [np.linalg.norm(got[p] - e) for p, e in zip(("P1", "P2", "P3", "P4"), expected)]
        assert max(err) < 0.05


def test_tracker_without_image_size_keeps_legacy_behaviour():
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points())
    got = run(calib, False)
    assert all(np.isfinite(v).all() for v in got.values())


def test_tracker_falls_back_when_camera_cannot_be_recovered():
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), (1_000_000, 1_000_000))
    with pytest.warns(UserWarning, match="No se pudo recuperar la cámara"):
        got = run(calib, False)
    assert all(np.isfinite(v).all() for v in got.values())
