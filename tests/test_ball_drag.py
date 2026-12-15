"""T-027: arrastre del aire en el modelo de arcos de `ball_events` y segunda cámara (ADR-028).

Gate reducido de la medida completa (`scripts/experiments/ball_events_drag_eval.py`).
"""

from __future__ import annotations

import pytest
from ball_hashes import ball_events_hash
from ball_scenarios import shots

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import track_ball

# SC8: huellas de los eventos de `track_ball` (EventParams por defecto) sobre `shots(5, seed=1)`, calculadas en
# `origin/main` ANTES de tocar `ball_events.py`.
_SC8_TRACK = (
    "876a581d028edc5c450e4446fc1ec8c1065227fe9ceafd016d04d9d41d37cc40",
    "87b53660c9ee8636c272abf56bbc041e8eff67100a81ba74f0085ac84d0525ae",
    "5d2a82f365d3a1bf81d03a0412b362ce65ca9a104cd368eab383dcc4924a3f2f",
    "ac75b70753224dfbdc81f3559191695f9a63f00c3e010cae016750c0392c146c",
    "76ccacfc2084bd0e14b7daf9fb125f8c36d9c91d758f56bc7d7a9df473dd2944",
)


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720))


def test_sc8_track_ball_default_params_is_bit_identical_to_main(calib):
    """T-027 SC8: con `EventParams()` (arrastre apagado) los eventos de `track_ball` son los de `origin/main`."""
    got = tuple(ball_events_hash(track_ball(s.t, s.uv, calib).events) for s in shots(5, seed=1))
    assert got == _SC8_TRACK
