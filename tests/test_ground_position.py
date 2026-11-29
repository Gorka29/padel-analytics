"""Punto de apoyo de los jugadores sin sesgo de perspectiva (T-007).

Criterio: error < 5 cm con tobillos y < 15 cm máx. sin ellos, en toda la pista.
"""

import numpy as np
import pytest

from padel.court import ANKLE_HEIGHT, CourtCalibration
from padel.sim import Camera, player_bbox, player_keypoints, player_skeleton
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

GRID = [(x, y) for x in np.linspace(0, 10, 41) for y in np.linspace(0, 20, 81)]


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def _errors(cam, calib, with_ankles: bool, **kw):
    pc = calib.camera()
    out = []
    for xy in GRID:
        det = PlayerDetection(bbox=player_bbox(cam, xy, **kw), conf=0.9,
                              keypoints=player_keypoints(cam, xy, **({"height": kw["height"]} if "height" in kw else {}))
                              if with_ankles else None)
        out.append(np.linalg.norm(ground_position(det, calib, pc) - np.array(xy)))
    return np.array(out)


def test_with_ankles_whole_court(cam, calib):
    e = _errors(cam, calib, True)
    assert e.max() < 0.05  # medido: 0,0 cm (rayo cortado a la altura del tobillo)


def test_without_ankles_whole_court(cam, calib):
    e = _errors(cam, calib, False)
    assert e.max() < 0.15  # medido: máx. 3,7 cm (antes de T-007: 53 cm)
    assert e.mean() < 0.03  # medido: 1,6 cm (antes: 14,5 cm)


@pytest.mark.parametrize(("height", "width"), [(1.65, 0.5), (1.95, 0.9)])
def test_without_ankles_other_body_sizes(cam, calib, height, width):
    """La corrección supone una persona típica (1,8 × 0,7 m) sólo para bboxes recortados."""
    e = _errors(cam, calib, False, height=height, width=width)
    assert e.mean() < 0.03  # medido: 1,1 y 2,2 cm
    assert np.percentile(e, 90) < 0.05
    assert e.max() < 0.25  # medido: 19 cm en las esquinas cercanas (bbox recortado por la imagen)


def test_old_method_was_biased(cam, calib):
    """Referencia: sin cámara (calibración sin image_size) se usa la homografía del
    `foot_point`, con el sesgo medido en T-001."""
    plain = CourtCalibration.from_points(cam.reference_image_points())
    e = [np.linalg.norm(ground_position(PlayerDetection(player_bbox(cam, xy), 0.9), plain) - np.array(xy))
         for xy in GRID]
    assert np.mean(e) > 0.10


def test_ankle_height_matters(cam, calib):
    """Proyectar los tobillos al suelo con la homografía los aleja de la cámara (~30 cm al fondo)."""
    xy = (5.0, 19.0)
    kps = player_keypoints(cam, xy)
    naive = calib.to_court(np.mean([kps[15][:2], kps[16][:2]], axis=0))[0]
    assert np.linalg.norm(naive - xy) > 0.2
    assert np.linalg.norm(ground_position(PlayerDetection(player_bbox(cam, xy), 0.9, kps), calib, calib.camera()) - xy) < 1e-6


def test_unreliable_ankles_fall_back_to_bbox(cam, calib):
    xy = (3.0, 8.0)
    kps = [(u, v, 0.1) for u, v, _ in player_keypoints(cam, xy)]
    det = PlayerDetection(player_bbox(cam, xy), 0.9, kps)
    assert np.linalg.norm(ground_position(det, calib, calib.camera()) - xy) < 0.05


def test_one_ankle_is_enough(cam, calib):
    xy = (7.0, 12.0)
    kps = player_keypoints(cam, xy)
    kps[15] = (kps[15][0], kps[15][1], 0.0)
    pos = ground_position(PlayerDetection(player_bbox(cam, xy), 0.9, kps), calib, calib.camera())
    assert np.linalg.norm(pos - np.array(xy)) < 0.15  # un tobillo está a 13 cm del centro


def test_backproject_to_height_inverts_projection(cam, calib):
    pc = calib.camera()
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(0, 10, 50), rng.uniform(0, 20, 50), rng.uniform(0, 2, 50)]
    for p in X:
        assert pc.backproject_to_height(cam.project(p), p[2])[0] == pytest.approx(p[:2], abs=1e-6)


def test_skeleton_and_keypoints(cam):
    sk = player_skeleton((4.0, 9.0))
    assert sk.shape == (17, 3)
    assert sk[15:, 2] == pytest.approx([ANKLE_HEIGHT, ANKLE_HEIGHT])
    assert sk[15:, :2].mean(axis=0) == pytest.approx([4.0, 9.0])
    assert sk[0, 2] > sk[5, 2] > sk[11, 2] > sk[13, 2] > sk[15, 2]  # cabeza > hombros > caderas > rodillas > tobillos
    assert all(c == 0.9 for *_, c in player_keypoints(cam, (5.0, 10.0)))


def test_offscreen_keypoints_have_zero_confidence_and_bbox_is_clipped(cam):
    xy = (0.0, 0.0)  # esquina cercana: parte del jugador queda fuera de la imagen
    x1 = player_bbox(cam, xy)[0]
    assert x1 == 0.0 and player_bbox(cam, xy, clip=False)[0] < 0
    uv = cam.project(player_skeleton(xy))
    kps = player_keypoints(cam, xy)
    for (u, _), (_, _, c) in zip(uv, kps):
        assert (c == 0.0) == (u < 0)
