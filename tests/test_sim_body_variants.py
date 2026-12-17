"""T-038 (SC1–SC3): variantes de cuerpo y de cámara del simulador. Con los valores por defecto la salida es
idéntica bit a bit a la de antes; con ellas, las cajas y los giros son los esperados."""

import math

import numpy as np
import pytest

from padel.court import ANKLE_HEIGHT
from padel.sim import Camera, player_bbox, player_keypoints, player_skeleton

GRID = [(x, y) for x in np.linspace(0, 10, 21) for y in np.linspace(0, 20, 41)]
CAMS = {"default": Camera.default, "corner": Camera.corner}


def _bbox_4_vertices(cam, xy, height=1.8, width=0.7, clip=True):
    """Fórmula de 4 vértices de antes de T-038, escrita aquí."""
    x, y = xy
    pts = np.array([[x - width / 2, y, 0], [x + width / 2, y, 0],
                    [x - width / 2, y, height], [x + width / 2, y, height]])
    uv = cam.project(pts)
    x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    if clip:
        x1, x2 = np.clip([x1, x2], 0, cam.width)
        y1, y2 = np.clip([y1, y2], 0, cam.height)
    return float(x1), float(y1), float(x2), float(y2)


@pytest.mark.parametrize("name", list(CAMS))
def test_sc1_defaults_are_bit_identical(name):
    cam = CAMS[name]()
    for xy in GRID:
        for clip in (True, False):
            assert player_bbox(cam, xy, clip=clip) == _bbox_4_vertices(cam, xy, clip=clip)
            assert player_bbox(cam, xy, 1.65, 0.5, clip) == _bbox_4_vertices(cam, xy, 1.65, 0.5, clip)
            assert player_bbox(cam, xy, clip=clip, depth=0.0, paddle=0.0, paddle_side=1,
                               yaw_deg=0.0) == _bbox_4_vertices(cam, xy, clip=clip)
        sk = player_skeleton(xy)
        assert np.array_equal(sk, player_skeleton(xy, ankle_height=ANKLE_HEIGHT))
        assert np.all(sk[15:, 2] == ANKLE_HEIGHT) and np.all(sk[:15, 2] > ANKLE_HEIGHT)
        assert player_keypoints(cam, xy) == player_keypoints(cam, xy, ankle_height=ANKLE_HEIGHT)
    base = cam.rotated(7.0, -3.0)
    same = cam.rotated(7.0, -3.0, roll_deg=0.0)
    assert np.array_equal(base.R, same.R) and np.array_equal(base.C, same.C)
    assert np.array_equal(cam.rotated().R, cam.R)


def test_sc1_ankle_height_only_moves_ankles():
    sk0, sk1 = player_skeleton((3.0, 4.0)), player_skeleton((3.0, 4.0), ankle_height=0.11)
    assert np.array_equal(sk0[:15], sk1[:15])
    assert np.all(sk1[15:, 2] == 0.11)
    assert np.array_equal(sk0[15:, :2], sk1[15:, :2])


def test_sc1_paddle_side_must_be_plus_or_minus_one():
    cam = Camera.default()
    for bad in (0, 2, -2):
        with pytest.raises(ValueError):
            player_bbox(cam, (5.0, 5.0), paddle=0.6, paddle_side=bad)


def _ground_angles(cam):
    pts = np.array([[x, y, 0.0] for x in (1.0, 5.0, 9.0) for y in (2.0, 8.0, 14.0, 18.0)])
    uv = cam.project(pts)
    cx, cy = cam.K[0, 2], cam.K[1, 2]
    return np.arctan2(uv[:, 1] - cy, uv[:, 0] - cx)


@pytest.mark.parametrize("roll", [5.0, -5.0])
def test_sc2_roll_rotates_image_about_principal_point(roll):
    cam = Camera.default()
    rolled = cam.rotated(roll_deg=roll)
    # el eje óptico no se mueve: el punto de la pista en el centro de la imagen sigue en el centro
    target = np.array([[5.0, 5.0, 0.0]])
    assert np.abs(cam.project(target) - rolled.project(target)).max() < 1e-9
    assert np.abs(rolled.project(target)[0] - [cam.K[0, 2], cam.K[1, 2]]).max() < 1e-9
    d = _ground_angles(rolled) - _ground_angles(cam)
    d = (d + math.pi) % (2 * math.pi) - math.pi
    assert np.abs(np.degrees(d) - (-roll)).max() < 1e-9


def test_sc2_roll_zero_is_identity():
    cam = Camera.default()
    assert np.array_equal(cam.rotated(roll_deg=0.0).R, cam.R)


def test_sc3_depth_paddle_yaw_boxes():
    cam = Camera.default()
    pts = [(x, y) for x in (1.0, 4.0, 7.5, 9.5) for y in (2.0, 6.0, 12.0, 15.0, 18.5)]
    assert len(pts) == 20
    for xy in pts:
        nom = player_bbox(cam, xy)
        deep = player_bbox(cam, xy, depth=0.3)
        assert deep[0] <= nom[0] and deep[1] <= nom[1] and deep[2] >= nom[2] and deep[3] >= nom[3]
        assert deep[3] > nom[3] or nom[3] == cam.height  # el pie delantero baja la base
        for side in (1, -1):
            p = player_bbox(cam, xy, paddle=0.6, paddle_side=side)
            if side == 1:
                assert p[2] > nom[2] and p[:2] == nom[:2] and p[3] == nom[3]
            else:
                assert p[0] < nom[0] and p[1] == nom[1] and p[2:] == nom[2:]
        sq = player_bbox(cam, xy, width=0.5, depth=0.5, yaw_deg=0.0, clip=False)
        rot = player_bbox(cam, xy, width=0.5, depth=0.5, yaw_deg=90.0, clip=False)
        assert np.abs(np.array(sq) - np.array(rot)).max() < 1e-9
        yawed = player_bbox(cam, xy, depth=0.3, yaw_deg=90.0, clip=False)
        flat = player_bbox(cam, xy, depth=0.3, clip=False)
        assert yawed != flat  # el giro cambia la huella (0,7 × 0,3 → 0,3 × 0,7)
