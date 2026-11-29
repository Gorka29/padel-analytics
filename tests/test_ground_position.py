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
    """La corrección del bbox sin recortar no usa tamaños: geometría pura. Sólo los bboxes
    recortados por la imagen (8 de 3.321 puntos, en las esquinas cercanas) suponen una persona
    de 1,8 × 0,7 m; ahí, con otros tamaños, el error llega a ~19 cm y NO cumple el criterio de
    15 cm (limitación documentada en T-007/T-038)."""
    clipped = np.array([player_bbox(cam, xy, height=height, width=width)
                        != player_bbox(cam, xy, height=height, width=width, clip=False) for xy in GRID])
    e = _errors(cam, calib, False, height=height, width=width)
    assert e[~clipped].max() < 0.15  # medido: ≤ 12 cm
    assert e.mean() < 0.03  # medido: 1,1 y 2,2 cm
    assert e[clipped].max() < 0.25  # medido: 19 cm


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
    """Con un solo tobillo se usa su altura y la u del eje del jugador (el tobillo está a 13 cm
    a un lado: usarlo tal cual dejaba ese sesgo)."""
    pc = calib.camera()
    e = []
    for xy in GRID[::7]:
        kps = player_keypoints(cam, xy)
        kps[15] = (kps[15][0], kps[15][1], 0.0)
        e.append(np.linalg.norm(ground_position(PlayerDetection(player_bbox(cam, xy), 0.9, kps), calib, pc) - xy))
    assert max(e) < 0.05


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


def _look_cam(C, target, f=640.0, cx=640.0, cy=360.0) -> Camera:
    C = np.array(C, float)
    fw = np.array(target, float) - C
    fw /= np.linalg.norm(fw)
    r = np.cross(fw, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return Camera(K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R=np.vstack([r, np.cross(fw, r), fw]), C=C)


def test_principal_point_off_center():
    """Cámara real con el punto principal desplazado (20, 15) px de lo supuesto: los tobillos
    usan la homografía (exacta) y sólo el centro óptico C de la cámara recuperada."""
    real = _look_cam([5, -3, 6], [5, 5, 0], cx=660, cy=345)
    calib = CourtCalibration.from_points(real.reference_image_points(), image_size=(1280, 720))
    pc = calib.camera()
    e_kp, e_bb = [], []
    for xy in GRID[::3]:
        bb = player_bbox(real, xy)
        e_kp.append(np.linalg.norm(ground_position(PlayerDetection(bb, 0.9, player_keypoints(real, xy)), calib, pc) - xy))
        e_bb.append(np.linalg.norm(ground_position(PlayerDetection(bb, 0.9), calib, pc) - xy))
    assert max(e_kp) < 0.01  # medido: 0,4 cm (con el rayo de la cámara: 28 cm)
    assert max(e_bb) < 0.10  # medido: 6 cm


def test_feet_outside_image_are_not_reliable():
    """Cámara menos inclinada: los jugadores pegados al fondo cercano tienen los pies fuera de
    la imagen; antes daban errores de metros dentro de la pista, ahora se descartan."""
    real = _look_cam([5, -3, 6], [5, 12, 0], f=700)
    calib = CourtCalibration.from_points(real.reference_image_points(), image_size=(1280, 720))
    pc = calib.camera()
    discarded, e = 0, []
    for xy in GRID:
        g = ground_position(PlayerDetection(player_bbox(real, xy), 0.9), calib, pc)
        if g is None:
            discarded += 1
            assert real.project([[xy[0], xy[1], 0.0]])[0, 1] > 718  # de verdad tiene los pies fuera
        else:
            e.append(np.linalg.norm(g - xy))
    assert discarded > 100 and max(e) < 0.05  # medido: 369 descartados, máx. 1,7 cm


def test_heads_outside_image_are_reconstructed():
    """Cámara más inclinada: las cabezas lejanas quedan fuera por arriba."""
    real = _look_cam([5, -3, 6], [5, 3, 0], f=600)
    calib = CourtCalibration.from_points(real.reference_image_points(), image_size=(1280, 720))
    pc = calib.camera()
    top = [xy for xy in GRID if player_bbox(real, xy)[1] == 0.0]
    assert top
    e = [np.linalg.norm(ground_position(PlayerDetection(player_bbox(real, xy), 0.9), calib, pc) - xy) for xy in top]
    assert max(e) < 0.05  # medido: 3,9 cm (sin reconstruir: 19,8 cm)


def test_tracker_falls_back_when_camera_cannot_be_recovered():
    """Cámara cenital: la focal no se puede recuperar de la homografía; el tracker avisa y usa
    el método antiguo en lugar de fallar."""
    from padel.tracking.players import PlayerTracker

    top = Camera(K=np.array([[500.0, 0, 640], [0, 500.0, 360], [0, 0, 1]]),
                 R=np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]), C=np.array([5.0, 10.0, 25.0]))
    calib = CourtCalibration.from_points(top.reference_image_points(), image_size=(1280, 720))
    with pytest.warns(UserWarning, match="sin cámara completa"):
        tracker = PlayerTracker(calib)
    assert tracker.cam is None
