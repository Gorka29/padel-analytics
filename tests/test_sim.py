"""T-001: el simulador es la fuente de verdad de los demás tests, así que se valida aquí."""

import numpy as np
import pytest

from padel.court import COURT_LENGTH, COURT_WIDTH, CourtCalibration, in_court
from padel.sim import Camera, G, make_frames, player_bbox, simulate_ball


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


def test_camera_projection_basics(cam):
    # el punto al que mira la cámara cae en el centro óptico
    uv = cam.project([5.0, 9.0, 0.0])[0]
    np.testing.assert_allclose(uv, [640, 360], atol=1e-6)
    # más lejos de la cámara → más arriba en la imagen
    v_near = cam.project([5.0, 3.0, 0.0])[0, 1]
    v_far = cam.project([5.0, 17.0, 0.0])[0, 1]
    assert v_far < v_near
    # un punto elevado se ve más arriba que su proyección en el suelo
    assert cam.project([5.0, 10.0, 2.0])[0, 1] < cam.project([5.0, 10.0, 0.0])[0, 1]
    # puntos 2D se interpretan en el suelo
    np.testing.assert_allclose(cam.project([3.0, 4.0]), cam.project([3.0, 4.0, 0.0]))


def test_far_half_and_net_are_in_frame(cam):
    pts = cam.reference_image_points()
    for name, (u, v) in pts.items():
        if name.startswith(("far", "net", "service")):
            assert 0 <= u <= cam.width and 0 <= v <= cam.height, name


def test_free_flight_matches_parabola():
    p0, v0 = np.array([5.0, 5.0, 1.0]), np.array([0.5, 6.0, 4.0])
    t, P, events = simulate_ball(p0, v0, duration=0.8, fps=50)
    assert not events  # vz=4 → vuelo de ~0.98 s, no toca el suelo en 0.8 s
    expected = p0 + np.outer(t, v0) + np.outer(-0.5 * G * t**2, [0, 0, 1])
    np.testing.assert_allclose(P, expected, atol=5e-3)


def test_bounce_events_and_restitution():
    e = 0.75
    t, P, events = simulate_ball([5, 4, 2.0], [0, 0.5, 0], duration=2.0, fps=200, restitution=e)
    bounces = [ev for ev in events if ev.kind == "bounce"]
    assert len(bounces) >= 2
    t1 = np.sqrt(2 * 2.0 / G)
    assert bounces[0].t == pytest.approx(t1, abs=2e-3)
    assert all(ev.xyz[2] == 0.0 for ev in bounces)
    # altura máxima tras el primer bote ≈ h0 · e²
    between = (t > bounces[0].t) & (t < bounces[1].t)
    assert P[between, 2].max() == pytest.approx(2.0 * e**2, rel=0.02)
    assert (P[:, 2] >= -1e-9).all()


def test_wall_rebound_keeps_ball_inside():
    _, P, events = simulate_ball([5, 15, 1.5], [0, 20, 2.0], duration=1.5)
    walls = [ev for ev in events if ev.kind == "wall"]
    assert walls and walls[0].wall == "back_far"
    assert walls[0].xyz[1] == pytest.approx(COURT_LENGTH, abs=0.05)
    assert (P[:, 1] <= COURT_LENGTH + 1e-9).all()
    _, P, events = simulate_ball([1, 10, 1.0], [-15, 0, 2.0], duration=0.5)
    assert any(ev.wall == "left" for ev in events)
    assert (P[:, 0] >= -1e-9).all() and (P[:, 0] <= COURT_WIDTH + 1e-9).all()


def test_player_bbox_foot_point_back_projects(cam):
    calib = CourtCalibration.from_points(cam.reference_image_points())
    from padel.types import PlayerDetection

    # Jugador en el eje de la cámara (x=5): la base-centro del bbox es exactamente el pie.
    # Fuera del eje la perspectiva inclina el cuerpo y la base-centro se sesga (hasta
    # ~0,39 m en las esquinas cercanas): ver T-006.
    for xy in [(5.0, 3.0), (5.0, 8.0), (5.0, 16.0), (5.0, 18.5)]:
        bb = player_bbox(cam, xy)
        assert bb[0] < bb[2] and bb[1] < bb[3]
        foot = PlayerDetection(bbox=bb, conf=1.0).foot_point()
        np.testing.assert_allclose(calib.to_court(foot)[0], xy, atol=1e-6)
    # un jugador lejano se ve más pequeño
    h_near = np.subtract(*player_bbox(cam, (5, 3))[3:1:-1])
    h_far = np.subtract(*player_bbox(cam, (5, 17))[3:1:-1])
    assert h_far < h_near


def test_make_frames(cam):
    times = np.arange(10) / 30
    players = {p: np.tile([[2.0 + i, 5.0 + 2 * i]], (10, 1)) for i, p in enumerate("ABCD")}
    players["A"][3] = np.nan
    ball = np.tile([5.0, 10.0, 1.0], (10, 1))
    frames = make_frames(cam, times, players, ball, extra_people=[(12.0, 5.0)], ball_noise_px=0.0)
    assert len(frames) == 10
    assert len(frames[0].players) == 5 and len(frames[3].players) == 4
    assert frames[0].ball is not None
    np.testing.assert_allclose(
        [frames[0].ball.u, frames[0].ball.v], cam.project(ball[0])[0], atol=1e-6
    )
    none = make_frames(cam, times, ball_xyz=ball, ball_drop_rate=1.0)
    assert all(f.ball is None for f in none)
    # el público fuera de pista sigue fuera al proyectarlo
    calib = CourtCalibration.from_points(cam.reference_image_points())
    assert not in_court(calib.to_court(frames[0].players[-1].foot_point())[0])
