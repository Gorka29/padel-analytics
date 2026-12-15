"""Tests del simulador: son la fuente de verdad del resto de tests, así que su física
y su proyección tienen que ser correctas."""

import numpy as np
import pytest

from padel.court import COURT_LENGTH, COURT_WIDTH, CourtCalibration
from padel.sim import BALL_DRAG_K, Camera, G, ball_drag_k, make_frames, player_bbox, simulate_ball


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


# ---------------------------------------------------------------- cámara
def test_camera_center_projects_target_to_image_center(cam):
    uv = cam.project([5.0, 5.0, 0.0])[0]
    assert uv == pytest.approx([640.0, 360.0], abs=1e-9)


def test_rotation_is_orthonormal(cam):
    assert np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(cam.R) == pytest.approx(1.0)


def test_whole_court_is_visible_and_in_front(cam):
    """Las 4 esquinas y la cabeza de un jugador alto en el fondo lejano caben en la imagen."""
    corners = np.array([[0, 0, 0], [10, 0, 0], [0, 20, 0], [10, 20, 0], [0, 20, 2.2], [10, 20, 2.2]], float)
    depth = (corners - cam.C) @ cam.R[2]
    assert (depth > 0).all()
    uv = cam.project(corners)
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < cam.width).all()
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < cam.height).all()


def test_image_orientation_conventions(cam):
    """x crece hacia la derecha de la imagen; el fondo lejano queda más arriba (v menor)."""
    left, right = cam.project([[0, 10, 0], [10, 10, 0]])
    assert left[0] < right[0]
    near, far = cam.project([[5, 0, 0], [5, 20, 0]])
    assert far[1] < near[1]


def test_elevated_point_projects_higher_in_image(cam):
    ground, up = cam.project([[5, 12, 0], [5, 12, 1.5]])
    assert up[1] < ground[1]


def test_project_accepts_2d_points_as_ground(cam):
    assert np.allclose(cam.project([[3, 7]]), cam.project([[3, 7, 0]]))


# ---------------------------------------------------------------- física de la pelota
def test_free_flight_matches_analytic_parabola():
    p0, v0 = np.array([5.0, 5.0, 2.0]), np.array([0.0, 4.0, 3.0])
    t, xyz, events = simulate_ball(p0, v0, 0.5, fps=50)
    assert events == []
    expected = p0 + np.outer(t, v0)
    expected[:, 2] -= 0.5 * G * t**2
    assert np.abs(xyz - expected).max() < 1e-9  # integración analítica: exacta


def test_time_axis():
    t, xyz, _ = simulate_ball([5, 5, 1], [0, 0, 0], 2.0, fps=30)
    assert len(t) == len(xyz) == 60
    assert np.allclose(np.diff(t), 1 / 30)
    assert t[0] == 0.0


def test_first_bounce_time_and_position():
    """Caída desde 1,5 m con velocidad horizontal: el bote coincide con el cálculo analítico."""
    p0, v0 = np.array([5.0, 5.0, 1.5]), np.array([0.0, 3.0, 0.0])
    _, _, events = simulate_ball(p0, v0, 1.0, fps=30)
    bounces = [e for e in events if e.kind == "bounce"]
    t_hit = np.sqrt(2 * p0[2] / G)
    assert bounces[0].t == pytest.approx(t_hit, abs=1e-12)
    assert bounces[0].xyz[1] == pytest.approx(p0[1] + v0[1] * t_hit, abs=0.01)
    assert bounces[0].xyz[0] == pytest.approx(p0[0], abs=1e-9)


def test_bounce_restitution_scales_apex():
    """Tras un bote con restitución e, la altura máxima es e² veces la de caída."""
    e = 0.75
    t, xyz, events = simulate_ball([5, 10, 2.0], [0, 0, 0], 1.3, fps=200, restitution=e)
    t_b = [ev.t for ev in events if ev.kind == "bounce"]
    assert len(t_b) == 1
    after = xyz[t > t_b[0], 2]
    assert after.max() == pytest.approx(2.0 * e**2, rel=0.02)


def test_ball_never_goes_below_floor_or_through_walls():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p0 = [rng.uniform(1, 9), rng.uniform(1, 19), rng.uniform(0.5, 2.5)]
        v0 = [rng.uniform(-20, 20), rng.uniform(-25, 25), rng.uniform(-3, 6)]
        _, xyz, _ = simulate_ball(p0, v0, 2.0)
        assert xyz[:, 2].min() >= 0
        assert xyz[:, 0].min() >= 0 and xyz[:, 0].max() <= COURT_WIDTH
        assert xyz[:, 1].min() >= 0 and xyz[:, 1].max() <= COURT_LENGTH


@pytest.mark.parametrize(
    ("v0", "wall"),
    [([0, 20, 2], "back_far"), ([0, -20, 2], "back_near"), ([-20, 0, 2], "left"), ([20, 0, 2], "right")],
)
def test_wall_event_names_and_position(v0, wall):
    _, _, events = simulate_ball([5, 10, 1.5], v0, 1.0)
    walls = [e for e in events if e.kind == "wall"]
    assert walls[0].wall == wall
    x, y, _ = walls[0].xyz
    expected = {"back_far": y == pytest.approx(20, abs=0.05), "back_near": y == pytest.approx(0, abs=0.05),
                "left": x == pytest.approx(0, abs=0.05), "right": x == pytest.approx(10, abs=0.05)}
    assert expected[wall]


def test_wall_restitution_reduces_speed():
    t, xyz, events = simulate_ball([5, 15, 1.0], [0, 10, 4], 1.0, fps=100, wall_restitution=0.7)
    t_w = next(e.t for e in events if e.kind == "wall")
    vy = np.gradient(xyz[:, 1], t)
    before = vy[(t < t_w - 0.05)].mean()
    after = vy[(t > t_w + 0.05) & (t < t_w + 0.2)].mean()
    assert after == pytest.approx(-0.7 * before, rel=0.03)


def test_bounce_then_back_wall_times_match_analytic():
    """Bote y luego pared del fondo: los tiempos coinciden con el cálculo analítico."""
    p0, v0 = np.array([5.0, 14.0, 1.0]), np.array([0.0, 8.0, 0.0])
    _, _, events = simulate_ball(p0, v0, 1.5, fps=30)
    t_bounce = np.sqrt(2 * p0[2] / G)
    t_wall = (20.0 - p0[1]) / v0[1]
    kinds = [(e.kind, e.wall) for e in events[:2]]
    assert kinds == [("bounce", None), ("wall", "back_far")]
    assert events[0].t == pytest.approx(t_bounce, abs=1e-12)
    assert events[1].t == pytest.approx(t_wall, abs=1e-12)


# ---------------------------------------------------------------- detecciones sintéticas
def test_player_bbox_bottom_center_vs_true_feet(cam):
    """La base del bbox está a la profundidad exacta de los pies, pero su centro horizontal
    tiene un sesgo de perspectiva (el cuerpo se inclina en la imagen). Se fija aquí la
    magnitud medida para detectar regresiones; corregirlo es T-007."""
    calib = CourtCalibration.from_points(cam.reference_image_points())
    errs_x, errs_y = [], []
    for x in np.linspace(0, 10, 11):
        for y in np.linspace(0, 20, 21):
            x1, y1, x2, y2 = player_bbox(cam, (x, y))
            assert x1 < x2 and y1 < y2
            fx, fy = calib.to_court([((x1 + x2) / 2, y2)])[0]
            errs_x.append(abs(fx - x))
            errs_y.append(abs(fy - y))
    assert max(errs_y) < 1e-6
    assert max(errs_x) < 0.6  # medido: 0,59 m en las esquinas cercanas
    # en el centro de la pista no hay sesgo
    x1, _, x2, y2 = player_bbox(cam, (5, 10))
    assert calib.to_court([((x1 + x2) / 2, y2)])[0][0] == pytest.approx(5.0, abs=1e-6)


def test_far_players_look_smaller(cam):
    near = player_bbox(cam, (5, 3))
    far = player_bbox(cam, (5, 17))
    assert (far[3] - far[1]) < (near[3] - near[1])


def test_make_frames_without_noise_is_exact(cam):
    t, xyz, _ = simulate_ball([5, 3, 1], [1, 10, 3], 1.0)
    frames = make_frames(cam, t, ball_xyz=xyz, ball_noise_px=0.0)
    uv = np.array([(f.ball.u, f.ball.v) for f in frames])
    assert np.allclose(uv, cam.project(xyz))
    assert [f.frame for f in frames] == list(range(len(t)))


def test_make_frames_noise_and_drop_rate(cam):
    n = 3000
    t = np.arange(n) / 30
    xyz = np.tile([5.0, 10.0, 1.0], (n, 1))
    frames = make_frames(cam, t, ball_xyz=xyz, rng=np.random.default_rng(7), ball_noise_px=2.0, ball_drop_rate=0.2)
    seen = [f for f in frames if f.ball is not None]
    assert len(seen) / n == pytest.approx(0.8, abs=0.03)
    res = np.array([(f.ball.u, f.ball.v) for f in seen]) - cam.project(xyz[0])
    assert res.std(axis=0) == pytest.approx([2.0, 2.0], rel=0.1)
    assert np.abs(res.mean(axis=0)).max() < 0.2


def test_make_frames_players_missing_and_extra_people(cam):
    t = np.arange(3) / 30
    players = {"P1": np.array([[2, 2], [np.nan, np.nan], [2, 2.1]], float)}
    frames = make_frames(cam, t, players_xy=players, extra_people=[(-2.0, 5.0)])
    assert [len(f.players) for f in frames] == [2, 1, 2]
    assert frames[1].players[0].conf == 0.6


@pytest.mark.parametrize(("p0", "v0"), [([9, 19, 2], [2, 2, 5]), ([0.3, 0.3, 1.0], [-0.3, -0.3, 0.0]),
                                         ([5, 10, 1], [10, 10, 0])])
def test_corner_hits_both_walls_and_ball_stays_in_court(p0, v0):
    """En una esquina se producen los dos choques (antes el segundo se perdía y la pelota
    salía de la pista)."""
    _, xyz, events = simulate_ball(p0, v0, 3.0)
    assert xyz[:, 0].min() >= -1e-9 and xyz[:, 0].max() <= COURT_WIDTH + 1e-9
    assert xyz[:, 1].min() >= -1e-9 and xyz[:, 1].max() <= COURT_LENGTH + 1e-9
    corner = [e for e in events if e.kind == "wall"]
    assert len({e.wall for e in corner}) >= 2


def test_floor_friction_scales_horizontal_speed():
    _, _, ev1 = simulate_ball([5, 5, 1.5], [0, 6, 0], 1.0)
    t, xyz, ev = simulate_ball([5, 5, 1.5], [0, 6, 0], 1.0, fps=200, floor_friction=0.7)
    tb = ev[0].t
    vy = np.gradient(xyz[:, 1], t)
    assert vy[(t > tb + 0.02) & (t < tb + 0.2)].mean() == pytest.approx(0.7 * 6.0, rel=1e-6)
    assert ev[0].t == pytest.approx(ev1[0].t)


# ------------------------------------------------------------------ T-027: arrastre del aire en el simulador


def test_t027_sc2_drag_acceleration_is_minus_k_speed_v():
    """SC2: con el arrastre encendido, a = −k·|v|·v (k = ρ·Cd·A/(2m) calculado aquí desde las constantes de la
    pelota, no desde `BALL_DRAG_K`) por diferencias finitas sobre la verdad; sin él no hay aceleración horizontal."""
    rho, cd, d, m = 1.2, 0.55, 0.065, 0.057
    k = rho * cd * np.pi * (d / 2) ** 2 / (2 * m)
    fps = 240.0
    p0, v0 = [5.0, 2.0, 1.0], np.array([12.0, 16.0, 0.0])
    _, xyz, _ = simulate_ball(p0, v0, 0.2, fps=fps, drag_k=BALL_DRAG_K)
    a = (xyz[0] - 2 * xyz[1] + xyz[2]) * fps**2  # diferencia central de 2.º orden en el fotograma 1
    v_mid = (xyz[2] - xyz[0]) * fps / 2
    for v in (v_mid, v0):
        pred = -k * np.linalg.norm(v) * v
        assert abs(a[0] / pred[0] - 1) <= 0.02 and abs(a[1] / pred[1] - 1) <= 0.02, (a, pred)
    _, xyz0, _ = simulate_ball(p0, v0, 0.2, fps=fps)
    a0 = (xyz0[0] - 2 * xyz0[1] + xyz0[2]) * fps**2
    assert abs(a0[0]) < 1e-6 and abs(a0[1]) < 1e-6  # sin arrastre el test fallaría


def test_t027_drag_k_validation():
    with pytest.raises(ValueError):
        simulate_ball([5, 5, 1], [1, 1, 1], 1.0, drag_k=-0.01)
    with pytest.raises(ValueError):
        simulate_ball([5, 5, 1], [1, 1, 1], 1.0, drag_k=float("nan"))


def test_t027_ball_drag_k_value():
    assert ball_drag_k() == BALL_DRAG_K
    assert pytest.approx(0.019211, abs=1e-6) == BALL_DRAG_K


def test_t027_sc3_integrator_branch_with_k_zero_matches_exact_truth():
    """SC3: `drag_k=0.0` (rama del integrador) reproduce la verdad exacta (`drag_k=None`) en 40 tiros de 3 s con
    paredes, esquinas y (al menos uno) rodando: misma lista de eventos, |Δpos| ≤ 1e-9 m y |Δt| ≤ 1e-9 s."""
    rng = np.random.default_rng(27)
    cases = [(np.array([rng.uniform(0.5, 9.5), rng.uniform(0.5, 19.5), rng.uniform(0.3, 3.0)]),
              np.array([*rng.uniform(-14, 14, 2), rng.uniform(-4, 8)])) for _ in range(34)]
    cases += [(np.array(p, float), np.array(v, float)) for p, v in (
        ([9, 19, 2], [2, 2, 5]), ([0.3, 0.3, 1.0], [-0.3, -0.3, 0.0]), ([5, 10, 1], [10, 10, 0]),
        ([5, 5, 0.3], [3, 2, 0.5]), ([1, 1, 1], [-6, -7, 0]), ([9, 1, 1], [8, -5, 0.5]))]
    max_dpos = max_dt = 0.0
    n_events = n_rolling = 0
    for p0, v0 in cases:
        ts, a, ea = simulate_ball(p0, v0, 3.0)
        tb, b, eb = simulate_ball(p0, v0, 3.0, drag_k=0.0)
        assert np.array_equal(ts, tb)
        # en una esquina exacta los dos choques son simultáneos y su orden es indiferente: se ordena por (t, nombre)
        ea, eb = (sorted(es, key=lambda e: (round(e.t, 6), e.kind, e.wall or "")) for es in (ea, eb))
        assert [(e.kind, e.wall) for e in ea] == [(e.kind, e.wall) for e in eb]
        max_dpos = max(max_dpos, float(np.abs(a - b).max()))
        if ea:
            max_dt = max(max_dt, max(abs(x.t - y.t) for x, y in zip(ea, eb, strict=True)))
        n_events += len(ea)
        n_rolling += bool(np.all(a[-10:, 2] == 0.0))
    assert max_dpos <= 1e-9 and max_dt <= 1e-9, (max_dpos, max_dt)
    assert n_events > 100 and n_rolling >= 1, (n_events, n_rolling)


def test_t027_sc4_corner_camera_sees_the_four_corners_and_is_calibrable():
    """SC4: `Camera.corner()` proyecta las 4 esquinas del suelo dentro de 1280×720 con ≥ 20 px de margen y
    delante de la cámara, su centro está a ≥ 2 m del de `default()` y la calibración desde sus puntos de
    referencia recupera C (≤ 1 cm) y la focal (≤ 0,1 %)."""
    cam = Camera.corner()
    corners = np.array([[0, 0, 0], [COURT_WIDTH, 0, 0], [0, COURT_LENGTH, 0], [COURT_WIDTH, COURT_LENGTH, 0]], float)
    uv = cam.project(corners)
    depth = ((corners - cam.C) @ cam.R.T)[:, 2]
    margin = min(uv[:, 0].min(), uv[:, 1].min(), cam.width - uv[:, 0].max(), cam.height - uv[:, 1].max())
    assert margin >= 20.0 and np.all(depth > 0), (margin, depth)
    assert np.linalg.norm(cam.C - Camera.default().C) >= 2.0
    pc = CourtCalibration.from_points(cam.reference_image_points(), (1280, 720)).camera()
    assert np.linalg.norm(pc.C - cam.C) <= 0.01
    assert abs(pc.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0] <= 1e-3


def test_t027_drag_decelerates_and_keeps_court_bounds():
    """Con arrastre la pelota llega menos lejos que sin él y sigue dentro de la pista (esquinas incluidas)."""
    _, free, _ = simulate_ball([5, 2, 1.0], [0, 20, 3], 0.6)
    _, drag, _ = simulate_ball([5, 2, 1.0], [0, 20, 3], 0.6, drag_k=BALL_DRAG_K)
    assert drag[-1, 1] < free[-1, 1] - 0.5
    for p0, v0 in (([9, 19, 2], [2, 2, 5]), ([0.3, 0.3, 1.0], [-0.3, -0.3, 0.0]), ([5, 10, 1], [10, 10, 0])):
        _, xyz, ev = simulate_ball(p0, v0, 3.0, drag_k=BALL_DRAG_K)
        assert xyz[:, 0].min() >= -1e-9 and xyz[:, 0].max() <= COURT_WIDTH + 1e-9
        assert xyz[:, 1].min() >= -1e-9 and xyz[:, 1].max() <= COURT_LENGTH + 1e-9
        assert len({e.wall for e in ev if e.kind == "wall"}) >= 2


def test_t027_drag_step_cap_raises_instead_of_returning_uninitialised_frames(monkeypatch):
    """Revisión: si se agota el tope de vuelos+choques, `simulate_ball(drag_k=...)` lanza RuntimeError (antes devolvía
    `pos` sin inicializar); con el tope normal todos los fotogramas son finitos."""
    from padel import sim

    p0, v0 = [5, 5, 1], [3, 10, 2]  # varios choques en 3 s
    _, xyz, ev = simulate_ball(p0, v0, 3.0, drag_k=BALL_DRAG_K)
    assert np.all(np.isfinite(xyz)) and len(ev) > 2
    monkeypatch.setattr(sim, "_DRAG_MAX_STEPS", 2)
    with pytest.raises(RuntimeError, match="simulate_ball"):
        simulate_ball(p0, v0, 3.0, drag_k=BALL_DRAG_K)
