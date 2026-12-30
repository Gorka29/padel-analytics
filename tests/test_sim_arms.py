"""T-279: pose de brazos del simulador (SC1, SC2)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from sim_hashes import keypoint_digests, people_digest

from padel.sim import (
    ArmPose,
    Camera,
    make_frames,
    player_bbox,
    player_keypoints,
    player_skeleton,
    simulate_rally,
)

KINDS = ("v", "one_left", "one_right", "overhead", "head")
YAWS = (0.0, 45.0, -45.0)
UPPER = math.hypot(0.05, 0.30)  # hombro–codo del esqueleto
FORE = math.hypot(0.02, 0.25)  # codo–muñeca
XY = (4.0, 6.0)

# SC1: calculadas con el `sim.py` de origin/main (anterior a la pose de brazos) y `tests/sim_hashes.py`.
_DIGESTS_MAIN = {
    "rally_kp_25": "6a0308ab4953749af2737f431d74ed141568d31aa276bae0d27e76bc9f4b6c3c",
    "extra_25": "7e5e6707397bcc0712485a6e7d5ea2db70d043ff5f9c61837103b8e872cb03c1",
    "rally_kp_30": "1c4b1f5227857968444dae601070742be79b08d7f3f17f3419b2b9c29b9d27c6",
    "extra_30": "dc72618f7fc8d0e3711e327923551c33a4ce82ff8305d1acf14e3102f672a3d1",
}


def test_sc1_sin_pose_la_salida_no_cambia():
    assert keypoint_digests() == _DIGESTS_MAIN


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sc1_make_frames_en_lote_da_los_mismos_bits_que_persona_a_persona(dtype):
    """`make_frames` proyecta en lote (float64) o persona a persona (lo demás): sin redondeos, lo de las funciones."""
    cam = Camera.default()
    xy = np.random.default_rng(3).uniform((-8.0, -6.0), (18.0, 30.0), (40, 2)).astype(dtype)  # también fuera
    xy[5:9, 0] = np.nan
    ball = np.random.default_rng(4).uniform((-5.0, -10.0, 0.0), (15.0, 25.0, 8.0), (40, 3)).astype(dtype)
    frames = make_frames(cam, np.arange(40) / 25.0, {"P1": xy}, ball, keypoints=True, extra_people=[(-1.0, 3.0)])
    noise = np.random.default_rng(0)  # el flujo por defecto de `make_frames`
    for k, f in enumerate(frames):
        noise.random()  # sorteo de pérdida de la pelota
        u, v = cam.project(ball[k])[0] + noise.normal(0, 1.0, 2)
        assert (f.ball.u, f.ball.v) == (u, v)
        expected = [] if 5 <= k < 9 else [(player_bbox(cam, xy[k]), player_keypoints(cam, xy[k]))]
        expected.append((player_bbox(cam, (-1.0, 3.0)), None))
        assert [(p.bbox, p.keypoints) for p in f.players] == expected


def test_sc1_la_huella_detecta_cambios_pequenos():
    cam = Camera.default()
    frames = make_frames(cam, np.arange(3) / 25.0, {"P1": np.tile(XY, (3, 1))}, extra_people=[(-1.0, 3.0)],
                         keypoints=True)
    base = people_digest(frames)

    def changed(edit) -> bytes:
        other = copy.deepcopy(frames)
        edit(other)
        return people_digest(other)

    def move(f):
        u, v, c = f[1].players[0].keypoints[9]
        f[1].players[0].keypoints[9] = (u + 0.01, v, c)

    def drop(f):
        del f[1].players[0].keypoints[9]

    def without_keypoints(f):
        f[1].players[0].keypoints = None

    def empty_keypoints(f):
        f[1].players[1].keypoints = []

    def move_person(f):  # las mismas personas en el mismo orden, repartidas de otra forma entre fotogramas
        f[1].players.insert(0, f[0].players.pop())

    edits = (move, drop, without_keypoints, empty_keypoints, move_person)
    digests = [base, *(changed(e) for e in edits)]
    assert len(set(digests)) == len(digests)
    assert changed(lambda f: None) == base


def _len(a, b) -> float:
    return float(np.linalg.norm(a - b))


@pytest.mark.parametrize("yaw", YAWS)
@pytest.mark.parametrize("kind", KINDS)
def test_sc2_longitudes_de_brazo_y_resto_del_cuerpo(kind, yaw):
    base = player_skeleton(XY)
    sk = player_skeleton(XY, arms=ArmPose(kind, yaw))
    if kind != "head":  # las manos en la cabeza son coordenadas literales del diseño
        for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
            assert _len(sk[shoulder], sk[elbow]) == pytest.approx(UPPER, abs=1e-9)
            assert _len(sk[elbow], sk[wrist]) == pytest.approx(FORE, abs=1e-9)
    # el giro es rígido: las distancias entre keypoints no cambian
    plain = player_skeleton(XY, arms=ArmPose(kind))
    assert np.allclose(np.linalg.norm(sk[:, None] - sk[None], axis=2),
                       np.linalg.norm(plain[:, None] - plain[None], axis=2), atol=1e-9)
    others = [i for i in range(17) if i not in range(7, 11)]
    if yaw == 0.0:
        assert np.array_equal(sk[others], base[others])
    else:  # giro alrededor de la vertical por (x, y), de x hacia y
        th = math.radians(yaw)
        d = base[others, 0] - XY[0]
        assert np.allclose(sk[others, 0], XY[0] + math.cos(th) * d, atol=1e-9)
        assert np.allclose(sk[others, 1], XY[1] + math.sin(th) * d, atol=1e-9)
        assert np.allclose(sk[others, 2], base[others, 2], atol=1e-9)


def test_sc2_la_v_abre_35_grados_y_un_solo_brazo():
    sk = player_skeleton((0.0, 0.0), arms=ArmPose("v"))
    base = player_skeleton((0.0, 0.0))
    for shoulder, elbow, wrist, sign in ((5, 7, 9, -1.0), (6, 8, 10, 1.0)):
        for a, b in ((shoulder, elbow), (elbow, wrist)):
            d = sk[b] - sk[a]
            assert math.degrees(math.atan2(sign * d[0], d[2])) == pytest.approx(35.0, abs=1e-9)
    assert sk[9] == pytest.approx((-0.518, 0.0, 1.925), abs=1e-3)
    over = player_skeleton((0.0, 0.0), arms=ArmPose("overhead"))
    assert over[10] == pytest.approx((0.20, 0.0, 2.025), abs=1e-3)
    head = player_skeleton((0.0, 0.0), arms=ArmPose("head"))
    assert head[8] == pytest.approx((0.45, 0.0, 1.62), abs=1e-12)
    assert head[10] == pytest.approx((0.10, 0.0, 1.72), abs=1e-12)
    # un brazo como en `v`, el otro abajo (5/7/9 es el izquierdo de COCO)
    left = player_skeleton((0.0, 0.0), arms=ArmPose("one_left"))
    right = player_skeleton((0.0, 0.0), arms=ArmPose("one_right"))
    assert np.array_equal(left[[7, 9]], sk[[7, 9]]) and np.array_equal(left[[8, 10]], base[[8, 10]])
    assert np.array_equal(right[[8, 10]], sk[[8, 10]]) and np.array_equal(right[[7, 9]], base[[7, 9]])
    with pytest.raises(ValueError, match="kind"):
        ArmPose("saludo")


def test_sc2_make_frames_con_pose_y_personas_de_fuera():
    cam = Camera.default()
    n = 4
    t = np.arange(n) / 25.0
    players = {"P1": np.tile((3.0, 6.0), (n, 1)), "P3": np.tile((7.0, 14.0), (n, 1))}
    pose = ArmPose("v", 20.0)
    arms = {"P1": [None, pose, pose, None]}
    extra = [(-1.5, 8.0)]
    plain = make_frames(cam, t, players, extra_people=extra, keypoints=True)
    posed = make_frames(cam, t, players, extra_people=extra, keypoints=True, arms=arms,
                        extra_arms=[[None, None, pose, None]])
    assert posed[0].players[:2] == plain[0].players[:2]
    p1 = posed[1].players[0]
    assert p1.keypoints == player_keypoints(cam, (3.0, 6.0), arms=pose)
    wrists = np.array([p1.keypoints[i][:2] for i in (9, 10)])
    old = plain[1].players[0].bbox
    assert p1.bbox[1] == pytest.approx(min(old[1], wrists[:, 1].min()), abs=1e-9) and p1.bbox[1] < old[1]
    assert p1.bbox[0] <= old[0] and p1.bbox[2] >= old[2] and p1.bbox[3] == old[3]
    assert posed[1].players[1] == plain[1].players[1]  # P3 sin pose
    # sin `extra_arms` la persona de fuera no lleva keypoints; con él sí, aunque la entrada sea None
    assert plain[0].players[2].keypoints is None
    assert posed[0].players[2].keypoints == player_keypoints(cam, extra[0])
    assert posed[2].players[2].keypoints == player_keypoints(cam, extra[0], arms=pose)
    assert posed[2].players[2].bbox[1] < plain[2].players[2].bbox[1]


def test_sc2_argumentos_invalidos():
    cam = Camera.default()
    t = np.arange(3) / 25.0
    players = {"P1": np.tile((3.0, 6.0), (3, 1))}
    ok = [None] * 3
    with pytest.raises(ValueError, match="keypoints"):
        make_frames(cam, t, players, arms={"P1": ok})
    with pytest.raises(ValueError, match="P2"):
        make_frames(cam, t, players, keypoints=True, arms={"P2": ok})
    with pytest.raises(ValueError, match="entradas"):
        make_frames(cam, t, players, keypoints=True, arms={"P1": ok[:2]})
    with pytest.raises(ValueError, match="extra_arms"):
        make_frames(cam, t, players, extra_people=[(-1.0, 3.0)], extra_arms=[ok, ok])
    with pytest.raises(ValueError, match="entradas"):
        make_frames(cam, t, players, extra_people=[(-1.0, 3.0)], extra_arms=[ok[:1]])
    with pytest.raises(ValueError, match="keypoints"):
        simulate_rally(1, 25.0, arms={"P1": ok})


def test_sc2_simulate_rally_con_pose():
    base = simulate_rally(3, 25.0, keypoints=True)
    n = len(base.t)
    posed = simulate_rally(3, 25.0, keypoints=True, arms={"P2": [ArmPose("v")] * n})
    assert np.array_equal(posed.ball_xyz, base.ball_xyz)
    assert [f.ball for f in posed.frames] == [f.ball for f in base.frames]
    assert posed.frames[5].players[0] == base.frames[5].players[0]
    assert posed.frames[5].players[1].keypoints != base.frames[5].players[1].keypoints
