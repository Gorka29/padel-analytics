"""T-266: piezas del estudio de la segunda cámara (`scripts/research/t266_two_cameras.py`), contra `padel.sim`.

Los tests fijan que las piezas del estudio son correctas (geometría, parábola, triangulación, oclusión, elección de
cámara), no las cifras del informe. Cargan el script por ruta con `importlib` y un nombre de módulo único, sin tocar
`sys.path` (el gate corre en paralelo) y sin escribir ficheros.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from padel.sim import Camera, simulate_rally

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/research/t266_two_cameras.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t266 = _load(SCRIPT, "t266_two_cameras_under_test")
S = np.diag([-1.0, -1.0, 1.0])
B = np.array([10.0, 20.0, 0.0])

_RALLIES: dict[int, object] = {}


def rally(seed):
    if seed not in _RALLIES:
        _RALLIES[seed] = simulate_rally(seed, detections=False)
    return _RALLIES[seed]


# ---------------------------------------------------------------- SC1


@pytest.mark.parametrize("name", ["default", "corner", "roll+5"])
def test_sc1_opposite_is_a_rotation_of_180_degrees(name):
    cam1 = t266.configs()[name]
    cam2 = t266.opposite(cam1)
    X = np.random.default_rng(123).uniform([0, 0, 0], [10, 20, 5], size=(200, 3))
    err = np.linalg.norm(cam2.project(X @ S.T + B) - cam1.project(X), axis=1).max()
    assert err < 1e-9
    assert abs(np.linalg.det(cam2.R) - 1.0) < 1e-12
    assert cam2.width == cam1.width and cam2.height == cam1.height
    assert np.allclose(cam2.K, cam1.K)
    # la calibración de la segunda cámara recupera su centro
    _, pc2 = t266.setup(cam2)
    assert np.linalg.norm(pc2.C - (S @ cam1.C + B)) < 1e-6


def test_sc1_opposite_keeps_height_and_default_is_centered():
    cam = Camera.default()
    cam2 = t266.opposite(cam)
    assert cam2.C[2] == cam.C[2]
    assert np.allclose(cam2.C, [5.0, 23.0, 6.0])
    assert np.allclose(t266.opposite(Camera.corner()).C, [11.5, 24.0, 6.5])


# ---------------------------------------------------------------- SC2


@pytest.mark.parametrize("name", ["default", "corner"])
def test_sc2_triangulation_without_noise_is_exact(name):
    r = rally(3)
    cam1 = t266.configs()[name]
    cam2 = t266.opposite(cam1)
    (_, pc1), (_, pc2) = t266.setup(cam1), t266.setup(cam2)
    ks, _ = t266.flight_frames(r)
    assert len(ks) > 20
    noise = np.zeros((len(ks), 3, 2))
    e, ok = t266.ball_errors(r.ball_xyz, ks, r.fps, (cam1, cam2), (pc1.P, pc2.P), noise, 0.0, 0.0)
    assert ok.sum() > 10
    assert np.linalg.norm(e, axis=1).max() < 1e-6


def test_e3_interpolation_compensates_a_known_delay():
    """E3: con σ = 0 y Δ = 20 ms la interpolación (pesos Δ·fps y 1 − Δ·fps) deja un error pequeño y sin ella es
    claramente mayor; intercambiar los pesos lo rompe."""
    r = rally(3)
    cam1 = Camera.default()
    cam2 = t266.opposite(cam1)
    (_, pc1), (_, pc2) = t266.setup(cam1), t266.setup(cam2)
    ks, _ = t266.flight_frames(r)
    noise = np.zeros((len(ks), 3, 2))
    args = (r.ball_xyz, ks, r.fps, (cam1, cam2), (pc1.P, pc2.P), noise, 0.0, 0.020)
    e_i, ok_i = t266.ball_errors(*args, interp=True)
    e_n, ok_n = t266.ball_errors(*args)
    assert ok_i.sum() > 50 and ok_n.sum() > 50
    n_i, n_n = np.linalg.norm(e_i, axis=1), np.linalg.norm(e_n, axis=1)
    assert np.median(n_i) < 0.02 and n_i.max() < 0.05
    assert np.median(n_n) > 0.10 and np.median(n_n) > 5 * np.median(n_i)


def test_sc2_triangulate_recovers_point_from_two_views():
    cam1 = Camera.default()
    cam2 = t266.opposite(cam1)
    (_, pc1), (_, pc2) = t266.setup(cam1), t266.setup(cam2)
    X = np.array([[5.0, 8.0, 2.0], [2.0, 15.0, 0.5], [9.0, 3.0, 3.0]])
    Xh = t266.triangulate(pc1.P, pc2.P, cam1.project(X), cam2.project(X), (cam1.width, cam1.height))
    assert np.abs(Xh - X).max() < 1e-6


# ---------------------------------------------------------------- SC3


@pytest.mark.parametrize("seed", [0, 3])
def test_sc3_flight_frames_and_parabola(seed):
    r = rally(seed)
    ks, counts = t266.flight_frames(r)
    assert len(ks) > 0
    ev_t = np.array([e.t for e in r.events])
    for k in ks:
        assert not np.any((ev_t >= r.t[k - 1] - 1e-9) & (ev_t <= r.t[k + 1] + 1e-9))
        assert np.all(r.ball_xyz[k - 1:k + 2, 2] > 0)
    assert set(counts) == {"evento", "z<=0", "residuo"}
    h = 1.0 / r.fps
    X = r.ball_xyz
    nxt = t266.ball_at(X, ks, +h, r.fps)
    prv = t266.ball_at(X, ks, -h, r.fps)
    assert np.abs(nxt - X[ks + 1]).max() < 1e-9
    assert np.abs(prv - X[ks - 1]).max() < 1e-9
    assert np.abs(t266.ball_at(X, ks, 0.0, r.fps) - X[ks]).max() == 0.0


# ---------------------------------------------------------------- SC4

NOMINAL = {"height": 1.8, "width": 0.7}  # sin fondo ni pala: la fracción tapada medida por el TL (0,695 / 0,393)


def _occ(cam, pts, tau, body=NOMINAL):
    xys = dict(pts)
    return t266.occluded(cam, xys, {n: body for n in xys}, tau)


def test_sc4_occlusion_depends_on_the_camera_side():
    c1 = Camera.default()
    c2 = t266.opposite(c1)
    pts = {"near": (5.0, 13.0), "far": (5.0, 15.0)}  # «near/far» respecto de la cámara 1
    f1 = t266.cover_fractions(c1, pts, {n: NOMINAL for n in pts})
    f2 = t266.cover_fractions(c2, pts, {n: NOMINAL for n in pts})
    assert f1["far"] == pytest.approx(0.695, abs=1e-3) and f1["near"] == 0.0
    assert f2["near"] == pytest.approx(0.393, abs=1e-3) and f2["far"] == 0.0
    assert _occ(c1, pts, 0.30) == {"far"}
    assert _occ(c2, pts, 0.30) == {"near"}
    assert _occ(c1, pts, 0.50) == {"far"}
    assert _occ(c2, pts, 0.50) == set()  # 0,393 < 0,5
    apart = {"a": (2.0, 12.0), "b": (8.0, 15.0)}
    assert _occ(c1, apart, 0.30) == set() and _occ(c2, apart, 0.30) == set()


def test_sc4_overlap_fraction_and_volumetric_body():
    box = (0.0, 0.0, 10.0, 10.0)
    assert t266.overlap_fraction(box, (0.0, 0.0, 2.0, 10.0)) == pytest.approx(0.2)
    assert t266.overlap_fraction(box, (0.0, 0.0, 4.0, 10.0)) == pytest.approx(0.4)
    assert t266.overlap_fraction(box, (20.0, 0.0, 30.0, 10.0)) == 0.0
    # el 20 % no es oclusión y el 40 % sí con τ = 0,30
    assert t266.overlap_fraction(box, (0.0, 0.0, 2.0, 10.0)) < 0.30 <= t266.overlap_fraction(box, (0.0, 0.0, 4.0, 10.0))
    # con el cuerpo volumétrico del estudio el orden de profundidad no cambia
    c1 = Camera.default()
    b = {"P1": {**t266.BODY, "paddle_side": 1}, "P3": {**t266.BODY, "paddle_side": 1}}
    c2 = t266.opposite(c1)
    pts = {"P1": (5.0, 13.0), "P3": (5.0, 15.0)}
    f = t266.cover_fractions(c1, pts, {"P1": b["P1"], "P3": b["P3"]})
    g = t266.cover_fractions(c2, pts, {"P1": b["P1"], "P3": b["P3"]})
    assert f["P3"] == pytest.approx(0.713, abs=1e-3) and f["P1"] == 0.0
    assert g["P1"] == pytest.approx(0.454, abs=1e-3) and g["P3"] == 0.0
    # con τ = 0,50 la cámara 1 ocluye y la 2 no, también con el cuerpo volumétrico
    assert t266.occluded(c1, pts, {"P1": b["P1"], "P3": b["P3"]}, 0.50) == {"P3"}
    assert t266.occluded(c2, pts, {"P1": b["P1"], "P3": b["P3"]}, 0.50) == set()


def test_sc4_feet_behind_net():
    c1 = Camera.default()
    c2 = t266.opposite(c1)
    assert t266.feet_behind_net(c1, (5.0, 10.3))  # pegado a la red por el lado lejano: tapado en la cámara 1
    assert not t266.feet_behind_net(c1, (5.0, 18.0))
    assert not t266.feet_behind_net(c1, (5.0, 5.0))  # mismo lado que la cámara
    assert t266.feet_behind_net(c2, (5.0, 9.7))
    assert not t266.feet_behind_net(c2, (5.0, 15.0))


# ---------------------------------------------------------------- SC5


def _grid():
    return [(float(x), float(y)) for x in np.linspace(0.5, 9.5, 5) for y in np.linspace(10.5, 19.5, 5)]


@pytest.mark.parametrize("keypoints", [True, False])
def test_sc5_second_camera_chain_is_symmetric(keypoints):
    c1 = Camera.default()
    c2 = t266.opposite(c1)
    cal1, pc1 = t266.setup(c1)
    cal2, pc2 = t266.setup(c2)
    worst, n = 0.0, 0
    for side in (1, -1):
        b1 = {**t266.BODY, "paddle_side": side}
        b2 = {**t266.BODY, "paddle_side": -side}
        for xy in _grid():
            g1 = t266.locate(t266.detect(c1, xy, b1, keypoints=keypoints), cal1, pc1)
            xy2 = S @ np.array([xy[0], xy[1], 0.0]) + B
            g2 = t266.locate(t266.detect(c2, tuple(xy2[:2]), b2, keypoints=keypoints), cal2, pc2)
            assert (g1 is None) == (g2 is None)
            if g1 is None:
                continue
            exp = (S @ np.array([g1[0], g1[1], 0.0]) + B)[:2]
            worst = max(worst, float(np.linalg.norm(g2 - exp)))
            n += 1
    assert n > 40
    assert worst < 1e-6


def test_sc5_noise_is_applied_after_projection_and_keeps_conf():
    c1 = Camera.default()
    b = {**t266.BODY, "paddle_side": 1}
    clean = t266.detect(c1, (5.0, 15.0), b)
    z = np.random.default_rng(1).normal(size=38)
    noisy = t266.detect(c1, (5.0, 15.0), b, sigma=1.0, noise=z)
    assert np.allclose(np.array(noisy.bbox), np.array(clean.bbox) + z[:4], atol=1e-9)
    assert [k[2] for k in noisy.keypoints] == [k[2] for k in clean.keypoints]
    assert noisy.keypoints[15][0] == pytest.approx(clean.keypoints[15][0] + z[4 + 30])
    assert t266.detect(c1, (5.0, 15.0), b, keypoints=False).keypoints is None
    assert t266.bodies(3) == t266.bodies(3)


# ---------------------------------------------------------------- SC6


def test_sc6_choose_camera_by_estimated_position():
    c1, c2 = np.array([5.0, -3.0]), np.array([5.0, 23.0])
    g = np.array([5.0, 18.0])
    assert t266.choose_camera(g, g, c1, c2) == (pytest.approx(g), 1, False)
    far_from_2 = np.array([5.0, 2.0])
    assert t266.choose_camera(far_from_2, far_from_2, c1, c2)[1:] == (0, False)
    mid = np.array([5.0, 10.0])
    assert t266.choose_camera(mid, mid, c1, c2)[1:] == (0, False)  # empate → cámara 1
    # la elegida (cámara 2) no da posición: se usa la otra y se cuenta
    got, cam, fb = t266.choose_camera(g, None, c1, c2)
    assert (cam, fb) == (0, True) and np.allclose(got, g)
    got, cam, fb = t266.choose_camera(None, far_from_2, c1, c2)  # ref = g2; la elegida es la 1, que es None
    assert (cam, fb) == (1, True) and np.allclose(got, far_from_2)
    assert t266.choose_camera(None, None, c1, c2)[0] is None
    # oráculo: la referencia es la verdad, no la estimación
    got, cam, _ = t266.choose_camera(np.array([5.0, 9.0]), np.array([5.0, 9.5]), c1, c2, ref=(5.0, 19.0))
    assert cam == 1 and np.allclose(got, [5.0, 9.5])
