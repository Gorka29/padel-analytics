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
