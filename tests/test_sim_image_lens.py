"""T-271 / SC3 y SC6 (parte de render): líneas curvas con `k1 ≠ 0` y `k1 = 0` sin cambios."""

from __future__ import annotations

import numpy as np
import pytest
from line_scene_lens import CAM_K, coverage_k
from scipy.ndimage import map_coordinates

from padel import sim_image
from padel.sim import NET_HEIGHT, Camera
from padel.sim_image import NET_GRAY, court_frame, floor_line_coverage


def _p(x: float, y: float, z: float = 0.0) -> np.ndarray:
    return CAM_K.project(np.array([[x, y, z]]))[0]


def _profile_bias(cov: np.ndarray, y_line: float) -> float:
    """Sesgo medio (px) del centroide del perfil a lo largo de la normal verdadera frente a la curva."""
    s = np.arange(-8.0, 8.0001, 0.25)
    biases = []
    for x in np.r_[np.arange(0.7, 4.4, 0.2), np.arange(5.6, 9.4, 0.2)]:  # a > 0,5 m de los cruces
        c = _p(x, y_line)
        t = _p(x + 0.01, y_line) - _p(x - 0.01, y_line)
        n = np.array([-t[1], t[0]]) / np.hypot(*t)
        f = map_coordinates(cov.astype(np.float64), [c[1] + s * n[1], c[0] + s * n[0]], order=1)
        biases.append(float((s * f).sum() / f.sum()))
    return float(np.mean(biases))


@pytest.fixture(scope="module")
def cov() -> np.ndarray:
    return coverage_k()


@pytest.mark.parametrize("y_line", [0.0, 3.05, 16.95, 20.0])
def test_sc3_cobertura_curva_sin_sesgo_subpixel(cov, y_line):
    assert cov.shape == (CAM_K.height, CAM_K.width) and cov.dtype == np.float32
    assert 0.0 <= cov.min() and cov.max() <= 1.0
    assert abs(_profile_bias(cov, y_line)) < 0.02


def test_sc3_la_linea_es_curva_no_la_cuerda(cov):
    chord = (_p(0.0, 0.0) + _p(10.0, 0.0)) / 2  # a ~41,9 px de la curva
    i, j = np.round(chord).astype(int)[::-1]
    assert cov[i, j] < 0.01
    u, v = np.round(_p(5.0, 0.0)).astype(int)
    assert cov[v, u] > 0.5


def test_sc3_red_curva_en_su_pixel():
    img = court_frame(coverage_k(), np.random.default_rng(0), CAM_K, players=False, noise_sigma=0.0)
    u, v = np.round(_p(5.0, 10.0, 0.5)).astype(int)
    assert img[v, u] == np.float32(NET_GRAY)
    # y la cinta superior, también curva
    ut, vt = np.round(_p(5.0, 10.0, NET_HEIGHT - 0.025)).astype(int)
    assert img[vt, ut] == np.float32(sim_image.NET_TAPE_GRAY)


def test_sc3_cobertura_determinista(cov):
    again = floor_line_coverage(CAM_K)
    assert np.array_equal(cov, again)


# ---------------------------------------------------------------- SC6 (render)
def test_sc6_k1_cero_no_toca_el_camino_curvo(monkeypatch):
    cam = Camera.default()
    cov0 = floor_line_coverage(cam)
    img0 = court_frame(cov0, np.random.default_rng([0, 1]), cam)

    def boom(*a, **k):
        raise AssertionError("camino con lente llamado con k1 = 0")

    monkeypatch.setattr(sim_image, "_coverage_lens", boom)
    monkeypatch.setattr(sim_image, "_fill_lens", boom)
    cov1 = floor_line_coverage(cam)
    img1 = court_frame(cov1, np.random.default_rng([0, 1]), cam)
    assert np.array_equal(cov0, cov1)
    assert np.array_equal(img0, img1)
    assert cov0.max() > 0.9
