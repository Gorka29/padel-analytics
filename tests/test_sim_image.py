"""T-111 / SC11: render sintético de las líneas de la pista y `Camera.rotated`.

Convención de píxel: el centro del píxel (fila i, columna j) está en (u, v) = (j, i).
"""

from __future__ import annotations

import numpy as np
import pytest

from padel.court import COURT_WIDTH, SERVICE_Y_FAR
from padel.sim import Camera
from padel.sim_image import court_frame, floor_line_coverage, floor_lines


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def cov(cam):
    return floor_line_coverage(cam)


def _centroid_bias(cam, cov, y_line: float) -> float:
    """Sesgo medio (px) del centroide de la cobertura a lo largo de v frente a la recta proyectada."""
    biases = []
    for x in np.r_[np.arange(0.7, 4.4, 0.2), np.arange(5.6, 9.4, 0.2)]:  # a > 0,5 m de los cruces
        u, v_true = cam.project(np.array([x, y_line, 0.0]))[0]  # recta horizontal en la imagen
        j = round(u)
        rows = np.arange(round(v_true) - 6, round(v_true) + 7)
        col = cov[rows, j].astype(np.float64)
        biases.append((rows * col).sum() / col.sum() - v_true)
    return float(np.mean(biases))


def test_sc11_cobertura_sin_sesgo_subpixel(cam, cov):
    assert cov.shape == (cam.height, cam.width)
    assert cov.dtype == np.float32
    assert 0.0 <= cov.min() and cov.max() <= 1.0
    assert abs(_centroid_bias(cam, cov, 20.0)) < 0.02  # fondo lejano
    assert abs(_centroid_bias(cam, cov, SERVICE_Y_FAR)) < 0.02  # saque lejana


def test_sc11_convencion_centro_de_pixel(cam):
    """El centroide de la cobertura nítida del fondo cercano cae en su `v` proyectada (centros en i)."""
    sharp = floor_line_coverage(cam, psf_px=0.0)
    # el fondo cercano es la línea más ancha en imagen: su centro está en la fila v(0) ≈ 680
    v_near = cam.project(np.array([5.0, 0.0, 0.0]))[0][1]
    col = sharp[:, 640].astype(np.float64)
    rows = np.arange(len(col))
    near = (rows > v_near - 8) & (rows < v_near + 8)
    centroid = (rows[near] * col[near]).sum() / col[near].sum()
    assert abs(centroid - v_near) < 0.05


def test_sc11_frame_determinista_y_con_ruido(cam, cov):
    a = court_frame(cov, np.random.default_rng([0, 3]), cam)
    b = court_frame(cov, np.random.default_rng([0, 3]), cam)
    c = court_frame(cov, np.random.default_rng([0, 4]), cam)
    assert a.shape == (cam.height, cam.width) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    clean = court_frame(cov, np.random.default_rng(0), cam, noise_sigma=0.0, players=False, net=False)
    noisy = court_frame(cov, np.random.default_rng(0), cam, noise_sigma=8.0, players=False, net=False)
    assert abs(float(np.std(noisy - clean)) - 8.0) < 0.2


def test_sc11_oclusores_pintan_sobre_las_lineas(cam, cov):
    free = court_frame(cov, np.random.default_rng(1), cam, noise_sigma=0.0, players=False, net=False)
    occl = court_frame(cov, np.random.default_rng(1), cam, noise_sigma=0.0, players=True, net=True)
    assert np.any(free != occl)
    # el fondo lejano libre es claro; la red (gris 50 con cinta 230) tapa tramos de las laterales
    assert free.max() > 200


def test_sc11_rotated(cam):
    assert np.allclose(cam.rotated(0.0, 0.0).R, cam.R, atol=1e-12, rtol=0)
    assert np.allclose(cam.rotated(0.0, 0.0).C, cam.C, atol=1e-12, rtol=0)
    pts = np.array([[x, y, 0.0] for x in (0.0, 10.0) for y in (0.0, 10.0, 20.0)])
    base = cam.project(pts)
    for pan, tilt in ((0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5)):
        rot = cam.rotated(pan, tilt)
        assert np.allclose(rot.R @ rot.R.T, np.eye(3), atol=1e-12)
        assert np.allclose(rot.C, cam.C) and np.array_equal(rot.K, cam.K)
        shift = np.linalg.norm(rot.project(pts) - base, axis=1)
        assert 4.0 < np.median(shift) < 8.0
    # el original no se muta
    assert np.array_equal(cam.R, Camera.default().R)


def test_sc11_rotated_ejes(cam):
    """Panorámica: eje vertical del mundo; inclinación: eje derecho de la cámara."""
    pan = cam.rotated(1.0, 0.0)
    # el eje de giro es z del mundo: la tercera columna de R (componente z de los ejes) no cambia
    assert np.allclose(pan.R[:, 2], cam.R[:, 2], atol=1e-12)
    tilt = cam.rotated(0.0, 1.0)
    assert np.allclose(tilt.R[0], cam.R[0], atol=1e-12)  # el eje derecho no se mueve


def test_floor_lines_sin_red():
    lines = floor_lines()
    assert set(lines) == {"back_near", "side_right", "back_far", "side_left", "service_near",
                          "service_far", "center"}
    assert COURT_WIDTH == 10.0
