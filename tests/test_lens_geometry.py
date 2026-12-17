"""T-270: geometría de la lente en cajas (SC6), vista sin distorsión (SC7) y cajas del simulador (SC9)."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from padel.court import (
    CourtCalibration,
    LensView,
    distort_bbox,
    distort_points,
    undistort_bbox,
    undistort_points,
)
from padel.sim import Camera, player_bbox

SIZE = (1280, 720)
GRID = [(x, y) for x in np.linspace(0, 10, 21) for y in np.linspace(0, 20, 41)]


def _dense(bbox, k1, fn, n=40000):
    x1, y1, x2, y2 = bbox
    t = np.linspace(0.0, 1.0, n)
    pts = np.concatenate([
        np.c_[x1 + (x2 - x1) * t, np.full(n, y1)], np.c_[x1 + (x2 - x1) * t, np.full(n, y2)],
        np.c_[np.full(n, x1), y1 + (y2 - y1) * t], np.c_[np.full(n, x2), y1 + (y2 - y1) * t]])
    out = fn(pts, k1, SIZE)
    return np.array([out[:, 0].min(), out[:, 1].min(), out[:, 0].max(), out[:, 1].max()])


def _random_boxes():
    rng = np.random.default_rng(270)
    boxes = []
    for _ in range(170):
        a = rng.uniform([0, 0], [1280, 720])
        b = rng.uniform([0, 0], [1280, 720])
        boxes.append((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
    boxes += [(0, 0, 40, 30), (1240, 690, 1280, 720), (0, 690, 30, 720), (1250, 0, 1280, 20),  # esquinas
              (600, 300, 700, 400), (0, 300, 1280, 400), (600, 0, 700, 720), (0, 0, 1280, 720),  # con el centro
              (630, 0, 650, 50), (0, 350, 50, 370)]
    return boxes


# ---------------------------------------------------------------- SC6
@pytest.mark.parametrize("k1", [-0.45, 0.2, -0.9])
def test_sc6_envolvente_exacta(k1):
    for fn_box, fn_pts in ((undistort_bbox, undistort_points), (distort_bbox, distort_points)):
        for bbox in _random_boxes():
            ref = _dense(bbox, k1, fn_pts)
            if np.isnan(ref).any():
                continue
            got = np.array(fn_box(bbox, k1, SIZE))
            assert np.isfinite(got).all()
            assert np.abs(got - ref).max() <= 1e-6
            # la densa nunca queda fuera de la exacta
            assert got[0] <= ref[0] + 1e-6 and got[1] <= ref[1] + 1e-6
            assert got[2] >= ref[2] - 1e-6 and got[3] >= ref[3] - 1e-6


def test_sc6_k1_cero_devuelve_la_entrada():
    box = (10.5, 20.25, 300.0, 400.125)
    assert undistort_bbox(box, 0.0, SIZE) == box
    assert distort_bbox(box, 0.0, SIZE) == box
    assert all(type(v) is float for v in undistort_bbox((1, 2, 3, 4), 0.0, SIZE))


def test_sc6_fuera_de_dominio_es_nan_sin_aviso():
    # esquina a r_d = 1,6 con k1 = -0,45: 1 + k1 r² < 0 -> NaN
    s = np.hypot(*SIZE) / 2
    box = (640.0, 360.0, 640.0 + 1.6 * s * 0.8, 360.0 + 1.6 * s * 0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = undistort_bbox(box, -0.45, SIZE)
    assert len(out) == 4 and all(np.isnan(v) for v in out)


# ---------------------------------------------------------------- SC7
@pytest.fixture(scope="module")
def calibs():
    cam0 = Camera.default()
    calib0 = CourtCalibration.from_points(cam0.reference_image_points(), SIZE)
    return calib0, dataclasses.replace(calib0, k1=-0.45)


def test_sc7_vista(calibs):
    calib0, calib_k = calibs
    v = calib_k.undistorted()
    assert v.k1 == 0.0 and v.image_size == calib_k.image_size
    assert np.array_equal(v.H_img2court, calib_k.H_img2court) and v.H_img2court is not calib_k.H_img2court
    a, b = v.camera(), calib_k.camera()
    for name in ("K", "R", "t", "C"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert v.lens == LensView(-0.45, undistort_bbox((0, 0, 1280, 720), -0.45, SIZE))
    assert v.lens.frame == undistort_bbox((0, 0, 1280, 720), -0.45, SIZE)
    assert calib0.undistorted() is calib0


def test_sc7_la_vista_no_se_guarda(calibs, tmp_path):
    _, calib_k = calibs
    with pytest.raises(ValueError, match="vista"):
        calib_k.undistorted().save(tmp_path / "calib.json")
    assert not (tmp_path / "calib.json").exists()
    calib_k.save(tmp_path / "ok.json")  # la original sí


def test_sc7_lens_exige_vista_consistente(calibs):
    calib0, calib_k = calibs
    lens = calib_k.undistorted().lens
    with pytest.raises(ValueError):
        CourtCalibration(calib0.H_img2court, k1=-0.1, image_size=SIZE, lens=lens)
    with pytest.raises(ValueError):
        CourtCalibration(calib0.H_img2court, k1=0.0, image_size=None, lens=lens)
    with pytest.raises(ValueError):
        CourtCalibration(calib0.H_img2court, k1=0.0, image_size=SIZE, lens=LensView(0.0, (0, 0, 1, 1)))


# ---------------------------------------------------------------- SC9
def _silhouette_env(cam, xy, height=1.8, width=0.7):
    x, y = xy
    pts = np.array([[x - width / 2, y, 0], [x + width / 2, y, 0], [x - width / 2, y, height],
                    [x + width / 2, y, height]])
    ii, jj = np.triu_indices(4, k=1)
    tt = np.linspace(0, 1, 2000)[None, :, None]
    dense = (pts[ii][:, None] * (1 - tt) + pts[jj][:, None] * tt).reshape(-1, 3)
    uv = cam.project(dense)
    x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    x1, x2 = np.clip([x1, x2], 0, cam.width)
    y1, y2 = np.clip([y1, y2], 0, cam.height)
    return np.array([x1, y1, x2, y2])


def test_sc9_caja_del_simulador_con_lente():
    cam_k = dataclasses.replace(Camera.default(), k1=-0.45)
    worst = max(np.abs(np.array(player_bbox(cam_k, xy)) - _silhouette_env(cam_k, xy)).max() for xy in GRID)
    assert worst < 0.05


def test_sc9_sin_lente_son_los_cuatro_vertices():
    cam = Camera.default()
    for xy in GRID:
        x, y = xy
        uv = cam.project(np.array([[x - .35, y, 0], [x + .35, y, 0], [x - .35, y, 1.8], [x + .35, y, 1.8]]))
        want = (float(np.clip(uv[:, 0].min(), 0, cam.width)), float(np.clip(uv[:, 1].min(), 0, cam.height)),
                float(np.clip(uv[:, 0].max(), 0, cam.width)), float(np.clip(uv[:, 1].max(), 0, cam.height)))
        assert player_bbox(cam, xy) == want
