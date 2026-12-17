"""T-269: distorsión radial de la lente (k1) en `court.py` y `sim.py`. Ground truth con `padel.sim`."""

from __future__ import annotations

import dataclasses
import json
import math
import warnings

import numpy as np
import pytest

from padel.court import (
    REFERENCE_POINTS,
    CourtCalibration,
    apply_homography,
    distort_points,
    undistort_points,
)
from padel.sim import Camera, Rally, simulate_rally

SIZE = (1280, 720)
K_TRUE = -0.45


def _image_grid() -> np.ndarray:
    return np.array([(u, v) for u in np.linspace(0, 1280, 65) for v in np.linspace(0, 720, 37)])


def _court_grid(step: float = 0.5) -> np.ndarray:
    return np.array([(x, y) for x in np.arange(0, 10.001, step) for y in np.arange(0, 20.001, step)])


def _sim_points(k: float, seed: int | None = None, names=None) -> dict[str, tuple[float, float]]:
    cam = dataclasses.replace(Camera.default(), k1=k)
    pts = {n: cam.project(np.array([[*xy, 0.0]]))[0] for n, xy in REFERENCE_POINTS.items()
           if names is None or n in names}
    if seed is not None:
        noise = np.random.default_rng(seed).normal(0, 1, (len(REFERENCE_POINTS), 2))
        idx = {n: i for i, n in enumerate(REFERENCE_POINTS)}
        pts = {n: p + noise[idx[n]] for n, p in pts.items()}
    return {n: (float(p[0]), float(p[1])) for n, p in pts.items()}


# ---------------------------------------------------------------- SC1 (parte de función)
@pytest.mark.parametrize("k", [-0.45, 0.45, -0.9])
def test_sc1_ida_y_vuelta_de_la_funcion(k):
    p = _image_grid()
    u = undistort_points(p, k, SIZE)
    assert np.isfinite(u).all()
    assert np.abs(distort_points(u, k, SIZE) - p).max() < 0.1


# ---------------------------------------------------------------- SC2
def test_sc2_simulador_contra_la_ecuacion_a_mano():
    cam = Camera.default()
    cam_k = dataclasses.replace(cam, k1=K_TRUE)
    X = np.c_[_court_grid(), np.zeros(861)]
    # pinhole escrito a mano: p_u = (K·R·(X − C))[:2] / z
    # (mismo orden de operaciones que el pinhole de antes de T-269, para poder exigir igualdad exacta)
    h = ((X - cam.C) @ cam.R.T) @ cam.K.T
    pu = h[:, :2] / h[:, 2:3]
    pd = cam_k.project(X)
    c = np.array([640.0, 360.0])
    s = math.hypot(1280, 720) / 2
    r_d2 = (((pd - c) / s) ** 2).sum(axis=1, keepdims=True)
    pred = c + (pd - c) / (1 + K_TRUE * r_d2)
    assert np.abs(pred - pu).max() < 1e-6
    assert np.array_equal(cam.project(X), pu)  # k1 = 0: el pinhole sin tocar


def test_sc2_rotated_y_meta_conservan_k1():
    cam_k = dataclasses.replace(Camera.default(), k1=K_TRUE)
    assert cam_k.rotated(5, 3, 2).k1 == K_TRUE
    r = simulate_rally(1, cam=cam_k)
    meta = json.loads(json.dumps(r.to_meta()))
    assert meta["camera"]["k1"] == K_TRUE
    assert Rally.from_meta(meta).cam.k1 == K_TRUE
    meta0 = simulate_rally(1).to_meta()
    assert "k1" not in meta0["camera"]
    assert Rally.from_meta(meta0).cam.k1 == 0.0


# ---------------------------------------------------------------- SC5
def _legacy_json(H: np.ndarray, size=SIZE) -> dict:
    return {"H_img2court": H.tolist(), "reprojection_error_m": 0.01, "image_size": list(size),
            "ground_error_1px_m": 0.03}


def test_sc5_calib_json_de_hoy_sin_k1(tmp_path):
    H = CourtCalibration.from_points(_sim_points(0.0), SIZE).H_img2court
    p = tmp_path / "calib.json"
    p.write_text(json.dumps(_legacy_json(H)))
    calib = CourtCalibration.load(p)
    assert calib.k1 == 0.0
    img, grid = _image_grid(), _court_grid()
    assert np.array_equal(calib.to_court(img), apply_homography(H, img))
    assert np.array_equal(calib.to_image(grid), apply_homography(np.linalg.inv(H), grid))


def test_sc5_save_load_con_k1(tmp_path):
    H = CourtCalibration.from_points(_sim_points(0.0), SIZE).H_img2court
    calib = CourtCalibration(H, 0.01, SIZE, 0.03, k1=K_TRUE)
    p = tmp_path / "calib.json"
    calib.save(p)
    back = CourtCalibration.load(p)
    assert back.k1 == K_TRUE
    assert np.array_equal(back.H_img2court, H)
    assert json.loads(p.read_text())["k1"] == K_TRUE


def test_sc5_to_court_to_image_con_k1_son_las_funciones():
    H = CourtCalibration.from_points(_sim_points(0.0), SIZE).H_img2court
    calib = CourtCalibration(H, image_size=SIZE, k1=K_TRUE)
    img, grid = _image_grid(), _court_grid()
    assert np.array_equal(calib.to_court(img), apply_homography(H, undistort_points(img, K_TRUE, SIZE)))
    assert np.array_equal(calib.to_image(grid),
                          distort_points(apply_homography(np.linalg.inv(H), grid), K_TRUE, SIZE))


def test_k1_cero_es_bit_a_bit_la_entrada():
    p = _image_grid()
    assert undistort_points(p, 0.0, SIZE) is not None
    assert np.array_equal(undistort_points(p, 0.0, SIZE), p)
    assert np.array_equal(distort_points(p, 0.0, SIZE), p)


# ---------------------------------------------------------------- SC7 (iii-vi)
def test_sc7_iii_k1_sin_image_size():
    H = np.eye(3)
    with pytest.raises(ValueError, match="image_size"):
        CourtCalibration(H, k1=-0.1)


@pytest.mark.parametrize("bad", ["NaN", "1.0", '"a"'])
def test_sc7_iv_k1_invalido_en_json(tmp_path, bad):
    H = CourtCalibration.from_points(_sim_points(0.0), SIZE).H_img2court
    p = tmp_path / "calib.json"
    p.write_text(json.dumps(_legacy_json(H))[:-1] + f', "k1": {bad}}}')
    with pytest.raises(ValueError, match="k1"):
        CourtCalibration.load(p)


def test_sc7_v_forma_image_points_con_k1(tmp_path):
    p = tmp_path / "calib.json"
    p.write_text(json.dumps({"image_points": _sim_points(0.0), "image_size": list(SIZE), "k1": -0.1}))
    with pytest.raises(ValueError, match="k1"):
        CourtCalibration.load(p)


def test_sc7_vi_fuera_de_dominio_es_nan_sin_avisos():
    c = np.array([640.0, 360.0])
    s = math.hypot(1280, 720) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = undistort_points(c + np.array([s * 1.6, 0.0]), -0.45, SIZE)
        assert np.isnan(out).all()
        out = distort_points(c + np.array([s * 1.0, 0.0]), 0.45, SIZE)
        assert np.isnan(out).all()


# ---------------------------------------------------------------- ajuste (tarea 2)
def _fit(k: float, seed: int, *, distortion: bool, names=None) -> CourtCalibration:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CourtCalibration.from_points(_sim_points(k, seed, names), SIZE, distortion=distortion)


def _ground_error(calib: CourtCalibration, k: float) -> float:
    cam_k = dataclasses.replace(Camera.default(), k1=k)
    grid = _court_grid()
    uv = cam_k.project(grid)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= 1280) & (uv[:, 1] >= 0) & (uv[:, 1] <= 720)
    assert inside.all()
    return float(np.linalg.norm(calib.to_court(uv) - grid, axis=1).mean())


def test_sc1_ida_y_vuelta_de_la_calibracion():
    calib = CourtCalibration.from_points(_sim_points(K_TRUE), SIZE, distortion=True)
    assert abs(calib.k1 - K_TRUE) < 0.05
    img = _image_grid()
    back = calib.to_image(calib.to_court(img))
    assert np.isfinite(back).all()
    assert np.abs(back - img).max() < 0.1
    grid = _court_grid()
    assert np.abs(calib.to_court(calib.to_image(grid)) - grid).max() < 1e-6


@pytest.mark.parametrize("seed", range(5))
def test_sc3_k1_ajustado_y_suelo(seed):
    calib = _fit(K_TRUE, seed, distortion=True)
    plain = _fit(K_TRUE, seed, distortion=False)
    e_fit, e_plain = _ground_error(calib, K_TRUE), _ground_error(plain, K_TRUE)
    print(f"SC3 seed={seed} k1={calib.k1:.4f} suelo_con={e_fit * 100:.2f}cm suelo_sin={e_plain * 100:.2f}cm")
    assert abs(calib.k1 - K_TRUE) <= 0.05
    assert e_fit < 0.05
    assert e_plain > 0.20  # control negativo: sin corrección no llega


@pytest.mark.parametrize("seed", range(5))
def test_sc4_sin_distorsion_no_empeora(seed):
    calib = _fit(0.0, seed, distortion=True)
    plain = _fit(0.0, seed, distortion=False)
    e_fit, e_plain = _ground_error(calib, 0.0), _ground_error(plain, 0.0)
    print(f"SC4 seed={seed} k1={calib.k1:.4f} delta_suelo={(e_fit - e_plain) * 100:+.2f}cm")
    assert abs(calib.k1) < 0.02
    assert e_fit - e_plain <= 0.005
    if calib.k1 == 0.0:
        assert np.array_equal(calib.H_img2court, plain.H_img2court)
        assert calib.reprojection_error_m == plain.reprojection_error_m
        assert calib.ground_error_1px_m == plain.ground_error_1px_m


@pytest.mark.parametrize("seed", range(5))
def test_sc9_diez_puntos_sin_esquinas_cercanas(seed):
    names = [n for n in REFERENCE_POINTS if n not in ("near_left", "near_right")]
    k = -0.46
    calib = _fit(k, seed, distortion=True, names=names)
    plain = _fit(k, seed, distortion=False, names=names)
    e_fit, e_plain = _ground_error(calib, k), _ground_error(plain, k)
    print(f"SC9 seed={seed} k1={calib.k1:.4f} suelo_con={e_fit * 100:.2f}cm suelo_sin={e_plain * 100:.2f}cm")
    assert calib.k1 != 0.0
    assert e_fit < 0.08
    assert e_plain > 0.20


def test_sc7_i_menos_de_seis_puntos():
    pts = _sim_points(0.0, names=list(REFERENCE_POINTS)[:5])
    with pytest.raises(ValueError, match="6"):
        CourtCalibration.from_points(pts, SIZE, distortion=True)


def test_sc7_ii_sin_image_size():
    with pytest.raises(ValueError, match="image_size"):
        CourtCalibration.from_points(_sim_points(0.0), None, distortion=True)


def test_sc7_vii_clics_en_el_centro_avisan():
    names = [n for n in REFERENCE_POINTS if n.startswith(("net_", "service_"))]
    assert len(names) == 8
    pts = _sim_points(K_TRUE, 0, names)
    w, h = SIZE
    r = max(np.hypot(p[0] - w / 2, p[1] - h / 2) for p in pts.values()) / (math.hypot(w, h) / 2)
    print(f"SC7 vii max r_d = {r:.3f}")
    assert r < 0.5
    with pytest.warns(UserWarning, match="borde"):
        CourtCalibration.from_points(pts, SIZE, distortion=True)


def test_distortion_false_no_guarda_diagnostico():
    assert CourtCalibration.from_points(_sim_points(0.0), SIZE).radial_fit is None
    rf = _fit(K_TRUE, 0, distortion=True).radial_fit
    assert rf is not None and rf.n_folds == 12 and rf.loo_px < rf.loo_px_plain
