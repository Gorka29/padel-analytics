"""Punto principal y focal con puntos de altura conocida (T-047), contra `padel.sim`.

Las semillas de clics 20–24 son la reserva de QA: aquí no aparecen. La medida completa (80 golpes por semilla) es
`scripts/experiments/camera_fit_eval.py`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from camera_fit_scenarios import (
    CAMERAS,
    POSTS,
    REFERENCE_PATH,
    SHIFTS,
    bad_clicks,
    calib_snapshot,
    calibrate,
    direct_fit,
    event_metrics,
    failures,
    ground_clicks,
    height_clicks,
    platform_id,
    pp_error,
    shot_events,
    true_camera,
)

from padel.court import HEIGHT_POINTS, CourtCalibration
from padel.sim import player_bbox, player_keypoints, wall_height
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

DEV_SEEDS = range(5)
ROBUST_SEEDS = range(100, 160)
CASES = [(c, s) for c in CAMERAS for s in SHIFTS]
SIZE = (1280, 720)


def test_height_points_are_the_ones_of_the_simulator():
    """Los 14 puntos, en el orden del sorteo: esquinas de fondo y escalones con `wall_height`; postes a 0,92 m."""
    pts = list(HEIGHT_POINTS.values())
    assert len(pts) == 14
    for x, y, z in pts[:4]:
        assert y in (0.0, 20.0) and z == wall_height("back_near" if y == 0 else "back_far", x)
    for x, y, z in pts[4:12]:
        assert x in (0.0, 10.0) and y in (2.0, 18.0) and z in (3.0, 4.0)
    assert pts[12:] == [(0.0, 10.0, 0.92), (10.0, 10.0, 0.92)]


@pytest.mark.parametrize(("cam_name", "n_plus", "n_other"), [("default", 6, 8), ("corner", 14, 14)])
def test_visible_height_points(cam_name, n_plus, n_other):
    for shift in SHIFTS:
        cam = true_camera(cam_name, shift)
        assert len(height_clicks(cam, 0)) == (n_plus if shift == "plus" else n_other)


# ---------- SC1 / SC4: aceptación y punto principal, sin eventos ----------

@pytest.mark.parametrize(("cam_name", "shift"), CASES)
def test_sc1_fit_accepted_and_principal_point_close(cam_name, shift):
    cam = true_camera(cam_name, shift)
    for seed in (*DEV_SEEDS, *ROBUST_SEEDS):
        pinhole, fit = direct_fit(ground_clicks(cam, seed), height_clicks(cam, seed))
        assert fit.ok and fit.reason == "", (seed, fit)
        assert np.linalg.norm(pinhole.K[:2, 2] - cam.K[:2, 2]) <= 10.0, (seed, pinhole.K[:2, 2])
        assert fit.pp_sigma_px <= 5.0 and fit.rms_px <= 2.5


@pytest.mark.parametrize("cam_name", list(CAMERAS))
def test_sc4_centered_camera_uses_the_points_without_warning(cam_name):
    cam = true_camera(cam_name, "zero")
    for seed in DEV_SEEDS:
        calib, notes = calibrate(cam, seed)
        assert notes == [] and calib.camera_fit.ok, (seed, notes, calib.camera_fit)
        assert calib.camera() is calib.pinhole and pp_error(calib, cam) <= 10.0
        assert calib.camera_fit.n_height == len(height_clicks(cam, seed))


def test_from_points_uses_the_fit_and_keeps_the_ground_homography():
    cam = true_camera("default", "plus")
    with_h, _ = calibrate(cam, 0)
    without, _ = calibrate(cam, 0, heights=False)
    assert np.array_equal(with_h.H_img2court, without.H_img2court)
    assert with_h.ground_error_1px_m == without.ground_error_1px_m
    assert with_h.reprojection_error_m == without.reprojection_error_m
    assert pp_error(with_h, cam) <= 10.0 < pp_error(without, cam)  # sin alturas: el centro, a 25 px


# ---------- SC1 / SC2: eventos ----------

def _events(cam_name: str, shift: str, seed: int, shot_seeds, heights: bool = True):
    cam = true_camera(cam_name, shift)
    calib, _ = calibrate(cam, seed, heights=heights)
    m = event_metrics([p for s in shot_seeds for p in shot_events((cam, calib, s))])
    return calib, cam, m


def test_sc1_events_corner_seed_137_tells_the_three_fits_apart():
    calib, cam, m = _events("corner", "plus", 137, (0, 1))
    assert calib.camera_fit.ok
    assert failures(m, pp_error(calib, cam)) == [], m


def test_sc1_events_default_shifted():
    calib, cam, m = _events("default", "plus", 0, (0,))
    assert calib.camera_fit.ok
    assert failures(m, pp_error(calib, cam)) == [], m


def test_sc2_negative_control_without_height_points():
    _, _, m = _events("default", "plus", 0, (0,), heights=False)
    assert m["false_pos"] > 4, m


# ---------- SC5: sólo postes ----------

@pytest.mark.parametrize("shift", list(SHIFTS))
def test_sc5_only_net_posts_warns_and_keeps_the_centre(shift):
    cam = true_camera("default", shift)
    for seed in DEV_SEEDS:
        assert set(height_clicks(cam, seed, POSTS)) == set(POSTS)
        calib, notes = calibrate(cam, seed, names=POSTS)
        base, _ = calibrate(cam, seed, heights=False)
        assert len(notes) == 1 and "puntos con altura" in notes[0] and "weak" in notes[0], notes
        assert calib.camera_fit.ok is False and calib.camera_fit.reason == "weak"
        assert calib.pinhole is None
        a, b = calib.camera(), base.camera()
        for attr in ("K", "R", "t", "C"):
            assert np.array_equal(getattr(a, attr), getattr(b, attr)), (seed, attr)


# ---------- SC6: sin puntos de altura, rango ----------

@pytest.mark.parametrize(("cam_name", "shift"), CASES)
def test_sc6_without_height_points_the_rank_check_rejects(cam_name, shift):
    cam = true_camera(cam_name, shift)
    for seed in DEV_SEEDS:
        pinhole, fit = direct_fit(ground_clicks(cam, seed), {})
        assert pinhole is None and fit.ok is False and fit.reason == "rank", (seed, fit)
        assert fit.n_height == 0 and np.isnan(fit.pp_sigma_px)


# ---------- SC7: clics malos ----------

@pytest.mark.parametrize(("cam_name", "shift"), CASES)
def test_sc7_a_40px_click_or_mirrored_heights_are_never_accepted(cam_name, shift):
    cam = true_camera(cam_name, shift)
    accepted = [label for label, g, h in bad_clicks(cam, 0) if direct_fit(g, h)[1].ok]
    assert accepted == []


# ---------- SC8: sin puntos de altura, idéntico a main ----------

def _assert_same(got: dict, want: dict, exact: bool) -> None:
    """Bit a bit en la plataforma que generó la referencia; en otra (CI), a 1e-9 (el SVD cambia el último bit)."""
    if exact:
        assert got == want
        return
    a, b = json.loads(got["saved"]), json.loads(want["saved"])
    assert list(a) == list(b)
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-9, atol=1e-12)
    for key in ("H", "K", "R", "t", "C"):
        np.testing.assert_allclose(got[key], want[key], rtol=1e-9, atol=1e-9)


def test_sc8_without_height_points_is_identical_to_main():
    ref = json.loads(REFERENCE_PATH.read_text())
    exact = ref["platform"] == platform_id()
    for name, case in ref["cases"].items():
        clicks = {k: tuple(v) for k, v in case["clicks"].items()}
        outs = []
        for hp in ("absent", None, {}):
            kw = {} if hp == "absent" else {"height_points": hp}
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                calib = CourtCalibration.from_points(clicks, image_size=SIZE, **kw)
            assert calib.pinhole is None and calib.camera_fit is None
            outs.append(calib_snapshot(calib))
        assert outs[0] == outs[1] == outs[2], name  # bit a bit entre sí en cualquier plataforma
        _assert_same(outs[0], case["out"], exact)


def test_sc8_old_calib_json_loads_as_in_main(tmp_path):
    ref = json.loads(REFERENCE_PATH.read_text())
    exact = ref["platform"] == platform_id()
    for key, case in ref["old"].items():
        p = tmp_path / f"{key}.json"
        p.write_text(json.dumps(case["file"]))
        calib = CourtCalibration.load(p)
        assert calib.pinhole is None
        _assert_same(calib_snapshot(calib), case["out"], exact)


# ---------- SC12: punto de apoyo de los jugadores ----------

_GRID = [(x, y) for x in np.linspace(0.5, 9.5, 7) for y in np.linspace(0.5, 19.5, 13)]


@pytest.mark.parametrize(("cam_name", "shift"), CASES)
def test_sc12_ground_position_is_not_worse(cam_name, shift):
    cam = true_camera(cam_name, shift)
    dets = {ankles: [(xy, PlayerDetection(bbox=player_bbox(cam, xy), conf=0.9,
                                          keypoints=player_keypoints(cam, xy) if ankles else None))
                     for xy in _GRID] for ankles in (True, False)}
    delta = {ankles: [] for ankles in dets}
    for seed in DEV_SEEDS:
        fitted, _ = calibrate(cam, seed)
        today, _ = calibrate(cam, seed, heights=False)
        assert fitted.camera_fit.ok
        for ankles, cases in dets.items():
            means = []
            for calib in (fitted, today):
                pc = calib.camera()
                got = [(xy, ground_position(det, calib, pc)) for xy, det in cases]
                errs = [np.linalg.norm(g - np.array(xy)) for xy, g in got if g is not None]
                assert len(errs) > 50
                means.append(float(np.mean(errs)))
            delta[ankles].append(means[0] - means[1])
    for ankles, d in delta.items():  # la métrica del diseño: media de las semillas 0–4
        assert float(np.mean(d)) <= 0.005, (ankles, d)
