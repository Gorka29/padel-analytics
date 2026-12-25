"""Punto principal y focal con puntos de altura conocida (T-047), contra `padel.sim`.

Las semillas de clics 20–24 son la reserva de QA: aquí no aparecen. La medida completa (80 golpes por semilla) es
`scripts/experiments/camera_fit_eval.py`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from ball_scenarios import shots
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
    few_point_cases,
    ground_clicks,
    ground_position_delta,
    height_clicks,
    platform_id,
    pp_error,
    shot_events,
    true_camera,
)

from padel.calibration import CalibrationInputError, load_height_points, points_template, write_png
from padel.cli import main
from padel.court import (
    HEIGHT_POINTS,
    REFERENCE_POINTS,
    CourtCalibration,
    LensView,
    _fit_camera,
    fit_homography,
)
from padel.court_lines import refine_calibration
from padel.sim import wall_height
from padel.tracking.ball import track_ball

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

def _events(cam_name: str, shift: str, seed: int, shot_seeds):
    cam = true_camera(cam_name, shift)
    calib, _ = calibrate(cam, seed)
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
    """FP > 4 en los 20 golpes de la semilla 0. Los falsos positivos se suman golpe a golpe (`evaluate`), así que se
    para en cuanto pasan de 4: el total de los 20 no puede ser menor. Con la cámara mala cada golpe cuesta mucho."""
    cam = true_camera("default", "plus")
    calib, _ = calibrate(cam, 0, heights=False)
    pairs = []
    for s in shots(20, seed=0, cam=cam):
        pairs.append((s, track_ball(s.t, s.uv, calib).events))
        if event_metrics(pairs)["false_pos"] > 4:
            break
    assert event_metrics(pairs)["false_pos"] > 4, event_metrics(pairs)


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

def _assert_close_json(got, want, path: str) -> None:
    """JSON contra JSON: los números, a 1e-9; todo lo demás (`null`, textos, booleanos, claves y largos), exacto."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and list(got) == list(want), path
        for key in want:
            _assert_close_json(got[key], want[key], f"{path}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _assert_close_json(g, w, f"{path}[{i}]")
    elif type(want) in (int, float):  # `bool` no: va por la rama exacta
        assert type(got) in (int, float), (path, got, want)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12, err_msg=path)
    else:
        assert type(got) is type(want) and got == want, (path, got, want)


def _assert_same(got: dict, want: dict, exact: bool) -> None:
    """Bit a bit en la plataforma que generó la referencia; en otra (CI), a 1e-9 (el SVD cambia el último bit)."""
    if exact:
        assert got == want
        return
    _assert_close_json(json.loads(got["saved"]), json.loads(want["saved"]), "saved")
    for key in ("H", "K", "R", "t", "C"):
        np.testing.assert_allclose(got[key], want[key], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(("got", "want"), [
    (1.0, None), (None, 1.0), (None, 0), ("1", 1.0), (True, 1), (1, True), ([1.0], [1.0, 1.0]), (1.0, [1.0]),
    ({"a": 1, "b": 2}, {"b": 2, "a": 1}), (1.0 + 1e-8, 1.0),
])
def test_sc8_the_off_platform_comparison_is_strict(got, want):
    with pytest.raises(AssertionError):
        _assert_close_json({"k": got}, {"k": want}, "saved")


# La rama a 1e-9 se recorre también en la plataforma de la referencia: si no, sólo la ejecuta el CI.
BRANCHES = pytest.mark.parametrize("off_platform", [False, True], ids=["esta", "otra"])


@BRANCHES
def test_sc8_without_height_points_is_identical_to_main(off_platform):
    ref = json.loads(REFERENCE_PATH.read_text())
    exact = ref["platform"] == platform_id() and not off_platform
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


@BRANCHES
def test_sc8_old_calib_json_loads_as_in_main(off_platform, tmp_path):
    ref = json.loads(REFERENCE_PATH.read_text())
    exact = ref["platform"] == platform_id() and not off_platform
    for key, case in ref["old"].items():
        p = tmp_path / f"{key}.json"
        p.write_text(json.dumps(case["file"]))
        calib = CourtCalibration.load(p)
        assert calib.pinhole is None
        _assert_same(calib_snapshot(calib), case["out"], exact)


# ---------- SC9: guardar y cargar ----------

@pytest.mark.parametrize(("cam_name", "shift"), CASES)
def test_sc9_save_and_load_keep_the_camera_exactly(cam_name, shift, tmp_path):
    cam = true_camera(cam_name, shift)
    calib, _ = calibrate(cam, 0)
    calib.save(tmp_path / "calib.json")
    data = json.loads((tmp_path / "calib.json").read_text())
    assert list(data["camera"]) == ["f", "cx", "cy", "R", "C"]
    loaded = CourtCalibration.load(tmp_path / "calib.json")
    a, b = calib.camera(), loaded.camera()
    for attr in ("K", "R", "t", "C"):
        assert np.array_equal(getattr(a, attr), getattr(b, attr)), attr
    assert np.array_equal(a.project(np.array(list(HEIGHT_POINTS.values()))),
                          b.project(np.array(list(HEIGHT_POINTS.values()))))
    loaded.save(tmp_path / "again.json")
    assert (tmp_path / "again.json").read_bytes() == (tmp_path / "calib.json").read_bytes()


def _corrupt(cam_data: dict, key: str, value):
    out = json.loads(json.dumps(cam_data))
    if value is None:
        del out[key]
    else:
        out[key] = value
    return out


@pytest.mark.parametrize(("key", "value"), [
    ("f", 0.0), ("f", -600.0), ("f", float("nan")), ("f", "600"), ("f", True), ("f", None), ("cx", float("inf")),
    ("cy", [1.0]), ("cy", None), ("R", [[1, 0, 0], [0, 1, 0]]), ("R", [[1, 0, 0], [0, 1, 0], [0, 0, 2]]),
    ("R", [[1, 0, 0], [0, 1, 0], [0, 0, -1]]), ("R", "no"), ("R", None), ("C", [5.0, -3.0]),
    ("C", [5.0, -3.0, -6.0]), ("C", [5.0, float("nan"), 6.0]), ("C", None),
])
def test_sc9_a_corrupt_camera_is_an_error_never_a_silent_fallback(key, value, tmp_path):
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    p = tmp_path / "calib.json"
    calib.save(p)
    data = json.loads(p.read_text())
    data["camera"] = _corrupt(data["camera"], key, value)
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="camera"):
        CourtCalibration.load(p)


@pytest.mark.parametrize("camera", [None, [], "x", 3])
def test_sc9_a_camera_that_is_not_an_object_is_an_error(camera, tmp_path):
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    p = tmp_path / "calib.json"
    calib.save(p)
    data = json.loads(p.read_text())
    data["camera"] = camera
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="camera"):
        CourtCalibration.load(p)


def test_sc9_camera_in_an_image_points_file_is_an_error(tmp_path):
    cam = true_camera("default", "plus")
    calib, _ = calibrate(cam, 0)
    calib.save(tmp_path / "calib.json")
    camera = json.loads((tmp_path / "calib.json").read_text())["camera"]
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"image_points": ground_clicks(cam, 0), "image_size": list(SIZE), "camera": camera}))
    with pytest.raises(ValueError, match="camera"):
        CourtCalibration.load(p)


# ---------- SC10: combinaciones que fallan con causa ----------

def test_sc10_height_points_with_distortion_is_an_error_before_fitting():
    cam = true_camera("default", "zero")
    kw = {"image_size": SIZE, "height_points": height_clicks(cam, 0)}
    with pytest.raises(ValueError, match="distorsión"):
        CourtCalibration.from_points(ground_clicks(cam, 0), distortion=True, **kw)  # k1 saldría 0
    with pytest.raises(ValueError, match="distorsión"):
        CourtCalibration.from_points({}, distortion=True, **kw)  # antes de ajustar nada


def test_sc10_height_points_need_image_size_and_known_names():
    cam = true_camera("default", "zero")
    ground, height = ground_clicks(cam, 0), height_clicks(cam, 0)
    with pytest.raises(ValueError, match="image_size"):
        CourtCalibration.from_points(ground, height_points=height)
    with pytest.raises(ValueError, match="desconocidos"):
        CourtCalibration.from_points(ground, image_size=SIZE, height_points={"farola": (1.0, 2.0)})
    with pytest.raises(ValueError, match="finitos"):
        CourtCalibration.from_points(ground, image_size=SIZE,
                                     height_points={"net_post_left_top": (float("nan"), 2.0)})


def test_sc10_a_pinhole_cannot_be_combined_with_a_lens(tmp_path):
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    H, pinhole = calib.H_img2court, calib.pinhole
    with pytest.raises(ValueError, match="k1"):
        CourtCalibration(H, image_size=SIZE, k1=-0.1, pinhole=pinhole)
    with pytest.raises(ValueError, match="image_size"):
        CourtCalibration(H, pinhole=pinhole)
    with pytest.raises(ValueError, match="vista"):
        CourtCalibration(H, image_size=SIZE, lens=LensView(-0.1, (0.0, 0.0, 1280.0, 720.0)), pinhole=pinhole)
    p = tmp_path / "calib.json"
    calib.save(p)
    data = json.loads(p.read_text()) | {"k1": -0.1}
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="k1"):
        CourtCalibration.load(p)


# ---------- SC11: refinado por líneas ----------

def test_sc11_refine_rejects_a_fitted_camera_and_returns_the_same_object():
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    refined, report = refine_calibration(np.zeros((720, 1280)), calib)
    assert refined is calib and report.ok is False
    assert "altura" in report.reason and report.passes == 0


# ---------- herramienta `padel calib` ----------

def _calib_cli(tmp_path, capsys, ground, height, *extra):
    frame = tmp_path / "f.png"
    write_png(frame, np.zeros((720, 1280, 3), np.uint8))
    data = {"points": {k: list(v) for k, v in ground.items()}}
    if height is not None:
        data["height_points"] = {k: (None if v is None else list(v)) for k, v in height.items()}
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps(data))
    code = main(["calib", "fit", str(pj), "--frame", str(frame), "--out", str(tmp_path / "calib.json"), *extra])
    cap = capsys.readouterr()
    return code, dict(line.split("=", 1) for line in cap.out.splitlines() if "=" in line), cap.err


def test_template_has_the_height_points_apart(tmp_path):
    data = points_template("f.png", SIZE)
    assert list(data["points"]) == list(REFERENCE_POINTS)
    assert list(data["height_points"]) == list(HEIGHT_POINTS) and set(data["height_points"].values()) == {None}
    assert "nominales" in data["_help_height"] and "comprueba" in data["_help_height"]
    p = tmp_path / "p.json"
    p.write_text(json.dumps(data))
    assert load_height_points(p, SIZE) == {}


@pytest.mark.parametrize(("value", "match"), [
    ({"farola": [1, 2]}, "desconocidos"), ({"net_post_left_top": [1]}, "2 números"),
    ({"net_post_left_top": [True, 2]}, "2 números"), ({"net_post_left_top": [2000, 2]}, "fuera de la imagen"),
    ([1, 2], "objeto"),
])
def test_load_height_points_validates_like_load_points(value, match, tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"points": {}, "height_points": value}))
    with pytest.raises(CalibrationInputError, match=match):
        load_height_points(p, SIZE)


def test_load_height_points_checks_the_image_size_and_has_no_minimum(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"image_size": [640, 360], "height_points": {"net_post_left_top": [1, 2]}}))
    with pytest.raises(CalibrationInputError, match="resolución"):
        load_height_points(p, SIZE)
    p.write_text(json.dumps({"height_points": {"net_post_left_top": [1, 2], "net_post_right_top": None}}))
    assert load_height_points(p, SIZE) == {"net_post_left_top": (1.0, 2.0)}


def test_calib_fit_with_height_points_saves_and_prints_the_camera(tmp_path, capsys):
    cam = true_camera("default", "plus")
    ground, height = ground_clicks(cam, 0), height_clicks(cam, 0)
    code, out, err = _calib_cli(tmp_path, capsys, ground, height)
    assert code == 0 and "AVISO" not in err
    assert out["camera_fit"] == "ok" and out["height_points_used"] == str(len(height))
    assert float(out["pp_sigma_px"]) <= 5.0 and float(out["camera_rms_px"]) <= 2.5
    assert float(out["pp_loo_sigma_px"]) <= 5.0 and float(out["pp_shift_px"]) <= 6.0
    cx, cy = (float(v) for v in out["principal_point"].split(","))
    assert np.hypot(cx - cam.K[0, 2], cy - cam.K[1, 2]) <= 10.0
    calib = CourtCalibration.load(tmp_path / "calib.json")
    assert calib.pinhole.K[0, 2] == cx and calib.pinhole.K[1, 2] == cy
    assert calib.pinhole.K[0, 0] == float(out["focal_px"])


def test_calib_fit_with_only_the_posts_warns_and_saves_no_camera(tmp_path, capsys):
    cam = true_camera("default", "plus")
    code, out, err = _calib_cli(tmp_path, capsys, ground_clicks(cam, 0), height_clicks(cam, 0, POSTS))
    assert code == 0 and "AVISO" in err and "weak" in err
    assert out["camera_fit"] == "weak" and out["height_points_used"] == "2"
    assert "principal_point" not in out and "focal_px" not in out
    assert "camera" not in json.loads((tmp_path / "calib.json").read_text())


def test_sc8_template_with_null_height_points_is_identical_to_no_key(tmp_path, capsys):
    cam = true_camera("default", "zero")
    ground = ground_clicks(cam, 0)
    outs = []
    for i, height in enumerate((None, dict.fromkeys(HEIGHT_POINTS))):
        d = tmp_path / str(i)
        d.mkdir()
        code, out, _ = _calib_cli(d, capsys, ground, height)
        assert code == 0 and "camera_fit" not in out
        outs.append((d / "calib.json").read_bytes())
    assert outs[0] == outs[1]
    ref = CourtCalibration.from_points(ground, image_size=SIZE)
    ref.save(tmp_path / "ref.json")
    assert outs[0] == (tmp_path / "ref.json").read_bytes()


def test_sc10_cli_height_points_with_distortion_exits_2_without_outputs(tmp_path, capsys):
    cam = true_camera("default", "zero")
    code, _, err = _calib_cli(tmp_path, capsys, ground_clicks(cam, 0), height_clicks(cam, 0), "--distortion")
    assert code == 2 and "distorsión" in err
    assert not (tmp_path / "calib.json").exists() and not (tmp_path / "calib_control.png").exists()


# ---------- `rms` y el `max(1, rms)` de `fragile`, cada uno solo ----------

def test_clicks_that_do_not_fit_a_camera_are_rms():
    """Todos los clics con el ruido × 2,8 (rms 2,69): las demás condiciones aceptarían (σ 1,4, quitar un clic lo
    mueve 1,5 px y σ 1,8, por debajo de 5 / rms), así que sólo `rms` lo rechaza."""
    cam = true_camera("default", "zero")
    clicks = []
    for noisy, exact in ((ground_clicks(cam, 0), ground_clicks(cam, None)),
                         (height_clicks(cam, 0), height_clicks(cam, None))):
        clicks.append({n: tuple(np.array(exact[n]) + 2.8 * (np.array(noisy[n]) - exact[n])) for n in noisy})
    pinhole, fit = direct_fit(*clicks)
    assert pinhole is None and fit.reason == "rms", fit
    assert fit.rms_px == pytest.approx(2.69, abs=0.05) and np.isnan(fit.pp_sigma_px)


def test_fragile_scales_the_leave_one_out_uncertainty_by_the_rms():
    """Un clic a 15 px con 2 alturas: sin cada clic σ ≤ 5 y el punto principal se mueve ≤ 6 px; rechaza sólo
    `σ(−i) · max(1, rms) > 5`."""
    cam = true_camera("default", "plus")
    label = "k=2 suelo=12 step_near_right_high dir 90"
    [(ground, height)] = [(g, h) for name, g, h in few_point_cases(cam, 100, ks=(2,), offset_px=15.0)
                          if name == label]
    pinhole, fit = direct_fit(ground, height)
    assert pinhole is None and fit.reason == "fragile", fit
    assert fit.pp_loo_sigma_px <= 5.0 and fit.pp_shift_px <= 6.0, fit
    assert fit.pp_loo_sigma_px * fit.rms_px > 5.0, fit
    assert fit.pp_loo_sigma_px == pytest.approx(2.65, abs=0.05) and fit.rms_px == pytest.approx(2.22, abs=0.05)


# ---------- un entero enorme en los puntos, y una `R` que da NaN ----------

@pytest.mark.parametrize("key", ["points", "height_points"])
def test_calib_fit_with_a_huge_integer_click_exits_2(key, tmp_path, capsys):
    cam = true_camera("default", "zero")
    ground, height = ground_clicks(cam, 0), height_clicks(cam, 0)
    target = ground if key == "points" else height
    target[next(iter(target))] = (10 ** 400, 5)
    code, _, err = _calib_cli(tmp_path, capsys, ground, height)
    assert code == 2 and "2 números finitos" in err
    assert not (tmp_path / "calib.json").exists()


def test_sc9_a_rotation_whose_error_overflows_is_a_value_error(tmp_path):
    """Entradas finitas que desbordan `R·Rᵀ` con `det(R)` = 1. El error sale NaN (inf − inf) o `inf` según el BLAS
    (con FMA no hay dos infinitos que restar): los dos se rechazan."""
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    p = tmp_path / "calib.json"
    calib.save(p)
    data = json.loads(p.read_text())
    a = 1.5e154
    data["camera"]["R"] = [[a, a, 0.0], [a, -a, 0.0], [0.0, 0.0, -0.5 / a / a]]
    with np.errstate(all="ignore"):
        R = np.array(data["camera"]["R"])
        assert not np.isfinite(np.abs(R @ R.T - np.eye(3)).max())
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9)
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="rotación"):
        CourtCalibration.load(p)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("term", ["ortonormalidad", "det"])
def test_sc9_a_nan_or_inf_rotation_error_fails_closed(term, bad, tmp_path, monkeypatch):
    """Cada error, por separado, en NaN e `inf` con una `R` válida. Se inyecta porque ninguna `R` finita da NaN en
    todos los BLAS; con NaN, un `error > tolerancia` la aceptaría."""
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    p = tmp_path / "calib.json"
    calib.save(p)
    CourtCalibration.load(p)  # control: sin inyectar, carga
    if term == "det":
        monkeypatch.setattr(np.linalg, "det", lambda a: bad)
    else:
        monkeypatch.setattr(np, "eye", lambda n: np.full((n, n), bad))
    with pytest.raises(ValueError, match="rotación"):
        CourtCalibration.load(p)


# ---------- SC15: un clic malo con pocos puntos ----------

def test_sc15_a_40px_click_with_few_points_is_never_accepted():
    cam = true_camera("default", "zero")
    cases = list(few_point_cases(cam, 0, ks=(1, 2, 4)))
    assert len(cases) == 496
    accepted = [(label, pinhole.K[:2, 2] - cam.K[:2, 2]) for label, g, h in cases
                for pinhole, _ in [direct_fit(g, h)] if pinhole is not None]
    assert accepted == []


# ---------- SC16: las tres partes de `fragile` ----------

def _click_off(clicks: dict, name: str, px: float, deg: float) -> dict:
    a = np.radians(deg)
    u, v = clicks[name]
    return clicks | {name: (u + px * np.cos(a), v + px * np.sin(a))}


@pytest.mark.parametrize("part", ["sin rango", "incertidumbre", "desplazamiento"])
def test_sc16_each_part_of_fragile_rejects_on_its_own(part):
    cam = true_camera("default", "zero")
    ground, height = ground_clicks(cam, 0), height_clicks(cam, 0)
    assert len(ground) == 12
    if part == "sin rango":
        height = _click_off({"net_post_left_top": height["net_post_left_top"]}, "net_post_left_top", 40, 225)
    elif part == "incertidumbre":
        height = {n: height[n] for n in ("step_near_right_low", "step_far_left_low")}
    else:
        ground = _click_off(ground, "near_left", 20, 135)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calib = CourtCalibration.from_points(ground, image_size=SIZE, height_points=height)
    fit = calib.camera_fit
    assert fit.ok is False and fit.reason == "fragile" and calib.pinhole is None, fit
    notes = [str(w.message) for w in caught]
    assert len(notes) == 1 and "fragile" in notes[0] and "un solo clic" in notes[0], notes
    today = CourtCalibration.from_points(ground, image_size=SIZE)
    for attr in ("K", "R", "t", "C"):
        assert np.array_equal(getattr(calib.camera(), attr), getattr(today.camera(), attr)), attr
    if part == "sin rango":
        assert np.isinf(fit.pp_loo_sigma_px) and np.isinf(fit.pp_shift_px)
    elif part == "incertidumbre":
        assert fit.pp_loo_sigma_px * max(1.0, fit.rms_px) > 5.0 and fit.pp_shift_px <= 6.0, fit
        assert fit.pp_loo_sigma_px == pytest.approx(9.7, abs=0.3) and fit.pp_shift_px == pytest.approx(2.1, abs=0.3)
    else:
        assert fit.pp_loo_sigma_px * max(1.0, fit.rms_px) <= 5.0 and fit.pp_shift_px > 6.0, fit
        assert fit.pp_loo_sigma_px == pytest.approx(1.8, abs=0.3) and fit.pp_shift_px == pytest.approx(14.1, abs=0.5)


def test_sc16_an_accepted_fit_reports_both_maxima():
    cam = true_camera("default", "plus")
    fit = calibrate(cam, 0)[0].camera_fit
    assert fit.ok and 0.0 < fit.pp_loo_sigma_px * max(1.0, fit.rms_px) <= 5.0 and 0.0 < fit.pp_shift_px <= 6.0


# ---------- SC17: `init`, `pose` y `max(1, rms)` ----------

def test_sc17_a_zenithal_image_is_init():
    def pixel(x, y):
        return (640.0 + 30.0 * (x - 5.0), 360.0 - 30.0 * (y - 10.0))

    ground = {n: pixel(*xy) for n, xy in REFERENCE_POINTS.items()}
    pinhole, fit = direct_fit(ground, {"net_post_left_top": pixel(0.0, 10.0)})
    assert pinhole is None and fit.reason == "init", fit


def test_sc17_a_point_behind_the_camera_is_pose():
    cam = true_camera("default", "zero")
    court = np.array([[*xy, 0.0] for xy in REFERENCE_POINTS.values()] + [list(p) for p in HEIGHT_POINTS.values()])
    behind = np.array([0.0, 0.0, 12.0])
    assert (behind - cam.C) @ cam.R[2] < 0  # queda detrás de la cámara
    court = np.vstack([court, behind])
    uv = cam.project(court)
    keep = [i for i in range(len(court) - 1) if 0 <= uv[i, 0] < 1280 and 0 <= uv[i, 1] < 720] + [len(court) - 1]
    H = fit_homography(uv[:len(REFERENCE_POINTS)], court[:len(REFERENCE_POINTS), :2])
    pinhole, fit = _fit_camera(np.linalg.inv(H), court[keep], uv[keep], SIZE)
    assert pinhole is None and fit.reason == "pose", fit


def test_sc17_the_uncertainty_is_scaled_by_the_rms():
    cam = true_camera("corner", "zero")
    clicks = []
    for noisy, exact in ((ground_clicks(cam, 0), ground_clicks(cam, None)),
                         (height_clicks(cam, 0), height_clicks(cam, None))):
        clicks.append({n: tuple(np.array(exact[n]) + 2.2 * (np.array(noisy[n]) - exact[n])) for n in noisy})
    pinhole, fit = direct_fit(*clicks)
    assert pinhole is None and fit.reason == "weak", fit
    assert fit.pp_sigma_px <= 5.0 and fit.rms_px <= 2.5 and fit.pp_sigma_px * fit.rms_px > 5.0
    assert fit.pp_sigma_px == pytest.approx(2.60, abs=0.05) and fit.rms_px == pytest.approx(2.11, abs=0.05)


# ---------- SC9: un entero enorme ----------

@pytest.mark.parametrize("key", ["f", "cx", "cy", "R", "C"])
def test_sc9_a_huge_integer_in_the_camera_is_a_value_error(key, tmp_path):
    calib, _ = calibrate(true_camera("default", "plus"), 0)
    p = tmp_path / "calib.json"
    calib.save(p)
    data = json.loads(p.read_text())
    huge = 10 ** 400
    if key == "R":
        data["camera"]["R"][0][0] = huge
    elif key == "C":
        data["camera"]["C"][2] = huge
    else:
        data["camera"][key] = huge
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="camera"):
        CourtCalibration.load(p)


# ---------- SC12: punto de apoyo de los jugadores ----------

_GRID = [(x, y) for x in np.linspace(0.5, 9.5, 7) for y in np.linspace(0.5, 19.5, 13)]


@pytest.mark.parametrize(("cam_name", "shift"), CASES)
def test_sc12_ground_position_is_not_worse(cam_name, shift):
    delta = ground_position_delta(true_camera(cam_name, shift), DEV_SEEDS, _GRID)
    for ankles, rows in delta.items():  # la métrica del diseño: media de las semillas 0–4
        assert all(r["n"] > 50 for r in rows)
        assert float(np.mean([r["mean"] for r in rows])) <= 0.005, (ankles, rows)
