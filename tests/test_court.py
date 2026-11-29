"""T-001: geometría de pista y calibración imagen↔pista."""

import numpy as np
import pytest

from padel.court import (
    COURT_LENGTH,
    COURT_WIDTH,
    NET_Y,
    REFERENCE_POINTS,
    SERVICE_Y_FAR,
    SERVICE_Y_NEAR,
    CourtCalibration,
    apply_homography,
    fit_homography,
    in_court,
    side_of,
    wall_distance,
    zone_of,
)
from padel.sim import Camera


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points())


# ------------------------------------------------------------------ homografía
def test_service_lines_are_regulation():
    assert SERVICE_Y_NEAR == pytest.approx(3.05)
    assert SERVICE_Y_FAR == pytest.approx(16.95)


def test_fit_homography_recovers_known_matrix():
    rng = np.random.default_rng(0)
    H = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, 2e-4, 1.0]])
    src = rng.uniform(0, 1000, (12, 2))
    dst = apply_homography(H, src)
    for n in (4, 12):
        Hf = fit_homography(src[:n], dst[:n])
        np.testing.assert_allclose(Hf, H, rtol=1e-6, atol=1e-9)


def test_fit_homography_least_squares_with_noise():
    rng = np.random.default_rng(1)
    H = np.array([[0.02, 0.001, -5.0], [0.0005, 0.03, -8.0], [1e-5, 3e-4, 1.0]])
    src = rng.uniform(0, 1280, (40, 2))
    dst = apply_homography(H, src)
    Hf = fit_homography(src, dst + rng.normal(0, 1e-3, dst.shape))
    err = np.linalg.norm(apply_homography(Hf, src) - dst, axis=1)
    assert err.mean() < 2e-3


def test_calibration_from_default_camera_is_exact(calib):
    assert calib.reprojection_error_m < 1e-6


def test_calibration_matches_camera_projection_on_floor(cam, calib):
    rng = np.random.default_rng(2)
    xy = np.c_[rng.uniform(0, COURT_WIDTH, 50), rng.uniform(0, COURT_LENGTH, 50)]
    uv = cam.project(xy)
    np.testing.assert_allclose(calib.to_court(uv), xy, atol=1e-6)
    np.testing.assert_allclose(calib.to_image(xy), uv, atol=1e-4)


def test_round_trip_image_court_image(calib):
    rng = np.random.default_rng(3)
    xy = np.c_[rng.uniform(-1, 11, 30), rng.uniform(-1, 21, 30)]
    np.testing.assert_allclose(calib.to_court(calib.to_image(xy)), xy, atol=1e-6)


def test_calibration_with_subset_of_points(cam):
    pts = cam.reference_image_points()
    subset = {k: pts[k] for k in ("far_left", "far_right", "service_near_left", "net_right")}
    c = CourtCalibration.from_points(subset)
    # con 4 puntos el error de ajuste es trivialmente 0: se valida con un punto no usado
    np.testing.assert_allclose(
        c.to_court(pts["near_left"])[0], REFERENCE_POINTS["near_left"], atol=1e-5
    )


def test_fewer_than_four_points_raises(cam):
    pts = cam.reference_image_points()
    with pytest.raises(ValueError):
        CourtCalibration.from_points({k: pts[k] for k in list(pts)[:3]})
    with pytest.raises(ValueError):
        fit_homography(np.zeros((3, 2)), np.zeros((3, 2)))


def test_collinear_points_raise(cam):
    pts = cam.reference_image_points()
    collinear = {k: pts[k] for k in ("near_left", "service_near_left", "net_left", "far_left")}
    with pytest.raises(ValueError, match="degenerados"):
        CourtCalibration.from_points(collinear)


@pytest.mark.parametrize("fn", [side_of, zone_of, lambda y: wall_distance((5.0, y))])
def test_nan_positions_are_rejected(fn):
    with pytest.raises(ValueError):
        fn(float("nan"))


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        fit_homography(np.zeros((5, 2)), np.zeros((4, 2)))


def test_unknown_reference_name_raises(cam):
    pts = dict(cam.reference_image_points())
    pts["esquina_inventada"] = (1.0, 2.0)
    with pytest.raises(ValueError, match="esquina_inventada"):
        CourtCalibration.from_points(pts)


def test_save_and_load_round_trip(tmp_path, calib, cam):
    p = tmp_path / "calib.json"
    calib.save(p)
    loaded = CourtCalibration.load(p)
    np.testing.assert_allclose(loaded.H_img2court, calib.H_img2court)
    assert loaded.reprojection_error_m == pytest.approx(calib.reprojection_error_m)


def test_load_from_image_points_file(tmp_path, cam):
    import json

    p = tmp_path / "calib_points.json"
    p.write_text(json.dumps({"image_points": cam.reference_image_points()}))
    loaded = CourtCalibration.load(p)
    assert loaded.reprojection_error_m < 1e-6


# ------------------------------------------------------------------ zonas y lados
@pytest.mark.parametrize(
    ("y", "side"),
    [(0.0, "near"), (9.999, "near"), (NET_Y, "far"), (10.001, "far"), (20.0, "far")],
)
def test_side_of(y, side):
    assert side_of(y) == side


@pytest.mark.parametrize(
    ("dist", "zone"),
    [
        (0.0, "net"),
        (4.0, "net"),
        (4.001, "transition"),
        (7.0, "transition"),
        (7.001, "defense"),
        (10.0, "defense"),
    ],
)
def test_zone_of_is_symmetric_around_net(dist, zone):
    assert zone_of(NET_Y - dist) == zone
    assert zone_of(NET_Y + dist) == zone


def test_in_court_limits_and_margin():
    assert in_court((0, 0)) and in_court((COURT_WIDTH, COURT_LENGTH))
    assert not in_court((-0.01, 5))
    assert not in_court((5, 20.01))
    assert in_court((-0.5, 20.5), margin=0.5)
    assert not in_court((-0.51, 5), margin=0.5)


@pytest.mark.parametrize(
    ("xy", "wall", "dist"),
    [
        ((0.5, 10.0), "left", 0.5),
        ((9.7, 10.0), "right", 0.3),
        ((5.0, 0.2), "back_near", 0.2),
        ((5.0, 19.0), "back_far", 1.0),
        ((0.0, 0.0), "left", 0.0),  # esquina: empate, gana la primera pared evaluada
        ((-1.0, 5.0), "left", -1.0),  # fuera de pista: distancia negativa
    ],
)
def test_wall_distance(xy, wall, dist):
    name, d = wall_distance(xy)
    assert name == wall
    assert d == pytest.approx(dist)
