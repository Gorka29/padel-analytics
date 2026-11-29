"""T-006: cámara recuperada de la homografía y punto de apoyo sin sesgo de perspectiva."""

import numpy as np
import pytest

from padel.camera import CameraModel
from padel.court import CourtCalibration
from padel.sim import Camera, player_bbox, player_keypoints

GRID = [(x, y) for x in np.linspace(0.5, 9.5, 10) for y in np.linspace(0.5, 19.5, 20)]


def look_at(C, target, f):
    C = np.asarray(C, float)
    fwd = np.asarray(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    K = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1.0]])
    return Camera(K=K, R=np.vstack([right, np.cross(fwd, right), fwd]), C=C)


CAMERAS = {
    "centrada": Camera.default(),
    "girada": look_at([2.0, -2.5, 5.0], [5.5, 10, 0], 900.0),
    "esquina_baja": look_at([9.5, -1.0, 4.0], [4.0, 11, 0], 800.0),
    "alta_gran_angular": look_at([5, -4, 8], [5, 8, 0], 600.0),
}


def calib_for(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), (cam.width, cam.height))


def foot_errors(cam, with_keypoints, noise_px=0.0, rng=None):
    model = calib_for(cam).camera
    rng = rng or np.random.default_rng(0)
    errs = []
    for xy in GRID:
        bb = np.asarray(player_bbox(cam, xy)) + rng.normal(0, noise_px, 4)
        kps = player_keypoints(cam, xy) if with_keypoints else None
        errs.append(np.linalg.norm(model.foot_to_court(bb, kps) - np.asarray(xy)))
    return np.asarray(errs)


@pytest.mark.parametrize("name", CAMERAS)
def test_camera_is_recovered_from_homography(name):
    cam = CAMERAS[name]
    m = calib_for(cam).camera
    assert m.K[0, 0] == pytest.approx(cam.K[0, 0], rel=1e-6)
    np.testing.assert_allclose(m.C, cam.C, atol=1e-6)
    pts = np.array([[1.0, 2.0, 0.0], [7.0, 15.0, 1.5], [5.0, 10.0, 3.0]])
    np.testing.assert_allclose(m.project(pts), cam.project(pts), atol=1e-6)
    vp, vp_true = m.vertical_vp, cam.K @ cam.R @ np.array([0, 0, 1.0])
    np.testing.assert_allclose(vp[:2] / vp[2], vp_true[:2] / vp_true[2], atol=1e-4)


def test_ray_to_plane_inverts_projection():
    m = calib_for(CAMERAS["girada"]).camera
    for X in ([3.0, 4.0, 0.0], [8.0, 17.0, 0.08], [1.0, 9.0, 2.5]):
        uv = m.project(X)[0]
        np.testing.assert_allclose(m.ray_to_plane(uv, X[2]), X[:2], atol=1e-6)


@pytest.mark.parametrize("name", CAMERAS)
@pytest.mark.parametrize("with_keypoints", [False, True])
def test_foot_point_acceptance_criterion(name, with_keypoints):
    """Criterio T-006: mediana < 0,05 m y máximo < 0,10 m en una rejilla 10×20."""
    e = foot_errors(CAMERAS[name], with_keypoints)
    assert np.median(e) < 0.05
    assert e.max() < 0.10


def test_corrected_beats_naive_bbox_base_center():
    cam = CAMERAS["centrada"]
    cal = calib_for(cam)
    naive = [
        np.linalg.norm(cal.to_court(((bb[0] + bb[2]) / 2, bb[3]))[0] - np.asarray(xy))
        for xy in GRID
        for bb in [player_bbox(cam, xy)]
    ]
    corrected = foot_errors(cam, with_keypoints=False)
    assert np.median(naive) > 0.15  # sesgo real del método ingenuo (≈ radio corporal)
    assert np.median(corrected) < np.median(naive) / 10


def test_robust_to_one_pixel_noise():
    """Con 1 px de ruido el error crece en jugadores lejanos (1 px ≈ varios cm), pero acotado."""
    for kp in (False, True):
        e = foot_errors(CAMERAS["girada"], kp, noise_px=1.0)
        assert np.median(e) < 0.05
        assert np.percentile(e, 95) < 0.20


def test_low_confidence_ankles_fall_back_to_bbox():
    cam = CAMERAS["girada"]
    m = calib_for(cam).camera
    xy = (3.0, 12.0)
    kps = [(u, v, 0.1) for u, v, _ in player_keypoints(cam, xy)]
    np.testing.assert_allclose(
        m.foot_to_court(player_bbox(cam, xy), kps), m.foot_to_court(player_bbox(cam, xy)), atol=1e-9
    )


def test_camera_requires_image_size():
    cam = Camera.default()
    cal = CourtCalibration.from_points(cam.reference_image_points())
    with pytest.raises(ValueError, match="image_size"):
        _ = cal.camera


def test_image_size_survives_save_load(tmp_path):
    cal = calib_for(Camera.default())
    p = tmp_path / "calib.json"
    cal.save(p)
    assert CourtCalibration.load(p).image_size == (1280, 720)


def test_degenerate_homography_is_rejected():
    with pytest.raises(ValueError):
        CameraModel.from_homography(np.eye(3), (1280, 720))


# ---------------------------------------------------------------- casos del revisor (T-006)
def visible_reference_points(cam):
    """Sólo los puntos de referencia que están delante de la cámara (como en una calibración real)."""
    from padel.court import REFERENCE_POINTS

    out = {}
    for name, uv in cam.reference_image_points().items():
        depth = ((np.array([*REFERENCE_POINTS[name], 0.0]) - cam.C) @ cam.R.T)[2]
        if depth > 0:
            out[name] = uv
    return out


def test_camera_over_the_court_with_origin_behind():
    """Cámara en un poste sobre la pista: la esquina (0, 0) queda detrás de ella."""
    cam = look_at([5, 4, 5], [5, 16, 1.5], 700.0)
    vis = visible_reference_points(cam)
    assert "near_left" not in vis
    m = CourtCalibration.from_points(vis, (cam.width, cam.height)).camera
    np.testing.assert_allclose(m.C, cam.C, atol=1e-6)
    e = [
        np.linalg.norm(m.foot_to_court(player_bbox(cam, xy), player_keypoints(cam, xy)) - xy)
        for xy in [(x, y) for x in np.linspace(0.5, 9.5, 10) for y in np.linspace(8, 19.5, 10)]
    ]
    assert max(e) < 1e-6


# Sensibilidad a los supuestos compartidos por el simulador y el algoritmo. Los límites fijan
# el error MEDIDO (2026-11-29) para que una regresión no pase desapercibida; NO son el criterio
# de T-006, que sólo se cumple con los supuestos correctos. Calibrarlos: T-007 y T-008.
def _errors_with(cam, model, *, radius=0.20, ankle=None):
    errs = []
    for xy in GRID:
        kps = None
        if ankle is not None:
            uv = cam.project([[xy[0] - 0.12, xy[1], ankle], [xy[0] + 0.12, xy[1], ankle]])
            kps = [(0.0, 0.0, 0.0)] * 15 + [(*uv[0], 0.9), (*uv[1], 0.9)]
        errs.append(
            np.linalg.norm(model.foot_to_court(player_bbox(cam, xy, radius=radius), kps) - xy)
        )
    return np.asarray(errs)


@pytest.mark.parametrize(
    ("kwargs", "max_median", "max_max"),
    [
        ({"radius": 0.15}, 0.06, 0.13),
        ({"radius": 0.25}, 0.06, 0.13),
        ({"ankle": 0.04}, 0.15, 0.25),
        ({"ankle": 0.12}, 0.15, 0.25),
    ],
)
def test_sensitivity_to_body_assumptions(kwargs, max_median, max_max):
    cam = CAMERAS["girada"]
    e = _errors_with(cam, calib_for(cam).camera, **kwargs)
    assert np.median(e) < max_median and e.max() < max_max


def test_sensitivity_to_principal_point_offset():
    cam = CAMERAS["girada"]
    K = cam.K.copy()
    K[0, 2] += 20
    K[1, 2] -= 15
    real = Camera(K=K, R=cam.R, C=cam.C)  # la cámara real no tiene el punto principal centrado
    model = CourtCalibration.from_points(real.reference_image_points(), (1280, 720)).camera
    e = _errors_with(real, model)
    assert np.median(e) < 0.20 and e.max() < 0.30


def test_displacement_is_bounded_in_degenerate_geometry():
    m = calib_for(CAMERAS["centrada"]).camera
    near = m.ray_to_plane((640.0, 719.0), 0.0)
    out = m.foot_to_court((600.0, 300.0, 680.0, 719.0))
    assert np.linalg.norm(out - near) <= 2 * 0.20 + 1e-9


def test_keypoints_without_confidence_are_ignored():
    cam = CAMERAS["girada"]
    m = calib_for(cam).camera
    xy = (3.0, 12.0)
    kps = [(u, v) for u, v, _ in player_keypoints(cam, xy)]
    np.testing.assert_allclose(
        m.foot_to_court(player_bbox(cam, xy), kps), m.foot_to_court(player_bbox(cam, xy)), atol=1e-9
    )
