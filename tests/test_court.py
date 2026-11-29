"""Tests de geometría de pista y calibración (homografía imagen→pista)."""

from __future__ import annotations

import numpy as np
import pytest

from padel.court import (
    COURT_LENGTH,
    COURT_WIDTH,
    NET_Y,
    NET_ZONE_MAX,
    REFERENCE_POINTS,
    SERVICE_Y_FAR,
    SERVICE_Y_NEAR,
    TRANSITION_MAX,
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
def cam() -> Camera:
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam: Camera) -> CourtCalibration:
    return CourtCalibration.from_points(cam.reference_image_points())


def test_constantes_reglamentarias():
    assert (COURT_WIDTH, COURT_LENGTH, NET_Y) == (10.0, 20.0, 10.0)
    assert SERVICE_Y_NEAR == pytest.approx(3.05)
    assert SERVICE_Y_FAR == pytest.approx(16.95)


# --- Homografía -------------------------------------------------------------------------


def test_error_reproyeccion_camara_por_defecto(cam, calib):
    """Con puntos exactos de una cámara pinhole el suelo es un plano: error ~0."""
    assert calib.reprojection_error_m < 1e-6
    img = cam.reference_image_points()
    for name, uv in img.items():
        xy = calib.to_court(uv)[0]
        assert np.linalg.norm(xy - np.array(REFERENCE_POINTS[name])) < 1e-6, name


def test_ida_y_vuelta_pista_imagen_pista(cam, calib):
    rng = np.random.default_rng(1)
    xy = np.c_[rng.uniform(0, COURT_WIDTH, 200), rng.uniform(0, COURT_LENGTH, 200)]
    uv = calib.to_image(xy)
    # La homografía coincide con la proyección real de la cámara para puntos del suelo.
    assert np.max(np.linalg.norm(uv - cam.project(xy), axis=1)) < 1e-6
    assert np.max(np.linalg.norm(calib.to_court(uv) - xy, axis=1)) < 1e-6


def test_ida_y_vuelta_imagen_pista_imagen(calib):
    rng = np.random.default_rng(2)
    uv = np.c_[rng.uniform(100, 1180, 100), rng.uniform(250, 700, 100)]
    assert np.max(np.linalg.norm(calib.to_image(calib.to_court(uv)) - uv, axis=1)) < 1e-6


def test_fit_homography_recupera_h_conocida():
    H_true = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, 2e-4, 1.0]])
    src = np.array([[0, 0], [100, 0], [100, 50], [0, 50], [40, 20]], float)
    dst = apply_homography(H_true, src)
    H = fit_homography(src, dst)
    assert np.allclose(H, H_true, atol=1e-9)
    assert H[2, 2] == pytest.approx(1.0)


def test_fit_homography_con_cuatro_puntos_exactos():
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    dst = np.array([[10, 10], [30, 12], [28, 40], [8, 35]], float)
    H = fit_homography(src, dst)
    assert np.allclose(apply_homography(H, src), dst, atol=1e-9)


def test_apply_homography_acepta_un_punto_suelto():
    out = apply_homography(np.eye(3), (3.0, 4.0))
    assert out.shape == (1, 2)
    assert np.allclose(out, [[3.0, 4.0]])


def test_fit_homography_menos_de_cuatro_puntos():
    pts = np.array([[0, 0], [1, 0], [1, 1]], float)
    with pytest.raises(ValueError):
        fit_homography(pts, pts)


def test_fit_homography_formas_distintas():
    with pytest.raises(ValueError):
        fit_homography(np.zeros((5, 2)), np.zeros((4, 2)))


def test_from_points_menos_de_cuatro_puntos(cam):
    img = cam.reference_image_points()
    pocos = {k: img[k] for k in ("near_left", "near_right", "far_left")}
    with pytest.raises(ValueError):
        CourtCalibration.from_points(pocos)


def test_from_points_nombre_desconocido(cam):
    img = dict(cam.reference_image_points())
    img["esquina_rara"] = (1.0, 2.0)
    with pytest.raises(ValueError, match="esquina_rara"):
        CourtCalibration.from_points(img)


def test_from_points_con_subconjunto_minimo(cam):
    img = cam.reference_image_points()
    esquinas = {k: img[k] for k in ("near_left", "near_right", "far_left", "far_right")}
    calib = CourtCalibration.from_points(esquinas)
    # Un punto que no se usó para calibrar también cae en su sitio.
    xy = calib.to_court(img["service_far_center"])[0]
    assert np.allclose(xy, REFERENCE_POINTS["service_far_center"], atol=1e-6)


def test_from_points_con_ruido_da_error_positivo(cam):
    rng = np.random.default_rng(3)
    img = {k: (u + rng.normal(0, 2), v + rng.normal(0, 2))
           for k, (u, v) in cam.reference_image_points().items()}
    calib = CourtCalibration.from_points(img)
    # 2 px de ruido ≈ 2–6 cm por píxel en el fondo lejano: con 20 semillas sale 0,05–0,11 m.
    assert 0 < calib.reprojection_error_m < 0.2


def test_save_load_ida_y_vuelta(tmp_path, calib):
    path = tmp_path / "calib.json"
    calib.save(path)
    loaded = CourtCalibration.load(path)
    assert np.allclose(loaded.H_img2court, calib.H_img2court)
    assert loaded.reprojection_error_m == pytest.approx(calib.reprojection_error_m)


def test_load_desde_image_points(tmp_path, cam, calib):
    import json

    path = tmp_path / "calib_points.json"
    pts = {k: list(v) for k, v in cam.reference_image_points().items()}
    path.write_text(json.dumps({"image_points": pts}))
    loaded = CourtCalibration.load(path)
    assert np.allclose(loaded.H_img2court, calib.H_img2court, atol=1e-9)


def test_h_court2img_es_la_inversa(calib):
    assert np.allclose(calib.H_court2img @ calib.H_img2court, np.eye(3), atol=1e-9)


# --- Zonas y lados ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "y, side",
    [(0.0, "near"), (9.999, "near"), (10.0, "far"), (10.001, "far"), (20.0, "far")],
)
def test_side_of(y, side):
    assert side_of(y) == side


@pytest.mark.parametrize(
    "y, zone",
    [
        (NET_Y, "net"),
        (NET_Y - NET_ZONE_MAX, "net"),  # límite incluido en red
        (NET_Y + NET_ZONE_MAX, "net"),
        (NET_Y - NET_ZONE_MAX - 1e-3, "transition"),
        (NET_Y + NET_ZONE_MAX + 1e-3, "transition"),
        (NET_Y - TRANSITION_MAX, "transition"),  # límite incluido en transición
        (NET_Y + TRANSITION_MAX, "transition"),
        (NET_Y - TRANSITION_MAX - 1e-3, "defense"),
        (NET_Y + TRANSITION_MAX + 1e-3, "defense"),
        (0.0, "defense"),
        (20.0, "defense"),
    ],
)
def test_zone_of(y, zone):
    assert zone_of(y) == zone


@pytest.mark.parametrize(
    "xy, wall, dist",
    [
        ((0.5, 10.0), "left", 0.5),
        ((9.7, 10.0), "right", 0.3),
        ((5.0, 0.2), "back_near", 0.2),
        ((5.0, 19.0), "back_far", 1.0),
        ((-0.4, 10.0), "left", -0.4),  # fuera de la pista: distancia negativa
    ],
)
def test_wall_distance(xy, wall, dist):
    name, d = wall_distance(xy)
    assert name == wall
    assert d == pytest.approx(dist)


@pytest.mark.parametrize(
    "xy, walls, dist",
    [
        ((5.0, 10.0), {"left", "right"}, 5.0),  # centro: el desempate no está especificado
        ((0.0, 0.0), {"left", "back_near"}, 0.0),  # esquina
    ],
)
def test_wall_distance_empates(xy, walls, dist):
    name, d = wall_distance(xy)
    assert name in walls
    assert d == pytest.approx(dist)


@pytest.mark.parametrize(
    "xy, margin, inside",
    [
        ((0.0, 0.0), 0.0, True),
        ((10.0, 20.0), 0.0, True),
        ((-0.01, 5.0), 0.0, False),
        ((-0.01, 5.0), 0.5, True),
        ((5.0, 20.6), 0.5, False),
    ],
)
def test_in_court(xy, margin, inside):
    assert in_court(xy, margin) is inside
