"""Tests de la geometría de pista y la calibración (homografía del suelo)."""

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
    ServiceBox,
    apply_homography,
    camera_from_homography,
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


def _grid(step=0.5):
    xs = np.arange(0, COURT_WIDTH + 1e-9, step)
    ys = np.arange(0, COURT_LENGTH + 1e-9, step)
    return np.array([(x, y) for x in xs for y in ys])


# ---------------------------------------------------------------- homografía
def test_reprojection_error_with_default_camera(calib):
    assert calib.reprojection_error_m < 1e-6


def test_image_to_court_matches_ground_truth_on_whole_floor(cam, calib):
    """Cualquier punto del suelo (no sólo los de referencia) vuelve a su posición real."""
    xy = _grid()
    uv = cam.project(xy)
    err = np.linalg.norm(calib.to_court(uv) - xy, axis=1)
    assert err.max() < 1e-6


def test_court_to_image_matches_camera_projection(cam, calib):
    xy = _grid()
    err_px = np.linalg.norm(calib.to_image(xy) - cam.project(xy), axis=1)
    assert err_px.max() < 1e-6


def test_round_trip_image_court_image(cam, calib):
    """Puntos de imagen repartidos por toda la pista, incluido el fondo lejano (peor condicionado)."""
    rng = np.random.default_rng(1)
    xy = np.c_[rng.uniform(0, COURT_WIDTH, 300), rng.uniform(0, COURT_LENGTH, 300)]
    uv = cam.project(xy)
    assert uv[:, 1].min() < 120 and uv[:, 1].max() > 650
    back = calib.to_image(calib.to_court(uv))
    assert np.abs(back - uv).max() < 1e-6


def test_round_trip_court_image_court(calib):
    xy = _grid(1.0)
    assert np.abs(calib.to_court(calib.to_image(xy)) - xy).max() < 1e-9


def test_four_points_are_enough(cam):
    pts = {n: p for n, p in cam.reference_image_points().items()
           if n in ("near_left", "near_right", "far_left", "far_right")}
    c = CourtCalibration.from_points(pts)
    xy = _grid()
    assert np.abs(c.to_court(cam.project(xy)) - xy).max() < 1e-6


def test_fit_homography_recovers_known_matrix():
    H = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, 2e-4, 1.0]])
    src = np.array([[0, 0], [100, 0], [100, 50], [0, 50], [40, 20], [70, 35]], float)
    dst = apply_homography(H, src)
    assert np.allclose(fit_homography(src, dst), H, atol=1e-9)


def test_noisy_points_give_small_error(cam):
    """Con 1 px de ruido en los clics y 12 puntos, el error en el suelo es de centímetros."""
    rng = np.random.default_rng(0)
    pts = {n: tuple(np.array(p) + rng.normal(0, 1.0, 2)) for n, p in cam.reference_image_points().items()}
    c = CourtCalibration.from_points(pts)
    xy = _grid()
    err = np.linalg.norm(c.to_court(cam.project(xy)) - xy, axis=1)
    assert 0 < c.reprojection_error_m < 0.05  # medido: 0,035 m
    assert err.mean() < 0.05  # medido: 0,028 m


def test_save_and_load_roundtrip(tmp_path, calib):
    path = tmp_path / "calib.json"
    calib.save(path)
    loaded = CourtCalibration.load(path)
    assert np.allclose(loaded.H_img2court, calib.H_img2court)
    assert loaded.reprojection_error_m == pytest.approx(calib.reprojection_error_m)


def test_load_from_image_points(tmp_path, cam, calib):
    import json

    path = tmp_path / "points.json"
    path.write_text(json.dumps({"image_points": {k: list(v) for k, v in cam.reference_image_points().items()}}))
    loaded = CourtCalibration.load(path)
    assert np.allclose(loaded.to_court([[640, 500]]), calib.to_court([[640, 500]]), atol=1e-9)


# ---------------------------------------------------------------- errores
def test_fewer_than_four_points_raises(cam):
    pts = dict(list(cam.reference_image_points().items())[:3])
    with pytest.raises(ValueError):
        CourtCalibration.from_points(pts)


def test_unknown_point_names_raise(cam):
    pts = cam.reference_image_points()
    pts["centro_del_mundo"] = (1.0, 2.0)
    with pytest.raises(ValueError, match="centro_del_mundo"):
        CourtCalibration.from_points(pts)


def test_fit_homography_shape_mismatch_raises():
    with pytest.raises(ValueError):
        fit_homography(np.zeros((4, 2)), np.zeros((5, 2)))


# ---------------------------------------------------------------- zonas y lados
@pytest.mark.parametrize(
    ("y", "expected"),
    [(0.0, "near"), (9.999, "near"), (NET_Y, "far"), (10.001, "far"), (20.0, "far")],
)
def test_side_of(y, expected):
    assert side_of(y) == expected


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        (NET_Y, "net"),
        (6.0, "net"),  # exactamente 4 m: todavía red
        (14.0, "net"),
        (5.999, "transition"),
        (3.0, "transition"),  # exactamente 7 m: todavía transición
        (17.0, "transition"),
        (2.999, "defense"),
        (0.0, "defense"),
        (20.0, "defense"),
    ],
)
def test_zone_of_boundaries(y, expected):
    assert zone_of(y) == expected


def test_zone_of_is_symmetric_around_net():
    for d in np.linspace(0, 10, 41):
        assert zone_of(NET_Y - d) == zone_of(NET_Y + d)


@pytest.mark.parametrize(
    ("xy", "name", "dist"),
    [
        ((0.0, 5.0), "left", 0.0),
        ((10.0, 5.0), "right", 0.0),
        ((5.0, 0.0), "back_near", 0.0),
        ((5.0, 20.0), "back_far", 0.0),
        ((1.0, 10.0), "left", 1.0),
        ((8.5, 12.0), "right", 1.5),
        ((5.0, 0.4), "back_near", 0.4),
        ((5.0, 19.3), "back_far", 0.7),
        ((5.0, 10.0), "left", 5.0),  # centro: empate, primera pared en orden
    ],
)
def test_wall_distance(xy, name, dist):
    got_name, got_dist = wall_distance(xy)
    assert got_name == name
    assert got_dist == pytest.approx(dist)


def test_wall_distance_outside_court_is_negative():
    name, dist = wall_distance((-0.5, 5.0))
    assert name == "left" and dist == pytest.approx(-0.5)


def test_in_court_edges_and_margin():
    assert in_court((0, 0)) and in_court((COURT_WIDTH, COURT_LENGTH))
    assert not in_court((-0.01, 5))
    assert not in_court((5, 20.01))
    assert in_court((-0.2, 20.2), margin=0.3)
    assert not in_court((-0.4, 5), margin=0.3)


def test_reference_points_are_on_court_lines():
    for name, (x, y) in REFERENCE_POINTS.items():
        assert in_court((x, y)), name


# ---------------------------------------------------------------- cámara completa (ADR-005)
def test_camera_recovered_exactly_from_homography(cam):
    c = CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720)).camera()
    assert c.K[0, 0] == pytest.approx(640.0, rel=1e-9)
    assert np.allclose(c.C, cam.C, atol=1e-9)
    pts = np.array([[3.0, 15.0, 1.5], [7.0, 2.0, 0.3], [0.0, 20.0, 3.0]])
    assert np.abs(c.project(pts) - cam.project(pts)).max() < 1e-6


def test_camera_recovery_with_click_noise(cam):
    rng = np.random.default_rng(0)
    for _ in range(30):
        pts = {n: tuple(np.array(p) + rng.normal(0, 2.0, 2)) for n, p in cam.reference_image_points().items()}
        c = CourtCalibration.from_points(pts, image_size=(1280, 720)).camera()
        assert abs(c.K[0, 0] / 640.0 - 1) < 0.03  # medido: máx. 2 %
        assert np.linalg.norm(c.C - cam.C) < 0.25  # medido: máx. 0,16 m


@pytest.mark.parametrize("eps", [(1e-17, 1e-17), (1e-17, -1e-17), (-1e-17, 1e-17), (0.0, 0.0)])
def test_overhead_camera_rejected_regardless_of_rounding(eps):
    """Cámara cenital: la focal no es observable. Antes, el signo del ruido de redondeo
    decidía entre ValueError y una focal absurda (~1e11 px en Python 3.11)."""
    f, cx, cy = 500.0, 640.0, 360.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    t = -R @ np.array([5.0, 10.0, 25.0])
    H = K @ np.c_[R[:, 0], R[:, 1], t]
    H = H / H[2, 2]
    H[2, 0] += eps[0]
    H[2, 1] += eps[1]
    with pytest.raises(ValueError, match="focal"):
        camera_from_homography(H, (cx, cy))


def test_camera_requires_image_size(calib):
    with pytest.raises(ValueError, match="image_size"):
        calib.camera()


def test_image_size_survives_save_load(tmp_path, cam):
    c = CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720))
    c.save(tmp_path / "c.json")
    assert CourtCalibration.load(tmp_path / "c.json").image_size == (1280, 720)


# ---------------------------------------------------------------- validación (T-008)
def _subset(cam, names):
    return {n: p for n, p in cam.reference_image_points().items() if n in names}


@pytest.mark.parametrize("names", [
    ("near_left", "service_near_left", "net_left", "far_left"),  # caso de la tarea: lateral izquierdo
    ("near_left", "service_near_left", "net_left", "far_left", "near_right"),  # 4 alineados + 1
    ("service_near_left", "service_near_center", "service_near_right", "near_left"),  # 3 + 1, sólo 4
])
@pytest.mark.parametrize("noise_px", [0.0, 0.3, 1.0])
def test_degenerate_points_raise(cam, names, noise_px):
    """También con ruido de clic real (sin ruido el sistema es exactamente singular; con ruido
    deja de serlo y sólo lo detecta la comprobación sobre las coordenadas de pista)."""
    rng = np.random.default_rng(0)
    pts = {n: tuple(np.array(p) + rng.normal(0, noise_px, 2)) for n, p in _subset(cam, names).items()}
    with pytest.raises(ValueError, match="degenerados"):
        CourtCalibration.from_points(pts)


def test_collinear_clicks_in_image_raise(cam):
    """Puntos de pista válidos pero clics alineados en la imagen (error del usuario)."""
    pts = {n: (100.0 + 10 * i, 200.0 + 5 * i) for i, n in enumerate(("near_left", "near_right", "far_left", "far_right"))}
    with pytest.raises(ValueError, match="degenerados"):
        CourtCalibration.from_points(pts)


def test_points_only_in_near_half_warn(cam):
    names = ("near_left", "near_right", "service_near_left", "service_near_right")
    with pytest.warns(UserWarning, match="poco fiable"):
        c = CourtCalibration.from_points(_subset(cam, names))
    assert c.ground_error_1px_m > 0.10  # medido: 12 cm


@pytest.mark.parametrize(("names", "max_err"), [
    (tuple(REFERENCE_POINTS), 0.04),  # medido: 2,5 cm
    (("near_left", "near_right", "far_left", "far_right"), 0.07),  # medido: 4,8 cm
])
def test_good_configurations_do_not_warn(cam, recwarn, names, max_err):
    c = CourtCalibration.from_points(_subset(cam, names))
    assert not [w for w in recwarn if "poco fiable" in str(w.message)]
    assert c.ground_error_1px_m < max_err


def test_sensitivity_is_saved(tmp_path, cam):
    c = CourtCalibration.from_points(cam.reference_image_points())
    c.save(tmp_path / "c.json")
    assert CourtCalibration.load(tmp_path / "c.json").ground_error_1px_m == pytest.approx(c.ground_error_1px_m)


def test_nearly_collinear_clicks_raise():
    """Fuzz de la revisión: 4 puntos válidos en la pista pero clics casi alineados en la imagen
    daban una H singular con sensibilidad NaN y ningún aviso."""
    pts = {"far_left": (494.5050744996445, 98.27304509254722), "net_right": (868.857694096874, 223.12203411047417),
           "service_far_right": (803.1954390470215, 125.29917775196036), "far_right": (785.4751142091487, 98.67410725576823)}
    with pytest.raises(ValueError, match="degenerados"):
        CourtCalibration.from_points(pts)


def test_repeated_click_warns(cam):
    """Un clic repetido (net_right en el mismo píxel que net_left) con 12 puntos: la homografía se
    puede calcular, pero los clics no encajan entre sí."""
    pts = cam.reference_image_points()
    pts["net_right"] = pts["net_left"]
    with pytest.warns(UserWarning, match="no encajan"):
        c = CourtCalibration.from_points(pts)
    assert c.reprojection_error_m > 0.15


def test_general_position_subset():
    from padel.court import has_general_position_subset

    assert has_general_position_subset(np.array([[0, 0], [10, 0], [0, 20], [10, 20]]))
    assert not has_general_position_subset(np.array([[0, 0], [0, 3.05], [0, 10], [0, 20], [10, 0]]))
    assert not has_general_position_subset(np.array([[0, 3.05], [5, 3.05], [10, 3.05], [0, 0]]))
    assert has_general_position_subset(np.array([[0, 3.05], [5, 3.05], [10, 3.05], [0, 0], [10, 20]]))


# ---------------------------------------------------------------- cuadro de saque (T-263)
@pytest.mark.parametrize("server, half, x0, x1, y0, y1", [
    ((2.0, 1.5), "far", 5.0, 10.0, 10.0, SERVICE_Y_FAR),    # cercana, izquierda -> cuadro lejano derecho
    ((8.0, 1.5), "far", 0.0, 5.0, 10.0, SERVICE_Y_FAR),     # cercana, derecha -> lejano izquierdo
    ((2.0, 18.5), "near", 5.0, 10.0, SERVICE_Y_NEAR, 10.0),  # lejana, izquierda -> cercano derecho
    ((8.0, 18.5), "near", 0.0, 5.0, SERVICE_Y_NEAR, 10.0),   # lejana, derecha -> cercano izquierdo
])
def test_service_box_for_server_cuatro_combinaciones(server, half, x0, x1, y0, y1):
    box = ServiceBox.for_server(server)
    assert (box.half, box.x0, box.x1, box.y0, box.y1) == (half, x0, x1, y0, y1)


def test_service_box_distancias_firmadas_a_mano():
    far_right = ServiceBox.for_server((2.0, 1.5))  # x en [5,10], y en [10; 16,95]
    ds, dc = far_right.distances((7.0, 16.85))
    assert ds == pytest.approx(0.10, abs=1e-9) and dc == pytest.approx(2.0, abs=1e-9)
    ds, dc = far_right.distances((4.9, 17.04))
    assert ds == pytest.approx(-0.09, abs=1e-9) and dc == pytest.approx(-0.10, abs=1e-9)
    near_left = ServiceBox.for_server((8.0, 18.5))  # x en [0,5], y en [3,05; 10]... receptor cercano
    assert near_left.half == "near"
    ds, dc = near_left.distances((2.0, 2.98))
    assert ds == pytest.approx(-0.07, abs=1e-9) and dc == pytest.approx(3.0, abs=1e-9)
    ds, dc = near_left.distances((5.03, 6.0))
    assert ds == pytest.approx(2.95, abs=1e-9) and dc == pytest.approx(-0.03, abs=1e-9)


def test_service_box_contains_las_lineas_son_dentro_y_la_otra_mitad_no():
    box = ServiceBox.for_server((2.0, 1.5))
    assert box.contains((5.0, 12.0))  # sobre la central: dentro (ancho 0)
    assert box.contains((7.0, SERVICE_Y_FAR))  # sobre la línea de saque
    assert box.contains((7.0, 10.0))  # sobre la red (borde del cuadro)
    assert not box.contains((4.99, 12.0))
    assert not box.contains((7.0, 16.9501))
    assert not box.contains((7.0, 9.5))  # mitad del sacador: distancias positivas pero fuera del cuadro
    assert not ServiceBox.for_server((8.0, 18.5)).contains((2.0, 10.2))

