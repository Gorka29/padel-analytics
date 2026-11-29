"""Tests del simulador sintético (cámara pinhole, física de pelota, detecciones)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from padel.court import COURT_LENGTH, COURT_WIDTH, CourtCalibration
from padel.sim import Camera, G, make_frames, player_bbox, simulate_ball
from padel.types import PlayerDetection


@pytest.fixture(scope="module")
def cam() -> Camera:
    return Camera.default()


# --- Cámara -----------------------------------------------------------------------------


def test_rotacion_ortonormal(cam):
    assert np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(cam.R) == pytest.approx(1.0)


def test_objetivo_proyecta_en_el_centro(cam):
    uv = cam.project([5.0, 9.0, 0.0])[0]
    assert np.allclose(uv, [640.0, 360.0], atol=1e-9)


def test_pista_en_perspectiva(cam):
    img = cam.reference_image_points()
    # El fondo cercano está más abajo en la imagen y es más ancho que el lejano.
    assert img["near_left"][1] > img["net_left"][1] > img["far_left"][1]
    ancho_cerca = img["near_right"][0] - img["near_left"][0]
    ancho_lejos = img["far_right"][0] - img["far_left"][0]
    assert ancho_cerca > ancho_lejos > 0
    # Izquierda de la pista (x=0) a la izquierda de la imagen.
    assert img["near_left"][0] < img["near_right"][0]


def test_visibles_desde_la_linea_de_saque_cercana(cam):
    """Red, líneas de saque y fondo lejano caen dentro de la imagen.

    Nota: con `Camera.default()` las esquinas del fondo cercano (y=0) quedan FUERA del
    fotograma (v≈885 > 720). Ver T-006 en el backlog.
    """
    img = cam.reference_image_points()
    for name, (u, v) in img.items():
        if name.startswith("near_"):
            continue
        assert 0 <= u <= cam.width and 0 <= v <= cam.height, name


def test_project_acepta_puntos_2d_en_el_suelo(cam):
    xy = np.array([[2.0, 3.0], [7.0, 15.0]])
    assert np.allclose(cam.project(xy), cam.project(np.c_[xy, np.zeros(2)]))


def test_punto_en_el_aire_no_es_el_del_suelo(cam):
    """Recuerda por qué la pelota en el aire no se puede proyectar con la homografía."""
    calib = CourtCalibration.from_points(cam.reference_image_points())
    xy_aire = calib.to_court(cam.project([5.0, 12.0, 1.5]))[0]
    assert np.linalg.norm(xy_aire - [5.0, 12.0]) > 1.0


# --- Jugadores --------------------------------------------------------------------------


@pytest.mark.parametrize("y", [2.0, 8.0, 12.0, 19.0])
def test_foot_point_exacto_en_el_eje_central(cam, y):
    """En x=5 (eje óptico) el bbox es simétrico y su base central es el punto de apoyo."""
    calib = CourtCalibration.from_points(cam.reference_image_points())
    det = PlayerDetection(bbox=player_bbox(cam, (5.0, y)), conf=0.9)
    assert np.allclose(calib.to_court(det.foot_point())[0], (5.0, y), atol=1e-6)


@pytest.mark.parametrize("xy", [(1.0, 8.0), (9.0, 12.0), (3.0, 19.0), (0.5, 1.0)])
def test_base_del_bbox_contiene_los_pies(cam, xy):
    """Fuera del eje la base del bbox está a la profundidad correcta y contiene los pies.

    El centro horizontal del bbox NO es el de los pies (la cabeza se proyecta desplazada
    por la inclinación de la cámara): sesgo lateral de hasta ~0,5 m. Ver T-007.
    """
    calib = CourtCalibration.from_points(cam.reference_image_points())
    x1, _, x2, y2 = player_bbox(cam, xy)
    u_foot, v_foot = cam.project([*xy, 0.0])[0]
    assert y2 == pytest.approx(v_foot, abs=1e-9)
    assert x1 < u_foot < x2
    # La v de la base fija la profundidad y exacta en la vertical de los pies.
    assert calib.to_court((u_foot, y2))[0][1] == pytest.approx(xy[1], abs=1e-6)


def test_bbox_mas_pequeno_cuanto_mas_lejos(cam):
    def alto(xy):
        x1, y1, x2, y2 = player_bbox(cam, xy)
        assert x2 > x1 and y2 > y1
        return y2 - y1

    assert alto((5.0, 2.0)) > alto((5.0, 10.0)) > alto((5.0, 18.0))


# --- Pelota -----------------------------------------------------------------------------


def test_vuelo_libre_parabola_exacta():
    """Sin contactos, la integración coincide con la parábola analítica."""
    p0, v0 = np.array([5.0, 5.0, 1.0]), np.array([0.0, 3.0, 6.0])
    ts, pos, events = simulate_ball(p0, v0, duration=1.0, fps=30.0)
    assert events == []
    assert len(ts) == 30 and ts[0] == 0.0
    assert np.allclose(np.diff(ts), 1 / 30)
    expected = p0 + np.outer(ts, v0) + np.outer(ts**2, [0, 0, -G / 2])
    # Euler semi-implícito con 20 subpasos: error O(dt) de unos milímetros.
    assert np.max(np.abs(pos - expected)) < 0.02


def test_primer_bote_en_tiempo_y_lugar_analiticos():
    p0, v0 = np.array([5.0, 3.0, 1.0]), np.array([1.0, 6.0, 2.0])
    _, _, events = simulate_ball(p0, v0, duration=1.2)
    bounces = [e for e in events if e.kind == "bounce"]
    assert bounces
    t_land = (v0[2] + np.sqrt(v0[2] ** 2 + 2 * G * p0[2])) / G
    b = bounces[0]
    assert b.t == pytest.approx(t_land, abs=0.01)
    assert np.allclose(b.xyz[:2], p0[:2] + v0[:2] * t_land, atol=0.05)


def test_botes_pierden_energia():
    ts, pos, events = simulate_ball([5, 10, 3.0], [0, 0, 0], duration=5.0, restitution=0.75)
    bounces = [e for e in events if e.kind == "bounce"]
    assert len(bounces) >= 5
    gaps = np.diff([b.t for b in bounces])
    # Tiempo entre botes ∝ velocidad vertical tras el bote → razón ≈ restitución.
    assert np.allclose(gaps[1:] / gaps[:-1], 0.75, atol=0.03)
    assert pos[:, 2].min() >= 0.0
    # Altura máxima entre botes consecutivos: decrece con razón ≈ restitución².
    tb = [b.t for b in bounces]
    apex = [pos[(ts > a) & (ts < b), 2].max() for a, b in pairwise(tb[:4])]
    assert np.allclose(np.diff(np.log(apex)), np.log(0.75**2), atol=0.1)


def test_rebote_en_pared_del_fondo():
    _, pos, events = simulate_ball([5, 17, 1.5], [0, 8, 4], duration=1.0)
    walls = [e for e in events if e.kind == "wall"]
    assert walls and walls[0].wall == "back_far"
    assert walls[0].xyz[1] == pytest.approx(COURT_LENGTH, abs=0.05)
    assert walls[0].t == pytest.approx(3 / 8, abs=0.01)
    assert pos[:, 1].max() <= COURT_LENGTH
    # Tras la pared vuelve hacia la red.
    assert pos[-1, 1] < COURT_LENGTH - 1


@pytest.mark.parametrize(
    "p0, v0, wall, t_wall, axis, coord",
    [
        ([1.0, 10, 1.5], [-6, 0, 3], "left", 1 / 6, 0, 0.0),
        ([9.0, 10, 1.5], [6, 0, 3], "right", 1 / 6, 0, COURT_WIDTH),
        ([5.0, 2, 1.5], [0, -8, 3], "back_near", 0.25, 1, 0.0),
    ],
)
def test_rebote_en_cada_pared(p0, v0, wall, t_wall, axis, coord):
    _, pos, events = simulate_ball(p0, v0, duration=0.6)
    walls = [e for e in events if e.kind == "wall"]
    assert len(walls) == 1 and walls[0].wall == wall
    assert walls[0].t == pytest.approx(t_wall, abs=0.01)
    assert walls[0].xyz[axis] == pytest.approx(coord, abs=0.05)
    assert (0 <= pos[:, 0]).all() and (pos[:, 0] <= COURT_WIDTH).all()
    assert (0 <= pos[:, 1]).all() and (pos[:, 1] <= COURT_LENGTH).all()


def test_simulacion_determinista():
    a = simulate_ball([5, 3, 1], [1, 14, 3], 2.0)
    b = simulate_ball([5, 3, 1], [1, 14, 3], 2.0)
    assert np.array_equal(a[1], b[1])
    assert [(e.t, e.kind) for e in a[2]] == [(e.t, e.kind) for e in b[2]]


# --- Detecciones sintéticas -------------------------------------------------------------


def test_make_frames_pelota_sin_ruido_es_la_proyeccion(cam):
    ts, pos, _ = simulate_ball([5, 3, 1], [1, 6, 3], 1.0)
    frames = make_frames(cam, ts, ball_xyz=pos, ball_noise_px=0.0)
    assert [f.frame for f in frames] == list(range(len(ts)))
    uv = np.array([[f.ball.u, f.ball.v] for f in frames])
    assert np.allclose(uv, cam.project(pos), atol=1e-9)


def test_make_frames_ruido_y_perdidas(cam):
    ts, pos, _ = simulate_ball([5, 3, 1], [1, 6, 3], 10.0)
    rng = np.random.default_rng(7)
    frames = make_frames(cam, ts, ball_xyz=pos, rng=rng, ball_noise_px=2.0, ball_drop_rate=0.2)
    present = [k for k, f in enumerate(frames) if f.ball is not None]
    assert abs(len(present) / len(frames) - 0.8) < 0.05
    err = np.array([[frames[k].ball.u, frames[k].ball.v] for k in present]) - cam.project(
        pos[present]
    )
    assert abs(err.std() - 2.0) < 0.2


def test_make_frames_jugadores_ausentes_y_publico(cam):
    ts = np.arange(5) / 30
    p1 = np.tile([5.0, 2.0], (5, 1))
    p3 = np.tile([5.0, 18.0], (5, 1))
    p3[2] = np.nan  # P3 no detectado en el fotograma 2
    frames = make_frames(
        cam, ts, players_xy={"P1": p1, "P3": p3}, extra_people=[(-2.0, 5.0)]
    )
    assert [len(f.players) for f in frames] == [3, 3, 2, 3, 3]
    assert all(f.ball is None for f in frames)
    publico = frames[0].players[-1]
    assert publico.conf == pytest.approx(0.6)
    calib = CourtCalibration.from_points(cam.reference_image_points())
    x_pub, y_pub = calib.to_court(publico.foot_point())[0]
    assert x_pub < 0 and y_pub == pytest.approx(5.0, abs=1e-6)  # fuera de la pista
