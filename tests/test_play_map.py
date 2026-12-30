"""T-305: mapa de juego (`padel.analytics.play_map`), escenarios SC1–SC5 del diseño.

Oráculo: `play_scenarios` (bucle por fotograma que no importa `play_map` ni `heatmap`).
"""

from __future__ import annotations

import numpy as np
import pytest
from play_scenarios import (
    AUTO_SOURCES,
    FPS,
    PIDS,
    auto_points,
    deviation,
    sm_of,
    truth_marks,
    truth_play,
)
from report_scenarios import smoothed_of
from serve_detect_scenarios import match

from padel.analytics.heatmap import player_occupancy
from padel.analytics.play_map import PLAY_SOURCES, play_occupancy

TOL = 1e-6


def whole(t) -> list[tuple[float, float]]:
    return [(float(t[0]), float(t[-1]))]


def one(xy, intervals=None, t=None) -> dict:
    """`to_dict()` de P1 con el recorrido `xy` a 25 fps (todo juego salvo que se den intervalos)."""
    t = np.arange(len(xy)) / FPS if t is None else np.asarray(t, float)
    sm = sm_of(t, {"P1": xy})
    return play_occupancy(sm, whole(t) if intervals is None else intervals).to_dict()


def grid(rep: dict, pid: str = "P1") -> np.ndarray:
    return np.array(rep["players"][pid]["map"]["grid_s"])


def near_path() -> np.ndarray:
    """300 posiciones de la mitad cercana que no pisan ningún borde de celda."""
    rng = np.random.default_rng(305)
    ix, iy = rng.integers(0, 20, 300), rng.integers(0, 20, 300)
    return np.column_stack([0.5 * ix + 0.2, 0.5 * iy + 0.3])


# --------------------------------------------------------------------------------------------------------------
# SC1, SC2: el giro
# --------------------------------------------------------------------------------------------------------------


def test_sc1_far_half_rotated_path_equals_near_path():
    near = near_path()
    rotated = np.column_stack([10.0 - near[:, 0], 20.0 - near[:, 1]])
    folded = one(np.vstack([near, rotated]))
    twice = one(np.vstack([near, near]))
    assert np.count_nonzero(grid(twice)) > 100  # no es una comparación de mapas vacíos
    assert np.abs(grid(folded) - grid(twice)).max() <= 1e-9
    for z, s in folded["players"]["P1"]["map"]["zones_s"].items():
        assert abs(s - twice["players"]["P1"]["map"]["zones_s"][z]) <= 1e-9, z


def test_sc2_standing_on_the_players_right_falls_in_one_cell():
    xy = np.vstack([np.tile([8.25, 3.25], (50, 1)), np.tile([1.75, 16.75], (75, 1))])
    rep = one(xy)
    g = grid(rep)
    assert g.shape == (20, 20)
    assert [(int(ix), int(iy)) for iy, ix in zip(*np.nonzero(g), strict=True)] == [(16, 6)]
    assert abs(g[6, 16] - 125 / FPS) <= 1e-9
    assert (rep["cell_m"], rep["nx"], rep["ny"]) == (0.5, 20, 20)
    assert PLAY_SOURCES == ("rallies", "serves", "marks")


# --------------------------------------------------------------------------------------------------------------
# SC3, SC3b: sólo juego, verdad exacta
# --------------------------------------------------------------------------------------------------------------


def _match_case(m: int):
    mt = match(m)
    return mt, smoothed_of(mt), truth_play(mt.t, mt.players_xy, truth_marks(mt))


@pytest.mark.parametrize("m", range(10))
def test_sc3_only_play_counts(m):
    mt, sm, truth = _match_case(m)
    rep = play_occupancy(sm, truth_marks(mt)).to_dict()
    assert rep["n_points"] == len(mt.truth) == 10
    assert deviation(rep, truth) <= TOL
    occ = player_occupancy(sm).to_dict()["players"]
    for pid in PIDS:
        p, want = rep["players"][pid], truth["players"][pid]
        cells = float(np.sum(p["map"]["grid_s"]))
        assert want["outside"] > 60  # hay pausas que quitar
        assert cells - want["inside"] <= TOL, pid  # 0 s contados fuera de los puntos
        assert abs(cells - p["inside_s"]) <= TOL and abs(sum(p["map"]["zones_s"].values()) - p["inside_s"]) <= TOL
        assert abs(p["inside_s"] + p["outside_s"] - occ[pid]["occupied_s"]) <= TOL, pid


@pytest.mark.parametrize("m", range(10))
def test_sc3b_control_without_removing_pauses_fails(m):
    mt, sm, truth = _match_case(m)
    rep = play_occupancy(sm, whole(mt.t)).to_dict()
    assert deviation(rep, truth) > TOL


# --------------------------------------------------------------------------------------------------------------
# SC4: bordes
# --------------------------------------------------------------------------------------------------------------


def _still(n: int = 100) -> np.ndarray:
    return np.tile([2.25, 3.25], (n, 1))


@pytest.mark.parametrize(
    ("intervals", "frames", "n_points"),
    [
        pytest.param([(0.0, 1.0), (0.5, 2.0), (0.5, 2.0)], 51, 3, id="solapados y repetidos, una vez"),
        pytest.param([(10 / FPS, 20 / FPS)], 11, 1, id="extremos justo en un t: incluidos"),
        pytest.param([(10.2 / FPS, 10.8 / FPS)], 0, 0, id="entre dos fotogramas: no cuenta"),
        pytest.param([(10 / FPS, 10 / FPS)], 1, 1, id="duración 0 sobre un fotograma"),
        pytest.param([(-5.0, 9 / FPS), (90 / FPS, 60.0)], 20, 2, id="a medias fuera"),
        pytest.param([(50.0, 60.0)], 0, 0, id="entero fuera del vídeo"),
        pytest.param([], 0, 0, id="ninguno"),
    ],
)
def test_sc4_intervals(intervals, frames, n_points):
    rep = one(_still(), intervals)
    assert rep["n_points"] == n_points
    assert abs(rep["inside_s"] - frames / FPS) <= 1e-9
    assert abs(rep["inside_s"] + rep["outside_s"] - 100 / FPS) <= 1e-9
    p = rep["players"]["P1"]
    assert abs(p["inside_s"] - frames / FPS) <= 1e-9 and abs(p["inside_s"] + p["outside_s"] - 100 / FPS) <= 1e-9
    if frames == 0:
        assert p["map"] is None and p["inside_s"] == 0.0 and p["outside_s"] > 0
    else:
        assert abs(grid(rep)[6, 4] - frames / FPS) <= 1e-9


@pytest.mark.parametrize("bad", [(2.0, 1.0), (float("nan"), 1.0), (0.0, float("nan")), (0.0, float("inf"))])
def test_sc4_invalid_interval_is_an_error(bad):
    with pytest.raises(ValueError, match="intervalo"):
        one(_still(), [(0.0, 1.0), bad])


def test_sc4_off_court_in_far_half_is_clipped_then_rotated():
    # x = 12, y = 23 (fuera, al fondo lejano) -> celda de borde (19, 39) -> girada (0, 0); x = -1 -> (19, 0)
    rep = one(np.vstack([np.tile([12.0, 23.0], (10, 1)), np.tile([-1.0, 23.0], (20, 1))]))
    g = grid(rep)
    assert abs(g[0, 0] - 10 / FPS) <= 1e-9 and abs(g[0, 19] - 20 / FPS) <= 1e-9
    assert np.count_nonzero(g) == 2
    assert abs(rep["players"]["P1"]["map"]["zones_s"]["defense"] - 30 / FPS) <= 1e-9


def test_sc4_net_line_belongs_to_the_far_half():
    rep = one(np.tile([2.25, 10.0], (10, 1)))
    assert abs(grid(rep)[19, 15] - 10 / FPS) <= 1e-9  # ix = 4 -> 15, iy = 20 -> 19 (pegada a la red)


def test_sc4_irregular_t_and_missing_positions():
    t = np.array([0.0, 0.04, 0.08, 0.20, 0.24, 0.50, 0.54, 0.58])
    xy = _still(len(t))
    xy[4] = np.nan  # parte el recorrido en dos tramos
    sm = sm_of(t, {"P1": xy})
    rep = play_occupancy(sm, [(0.04, 0.24)]).to_dict()
    p = rep["players"]["P1"]
    occupied = player_occupancy(sm).to_dict()["players"]["P1"]["occupied_s"]
    assert rep["n_points"] == 1
    assert abs(p["inside_s"] + p["outside_s"] - occupied) <= 1e-9
    # fotogramas 1-3 (el 4 no tiene posición): punto medio en t real -> 0,04 + (0,02 + 0,06) + (0,06 + 0,02)
    assert abs(p["inside_s"] - (0.04 + 0.08 + 0.08)) <= 1e-9


# --------------------------------------------------------------------------------------------------------------
# SC5: con puntos automáticos, el mapa es el de los puntos emitidos
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", range(10))
def test_sc5_map_equals_truth_of_emitted_points(m):
    for rep_n in range(5):
        for source in AUTO_SOURCES:
            mt, _events, points = auto_points(m, rep_n, source)
            intervals = [(p.start, p.end) for p in points]
            assert len(intervals) >= 5, (rep_n, source)
            got = play_occupancy(smoothed_of(mt), intervals).to_dict()
            worst = deviation(got, truth_play(mt.t, mt.players_xy, intervals))
            assert worst <= TOL, (m, rep_n, source, worst)
