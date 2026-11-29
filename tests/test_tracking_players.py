"""Tests del tracker de jugadores contra ground truth de `padel.sim` (T-002).

Criterio: 0 cambios de identidad, error medio < 5 cm sin ruido, cambio de lado ±1 s.
"""

import numpy as np
import pytest
from player_scenarios import (
    FPS,
    HOME,
    add_ankle_noise,
    detections,
    identity_report,
    max_speed,
    segment,
    times,
    wander,
)

from padel.court import NET_Y, CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players
from padel.types import PLAYER_IDS


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points())


def _assert_clean(rep, max_mean=0.05):
    assert rep["wrong"] == 0, rep
    assert rep["switches"] == 0, rep
    assert rep["far"] == 0, rep
    assert rep["mean_err"] < max_mean, rep


def test_identity_report_detects_swaps(cam, calib):
    """Control negativo del medidor: intercambiar dos identidades a mitad se detecta."""
    t = times(5.0)
    truth = wander(t, 0)
    track = track_players(calib, detections(cam, t, truth))
    p1, p2 = track.positions["P1"].copy(), track.positions["P2"].copy()
    track.positions["P1"][60:], track.positions["P2"][60:] = p2[60:], p1[60:]
    rep = identity_report(track, truth)
    assert rep["wrong"] == 2 * (len(t) - 60)
    assert rep["switches"] == 2


# ---------------------------------------------------------------- 4 jugadores moviéndose
@pytest.mark.parametrize("seed", range(5))
def test_four_players_moving(cam, calib, seed):
    t = times(20.0)
    truth = wander(t, seed)
    assert 2.0 < max_speed(truth) < 7.0  # movimiento realista (sprint de pádel: 6–7 m/s)
    track = track_players(calib, detections(cam, t, truth))
    rep = identity_report(track, truth)
    _assert_clean(rep, max_mean=1e-6)  # tobillos exactos y sin ruido: error nulo
    assert rep["tracked"] == 4 * len(t)
    assert track.side_changes == []


def test_four_players_moving_with_bbox_only(cam, calib):
    """Sin keypoints el punto de apoyo es la base del bbox: la identidad no se pierde, pero el
    error queda limitado por el sesgo de perspectiva medido en T-001 (ver T-007)."""
    t = times(20.0)
    truth = wander(t, 0)
    track = track_players(calib, detections(cam, t, truth, ankles=False))
    rep = identity_report(track, truth)
    assert rep["wrong"] == 0 and rep["switches"] == 0, rep
    assert rep["mean_err"] < 0.15, rep  # medido: 0,10 m (máx. 0,20 m)


@pytest.mark.parametrize("seed", range(3))
def test_four_players_moving_with_noise(cam, calib, seed):
    """2 px de ruido en los pies: en el fondo lejano 1 px son ~12 cm, pero no hay cambios de
    identidad. El error de posición es el del ruido, sin suavizar (eso es T-010)."""
    t = times(20.0)
    truth = wander(t, seed)
    frames = add_ankle_noise(detections(cam, t, truth), 2.0, seed)
    rep = identity_report(track_players(calib, frames), truth, far_m=1.0)
    assert rep["wrong"] == 0 and rep["switches"] == 0 and rep["far"] == 0, rep
    assert rep["mean_err"] < 0.15, rep  # medido: 0,10 m


# ---------------------------------------------------------------- cruces entre compañeros
@pytest.mark.parametrize("depth_gap", [1.0, 0.6])
def test_partners_cross(cam, calib, depth_gap):
    """Los dos compañeros de cada pareja se cruzan lateralmente (cambio de posición
    derecha/izquierda) a la vez, a ~3,5 m/s de pico."""
    n_hold, n_cross = round(1.0 * FPS), round(1.8 * FPS)
    t = times((2 * n_hold + n_cross) / FPS)
    truth = {}
    for a, b, y in (("P1", "P2", 6.0), ("P3", "P4", 14.0)):
        pa0, pb0 = (2.5, y - depth_gap / 2), (7.5, y + depth_gap / 2)
        pa1, pb1 = (7.5, y - depth_gap / 2), (2.5, y + depth_gap / 2)
        truth[a] = np.vstack([segment(pa0, pa0, n_hold), segment(pa0, pa1, n_cross), segment(pa1, pa1, n_hold)])
        truth[b] = np.vstack([segment(pb0, pb0, n_hold), segment(pb0, pb1, n_cross), segment(pb1, pb1, n_hold)])
    track = track_players(calib, detections(cam, t, truth))
    _assert_clean(identity_report(track, truth), max_mean=1e-6)
    # al final cada uno está en el lado contrario al del principio
    assert track.positions["P1"][-1][0] > 7 and track.positions["P2"][-1][0] < 3


# ---------------------------------------------------------------- 1 s sin detección
@pytest.mark.parametrize("pid", PLAYER_IDS)
def test_player_missing_one_second(cam, calib, pid):
    t = times(12.0)
    truth = wander(t, 3)
    gap = slice(round(5 * FPS), round(6 * FPS))
    observed = {p: v.copy() for p, v in truth.items()}
    observed[pid][gap] = np.nan
    track = track_players(calib, detections(cam, t, observed))
    rep = identity_report(track, truth)
    _assert_clean(rep, max_mean=1e-6)
    assert np.isnan(track.positions[pid][gap]).all()
    # se recupera en el primer fotograma tras el hueco
    assert not np.isnan(track.positions[pid][gap.stop]).any()
    assert rep["tracked"] == 4 * len(t) - (gap.stop - gap.start)


def test_two_partners_missing_while_crossing(cam, calib):
    """Caso duro: los dos compañeros desaparecen 1 s justo durante un cruce lateral."""
    n_hold, n_cross = round(1.0 * FPS), round(1.8 * FPS)
    t = times((2 * n_hold + n_cross) / FPS)
    truth = wander(t, 1)
    truth["P1"] = np.vstack([segment((2.5, 6), (2.5, 6), n_hold), segment((2.5, 6), (7.5, 6.8), n_cross),
                             segment((7.5, 6.8), (7.5, 6.8), n_hold)])
    truth["P2"] = np.vstack([segment((7.5, 7), (7.5, 7), n_hold), segment((7.5, 7), (2.5, 6.2), n_cross),
                             segment((2.5, 6.2), (2.5, 6.2), n_hold)])
    observed = {p: v.copy() for p, v in truth.items()}
    gap = slice(n_hold + 12, n_hold + 12 + round(FPS))
    observed["P1"][gap] = np.nan
    observed["P2"][gap] = np.nan
    track = track_players(calib, detections(cam, t, observed))
    _assert_clean(identity_report(track, truth), max_mean=1e-6)


# ---------------------------------------------------------------- público fuera de pista
def test_people_outside_court_are_ignored(cam, calib):
    t = times(15.0)
    truth = wander(t, 2)
    extra = [(-2.0, 5.0), (12.0, 15.0), (-1.5, 10.5), (11.3, 2.0), (5.0, 21.5)]
    track = track_players(calib, detections(cam, t, truth, extra_people=extra))
    rep = identity_report(track, truth)
    _assert_clean(rep, max_mean=1e-6)
    assert rep["tracked"] == 4 * len(t)


def test_people_outside_court_while_player_missing(cam, calib):
    """Un jugador desaparece 1 s junto a la pared y hay público cerca: no se lo queda el público."""
    t = times(10.0)
    truth = wander(t, 4)
    observed = {p: v.copy() for p, v in truth.items()}
    gap = slice(round(4 * FPS), round(5 * FPS))
    observed["P2"][gap] = np.nan
    _, y = truth["P2"][gap.start]
    extra = [(11.6, y), (-1.6, 12.0)]
    track = track_players(calib, detections(cam, t, observed, extra_people=extra))
    _assert_clean(identity_report(track, truth), max_mean=1e-6)
    assert np.isnan(track.positions["P2"][gap]).all()


# ---------------------------------------------------------------- cambio de lado
def _side_change_scenario(t_change: float, walk_s: float = 6.0, after_s: float = 10.0):
    """Juego normal, luego ambas parejas cambian de lado rodeando la red (T1 por la izquierda,
    T2 por la derecha) y siguen jugando en la otra mitad."""
    before = times(t_change)
    play0 = wander(before, 5)
    n_walk = round(walk_s * FPS)
    n_after = round(after_s * FPS)
    after = times(after_s)
    play1 = wander(after, 6)
    swap = {"P1": "P3", "P2": "P4", "P3": "P1", "P4": "P2"}  # nueva posición base
    truth, cross_t = {}, {}
    for pid in PLAYER_IDS:
        start = play0[pid][-1]
        lane = 0.6 if pid in ("P1", "P2") else 9.4
        lane += 0.0 if pid in ("P1", "P3") else (0.5 if lane < 5 else -0.5)
        target = play1[swap[pid]][0]
        third = n_walk // 3
        path = np.vstack([
            segment(start, (lane, start[1]), third),
            segment((lane, start[1]), (lane, target[1]), third),
            segment((lane, target[1]), target, n_walk - 2 * third),
        ])
        truth[pid] = np.vstack([play0[pid], path, play1[swap[pid]]])
    t = times(len(truth["P1"]) / FPS)
    for team, (a, b) in (("T1", ("P1", "P2")), ("T2", ("P3", "P4"))):
        # instante real: cuando el último de los dos pasa la red
        ks = [int(np.argmax((truth[p][:, 1] > NET_Y) if team == "T1" else (truth[p][:, 1] < NET_Y)))
              for p in (a, b)]
        cross_t[team] = max(ks) / FPS
    assert len(t) == len(before) + n_walk + n_after
    return t, truth, cross_t


def test_both_teams_change_sides(cam, calib):
    t, truth, cross_t = _side_change_scenario(8.0)
    track = track_players(calib, detections(cam, t, truth))
    _assert_clean(identity_report(track, truth), max_mean=1e-6)
    changes = {c.team: c for c in track.side_changes}
    assert set(changes) == {"T1", "T2"}
    assert changes["T1"].new_side == "far" and changes["T2"].new_side == "near"
    for team in ("T1", "T2"):
        assert abs(changes[team].t - cross_t[team]) <= 1.0, (team, changes[team].t, cross_t[team])


def test_side_change_not_reported_for_short_visit(cam, calib):
    """Un jugador que pasa un momento al otro lado (o la pareja menos de 5 s) no es un cambio."""
    t = times(12.0)
    truth = wander(t, 7)
    k0, k1 = round(4 * FPS), round(6 * FPS)
    for pid in ("P1", "P2"):
        x = truth[pid][k0:k1, 0]
        truth[pid][k0:k1] = np.c_[x, segment((0, 6.5), (0, 11.5), k1 - k0)[:, 1]]
    track = track_players(calib, detections(cam, t, truth))
    assert track.side_changes == []


def test_home_positions_are_realistic():
    for pid, (x, y) in HOME.items():
        assert 0 < x < 10 and (y < NET_Y) == (pid in ("P1", "P2"))
