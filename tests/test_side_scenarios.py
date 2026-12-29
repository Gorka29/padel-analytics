"""T-312: el generador de partidos con lados estables cumple lo que promete, y prueba el fallo en `main` (SC1)."""

from __future__ import annotations

import functools
import itertools

import numpy as np
import pytest
from clothing_scenarios import CALIB, tracked
from player_scenarios import origin_frames
from side_scenarios import (
    CHANGE_PAUSES,
    DOUBT_PAUSES,
    KINDS,
    MAX_SPEED,
    N_POINTS,
    PARTNER_SEP_M,
    RIVAL_SEP_M,
    partner_heat,
    rival_frames,
    side_match,
)

from padel.analytics.play_map import play_frames
from padel.types import PLAYER_IDS, TEAMS


@functools.cache
def match(seed: int, kind: str, fps: float = 30.0):
    return side_match(seed, kind, fps)


def _own_left(m, pid: str) -> np.ndarray:
    """¿Está `pid` a la izquierda de su mitad, fotograma a fotograma?"""
    xy = m.truth[pid]
    return np.where(xy[:, 1] < 10, xy[:, 0] < 5, xy[:, 0] > 5)


@pytest.mark.parametrize("kind", KINDS)
def test_match_shape_speed_and_separation(kind):
    m = match(3, kind)
    assert len(m.points) == N_POINTS
    durations = [b - a for a, b in m.points]
    pauses = [m.points[i + 1][0] - m.points[i][1] for i in range(N_POINTS - 1)]
    assert all(10.0 <= d <= 20.0 for d in durations) and all(10.0 <= p <= 20.0 for p in pauses)
    for v in m.truth.values():
        assert np.linalg.norm(np.diff(v, axis=0), axis=1).max() * 30.0 <= MAX_SPEED
    close = {team: np.zeros(len(m.t), bool) for team in TEAMS}
    for team, a, b in m.close:
        close[team] |= (m.t >= a) & (m.t <= b)
    for i, a in enumerate(PLAYER_IDS):
        for j in range(i + 1, 4):
            d = np.linalg.norm(m.observed[a] - m.observed[PLAYER_IDS[j]], axis=1)
            if i // 2 == j // 2:
                assert np.nanmin(np.where(close["T1" if i < 2 else "T2"], np.nan, d)) >= PARTNER_SEP_M
            else:
                assert np.nanmin(d) >= RIVAL_SEP_M


@pytest.mark.parametrize("seed", [0, 7])
def test_sides_are_kept_between_80_and_95_percent_of_play(seed):
    m = match(seed, "b")
    play = play_frames(m.t, m.points)
    for pid in PLAYER_IDS:
        natural = bool(_own_left(m, pid)[0])
        assert 0.80 <= (_own_left(m, pid) == natural)[play].mean() <= 0.95
    assert m.doubts == [] and m.changes == {"T1": [], "T2": []}


@pytest.mark.parametrize("seed", [0, 7])
def test_change_of_halves_every_six_points(seed):
    m = match(seed, "b")
    for i, (a, b) in enumerate(m.points):
        near = bool(m.truth["P1"][(m.t >= a) & (m.t <= b), 1].mean() < 10)
        assert near == (sum(k < i for k in CHANGE_PAUSES) % 2 == 0)


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_four_doubts_per_pair_with_four_points_left(seed):
    m = match(seed, "a")
    pause_of = [(m.points[k][1], m.points[k + 1][0]) for k in range(N_POINTS - 1)]
    for team in TEAMS:
        found = [next(k for k, (p, q) in enumerate(pause_of) if p <= a and b <= q)
                 for t, _, a, b in m.doubts if t == team]
        assert len(found) == len(set(found)) == 4
        assert max(found) < DOUBT_PAUSES and set(found) & set(CHANGE_PAUSES)


def test_b_is_the_same_match_without_doubts():
    a, b = match(3, "a"), match(3, "b")
    assert a.points == b.points
    play = play_frames(a.t, a.points)
    for pid in PLAYER_IDS:
        assert np.array_equal(a.truth[pid][play], b.truth[pid][play])


@pytest.mark.parametrize("kind", ["a", "d2", "e_fast"])
def test_fps_only_changes_the_sampling(kind):
    slow, fast = match(1, kind, 15.0), match(1, kind)
    for pid in PLAYER_IDS:
        np.testing.assert_allclose(slow.observed[pid], fast.observed[pid][::2][:len(slow.t)], atol=1e-9)


@pytest.mark.parametrize(("kind", "lo", "hi"), [("e_fast", 4.0, 10.0), ("e_slow", 15.0, 30.0)])
def test_unsided_pair_changes_at_its_rhythm(kind, lo, hi):
    m = match(2, kind)
    gaps = np.diff(m.changes["T1"])
    assert len(gaps) > 10 and gaps.min() >= lo - 1e-9 and gaps.max() <= hi + 1e-9
    assert m.changes["T2"] == []
    play = play_frames(m.t, m.points)
    assert 0.3 <= _own_left(m, "P1")[play].mean() <= 0.7


def test_real_change_hides_one_player_only_in_d2():
    seen, hidden = match(4, "d1"), match(4, "d2")
    assert not seen.doubts and all(len(v) == 1 for v in seen.changes.values())
    assert not any(np.isnan(v).any() for v in seen.observed.values())
    assert hidden.changes == seen.changes and hidden.manual == hidden.changes
    for team, pids in TEAMS.items():
        t_change = hidden.changes[team][0]
        k = int(np.searchsorted(hidden.t, t_change))
        assert sum(np.isnan(hidden.observed[p][k, 0]) for p in pids) == 1


@pytest.mark.parametrize("kind", ["c", "c_doubt"])
def test_plays_swap_two_whole_points_in_sight(kind):
    m = match(5, kind)
    for pids in TEAMS.values():
        swapped = np.ones(len(m.t), bool)
        for pid in pids:
            natural = bool(_own_left(m, pid)[0])
            swapped &= _own_left(m, pid) != natural
        whole = [bool(swapped[(m.t >= a + 3.0) & (m.t <= b - 3.0)].mean() > 0.95) for a, b in m.points]
        assert any(x and y for x, y in itertools.pairwise(whole))
    missing = sum(int(np.isnan(v).any()) for v in m.observed.values())
    assert missing == (0 if kind == "c" else 2) and m.changes == {"T1": [], "T2": []}


@pytest.mark.parametrize("seed", [0, 1])
def test_sc1_main_confuses_partners(seed):
    """SC1 en dos semillas (las 20 las mide `sides_eval.py dev`): en `main` algún nombre tiene ≥ 20 % de calor del
    compañero y los rivales no se mezclan."""
    m = match(seed, "a")
    frames, track, _ = tracked(m.t, m.observed, seed, 0.0)
    origin = origin_frames(track, frames)
    assert max(partner_heat(track, origin, m.points, CALIB).values()) >= 0.20
    assert rival_frames(origin) == 0
