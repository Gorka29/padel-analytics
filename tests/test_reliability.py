"""T-308: fiabilidad del informe de jugadores (SC6–SC8 y SC10 del diseño).

SC6–SC8 van sobre los partidos 0–9 con posiciones de la verdad manipuladas (`clear_report_scenarios`); SC10, sobre
posiciones puestas a mano.
"""

from __future__ import annotations

import numpy as np
import pytest
from clear_report_scenarios import (
    LOST_HOWS,
    MATCHES,
    PIDS,
    SWAP_PLACES,
    lost,
    lost_player,
    scene,
    scope_intervals,
    swapped,
)
from play_scenarios import sm_of

from padel.analytics.play_map import play_frames
from padel.analytics.reliability import params, reliability
from padel.types import partner_of

SOURCES = ("marks", "rallies", "serves")


def scopes(m: int, sm) -> dict:
    """Los cuatro ámbitos: partido entero y juego con marcas, `rallies` y `serves`."""
    out = {}
    for source, intervals in scope_intervals(m).items():
        rel = reliability(sm, play_frames(sm.times, intervals))
        out["match"], out[source] = rel.match, rel.play
    return out


def flagged(block) -> set[str]:
    """Jugadores marcados: los que pasan el límite y sus compañeros."""
    low = {p for p, s in block.players.items() if s.low}
    return low | {partner_of(p) for p in low}


def test_the_limits_are_the_ones_of_the_design():
    assert params() == {"mixed_run_s": 5.0, "mixed_pct": 5.0, "no_position_pct": 20.0}


@pytest.mark.parametrize("m", MATCHES)
def test_sc6_untouched_matches_have_no_warnings(m):
    for name, block in scopes(m, scene(m)[1]).items():
        assert not block.mixed and block.mixed_s == 0.0, name
        assert not any(s.low for s in block.players.values()), name


@pytest.mark.parametrize("where", SWAP_PLACES)
@pytest.mark.parametrize("m", MATCHES)
def test_sc7_swapped_identities_are_mixed_teams(m, where):
    for name, block in scopes(m, swapped(m, where)).items():
        assert block.mixed, name
        assert block.mixed_pct > 5.0 and flagged(block) == set()


@pytest.mark.parametrize("how", LOST_HOWS)
@pytest.mark.parametrize("m", MATCHES)
def test_sc8_a_player_without_position_marks_him_and_his_partner_only(m, how):
    gone = lost_player(m)
    for name, block in scopes(m, lost(m, how)).items():
        assert {p for p, s in block.players.items() if s.low} == {gone}, name
        assert flagged(block) == {gone, partner_of(gone)}
        assert not block.mixed, name


# --------------------------------------------------------------------------------------------------------------
# SC10: a mano
# --------------------------------------------------------------------------------------------------------------

HOME = {"P1": (2.0, 3.0), "P2": (8.0, 3.0), "P3": (2.0, 17.0), "P4": (8.0, 17.0)}
N = 2500  # 100 s a 25 fps


def still() -> dict[str, np.ndarray]:
    return {p: np.tile(np.array(xy), (N, 1)) for p, xy in HOME.items()}


def put(players, pid, a, b, where) -> None:
    players[pid][a:b] = HOME[where]


def mix(players, a: int, b: int) -> None:
    """P2 y P3 intercambian su sitio: en cada mitad queda uno de cada pareja."""
    put(players, "P2", a, b, "P3")
    put(players, "P3", a, b, "P2")


def measured(players, mask=None):
    return reliability(sm_of(np.arange(N) / 25.0, players), mask)


@pytest.mark.parametrize(("frames", "seconds"), [(124, 0.0), (125, 5.0)])
def test_sc10_only_runs_of_5_s_or_more_count(frames, seconds):
    players = still()
    mix(players, 100, 100 + frames)
    assert measured(players).match.mixed_s == pytest.approx(seconds, abs=1e-9)


def test_sc10_a_gap_without_the_four_does_not_cut_the_run():
    players = still()
    mix(players, 100, 162)
    players["P1"][162:400] = np.nan
    mix(players, 400, 463)  # 62 + 63 fotogramas = 5 s
    block = measured(players).match
    assert block.mixed_s == pytest.approx(5.0, abs=1e-9)
    assert block.checked_s == pytest.approx((N - 238) / 25.0, abs=1e-9)


def test_sc10_a_normal_frame_does_cut_the_run():
    players = still()
    mix(players, 100, 162)
    mix(players, 163, 226)
    assert measured(players).match.mixed_s == 0.0


def test_sc10_three_against_one_does_not_count():
    players = still()
    put(players, "P2", 0, N, "P3")  # P1 solo en la mitad cercana: 1-3
    block = measured(players).match
    assert block.mixed_s == 0.0 and block.checked_s == pytest.approx(100.0)


def test_sc10_the_two_whole_teams_swapped_do_not_count():
    players = still()
    for a, b in (("P1", "P3"), ("P2", "P4")):
        put(players, a, 0, N, b)
        put(players, b, 0, N, a)
    assert measured(players).match.mixed_s == 0.0


@pytest.mark.parametrize(("frames", "warns"), [(125, False), (126, True)])
def test_sc10_exactly_5_percent_of_mix_does_not_warn(frames, warns):
    players = still()
    mix(players, 100, 100 + frames)
    block = measured(players).match
    assert block.mixed_pct == pytest.approx(100.0 * frames / N)
    assert block.mixed is warns


@pytest.mark.parametrize(("frames", "warns"), [(500, False), (501, True)])
def test_sc10_exactly_20_percent_without_position_does_not_warn(frames, warns):
    players = still()
    players["P4"][100 : 100 + frames] = np.nan
    s = measured(players).match.players["P4"]
    assert s.no_position_pct == pytest.approx(100.0 * frames / N)
    assert s.no_position_s == pytest.approx(frames / 25.0)
    assert s.low is warns


def test_the_warning_of_each_scope_only_looks_at_its_own_time():
    players = still()
    mix(players, 0, 750)  # mezcla en la pausa
    players["P1"][750:1500] = np.nan  # y P1 perdido también en la pausa
    mask = np.zeros(N, bool)
    mask[1500:] = True
    rel = measured(players, mask)
    assert rel.match.mixed and rel.match.players["P1"].low
    assert not rel.play.mixed and not rel.play.players["P1"].low
    assert rel.play.total_s == pytest.approx(40.0) and rel.play.checked_s == pytest.approx(40.0)
    assert measured(players).play is None and measured(players, np.zeros(N, bool)).play is None


def test_a_player_never_seen_leaves_nothing_to_check():
    players = still()
    players["P3"][:] = np.nan
    block = measured(players).match
    assert block.checked_s == 0.0 and block.mixed_pct is None and not block.mixed
    assert {p for p, s in block.players.items() if s.low} == {"P3"}
    assert set(block.players) == set(PIDS)
