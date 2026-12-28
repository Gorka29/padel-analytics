"""T-308: los módulos de estadística con máscara de juego (SC1, SC2, SC2b, SC3, SC3b y SC17 del diseño).

Oráculo: `clear_report_scenarios` (bucles por fotograma que no importan los módulos que prueban, salvo `speed_profile`
en la integral de la distancia) y `play_scenarios` para las zonas.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from clear_report_scenarios import (
    FPS,
    MATCHES,
    PAIRS,
    STATES,
    distance_parts,
    distance_play,
    scene,
    truth_separation,
    truth_states,
)
from play_scenarios import PIDS, truth_player
from report_scenarios import smoothed_of
from serve_detect_scenarios import match

from padel.analytics.movement import player_movement, speed_profile
from padel.analytics.pairs import partner_stats
from padel.analytics.play_map import play_frames, play_occupancy
from padel.analytics.positioning import pair_positioning
from padel.tracking.smoothing import SmoothedTrack

TOL = 1e-6


def _zone_gap(mt, sm, playing, intervals) -> float:
    """Mayor diferencia en s entre las zonas del mapa de juego y las de la verdad."""
    play = play_occupancy(sm, intervals).players
    gaps = []
    for pid in PIDS:
        want = truth_player(mt.players_xy[pid], playing.tolist())
        got = play[pid].map.zones_s
        gaps += [abs(got[z] - want["zones"][z]) for z in got]
    return max(gaps)


def _sc1_gap(mt, sm, playing, intervals, mask) -> tuple[float, float]:
    """`(s de zonas y estados, m de separación)`: mayor diferencia con la verdad de `playing`."""
    seconds = [_zone_gap(mt, sm, playing, intervals)]
    metres = []
    pos, pa = pair_positioning(sm, mask=mask).teams, partner_stats(sm, mask=mask).teams
    for tid, (a, b) in PAIRS.items():
        want = truth_states(mt.players_xy[a], mt.players_xy[b], playing)
        seconds += [abs(pos[tid].time_s[s] - want["time_s"][s]) for s in STATES]
        seconds.append(abs(pos[tid].no_data_s - want["no_data_s"]))
        metres.append(abs(pa[tid].separation.mean_m - truth_separation(mt.players_xy[a], mt.players_xy[b], playing)))
    return max(seconds), max(metres)


def test_play_frames_is_the_mask_of_t305():
    _, sm, marks, playing = scene(0)
    assert np.array_equal(play_frames(sm.times, marks), playing)
    assert not play_frames(sm.times, ()).any()
    with pytest.raises(ValueError, match="intervalo"):
        play_frames(sm.times, [(2.0, 1.0)])


@pytest.mark.parametrize("m", MATCHES)
def test_sc1_zones_states_and_separation_of_play(m):
    mt, sm, marks, playing = scene(m)
    seconds, metres = _sc1_gap(mt, sm, playing, marks, play_frames(sm.times, marks))
    assert seconds <= TOL and metres <= TOL


@pytest.mark.parametrize("m", MATCHES)
def test_sc2_distance_of_play_is_the_t011_integral(m):
    _, sm, marks, _playing = scene(m)
    mask = play_frames(sm.times, marks)
    whole = player_movement(sm).players
    play = player_movement(sm, mask=mask).players
    out = player_movement(sm, mask=~mask).players
    for pid in PIDS:
        integral, _, seconds = distance_play(m, pid)
        assert abs(play[pid].distance_m + out[pid].distance_m - whole[pid].distance_m) <= TOL
        assert abs(play[pid].time_s + out[pid].time_s - whole[pid].time_s) <= TOL
        assert abs(play[pid].distance_m - integral) <= TOL
        assert abs(play[pid].time_s - seconds) <= TOL
        assert abs(play[pid].mean_speed - integral / seconds) <= TOL


@pytest.mark.parametrize("m", MATCHES)
def test_sc2b_distance_of_play_within_5_percent_of_the_truth(m):
    _, sm, marks, _ = scene(m)
    play = player_movement(sm, mask=play_frames(sm.times, marks)).players
    for pid in PIDS:
        truth = distance_play(m, pid)[1]
        assert abs(play[pid].distance_m / truth - 1.0) <= 0.05, pid


@pytest.mark.parametrize("m", MATCHES)
def test_sc3_max_transitions_and_positions_of_the_pause(m):
    mt, sm, marks, playing = scene(m)
    mask = play_frames(sm.times, marks)
    mv = player_movement(sm, mask=mask).players
    for pid in PIDS:
        speed, _, sample = speed_profile(sm, pid)
        assert mv[pid].max_speed == speed[sample & playing].max()
        assert mv[pid].p95_speed == np.percentile(speed[sample & playing], 95)
        assert mv[pid].n_speed_samples == int((sample & playing).sum())
    pos = pair_positioning(sm, mask=mask)
    for tid, (a, b) in PAIRS.items():
        want = truth_states(mt.players_xy[a], mt.players_xy[b], playing)["transitions"]
        got = [(t.frame, t.from_state, t.to_state) for t in pos.teams[tid].transitions]
        assert got == want
        for frame, *_ in got:  # el estado anterior es del mismo punto
            start = next(a for a, b in marks if a <= mt.t[frame] <= b)
            assert mt.t[frame] > start

    # el mismo partido con otras posiciones en la pausa: nada de pareja cambia
    rng = np.random.default_rng([308, m])
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    for p in PIDS:
        where = np.flatnonzero(~playing & np.isfinite(players[p]).all(axis=1))
        players[p][where] = rng.uniform((0.0, 0.0), (10.0, 20.0), (len(where), 2))
    other = SmoothedTrack(times=sm.times, frames=sm.frames, positions=players, interpolated=sm.interpolated,
                          segments=sm.segments, noise_px=sm.noise_px)
    assert pair_positioning(other, mask=mask).to_dict() == pos.to_dict()
    assert partner_stats(other, mask=mask).to_dict() == partner_stats(sm, mask=mask).to_dict()


@pytest.mark.parametrize("m", MATCHES)
def test_sc3b_without_removing_the_pauses_everything_fails(m):
    """Control: un intervalo que cubre el vídeo frente a la verdad del juego (SC1, SC2 y SC2b fallan)."""
    mt, sm, _marks, playing = scene(m)
    whole = [(float(mt.t[0]), float(mt.t[-1]))]
    mask = play_frames(sm.times, whole)
    seconds, metres = _sc1_gap(mt, sm, playing, whole, mask)
    assert seconds > TOL and metres > TOL
    mv = player_movement(sm, mask=mask).players
    for pid in PIDS:
        integral, truth, _ = distance_play(m, pid)
        assert abs(mv[pid].distance_m - integral) > TOL
        assert abs(mv[pid].distance_m / truth - 1.0) > 0.05
        assert distance_parts(m)[pid]["integral"].sum() == pytest.approx(mv[pid].distance_m, abs=TOL)


def test_empty_mask_has_no_data():
    _, sm, _, _ = scene(0)
    none = np.zeros(len(sm.times), bool)
    for s in player_movement(sm, mask=none).players.values():
        assert (s.distance_m, s.time_s, s.mean_speed, s.max_speed, s.p95_speed) == (0.0, 0.0, None, None, None)
        assert (s.n_speed_samples, s.n_segments, s.n_interpolated) == (0, 0, 0)
    for t in pair_positioning(sm, mask=none).teams.values():
        assert t.total_s == 0.0 and set(t.pct.values()) == {None} and t.transitions == ()
    for t in partner_stats(sm, mask=none).teams.values():
        assert t.separation.mean_m is None and t.area_m2 == 0.0 and t.n_points == 0


@pytest.mark.parametrize("fn", [player_movement, partner_stats, pair_positioning])
def test_a_mask_of_another_shape_or_type_is_an_error(fn):
    _, sm, _, _ = scene(0)
    for bad in (np.zeros(len(sm.times) - 1, bool), np.zeros(len(sm.times))):
        with pytest.raises(ValueError, match="mask"):
            fn(sm, mask=bad)


def _close(a, b, where="") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _close(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{where}/{i}")
    elif isinstance(a, float):
        assert b == pytest.approx(a, abs=1e-9), where
    else:
        assert a == b, where


def test_sc17_without_mask_the_output_is_todays():
    """La referencia (`tests/data/t308_mask_none.json`) se generó con el código de `origin/main` (aed7e93)."""
    want = json.loads((Path(__file__).parent / "data" / "t308_mask_none.json").read_text(encoding="utf-8"))
    sm = smoothed_of(match(0, FPS))
    got = {
        "movement": {p: asdict(s) for p, s in player_movement(sm, mask=None).players.items()},
        "partners": partner_stats(sm, mask=None).to_dict(),
        "positioning": pair_positioning(sm, mask=None).to_dict(),
    }
    _close(want, json.loads(json.dumps(got)))
