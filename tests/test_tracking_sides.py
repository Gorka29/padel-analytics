"""T-312: `review_sides`, el lado de cada compañero como suposición posterior al tracker.

Los de unidad usan trayectorias escritas a mano; los de escenario, los partidos de `side_scenarios`: con el tracker en
pocas semillas y, en las 20, sobre la verdad con ruido y nombres cambiados a propósito en las dudas. El criterio en
0–19 lo mide `scripts/experiments/sides_eval.py dev`."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from clothing_scenarios import CALIB, tracked
from player_scenarios import origin_frames
from side_scenarios import partner_heat, side_match

from padel.analytics.play_map import play_frames
from padel.tracking.clothing import ClothingDecision, side_changes
from padel.tracking.players import PlayerTrack, SideChange
from padel.tracking.sides import CONSTANTS, review_sides
from padel.types import PLAYER_IDS, TEAMS

FPS = 10.0
MIN_S = 2.0  # `side_change_min_s` de los tests
_HOME = {"P1": (2.5, 7.0), "P2": (7.5, 3.0), "P3": (2.5, 13.0), "P4": (7.5, 17.0)}


def still(seconds: float, fps: float = FPS):
    """Los cuatro quietos en su sitio: `(t, posiciones)`."""
    t = np.arange(round(seconds * fps)) / fps
    return t, {p: np.tile(np.array(_HOME[p]), (len(t), 1)) for p in PLAYER_IDS}


def between(t, a: float, b: float) -> np.ndarray:
    return (t >= a - 1e-9) & (t < b - 1e-9)


def cross(t, pos, a: float, b: float, team: str = "T1") -> None:
    """Los dos de `team` intercambian su posición lateral en `[a, b)`, a la vista y a distinta profundidad."""
    p, q = TEAMS[team]
    m = between(t, a, b)
    xp = pos[p][m, 0].copy()
    pos[p][m, 0], pos[q][m, 0] = pos[q][m, 0].copy(), xp


def rename(t, pos, a: float, b: float, team: str = "T1") -> None:
    """Los dos nombres de `team` cambiados en `[a, b)` (lo que haría el tracker al confundirlos)."""
    p, q = TEAMS[team]
    m = between(t, a, b)
    old = pos[p][m].copy()
    pos[p][m], pos[q][m] = pos[q][m].copy(), old


def gap(t, pos, pid: str, a: float, seconds: float = 1.0) -> None:
    pos[pid][between(t, a - seconds, a)] = np.nan


def as_track(t, pos, changes=()) -> PlayerTrack:
    bboxes = {}
    for p in PLAYER_IDS:
        xy = pos[p]
        bboxes[p] = np.c_[xy, xy + 1.0]
    return PlayerTrack(times=t, frames=np.arange(len(t)) + 100, positions={p: v.copy() for p, v in pos.items()},
                       side_changes=list(changes), bboxes=bboxes)


def frame(t, at: float) -> int:
    return int(np.searchsorted(t, at - 1e-9)) + 100


def assert_same(a: PlayerTrack, b: PlayerTrack) -> None:
    for p in PLAYER_IDS:
        assert np.array_equal(a.positions[p], b.positions[p], equal_nan=True), p
        assert np.array_equal(a.bboxes[p], b.bboxes[p], equal_nan=True), p
    assert a.side_changes == b.side_changes


def run(t, pos, **kw):
    track = as_track(t, pos)
    before = as_track(t, pos)
    out, decisions = review_sides(track, MIN_S, **kw)
    assert_same(track, before)  # la entrada no se muta
    return track, out, [d for d in decisions if d.team == "T1"], [d for d in decisions if d.team == "T2"]


def confused(a: float = 100.0, b: float | None = 160.0, seconds: float = 300.0):
    """Nombres de T1 cambiados desde una duda en `a` hasta otra en `b` (o hasta el final)."""
    t, truth = still(seconds)
    pos = {p: v.copy() for p, v in truth.items()}
    rename(t, pos, a, seconds if b is None else b)
    for at in (a, b):
        if at is not None:
            gap(t, pos, "P1", at)
    return t, truth, pos


def test_constants_are_the_frozen_ones():
    frozen = {"switch_s": 22.0, "doubt_tol_s": 14.0, "near_m": 0.5, "clear_min": 0.5, "max_seen": 2,
              "relearn_s": 75.0, "ref_s": 12.0}
    assert {k: CONSTANTS[k] for k in frozen} == frozen


def test_nothing_to_say_leaves_the_output_identical():
    t, pos = still(200.0)
    gap(t, pos, "P1", 80.0)
    track, out, t1, t2 = run(t, pos)
    assert_same(out, track)
    assert t1 == t2 == []


def test_swapped_names_between_two_doubts_are_put_back():
    t, truth, pos = confused()
    track, out, t1, t2 = run(t, pos)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("assumed", frame(t, 100.0), frame(t, 160.0))]
    assert t1[0].evidence_s == pytest.approx(59.0, abs=1.0) and t2 == []
    for p in PLAYER_IDS:
        seen = np.isfinite(pos["P1"][:, 0])
        np.testing.assert_array_equal(out.positions[p][seen], truth[p][seen])
        np.testing.assert_array_equal(out.bboxes[p][seen, :2], truth[p][seen])
    assert np.array_equal(out.positions["P3"], track.positions["P3"])


def test_swapped_names_from_a_doubt_to_the_end():
    t, truth, pos = confused(100.0, None)
    _, out, t1, _ = run(t, pos)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("assumed", frame(t, 100.0), None)]
    seen = between(t, 100.0, 300.0)
    np.testing.assert_array_equal(out.positions["P1"][seen], truth["P1"][seen])


@pytest.mark.parametrize(("a", "b"), [(100.0, 115.0), (100.0, 120.0)])
def test_a_short_stretch_is_left_alone(a, b):
    """Un tramo interior necesita ≥ `SWITCH_S` de evidencia neta."""
    t, _, pos = confused(a, b)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert t1 == []


def test_other_pair_is_decided_alone_and_never_swaps_rivals():
    t, truth, pos = confused()
    rename(t, pos, 200.0, 300.0, "T2")
    gap(t, pos, "P4", 200.0)
    _, out, t1, t2 = run(t, pos)
    assert [d.kind for d in t1] == [d.kind for d in t2] == ["assumed"]
    for p in PLAYER_IDS:
        ok = np.isfinite(out.positions[p][:, 0])  # el hueco cambia de nombre con la corrección
        np.testing.assert_array_equal(out.positions[p][ok], truth[p][ok])


def test_change_seen_until_the_end_is_real():
    t, pos = still(300.0)
    cross(t, pos, 150.0, 300.0)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("real", frame(t, 150.0), None)]


@pytest.mark.parametrize("b", [190.0, 200.0])
def test_long_play_seen_is_not_touched(b):
    t, pos = still(300.0)
    cross(t, pos, 150.0, b)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("play", frame(t, 150.0), frame(t, b))]


def test_doubt_only_at_the_start_is_a_play():
    t, pos = still(300.0)
    cross(t, pos, 150.0, 200.0)
    gap(t, pos, "P1", 150.0)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [d.kind for d in t1] == ["play"]


def test_change_before_the_end_of_a_video_with_doubt_only_at_the_end_is_seen():
    t, pos = still(300.0)
    cross(t, pos, 150.0, 200.0)
    gap(t, pos, "P2", 200.0)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [d.kind for d in t1] == ["play"]


def test_two_changes_seen_say_unknown():
    t, pos = still(400.0)
    cross(t, pos, 100.0, 140.0)
    cross(t, pos, 250.0, 290.0)
    rename(t, pos, 350.0, 400.0)  # ni siquiera un error claro se corrige
    gap(t, pos, "P1", 350.0)
    track, out, t1, t2 = run(t, pos)
    assert_same(out, track)
    assert [d.kind for d in t1] == ["unknown"] and t2 == []


def test_pair_without_sides_is_unknown():
    t, pos = still(300.0)
    for k, a in enumerate(np.arange(0.0, 300.0, 7.0)):
        if k % 2:
            cross(t, pos, a, a + 7.0)
    for at in (60.0, 120.0, 180.0):
        gap(t, pos, "P1", at)
    track, out, t1, t2 = run(t, pos)
    assert_same(out, track)
    assert [d.kind for d in t1] == ["unknown"] and t2 == []


def test_pair_never_seen_is_unknown():
    t, pos = still(100.0)
    pos["P1"][:] = np.nan
    pos["P2"][:] = np.nan
    track, out, t1, t2 = run(t, pos)
    assert_same(out, track)
    assert [d.kind for d in t1] == ["unknown"] and t2 == []


@pytest.mark.parametrize(("sep", "kind"), [(0.3, "assumed"), (0.8, "play")])
def test_partners_together_are_a_doubt_only_under_near_m(sep, kind):
    t, pos = still(300.0)
    rename(t, pos, 100.0, 160.0)
    for at in (100.0, 160.0):
        m = between(t, at - 0.5, at + 0.5)
        pos["P1"][m] = (5.0, 5.0)
        pos["P2"][m] = (5.0 + sep, 5.0)
    _, _, t1, _ = run(t, pos)
    assert [d.kind for d in t1] == [kind]


def test_manual_change_is_believed():
    t, pos = still(300.0)
    cross(t, pos, 150.0, 300.0)
    gap(t, pos, "P1", 150.0)  # sin indicarlo se toma por un error
    _, _, t1, _ = run(t, pos)
    assert [d.kind for d in t1] == ["assumed"]
    track, out, t1, t2 = run(t, pos, manual={"T1": [150.0]})
    assert_same(out, track)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("manual", frame(t, 150.0), None)] and t2 == []


@pytest.mark.parametrize("manual", [{"T1": [float("nan")]}, {"T1": [float("inf")]}, {"T1": [-1.0]},
                                    {"T2": [1000.0]}, {"T3": [1.0]}])
def test_manual_rejects_bad_instants(manual):
    t, pos = still(50.0)
    with pytest.raises(ValueError):
        review_sides(as_track(t, pos), MIN_S, manual=manual)


def _clothing(t, a: float, b: float, *, t1=True, after_gap=False) -> ClothingDecision:
    return ClothingDecision(frame(t, a), frame(t, a), frame(t, b) - 1, PLAYER_IDS, True, {"T1": t1, "T2": False},
                            "ok", after_gap)


@pytest.mark.parametrize(("a", "b", "blocked"), [(120.0, 130.0, True), (90.0, 101.0, True), (20.0, 90.0, False),
                                                 (170.0, 200.0, False)])
def test_what_clothing_secures_is_not_touched(a, b, blocked):
    """SC11: una corrección que toca un intervalo asegurado se descarta entera y se anota."""
    t, _, pos = confused()
    track, out, t1, _ = run(t, pos, clothing=[_clothing(t, a, b)])
    assert [d.kind for d in t1] == ["blocked" if blocked else "assumed"]
    if blocked:
        assert_same(out, track)
        assert (t1[0].cut_frame, t1[0].end_frame) == (frame(t, 100.0), frame(t, 160.0))


def test_clothing_that_does_not_secure_this_pair_does_not_block():
    t, _, pos = confused()
    _, _, t1, _ = run(t, pos, clothing=[_clothing(t, 120.0, 130.0, t1=False)])
    assert [d.kind for d in t1] == ["assumed"]


def test_clothing_reference_after_gap_counts_the_first_decision():
    t, _, pos = confused()
    first = _clothing(t, 110.0, 130.0, t1=False, after_gap=True)
    later = _clothing(t, 250.0, 260.0, after_gap=True)
    _, _, t1, _ = run(t, pos, clothing=[first, later])
    assert [d.kind for d in t1] == ["blocked"]
    _, _, t1, _ = run(t, pos, clothing=[first])  # sin ningún tramo asegurado no hay nada que proteger
    assert [d.kind for d in t1] == ["assumed"]


def test_side_changes_follow_the_corrected_history():
    """SC14: con correcciones, `side_changes` es el repaso de la historia corregida con la regla del tracker."""
    t, truth = still(300.0)
    for p, y in (("P1", 13.0), ("P2", 17.0), ("P3", 7.0), ("P4", 3.0)):
        truth[p][t >= 200.0, 1] = y
        truth[p][t >= 200.0, 0] = 10.0 - truth[p][t >= 200.0, 0]
    pos = {p: v.copy() for p, v in truth.items()}
    rename(t, pos, 100.0, 260.0)
    gap(t, pos, "P1", 100.0)
    gap(t, pos, "P1", 260.0)
    stale = [SideChange(0.0, 100, "T1", "far")]
    out, decisions = review_sides(as_track(t, pos, stale), MIN_S)
    assert [d.kind for d in decisions] == ["assumed"]
    want = side_changes(as_track(t, truth), [out.positions[p] for p in PLAYER_IDS], MIN_S)
    assert out.side_changes == want
    assert [(c.team, c.new_side) for c in out.side_changes] == [("T1", "far"), ("T2", "near")]
