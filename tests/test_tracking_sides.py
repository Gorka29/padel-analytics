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
from side_scenarios import burst_losses, partner_heat, side_match
from side_start_scenarios import force

from padel.analytics.play_map import play_frames
from padel.tracking.clothing import ClothingDecision, side_changes
from padel.tracking.players import PlayerTrack, SideChange
from padel.tracking.sides import CONSTANTS, _doubts, _evidence, review_sides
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


def both_gone(t, pos, a: float, seconds: float = 1.5) -> None:
    """Los dos de T1 sin ver en `[a − seconds, a)`."""
    for pid in TEAMS["T1"]:
        gap(t, pos, pid, a, seconds)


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
              "relearn_s": 75.0, "ref_s": 12.0, "jump_m": 1.0, "cross_mps": 6.0, "cross_slack_m": 0.5}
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
    """Un cambio real con los dos sin verse se toma por un error; indicado a mano, no se corrige."""
    t, pos = still(300.0)
    cross(t, pos, 150.0, 300.0)
    both_gone(t, pos, 150.0)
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


# ------------------------------------------------- qué es una duda, el orden de los cortes y la evidencia entre ellos


def _ordered(decisions) -> bool:
    return all(d.end_frame is None or d.end_frame > d.cut_frame for d in decisions)


def test_each_cut_is_after_the_previous_one():
    t, pos = still(300.0)
    rename(t, pos, 100.0, 113.0)
    rename(t, pos, 116.0, 129.0)
    gap(t, pos, "P1", 113.0, 0.5)
    gap(t, pos, "P1", 116.0, 0.5)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)  # entre los dos cortes los nombres están bien: no se corrige
    assert t1 and _ordered(t1) and not [d for d in t1 if d.kind == "assumed"]


def test_every_cut_is_before_its_end_on_random_trajectories():
    seen = 0
    for seed in range(300):
        rng = np.random.default_rng((seed, 312))
        t, pos = still(300.0)
        for _ in range(int(rng.integers(2, 7))):
            a = float(rng.integers(20, 270))
            rename(t, pos, a, a + float(rng.integers(5, 45)))
        for _ in range(int(rng.integers(1, 9))):
            at = float(rng.integers(20, 290))
            if rng.random() < 0.5:
                both_gone(t, pos, at)
            else:
                gap(t, pos, "P1", at, 0.5)
        _, decisions = review_sides(as_track(t, pos), MIN_S)
        assert _ordered(decisions), seed
        seen += sum(d.end_frame is not None for d in decisions)
    assert seen > 50  # la comprobación tiene algo que mirar


def test_one_missing_with_the_other_in_place_is_not_a_doubt():
    t, pos = still(300.0)
    cross(t, pos, 150.0, 300.0)
    gap(t, pos, "P1", 145.0)  # 5 s antes del cambio visto, con P2 quieto y lejos
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [(d.kind, d.cut_frame) for d in t1] == [("real", frame(t, 150.0))]


def test_both_missing_and_back_swapped_is_put_back():
    t, truth = still(300.0)
    pos = {p: v.copy() for p, v in truth.items()}
    rename(t, pos, 100.0, 300.0)
    both_gone(t, pos, 100.0)
    _, out, t1, _ = run(t, pos)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("assumed", frame(t, 100.0), None)]
    seen = between(t, 100.0, 300.0)
    np.testing.assert_array_equal(out.positions["P1"][seen], truth["P1"][seen])


@pytest.mark.parametrize(("seconds", "doubt"), [(0.5, False), (1.5, True)])
def test_both_missing_is_a_doubt_only_if_there_was_time_to_cross(seconds, doubt):
    """A 6,4 m y cada uno de vuelta en su sitio: en 0,6 s no se llegan a cruzar; en 1,6 s sí."""
    t, pos = still(100.0)
    both_gone(t, pos, 50.0, seconds)
    found = _doubts(t, pos["P1"], pos["P2"])
    assert found == ([frame(t, 50.0) - 100] if doubt else [])


def test_the_other_name_showing_up_where_one_was_lost_is_a_doubt():
    t, pos = still(100.0)
    gap(t, pos, "P1", 50.0, 0.5)
    assert _doubts(t, pos["P1"], pos["P2"]) == []
    pos["P2"][between(t, 49.5, 50.0)] = pos["P1"][0] + (0.9, 0.0)  # a 0,9 m de donde se perdió
    assert frame(t, 50.0) - 100 in _doubts(t, pos["P1"], pos["P2"])


def test_a_bad_stretch_is_not_moved_to_doubts_that_undo_more_than_they_fix():
    """24 s mal y las dos dudas a 13 s: entre los cortes hay más segundos buenos que malos."""
    t, pos = still(300.0)
    rename(t, pos, 100.0, 124.0)
    both_gone(t, pos, 87.0)
    both_gone(t, pos, 137.0)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [("play", frame(t, 87.0), frame(t, 137.0))]


def test_one_noisy_frame_together_is_not_a_doubt():
    """La separación se promedia en `NEAR_SMOOTH_S`: un fotograma suelto con uno encima del otro no es duda. Sólo se
    prueba a 30 fps: por debajo de 12 fps no se promedia y ese fotograma sí cuenta."""
    t, pos = still(300.0, 30.0)
    cross(t, pos, 150.0, 300.0)
    k = int(np.searchsorted(t, 145.0))
    pos["P1"][k] = pos["P2"][k]
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert [d.kind for d in t1] == ["real"]


def test_a_new_side_seen_for_long_is_learned_and_errors_after_it_are_fixed():
    """Cambio real a la vista a los 100 s y, desde una duda en 200 s, los nombres cambiados: el lado nuevo se aprende
    aunque su tramo (≥ `RELEARN_S`) no llegue al final, y contra él se ve el error."""
    t, truth = still(300.0)
    cross(t, truth, 100.0, 300.0)
    pos = {p: v.copy() for p, v in truth.items()}
    rename(t, pos, 200.0, 300.0)
    gap(t, pos, "P1", 200.0)
    _, out, t1, _ = run(t, pos)
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == [
        ("real", frame(t, 100.0), frame(t, 200.0)), ("assumed", frame(t, 200.0), None)]
    seen = between(t, 200.0, 300.0)
    np.testing.assert_array_equal(out.positions["P1"][seen], truth["P1"][seen])


def test_a_start_shorter_than_ref_s_is_not_the_reference():
    """11 s con los nombres cambiados al principio no bastan para aprender el lado: lo de antes no se toca."""
    t, pos = still(300.0)
    rename(t, pos, 0.0, 11.8)
    gap(t, pos, "P1", 11.8, 0.4)
    track, out, t1, _ = run(t, pos)
    assert_same(out, track)
    assert t1 == []


@pytest.mark.parametrize("fps", [10.0, 30.0])
def test_one_lost_frame_of_the_partner_is_not_being_missing(fps):
    """Respuesta 2 (M12): P1 sin ver 2 s y a P2 le falta un solo fotograma; el cambio visto a 5 s sigue siendo `real`."""
    t, pos = still(300.0, fps)
    cross(t, pos, 150.0, 300.0)
    gap(t, pos, "P1", 145.0, 2.0)
    pos["P2"][int(np.searchsorted(t, 144.0 - 1e-9))] = np.nan
    track, out, t1, _ = run(t, pos)
    assert [(d.kind, d.cut_frame) for d in t1] == [("real", frame(t, 150.0))]
    assert_same(out, track)


@pytest.mark.parametrize(("seconds", "kind"), [(0.2, "real"), (0.4, "assumed")])
def test_the_partner_is_missing_only_over_gap_s(seconds, kind):
    """El borde: con 0,4 s sin ver a P2 ya «faltaron los dos». `assumed` es ahí el límite declarado, no un acierto."""
    t, pos = still(300.0)
    cross(t, pos, 150.0, 300.0)
    gap(t, pos, "P1", 145.0, 2.0)
    gap(t, pos, "P2", 144.0, seconds)
    _, _, t1, _ = run(t, pos)
    assert [d.kind for d in t1] == [kind]


def test_a_clock_jump_without_rows_is_both_missing():
    """Sin filas en [48,5, 50) es como con los dos en NaN. Con los nombres cambiados saltaría la otra condición."""
    t, pos = still(100.0)
    keep = ~between(t, 48.5, 50.0)
    t, pos = t[keep], {p: v[keep] for p, v in pos.items()}
    assert _doubts(t, pos["P1"], pos["P2"]) == [int(np.searchsorted(t, 50.0 - 1e-9))]
    track, out, t1, t2 = run(t, pos)
    assert_same(out, track)
    assert not [d for d in t1 + t2 if d.kind == "assumed"]


def test_a_clock_jump_adds_at_most_dt_max_s_of_evidence():
    t = np.array([0.0, 0.1, 5.1])
    a, b = np.tile([7.0, 5.0], (3, 1)), np.tile([1.0, 5.0], (3, 1))
    assert _evidence(t, a, b).tolist() == pytest.approx([0.1, 0.1, CONSTANTS["dt_max_s"]])


@pytest.mark.parametrize("instants", [[150.0, 150.0], [149.95, 150.0]])
def test_manual_instants_on_the_same_frame_count_once(instants):
    t, pos = still(300.0)
    cross(t, pos, 150.0, 300.0)
    both_gone(t, pos, 150.0)
    _, once, t1_once, _ = run(t, pos, manual={"T1": [150.0]})
    _, out, t1, _ = run(t, pos, manual={"T1": instants})
    assert t1 == t1_once and [d.kind for d in t1] == ["manual"]
    assert_same(out, once)


def test_a_long_error_without_doubt_is_learned_as_a_change():
    """Límite declarado (M1): los nombres cambiados [100, 200) sin ninguna duda al empezar se aprenden como cambio
    real, y la vuelta correcta a su sitio, en una duda, se deshace. Las dos decisiones son FALSAS."""
    t, pos = still(400.0)
    rename(t, pos, 100.0, 200.0)
    both_gone(t, pos, 200.0)
    _, _, t1, _ = run(t, pos)
    assert [d.kind for d in t1] == ["real", "assumed"]


def test_truth_with_bursts_and_lost_frames_in_the_20_seeds():
    """SC16 sobre la verdad con ruido: 5 % en rachas y un 3 % de fotogramas sueltos; ≤ 2 parejas de 40 corregidas."""
    broken = 0
    for seed in range(20):
        m = side_match(seed, "d1", FPS)
        rng = np.random.default_rng((seed, 79))
        observed = burst_losses(m.observed, m.t, seed, 0.05)
        for i, p in enumerate(PLAYER_IDS):
            observed[p][np.random.default_rng((seed, 312, 9, i)).random(len(m.t)) < 0.03] = np.nan
        track = as_track(m.t, {p: observed[p] + rng.normal(0.0, 0.05, observed[p].shape) for p in PLAYER_IDS})
        _, decisions = review_sides(track, MIN_S)
        broken += len({d.team for d in decisions if d.kind == "assumed"})
    assert broken <= 2


def test_both_missing_at_the_change_is_never_silent_in_the_20_seeds():
    """(M2) Con los dos de la pareja sin ver 3,2 s en el cambio la suposición sale falsa: queda anotada, y a mano no
    se corrige nada."""
    for seed in range(20):
        m, _, _ = _truth_track(seed, "d1", swap=False)
        rng = np.random.default_rng((seed, 80))
        observed = {p: m.observed[p] + rng.normal(0.0, 0.05, m.observed[p].shape) for p in PLAYER_IDS}
        for team, (change,) in m.changes.items():
            for p in TEAMS[team]:
                observed[p][between(m.t, change - 1.6, change + 1.6)] = np.nan
        track = as_track(m.t, observed)
        _, decisions = review_sides(track, MIN_S)
        assert {d.team for d in decisions if d.kind == "assumed"} == set(TEAMS), seed
        out, decisions = review_sides(track, MIN_S, manual=m.manual)
        assert not [d for d in decisions if d.kind == "assumed"], seed
        assert_same(out, track)


@pytest.mark.parametrize("kind", ["c", "d1"])
def test_truth_with_losses_never_breaks_right_names_in_the_20_seeds(kind):
    """SC15 sobre la verdad con ruido y un 2 % de detecciones perdidas por persona: 0 correcciones."""
    for seed in range(20):
        m = side_match(seed, kind, FPS)
        rng = np.random.default_rng((seed, 79))
        observed = burst_losses(m.observed, m.t, seed, 0.02)
        track = as_track(m.t, {p: observed[p] + rng.normal(0.0, 0.05, observed[p].shape) for p in PLAYER_IDS})
        out, decisions = review_sides(track, MIN_S)
        assert not [d for d in decisions if d.kind == "assumed"], seed
        assert_same(out, track)


# ------------------------------------------------- las 20 semillas sin tracker: la verdad con ruido y nombres cambiados


def _doubt_instant(m, team: str, kind: str, a: float, b: float) -> int:
    """Fotograma de la duda en el que un tracker podría cambiar los nombres: la reaparición o la mayor cercanía."""
    p, q = TEAMS[team]
    lo, hi = np.searchsorted(m.t, (a - 1e-9, b + 1e-9))
    if kind == "join":
        return int(lo + np.nanargmin(np.linalg.norm(m.observed[p][lo:hi] - m.observed[q][lo:hi], axis=1)))
    gone = np.isnan(m.observed[p][lo:hi, 0]) | np.isnan(m.observed[q][lo:hi, 0])
    return int(lo + np.flatnonzero(gone)[-1] + 1)


@functools.cache
def _truth_track(seed: int, kind: str, swap: bool = True):
    """`(partido, fotogramas con los nombres cambiados por pareja, track)` sin tracker: posiciones verdaderas con 5 cm
    de ruido y, con `swap`, los nombres sorteados de nuevo en cada duda."""
    m = side_match(seed, kind, FPS)
    rng = np.random.default_rng((seed, 77))
    pos = {p: m.observed[p] + rng.normal(0.0, 0.05, m.observed[p].shape) for p in PLAYER_IDS}
    swapped = {team: np.zeros(len(m.t), bool) for team in TEAMS}
    for team, dk, a, b in m.doubts if swap else []:
        if rng.random() < 0.5:
            swapped[team][_doubt_instant(m, team, dk, a, b):] ^= True
    for team, (p, q) in TEAMS.items():
        k = swapped[team]
        pos[p][k], pos[q][k] = pos[q][k].copy(), pos[p][k].copy()
    return m, swapped, as_track(m.t, pos)


def _heat(m, swapped, track, out, team: str) -> float:
    """Fracción del juego en la que los nombres de `team` quedan cambiados tras `review_sides`."""
    pid = TEAMS[team][0]
    moved = np.any(np.nan_to_num(out.positions[pid], nan=-1) != np.nan_to_num(track.positions[pid], nan=-1), axis=1)
    play = play_frames(m.t, m.points)
    return float((swapped[team] ^ moved)[play].mean())


def test_truth_with_names_swapped_at_doubts_is_put_back_in_the_20_seeds():
    worst, broken = [], 0
    for seed in range(20):
        m, swapped, track = _truth_track(seed, "a")
        out, _ = review_sides(track, MIN_S)
        worst.append(max(_heat(m, swapped, track, out, team) for team in TEAMS))
        broken += any(swapped[team][play_frames(m.t, m.points)].mean() >= 0.2 for team in TEAMS)
    assert broken >= 10  # la prueba tiene algo que arreglar
    assert sum(v <= 0.05 for v in worst) >= 18 and max(worst) <= 0.15, worst


@pytest.mark.parametrize("kind", ["b", "c", "c_doubt"])
def test_truth_with_right_names_is_never_touched_in_the_20_seeds(kind):
    for seed in range(20):
        _, _, track = _truth_track(seed, kind, swap=False)
        out, decisions = review_sides(track, MIN_S)
        assert not [d for d in decisions if d.kind == "assumed"], seed
        assert_same(out, track)


def test_truth_with_a_real_change_in_sight_is_noted_in_the_20_seeds():
    for seed in range(20):
        _, _, track = _truth_track(seed, "d1", swap=False)
        out, decisions = review_sides(track, MIN_S)
        assert sorted((d.team, d.kind) for d in decisions) == [("T1", "real"), ("T2", "real")], seed
        assert_same(out, track)


@pytest.mark.parametrize(("kind", "not_unknown"), [("e_fast", set()), ("e_slow", {10})])
def test_truth_of_the_pair_without_sides_is_never_corrected_in_the_20_seeds(kind, not_unknown):
    """Límite medido: con los nombres ciertos, la pareja que cambia cada 15–30 s de la semilla 10 no sale «no se sabe»
    (la mayoría de sus tramos no llega a `SWITCH_S` y queda como una jugada larga). Nada se corrige."""
    found = set()
    for seed in range(20):
        _, _, track = _truth_track(seed, kind, swap=False)
        out, decisions = review_sides(track, MIN_S)
        t1 = [d.kind for d in decisions if d.team == "T1"]
        assert "assumed" not in t1, seed
        assert_same(out, track)
        if t1 != ["unknown"]:
            found.add(seed)
    assert found == not_unknown


# ------------------------------------------------------------------ con el tracker (el criterio, en `sides_eval.py`)


@functools.cache
def _tracked(seed: int, kind: str):
    m = side_match(seed, kind)
    frames, track, _ = tracked(m.t, m.observed, seed, 2.0)
    return m, frames, track


def _score(m, frames, track, **kw):
    out, decisions = review_sides(track, MIN_S, **kw)
    origin = origin_frames(out, frames)
    heat = partner_heat(out, origin, m.points, CALIB)
    return out, decisions, heat


@pytest.mark.parametrize("seed", [2, 12])
def test_sc2_partner_heat_is_fixed(seed):
    m, frames, track = _tracked(seed, "a")
    before = partner_heat(track, origin_frames(track, frames), m.points, CALIB)
    _, decisions, heat = _score(m, frames, track)
    assert max(before.values()) >= 0.20 and max(heat.values()) <= 0.05
    assert any(d.kind == "assumed" for d in decisions)


@pytest.mark.parametrize("kind", ["b", "c", "c_doubt"])
def test_sc3_sc4_sc5_what_was_right_is_left_identical(kind):
    m, frames, track = _tracked(0, kind)
    out, decisions, _ = _score(m, frames, track)
    assert not [d for d in decisions if d.kind == "assumed"]
    assert_same(out, track)


def test_sc6_real_change_in_sight_is_noted():
    m, frames, track = _tracked(0, "d1")
    out, decisions, heat = _score(m, frames, track)
    assert sorted((d.team, d.kind) for d in decisions) == [("T1", "real"), ("T2", "real")]
    assert max(heat.values()) == 0.0
    assert_same(out, track)


def test_sc7_change_unseen_is_noted_and_manual_fixes_it():
    m, frames, track = _tracked(0, "d2")
    _, decisions, heat = _score(m, frames, track)
    # a T1 se le ve cruzar (sólo falta uno); a T2 la suposición le sale falsa
    assert sorted((d.team, d.kind) for d in decisions) == [("T1", "real"), ("T2", "assumed")]
    assert max(heat.values()) > 0.2  # la suposición es falsa: por eso se anota
    out, decisions, heat = _score(m, frames, track, manual=m.manual)
    assert {d.kind for d in decisions} == {"manual"} and max(heat.values()) <= 0.05
    assert_same(out, track)


@pytest.mark.parametrize("kind", ["e_fast", "e_slow"])
def test_sc8_pair_without_sides_is_left_alone(kind):
    m, frames, track = _tracked(0, kind)
    _, decisions, heat = _score(m, frames, track)
    assert [d.kind for d in decisions if d.team == "T1"] == ["unknown"]
    assert max(heat["P3"], heat["P4"]) <= 0.05


@pytest.mark.parametrize("fps", [15.0, 25.0])
def test_sc14_other_frame_rates(fps):
    """(a) a 15 y 25 fps, semillas 0–4, sin tracker: los nombres cambiados en las dudas vuelven."""
    for seed in range(5):
        m = side_match(seed, "a", fps)
        rng = np.random.default_rng((seed, 78))
        pos = {p: m.observed[p].copy() for p in PLAYER_IDS}
        swapped = {team: np.zeros(len(m.t), bool) for team in TEAMS}
        for team, dk, a, b in m.doubts:
            if rng.random() < 0.5:
                swapped[team][_doubt_instant(m, team, dk, a, b):] ^= True
        for team, (p, q) in TEAMS.items():
            k = swapped[team]
            pos[p][k], pos[q][k] = pos[q][k].copy(), pos[p][k].copy()
        track = as_track(m.t, pos)
        out, _ = review_sides(track, MIN_S)
        assert max(_heat(m, swapped, track, out, team) for team in TEAMS) <= 0.05, seed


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


# ------------------------------------------------- T-315: con un comienzo dudoso, la pareja se calla (ADR-047)


def _wrong_until_a_doubt(a: float):
    """Nombres de T1 cambiados desde `a` hasta una duda en 200 s."""
    def build(t, pos):
        rename(t, pos, a, 200.0)
        both_gone(t, pos, 200.0)

    return build


def _crossed_start(x: float, doubt: float):
    """T1 cruzada de verdad desde el principio hasta `x`, a la vista, y los dos sin ver justo antes de `doubt`."""
    def build(t, pos):
        cross(t, pos, 0.0, x)
        both_gone(t, pos, doubt)

    return build


def _corrected(t, pos, a: float):
    """La salida con los nombres de T1 intercambiados desde `a`."""
    want = {p: v.copy() for p, v in pos.items()}
    rename(t, want, a, t[-1] + 1.0)
    return as_track(t, want)


@pytest.mark.parametrize("fps", [10.0, 30.0])
@pytest.mark.parametrize(("build", "kinds", "swapped_from"), [
    # regla 1: comienzo contrario de ≥ `START_S`, demasiado corto para mandar
    pytest.param(_wrong_until_a_doubt(10.0), [("unclear_start", 0.0, None)], None, id="regla1"),
    # límite declarado: por debajo de `START_S` la corrección (falsa) sale
    pytest.param(_wrong_until_a_doubt(3.0), [("assumed", 200.0, None)], 200.0, id="regla1-limite"),
    # regla 2: referencia corta cuyo final se vio fuera de la duda
    pytest.param(_crossed_start(15.0, 19.5), [("unclear_start", 0.0, None)], None, id="regla2"),
    # límite declarado: la vuelta tapada por la duda es indistinguible de un error de nombres
    pytest.param(_crossed_start(15.0, 16.5), [("assumed", 16.5, None)], 16.5, id="regla2-limite"),
    # regla 3: un lado nuevo aprendido cuando el anterior llevaba < `RELEARN_S`
    pytest.param(_wrong_until_a_doubt(40.0), [("unclear_start", 0.0, None)], None, id="regla3"),
    pytest.param(_wrong_until_a_doubt(90.0), [("real", 90.0, 200.0), ("assumed", 200.0, None)], 200.0,
                 id="regla3-limite"),
    # regla 2, tope: con una referencia de ≥ `SWITCH_S` netos no se mira el final
    pytest.param(_crossed_start(30.0, 34.5), [("assumed", 34.5, None)], 34.5, id="regla2-tope"),
    # regla 2, margen: entre la vuelta y la duda hay hasta `BLOCK_S / 2` de evidencia sin callar
    pytest.param(_crossed_start(15.0, 16.8), [("assumed", 16.8, None)], 16.8, id="regla2-margen-dentro"),
    pytest.param(_crossed_start(15.0, 17.1), [("unclear_start", 0.0, None)], None, id="regla2-margen-fuera"),
    # límite declarado: desde la vuelta de verdad el margen depende de dónde caiga en su bloque
    pytest.param(_crossed_start(15.4, 17.5), [("assumed", 17.5, None)], 17.5, id="regla2-margen-bloque"),
])
def test_t315_start_rules(fps, build, kinds, swapped_from):
    t, pos = still(300.0, fps)
    build(t, pos)
    track, out, t1, t2 = run(t, pos)
    want = [(k, frame(t, a), None if b is None else frame(t, b)) for k, a, b in kinds]
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t1] == want and t2 == []
    assert_same(out, track if swapped_from is None else _corrected(t, pos, swapped_from))


@pytest.mark.parametrize("fps", [10.0, 30.0])
@pytest.mark.parametrize(("error_from", "change", "silent"), [
    # regla 3: el tramo ya corregido no resta al lado asentado
    pytest.param(60.0, 250.0, False, id="corregido-no-resta"),
    # límite declarado: tampoco suma, y fuera de él quedan < `RELEARN_S` antes del cambio
    pytest.param(30.0, 190.0, True, id="corregido-no-suma"),
])
def test_t315_settled_side_leaves_out_what_was_already_corrected(fps, error_from, change, silent):
    t, pos = still(400.0, fps)
    cross(t, pos, change, 400.0)
    rename(t, pos, error_from, 160.0)
    for at in (error_from, 160.0):
        both_gone(t, pos, at)
    track, out, t1, t2 = run(t, pos)
    got = [(d.kind, d.cut_frame, d.end_frame) for d in t1]
    assert t2 == []
    if silent:
        assert got == [("unclear_start", frame(t, 0.0), None)]
        assert_same(out, track)
        return
    assert got == [("assumed", frame(t, error_from), frame(t, 160.0)), ("real", frame(t, change), None)]
    want = {p: v.copy() for p, v in pos.items()}
    rename(t, want, error_from, 160.0)
    assert_same(out, as_track(t, want))


def test_t315_the_silent_note_gives_the_seconds_of_the_reference():
    t, pos = still(300.0)
    _wrong_until_a_doubt(10.0)(t, pos)
    _, _, (decision,), _ = run(t, pos)
    assert decision.kind == "unclear_start" and decision.evidence_s == pytest.approx(178.5, abs=2.0)


def test_t315_manual_change_takes_the_silence_away():
    """Con la vuelta indicada a mano no hay comienzo que dudar: sólo queda `manual` y el error posterior se corrige."""
    t, pos = still(300.0)
    _crossed_start(15.0, 19.5)(t, pos)
    track, out, t1, _ = run(t, pos, manual={"T1": [15.0]})
    assert [(d.kind, d.cut_frame) for d in t1] == [("manual", frame(t, 15.0))]
    assert_same(out, track)
    rename(t, pos, 200.0, 300.0)
    both_gone(t, pos, 200.0)
    _, out, t1, _ = run(t, pos)
    assert [d.kind for d in t1] == ["unclear_start"]
    _, out, t1, _ = run(t, pos, manual={"T1": [15.0]})
    assert [(d.kind, d.cut_frame) for d in t1] == [("assumed", frame(t, 200.0)), ("manual", frame(t, 15.0))]
    assert_same(out, _corrected(t, pos, 200.0))


def test_t315_nothing_to_correct_says_nothing():
    t, pos = still(300.0)
    cross(t, pos, 0.0, 8.0)
    both_gone(t, pos, 100.0)
    track, out, t1, t2 = run(t, pos)
    assert t1 == t2 == []
    assert_same(out, track)


def test_t315_unknown_wins_over_a_doubtful_start():
    t, pos = still(400.0)
    cross(t, pos, 0.0, 8.0)
    cross(t, pos, 100.0, 140.0)
    cross(t, pos, 250.0, 290.0)
    track, out, t1, t2 = run(t, pos)
    assert [d.kind for d in t1] == ["unknown"] and t2 == []
    assert_same(out, track)


def test_t315_the_other_pair_is_corrected_and_clothing_does_not_block_a_silent_one():
    t, pos = still(300.0)
    _wrong_until_a_doubt(10.0)(t, pos)
    rename(t, pos, 100.0, 160.0, "T2")
    for at in (100.0, 160.0):
        gap(t, pos, "P3", at)
    _, out, t1, t2 = run(t, pos, clothing=[_clothing(t, 220.0, 230.0)])
    assert [d.kind for d in t1] == ["unclear_start"]
    assert [(d.kind, d.cut_frame, d.end_frame) for d in t2] == [("assumed", frame(t, 100.0), frame(t, 160.0))]
    want = {p: v.copy() for p, v in pos.items()}
    rename(t, want, 100.0, 160.0, "T2")
    assert_same(out, as_track(t, want))


def test_t315_start_s_is_published_with_the_other_constants():
    assert CONSTANTS["start_s"] == 5.0


def test_t315_a_silent_pair_is_noted_once_and_untouched_on_random_trajectories():
    silent = 0
    for seed in range(300):
        rng = np.random.default_rng((seed, 315))
        t, pos = still(300.0)
        cross(t, pos, 0.0, float(rng.uniform(5.0, 20.0)))
        for _ in range(int(rng.integers(1, 5))):
            a = float(rng.integers(30, 270))
            rename(t, pos, a, a + float(rng.integers(20, 120)))
        for _ in range(int(rng.integers(3, 9))):
            both_gone(t, pos, float(rng.integers(20, 290)))
        track = as_track(t, pos)
        out, decisions = review_sides(track, MIN_S)
        kinds = [d.kind for d in decisions if d.team == "T1"]
        if "unclear_start" in kinds:
            silent += 1
            assert kinds == ["unclear_start"], seed
            assert_same(out, track)
    assert silent >= 50  # la comprobación tiene algo que mirar


@pytest.mark.parametrize("name", ["start_play", "start_seen"])
def test_t315_forced_start_on_the_tracker_is_left_as_it_was(name):
    """SC3 con el tracker, una semilla: la regla de T-312 deshacía aquí la vuelta correcta."""
    _, frames, track = _tracked(0, "b")
    forced, _ = force(name, 0, "T1", track, origin_frames(track, frames))
    out, decisions = review_sides(forced, MIN_S)
    assert [d.kind for d in decisions if d.team == "T1"] == ["unclear_start"]
    assert_same(out, forced)
