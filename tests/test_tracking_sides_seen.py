"""T-318: un cambio de lado visto entero no se atribuye a una duda cara, sólo en vídeos de 20 minutos o menos.

Trayectorias escritas a mano de T1 (P1 en x = 2,5 y P2 en x = 7,5, a distinta profundidad) y, en la mitad lejana, de
T2. El cruce de verdad es una rampa en coseno de 2 s; *ocultos hasta `c`* = los dos de la pareja sin ver 1,5 s, que deja
una duda en `c`."""

from __future__ import annotations

import numpy as np
import pytest
from test_tracking_sides import as_track, assert_same, between, both_gone, gap, rename, run, still

from padel.tracking.sides import CONSTANTS, is_short_video
from padel.types import PLAYER_IDS, TEAMS

FPS = (10.0, 30.0)


def walk(t, pos, a: float, b: float | None = None, team: str = "T1") -> None:
    """Cruce de verdad y a la vista de los dos de `team`: van desde `a` y, con `b`, vuelven desde `b`."""

    def ramp(at):
        return (1.0 - np.cos(np.pi * np.clip((t - at) / 2.0, 0.0, 1.0))) / 2.0

    weight = ramp(a) - (0.0 if b is None else ramp(b))
    for pid in TEAMS[team]:
        pos[pid][:, 0] += weight * (10.0 - 2.0 * pos[pid][:, 0])


def told(t, decisions) -> list[tuple]:
    def at(number):
        return None if number is None else pytest.approx(float(t[number - 100]), abs=1e-6)

    return [(d.kind, at(d.cut_frame), at(d.end_frame)) for d in decisions]


def swapped(track, a: float, b: float = np.inf):
    """Copia de `track` con los dos nombres de T1 intercambiados en `[a, b)`."""
    out = as_track(track.times, track.positions)
    mask = between(track.times, a, b)
    for old, new in ((track.positions, out.positions), (track.bboxes, out.bboxes)):
        new["P1"][mask], new["P2"][mask] = old["P2"][mask], old["P1"][mask]
    return out


def check(t, pos, expected, *swaps, team: str = "T1", **kw):
    """Decisiones exactas de `team` (la otra pareja, ninguna) y salida entera: la entrada con los intercambios `swaps`
    de T1 y nada más."""
    track, out, t1, t2 = run(t, pos, **kw)
    mine, other = (t1, t2) if team == "T1" else (t2, t1)
    assert told(t, mine) == expected and other == []
    want = track
    for a, b in swaps:
        want = swapped(want, a, b)
    assert_same(out, want)


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("hidden", [162.5, 141.0])
def test_a_crossing_seen_whole_is_not_taken_to_an_expensive_doubt(fps, hidden):
    """La regla anterior lo corregía en falso (`assumed` desde la duda hasta el final)."""
    t, pos = still(300.0, fps)
    walk(t, pos, 150.0)
    both_gone(t, pos, hidden)
    check(t, pos, [("real", 151.0, None)])


@pytest.mark.parametrize("fps", FPS)
def test_a_doubt_under_5_s_of_evidence_still_takes_the_change(fps):
    """Límite declarado (la pieza del coste mínimo): el cruce se ve, pero la duda cuesta menos de `SEEN_COST_S`."""
    t, pos = still(300.0, fps)
    walk(t, pos, 150.0)
    both_gone(t, pos, 155.5)
    check(t, pos, [("assumed", 155.5, None)], (155.5, np.inf))


@pytest.mark.parametrize("fps", FPS)
def test_names_swapped_between_two_doubts_are_still_put_back(fps):
    t, pos = still(300.0, fps)
    rename(t, pos, 100.0, 160.0)
    both_gone(t, pos, 100.0)
    both_gone(t, pos, 160.0)
    check(t, pos, [("assumed", 100.0, 160.0)], (100.0, 160.0))


def _serve_error(fps: float, back: float):
    """Nombres cambiados 100–200 entre dos dudas, durante un cruce de saque que va en 98 y vuelve en `back`."""
    t, pos = still(300.0, fps)
    walk(t, pos, 98.0, back)
    rename(t, pos, 100.0, 200.0)
    both_gone(t, pos, 100.0, 1.0)
    both_gone(t, pos, 200.0)
    return t, pos


@pytest.mark.parametrize("fps", FPS)
def test_an_error_during_a_serve_crossing_that_ends_soon_is_still_put_back(fps):
    """La vuelta del saque se ve, y cuesta menos de 5 s llevarla a la duda del error."""
    t, pos = _serve_error(fps, 103.0)
    check(t, pos, [("assumed", 100.0, 200.0)], (100.0, 200.0))


@pytest.mark.parametrize("fps", FPS)
def test_the_declared_limit_that_gets_worse_with_a_serve_crossing_that_ends_late(fps):
    """Antes: `assumed` 100–200. Ahora la vuelta del saque parece un cambio visto y, como detrás saldría una
    corrección, la pareja se calla (R1): el error queda como lo dio el tracker."""
    t, pos = _serve_error(fps, 106.0)
    check(t, pos, [("unknown", 0.0, None)])


@pytest.mark.parametrize("fps", FPS)
def test_a_change_told_by_hand_turns_the_crossing_too(fps):
    """Los nombres saltan en 60 y el usuario lo indica: el cruce de 150 se mira con ese giro (sin él, `assumed`)."""
    t, pos = still(300.0, fps)
    rename(t, pos, 60.0, 300.0)
    walk(t, pos, 150.0)
    both_gone(t, pos, 162.5)
    check(t, pos, [("real", 151.0, None), ("manual", 60.0, None)], manual={"T1": [60.0]})


@pytest.mark.parametrize("fps", FPS)
def test_names_that_jump_are_not_a_crossing_seen(fps):
    """Nombres que saltan a la vista en 100 (el tracker) y duda en 110: nadie anda 5 m de un fotograma al siguiente."""
    t, pos = still(300.0, fps)
    rename(t, pos, 100.0, 300.0)
    both_gone(t, pos, 110.0)
    check(t, pos, [("assumed", 110.0, None)], (110.0, np.inf))


# ------------------------------------------------------- R1: tras un cambio conservado no se corrige nada más


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize(("back", "first", "second"), [
    (250.0, 162.5, 253.0),
    (300.0, 141.0, 303.0),
    (250.0, 162.5, 251.5),  # la vuelta queda tapada a medias
])
def test_a_real_return_after_a_kept_change_is_not_corrected_away(fps, back, first, second):
    """Dos cambios de verdad, nombres siempre bien. Sin R1 la vuelta salía `assumed` y dejaba mal toda la cola."""
    t, pos = still(900.0, fps)
    walk(t, pos, 150.0, back)
    both_gone(t, pos, first)
    both_gone(t, pos, second)
    check(t, pos, [("unknown", 0.0, None)])


@pytest.mark.parametrize("fps", FPS)
def test_a_real_error_after_a_kept_change_is_left_alone(fps):
    """Límite de R1: sin vuelta, nombres cambiados desde 400. No se corrige y la pareja se calla."""
    t, pos = still(900.0, fps)
    walk(t, pos, 150.0)
    rename(t, pos, 400.0, 900.0)
    both_gone(t, pos, 162.5)
    both_gone(t, pos, 400.0)
    check(t, pos, [("unknown", 0.0, None)])


@pytest.mark.parametrize("fps", FPS)
def test_a_change_seen_with_no_doubt_does_not_silence_the_next_correction(fps):
    """R1 sólo se activa tras un cambio descartado: el `real` de 150 no tenía ninguna duda."""
    t, pos = still(900.0, fps)
    walk(t, pos, 150.0, 250.0)
    both_gone(t, pos, 253.0)
    check(t, pos, [("real", 151.0, 253.0), ("assumed", 253.0, None)], (253.0, np.inf))


# ------------------------------------------------------------------- R2: lo indicado a mano no es un cruce visto


@pytest.mark.parametrize("fps", FPS)
def test_a_change_of_sign_told_by_hand_is_not_a_crossing_seen(fps):
    """Nadie se mueve y el usuario dice que cambiaron en 150: los nombres están mal desde la duda de 162,5."""
    t, pos = still(300.0, fps)
    both_gone(t, pos, 162.5)
    check(t, pos, [("assumed", 162.5, None), ("manual", 150.0, None)], (162.5, np.inf), manual={"T1": [150.0]})


# ------------------------------------------------------------------------------------- T2, en la mitad lejana


def _gone_t2(t, pos, at: float) -> None:
    for pid in TEAMS["T2"]:
        gap(t, pos, pid, at, 1.5)


@pytest.mark.parametrize("fps", FPS)
def test_a_crossing_seen_whole_in_the_far_half_keeps_the_names(fps):
    t, pos = still(300.0, fps)
    walk(t, pos, 150.0, team="T2")
    _gone_t2(t, pos, 162.5)
    check(t, pos, [("real", 151.0, None)], team="T2")


@pytest.mark.parametrize("fps", FPS)
def test_a_real_return_in_the_far_half_is_not_corrected_away(fps):
    t, pos = still(900.0, fps)
    walk(t, pos, 150.0, 250.0, team="T2")
    _gone_t2(t, pos, 162.5)
    _gone_t2(t, pos, 253.0)
    check(t, pos, [("unknown", 0.0, None)], team="T2")


# ------------------------------------------------------------------------------------------- la frontera


def _boundary(fps: float, frames: int, offset: float):
    t = np.arange(frames) / fps
    _, short = still(1.0, fps)
    pos = {p: np.tile(short[p][0], (frames, 1)) for p in PLAYER_IDS}
    walk(t, pos, 600.0)
    both_gone(t, pos, 612.5)
    return t + offset, pos


@pytest.mark.parametrize("offset", [0.0, 500.0])
@pytest.mark.parametrize("fps", FPS)
def test_twenty_minutes_exactly_use_the_new_rule(fps, offset):
    t, pos = _boundary(fps, round(1200 * fps), offset)
    assert is_short_video(t)
    check(t, pos, [("real", offset + 601.0, None)])


@pytest.mark.parametrize("offset", [0.0, 500.0])
@pytest.mark.parametrize("fps", FPS)
def test_one_frame_more_keeps_the_previous_rule(fps, offset):
    """La duración cuenta el periodo del último fotograma: de otro modo, 1200·fps + 1 darían 1200 s justos."""
    t, pos = _boundary(fps, round(1200 * fps) + 1, offset)
    assert not is_short_video(t)
    _, out, t1, t2 = run(t, pos)
    assert told(t, t1) == [("assumed", offset + 612.5, None)] and t2 == []
    assert_same(out, swapped(as_track(t, pos), offset + 612.5))


def test_a_single_frame_is_short_and_the_new_constants_are_published():
    assert is_short_video(np.array([7.0]))
    assert (CONSTANTS["seen_cost_s"], CONSTANTS["short_max_s"]) == (5.0, 1200.0)
