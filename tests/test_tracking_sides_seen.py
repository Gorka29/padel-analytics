"""T-318: un cambio de lado visto entero no se atribuye a una duda cara, sólo en vídeos de 20 minutos o menos.

Trayectorias escritas a mano de T1 (P1 en x = 2,5 y P2 en x = 7,5, a distinta profundidad) y, en la mitad lejana, de
T2. El cruce de verdad es una rampa en coseno de 2 s; *ocultos hasta `c`* = los dos de la pareja sin ver 1,5 s, que deja
una duda en `c`."""

from __future__ import annotations

import numpy as np
import pytest
from test_tracking_sides import as_track, assert_same, between, both_gone, gap, rename, run, still

from padel.tracking import sides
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


def swapped(track, a: float, b: float = np.inf, team: str = "T1"):
    """Copia de `track` con los dos nombres de `team` intercambiados en `[a, b)`."""
    out = as_track(track.times, track.positions)
    mask = between(track.times, a, b)
    p, q = TEAMS[team]
    for old, new in ((track.positions, out.positions), (track.bboxes, out.bboxes)):
        new[p][mask], new[q][mask] = old[q][mask], old[p][mask]
    return out


def check(t, pos, expected, *swaps, team: str = "T1", **kw):
    """Decisiones exactas de `team` (la otra pareja, ninguna) y salida entera: la entrada con los intercambios `swaps`
    de `team` y nada más."""
    track, out, t1, t2 = run(t, pos, **kw)
    mine, other = (t1, t2) if team == "T1" else (t2, t1)
    assert told(t, mine) == expected and other == []
    want = track
    for a, b in swaps:
        want = swapped(want, a, b, team)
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


# --------------------------------------------------------------------- el control de saltos (segunda ronda)


def _fault(t, pos, team: str, at: float, turn: np.ndarray | None = None) -> str | None:
    """`_crossing_fault` del cambio de lado que empieza en `at`, con el signo del lado que queda después."""
    pa, pb = (pos[p] for p in TEAMS[team])
    k = int(np.searchsorted(t, at - 1e-9))
    lateral = sides._lateral(pa, pb)
    toward = lateral * np.sign(lateral[np.isfinite(lateral)][-1])
    return sides._crossing_fault(t, pa, pb, toward, np.ones(len(t)) if turn is None else turn, k)


def _side_by_side(t, pos, team: str, apart: float) -> None:
    """Los dos de `team` a la misma profundidad y a `apart` metros."""
    y = 5.0 if team == "T1" else 15.0
    for pid, x in zip(TEAMS[team], (5.0 - apart / 2, 5.0 + apart / 2), strict=True):
        pos[pid][:] = (x, y)


@pytest.mark.parametrize("apart", [1.6, 5.0])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_a_visible_swap_of_names_is_a_jump_not_a_crossing(fps, team, apart):
    """SC18. Va directo sobre el control: a 30 fps, con menos de 2,5 m, el intercambio crea además su propia duda."""
    t, pos = still(300.0, fps)
    _side_by_side(t, pos, team, apart)
    rename(t, pos, 100.0, 300.0, team=team)
    assert _fault(t, pos, team, 100.0) == "salto"


@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_the_fault_says_which_condition_fails(fps, team):
    t, pos = still(300.0, fps)
    walk(t, pos, 150.0, team=team)
    assert _fault(t, pos, team, 151.0) is None
    told_at = np.ones(len(t))
    told_at[int(np.searchsorted(t, 151.0)) :] = -1.0
    assert _fault(t, pos, team, 151.0, told_at) == "manual"
    still_t, still_pos = still(300.0, fps)
    assert _fault(still_t, still_pos, team, 150.0) == "sin tramo"  # nadie ha estado en el otro lado


def _one_frame_off(fps: float, team: str, offset: float):
    """Cruce de verdad en 150, los dos ocultos hasta 162,5 y un solo fotograma de P1 (o P3), el de 151 s, movido
    `offset` m en `y`."""
    t, pos = still(300.0, fps)
    walk(t, pos, 150.0, team=team)
    if team == "T1":
        both_gone(t, pos, 162.5)
    else:
        _gone_t2(t, pos, 162.5)
    pos[TEAMS[team][0]][round(151.0 * fps), 1] += offset
    return t, pos


@pytest.mark.parametrize(("fps", "offset"), [(30.0, 0.95), (30.0, -0.95), (10.0, 1.4), (10.0, -1.4)])
@pytest.mark.parametrize("team", ["T1", "T2"])
def test_a_noisy_step_away_from_the_partner_does_not_hide_a_crossing(team, fps, offset):
    """Con la regla de 3566a64 salía `assumed` desde 162,5: el paso no cabía en lo que anda una persona."""
    t, pos = _one_frame_off(fps, team, offset)
    check(t, pos, [("real", 151.0, None)], team=team)


@pytest.mark.parametrize("offset", [3.0, -3.0])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_a_jump_to_a_reflection_is_still_not_a_crossing_seen(fps, team, offset):
    t, pos = _one_frame_off(fps, team, offset)
    check(t, pos, [("assumed", 162.5, None)], (162.5, np.inf), team=team)


# ------------------------------------------------------- el compañero sin ver y lo que fija el control (tarea 7b)


def _stale(fps: float, team: str, age: float, apart: float = 1.2, speed: float = 6.0):
    """Caso 1. P1 (P3) quieto; su compañero llega a `apart` m corriendo en profundidad a `speed`, lleva `age` s sin
    verse y en 100 s, al reaparecer, los nombres se intercambian a la vista."""
    t, pos = still(300.0, fps)
    first, second = TEAMS[team]
    side, y0 = (1.0, 5.0) if team == "T1" else (-1.0, 15.0)  # vista desde su mitad
    x0 = 5.0 - 2.5 * side
    pos[first][:] = (x0, y0)
    pos[second][:, 0] = x0 + side * np.interp(t, [98.0, 99.0, 101.0, 102.0], [5.0, apart, apart, 5.0])
    pos[second][:, 1] = y0 + speed * np.interp(t, [99.5, 100.25], [-0.5, 0.25])
    pos[second][between(t, 100.0 - age, 100.0)] = np.nan
    rename(t, pos, 100.0, 300.0, team=team)
    return t, pos


@pytest.mark.parametrize(("fps", "age"), [(30.0, 0.2), (10.0, 0.1), (10.0, 0.2)])
@pytest.mark.parametrize("team", ["T1", "T2"])
def test_a_swap_with_a_partner_unseen_for_a_moment_is_still_a_jump(team, fps, age):
    """Comparando con su última posición, vieja, el paso parecía no ir hacia él."""
    t, pos = _stale(fps, team, age)
    assert _fault(t, pos, team, 100.0) == "salto"


@pytest.mark.parametrize("doubt", [108.0, 110.0])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_that_swap_is_still_put_back_at_the_doubt_as_before(fps, team, doubt):
    t, pos = _stale(fps, team, 0.2)
    for pid in TEAMS[team]:
        gap(t, pos, pid, doubt, 1.5)
    check(t, pos, [("assumed", doubt, None)], (doubt, np.inf), team=team)


def _scene(fps: float, team: str, depth: float, pause: bool):
    """Cruce de verdad en rampa de 2 s desde 150, los dos separados `depth` m en profundidad. Con `pause`, se paran 1 s
    (151–152) a mitad, los dos en x = 5."""
    t, pos = still(300.0, fps)
    side, mid = (1.0, 5.0) if team == "T1" else (-1.0, 15.0)

    def half(at):
        return (1.0 - np.cos(np.pi * np.clip((t - at) / 2.0, 0.0, 0.5))) / 2.0

    ramp = half(150.0) + half(152.0) if pause else (1.0 - np.cos(np.pi * np.clip((t - 150.0) / 2.0, 0.0, 1.0))) / 2.0
    for pid, sign in zip(TEAMS[team], (-1.0, 1.0), strict=True):
        pos[pid][:, 0] = 5.0 + side * sign * 2.5 * (1.0 - 2.0 * ramp)
        pos[pid][:, 1] = mid + sign * depth / 2.0
    return t, pos


@pytest.mark.parametrize("hidden", [0.2, 0.3])
@pytest.mark.parametrize("who", [0, 1])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_a_gap_that_can_be_walked_is_not_a_jump(fps, team, who, hidden):
    """Caso 2: lo andable cuenta lo que duró el hueco."""
    t, pos = _scene(fps, team, 0.7, pause=False)
    lost = round(hidden * fps)
    start = round(151.0 * fps) - lost // 2
    pos[TEAMS[team][who]][start : start + lost] = np.nan
    assert _fault(t, pos, team, 151.5) is None


def _moved(fps: float, team: str, who: int, depth: float, move: float) -> str | None:
    """`_crossing_fault` de un cruce con pausa en el que un solo fotograma de un jugador, en 151,5, se mueve `move` m
    en profundidad hacia su compañero (negativo: alejándose)."""
    t, pos = _scene(fps, team, depth, pause=True)
    pos[TEAMS[team][who]][round(151.5 * fps), 1] += move if who == 0 else -move
    return _fault(t, pos, team, 151.5)


@pytest.mark.parametrize("who", [0, 1])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_a_step_within_the_slack_is_walking_and_past_it_into_the_partner_a_jump(fps, team, who):
    """Caso 3a: cada uno aparece en el sitio del otro, a lo andable + 0,45 y + 0,55."""
    walked = 6.0 / fps
    assert _moved(fps, team, who, walked + 0.45, walked + 0.45) is None
    assert _moved(fps, team, who, walked + 0.55, walked + 0.55) == "salto"


@pytest.mark.parametrize("who", [0, 1])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_a_long_step_is_a_jump_only_if_it_ends_where_the_partner_could_be(fps, team, who):
    """Caso 3b: paso de lo andable + 1,0 hacia el otro, que está a la vista."""
    step = 6.0 / fps + 1.0
    assert _moved(fps, team, who, 2 * step + 0.05, step) is None
    assert _moved(fps, team, who, 2 * step - 0.05, step) == "salto"


@pytest.mark.parametrize("who", [0, 1])
@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_a_step_away_from_the_partner_is_a_jump_only_past_the_cap(fps, team, who):
    """Caso 4: el tope es lo andable + `SEEN_HARD_M`."""
    walked = 6.0 / fps
    assert _moved(fps, team, who, 3.0, -(walked + 1.45)) is None
    assert _moved(fps, team, who, 3.0, -(walked + 1.55)) == "salto"


@pytest.mark.parametrize("team", ["T1", "T2"])
@pytest.mark.parametrize("fps", FPS)
def test_no_visible_swap_passes_with_a_partner_running_unseen(fps, team):
    """SC18, barrido: el compañero corre a 6 m/s en 8 direcciones, lleva 0–0,3 s sin verse y los nombres se
    intercambian al reaparecer a 0,8, 1,2 y 1,6 m. El tramo del cruce se da hecho (viejo antes, nuevo desde el
    intercambio), así que sólo decide el control de saltos."""
    first, second = TEAMS[team]
    t, _ = still(3.0, fps)
    q = round(2.0 * fps)  # el fotograma del intercambio
    y0 = 5.0 if team == "T1" else 15.0
    tried = dict.fromkeys((0.0, 0.1, 0.2, 0.3), 0)
    for age in tried:
        lost = round(age * fps)
        last = q - lost - 1  # la última vez que se vio al compañero
        for apart in (0.8, 1.2, 1.6):
            for angle in np.arange(8) * np.pi / 4:
                here = np.array([3.0, y0])
                there = here + (apart, 0.0)
                _, pos = still(3.0, fps)
                pa, pb = pos[first], pos[second]
                pa[:] = here
                pb[:] = there - 6.0 * (t[q] - t[last]) * np.array([np.cos(angle), np.sin(angle)])
                pb[last + 1 : q] = np.nan
                pa[q:], pb[q:] = there, here  # nombres cambiados
                walked = 6.0 * (t[q] - t[[q - 1, last]]) + 0.5
                steps = (np.linalg.norm(pa[q] - pa[q - 1]), np.linalg.norm(pb[q] - pb[last]))
                if not (steps[0] > walked[0] or steps[1] > walked[1]):
                    continue  # cabe en lo andable: límite declarado
                toward = np.where(np.isfinite(pb[:, 0]), np.where(np.arange(len(t)) < q, -3.0, 3.0), np.nan)
                assert sides._crossing_fault(t, pa, pb, toward, np.ones(len(t)), q) == "salto", (age, apart, angle)
                tried[age] += 1
    assert min(tried.values()) > 0, tried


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
    assert (CONSTANTS["seen_cost_s"], CONSTANTS["short_max_s"], CONSTANTS["seen_hard_m"]) == (5.0, 1200.0, 1.5)
