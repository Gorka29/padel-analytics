"""Verdad de las cifras de sólo juego (T-308, diseño `docs/designs/T-308.md`).

Todo se calcula aquí con bucles por fotograma que **no importan** los módulos que prueban, salvo `speed_profile` en la
integral de la distancia (SC2: la comprobación exacta es frente a la integral de T-011).

«Partidos» = 0–9 de `build_match(preserve=True)`, 25 fps, `smoothed_of`; marcas = `play_scenarios.truth_marks`.

Ejecutado como script escribe las dos tablas de distancia del diario (SC2c):

    .venv/bin/python tests/clear_report_scenarios.py
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import numpy as np

if __name__ == "__main__":  # como script no hay `pythonpath` de pytest
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root / "tests")]

from play_scenarios import PIDS, auto_points, sm_of, truth_marks
from report_scenarios import smoothed_of
from serve_detect_scenarios import match

FPS = 25.0
MATCHES = range(10)
OTHER_MATCHES = range(10, 20)  # SC2c: se miran una sola vez, con el código cerrado
PAIRS = {"T1": ("P1", "P2"), "T2": ("P3", "P4")}
STATES = ("attack", "mixed", "defense")
MIN_DWELL_S = 0.5


@cache
def scene(m: int):
    """`(partido, SmoothedTrack de la verdad, marcas de la verdad, máscara de juego escrita aquí)`."""
    mt = match(m)
    marks = tuple(truth_marks(mt))
    return mt, smoothed_of(mt), marks, play_mask(mt.t, marks)


def play_mask(t: np.ndarray, intervals) -> np.ndarray:
    return np.array([any(a <= tk <= b for a, b in intervals) for tk in t.tolist()], bool)


# --------------------------------------------------------------------------------------------------------------
# Fiabilidad (SC6–SC9)
# --------------------------------------------------------------------------------------------------------------

SWAP_PLACES = ("principio", "centro", "final")
LOST_HOWS = ("segunda mitad", "alternos")


def swapped(m: int, where: str):
    """Partido `m` con las posiciones de P1 y P3 cambiadas entre sí en un tramo seguido del 25 % del partido."""
    mt = scene(m)[0]
    n = len(mt.t)
    length = n // 4
    a = {"principio": 0, "centro": (n - length) // 2, "final": n - length}[where]
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    players["P1"][a : a + length] = mt.players_xy["P3"][a : a + length]
    players["P3"][a : a + length] = mt.players_xy["P1"][a : a + length]
    return sm_of(mt.t, players)


def lost_player(m: int) -> str:
    return PIDS[m % 4]


def lost(m: int, how: str):
    """Partido `m` sin posición del jugador `m mod 4` en la segunda mitad, o en fotogramas alternos."""
    mt = scene(m)[0]
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    xy = players[lost_player(m)]
    if how == "segunda mitad":
        xy[len(mt.t) // 2 :] = np.nan
    else:
        xy[1::2] = np.nan
    return sm_of(mt.t, players)


@cache
def auto_intervals(m: int, source: str) -> tuple:
    """Intervalos de los puntos emitidos (`rallies` o `serves`, `rep` 0)."""
    return tuple((p.start, p.end) for p in auto_points(m, 0, source)[2])


def scope_intervals(m: int) -> dict[str, tuple]:
    """Las tres fuentes de tiempo de juego del partido `m`."""
    return {"marks": scene(m)[2], "rallies": auto_intervals(m, "rallies"), "serves": auto_intervals(m, "serves")}


# --------------------------------------------------------------------------------------------------------------
# Distancia (SC2, SC2b)
# --------------------------------------------------------------------------------------------------------------


def half_weights(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Segundos de cada fotograma: la mitad de sus dos intervalos vecinos, sin salir del tramo (racha finita)."""
    ok = np.isfinite(xy).all(axis=1)
    w = np.zeros(len(t))
    for k in range(len(t) - 1):
        if ok[k] and ok[k + 1]:
            half = (t[k + 1] - t[k]) / 2
            w[k] += half
            w[k + 1] += half
    return w


def half_steps(xy: np.ndarray) -> np.ndarray:
    """Metros de cada fotograma: la mitad de sus dos pasos vecinos entre posiciones de la verdad."""
    ok = np.isfinite(xy).all(axis=1)
    out = np.zeros(len(xy))
    for k in range(len(xy) - 1):
        if ok[k] and ok[k + 1]:
            half = float(np.hypot(*(xy[k + 1] - xy[k]))) / 2
            out[k] += half
            out[k + 1] += half
    return out


@cache
def distance_parts(m: int) -> dict[str, dict[str, np.ndarray]]:
    """Por jugador y fotograma: `integral` (m de T-011), `truth` (m del recorrido verdadero) y `seconds`, sólo en los
    fotogramas en movimiento (`speed_profile`); fuera de ellos `integral` y `truth` son 0. La máscara de juego se aplica
    después (`distance_play`)."""
    from padel.analytics.movement import speed_profile

    mt, sm, _, _ = scene(m)
    out = {}
    for pid in PIDS:
        speed, moving, _ = speed_profile(sm, pid)
        xy = mt.players_xy[pid]
        seconds = half_weights(mt.t, xy)
        out[pid] = {
            "integral": np.where(moving, np.nan_to_num(speed), 0.0) * seconds,
            "truth": np.where(moving, half_steps(xy), 0.0),
            "seconds": seconds,
        }
    return out


def distance_play(m: int, pid: str) -> tuple[float, float, float]:
    """`(integral, recorrido verdadero, segundos)` del juego del partido `m`."""
    play = scene(m)[3]
    p = distance_parts(m)[pid]
    return float(p["integral"][play].sum()), float(p["truth"][play].sum()), float(p["seconds"][play].sum())


def distance_errors(matches) -> list[float]:
    """Error relativo (distancia de juego / recorrido verdadero − 1) por partido y jugador, en %."""
    out = []
    for m in matches:
        for pid in PIDS:
            integral, truth, _ = distance_play(m, pid)
            out.append(100.0 * (integral / truth - 1.0))
    return out


# --------------------------------------------------------------------------------------------------------------
# Estados de pareja y separación (SC1)
# --------------------------------------------------------------------------------------------------------------


def _zone(y: float) -> str:
    d = abs(min(max(y, 0.0), 20.0) - 10.0)
    return "net" if d <= 4.0 else "transition" if d <= 7.0 else "defense"


def _state(a, b) -> str | None:
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    za, zb = _zone(float(a[1])), _zone(float(b[1]))
    return "attack" if za == zb == "net" else "defense" if za == zb == "defense" else "mixed"


def truth_states(xy_a: np.ndarray, xy_b: np.ndarray, playing: np.ndarray, fps: float = FPS) -> dict:
    """Segundos por estado, sin dato y transiciones `(fotograma, desde, hasta)` con la histéresis aplicada por separado
    en cada racha de fotogramas de juego."""
    need = MIN_DWELL_S * fps - 1e-6  # fotogramas
    frames = dict.fromkeys(STATES, 0)
    no_data = 0
    transitions: list[tuple[int, str, str]] = []
    k, n = 0, len(playing)
    while k < n:
        if not playing[k]:
            k += 1
            continue
        end = k
        while end < n and playing[end]:
            end += 1
        runs: list[tuple[str, list[int]]] = []
        for j in range(k, end):
            s = _state(xy_a[j], xy_b[j])
            if s is None:
                no_data += 1
            elif runs and runs[-1][0] == s:
                runs[-1][1].append(j)
            else:
                runs.append((s, [j]))
        long = [s for s, js in runs if len(js) >= need]
        current = long[0] if long else None
        for s, js in runs:
            if current is None:
                frames[s] += len(js)
                continue
            if len(js) >= need and s != current:
                transitions.append((js[0], current, s))
                current = s
            frames[current] += len(js)
        k = end
    return {
        "time_s": {s: frames[s] / fps for s in STATES},
        "no_data_s": no_data / fps,
        "transitions": transitions,
    }


def truth_separation(xy_a: np.ndarray, xy_b: np.ndarray, playing: np.ndarray) -> float:
    d = [float(np.hypot(*(a - b))) for a, b, on in zip(xy_a, xy_b, playing, strict=True)
         if on and np.isfinite(a).all() and np.isfinite(b).all()]
    return sum(d) / len(d)


def main() -> int:
    for label, matches in (("0–9", MATCHES), ("10–19", OTHER_MATCHES)):
        errors = distance_errors(matches)
        over = sum(abs(e) > 5.0 for e in errors)
        print(f"partidos {label}: error de la distancia de juego (%): media {np.mean(errors):+.2f}, "
              f"mínimo {min(errors):+.2f}, máximo {max(errors):+.2f}; pasan de ±5 %: {over} de {len(errors)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
