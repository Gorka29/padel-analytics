"""Escenarios de T-315: comienzos dudosos forzados sobre la salida del tracker y partidos largos.

No toca `side_scenarios.py` (congelado): `force` trabaja sobre una copia de la salida del `PlayerTracker` porque desde
un fichero de detecciones no se le puede obligar a cambiar dos nombres, y `long_match` encadena partidos de T-312.

GENERADOR CONGELADO desde su primer commit. Las semillas 8200–8219 son la reserva de QA.

*Ocultar* = `NaN` en posiciones y cajas de los dos y −1 en su origen. *Cambiar nombres* = intercambiar posiciones,
cajas y origen. *Cruzar* con peso `s`: `x ← x + s·(10 − 2x)` en los dos; cajas y origen no se tocan.
"""

from __future__ import annotations

import numpy as np
from side_scenarios import MASTER_FPS, SideMatch, _ramp, side_match

from padel.court import COURT_LENGTH, COURT_WIDTH, NET_Y
from padel.tracking.players import PlayerTrack
from padel.types import PLAYER_IDS, TEAMS

# nombre -> (`n` del sorteo, partido de T-312 sobre el que se fuerza)
FORCED = {"start_seen": (0, "b"), "start_doubt": (1, "b"), "start_play": (2, "b"), "lim_hidden": (3, "b"),
          "lim_hidden_as_study": (3, "b"), "lim_short": (4, "b"), "lim_long_start": (5, "b"), "lim_near": (6, "b"),
          "lim_play_a": (7, "a"), "lim_short_a": (8, "a"), "lim_real_error": (9, "b"), "lim_end": (10, "b"),
          "lim_between": (11, "b"), "lim_short_hidden": (12, "b")}
STREAM = 315
# aquí el cruce no refleja los fotogramas en los que la pareja ya está cruzada respecto a su lado natural
_KEEP_CROSSED = ("start_play", "lim_short", "lim_hidden")
_LEFT_OF = {"T1": ("P1", "P2"), "T2": ("P4", "P3")}  # (izquierda, derecha) naturales, vistas desde su mitad
LONG_KINDS = ("bbbbb", "aaaaa", "abcba", "acbca")
LONG_WALK_S = 5.0


def instants(name: str, seed: int, team: str, end: float) -> dict[str, float]:
    """Instantes sorteados del caso, en segundos; `end` es el último instante del vídeo."""
    n = FORCED[name][0]
    rng = np.random.default_rng((seed, STREAM, n, list(TEAMS).index(team)))
    if n in (0, 1):
        return {"a": float(rng.uniform(10, 40)), "z": float(rng.uniform(60, 300))}
    if n in (2, 4, 5, 6, 7, 8):
        lo, hi = {2: (12, 20), 4: (5, 12), 5: (20, 40), 6: (12, 20), 7: (12, 20), 8: (5, 12)}[n]
        x = float(rng.uniform(lo, hi))
        after = {2: (3, 10), 6: (0, 3)}.get(n, (0, 10))
        return {"x": x, "z": x + 2.0 + float(rng.uniform(*after))}
    if n in (3, 12):
        return {"x": float(rng.uniform(12, 20) if n == 3 else rng.uniform(5, 12))}
    if n == 9:
        return {"c": float(rng.uniform(20, 70)), "z": float(rng.uniform(200, 500))}
    if n == 10:
        return {"z": end - float(rng.uniform(12, 20))}
    a = float(rng.uniform(150, 400))
    return {"a": a, "b": a + float(rng.uniform(24, 60))}


def crossed(positions: dict[str, np.ndarray], team: str) -> np.ndarray:
    """Fotogramas en los que la pareja está cruzada respecto a su lado natural (cada uno visto desde su mitad)."""
    left, right = (positions[p] for p in _LEFT_OF[team])

    def own(xy):
        return np.where(xy[:, 1] < NET_Y, xy[:, 0], COURT_WIDTH - xy[:, 0])

    with np.errstate(invalid="ignore"):
        return np.isfinite(left[:, 0]) & np.isfinite(right[:, 0]) & (own(left) > own(right))


def force(name: str, seed: int, team: str, track: PlayerTrack,
          origin: dict[str, np.ndarray]) -> tuple[PlayerTrack, dict[str, np.ndarray]]:
    """Copia de `(track, origin)` con el caso `name` forzado en la pareja `team`; la entrada no se muta."""
    t = np.asarray(track.times, float)
    pos = {p: track.positions[p].copy() for p in PLAYER_IDS}
    box = {p: track.bboxes[p].copy() for p in PLAYER_IDS}
    who = {p: origin[p].copy() for p in PLAYER_IDS}
    i = instants(name, seed, team, float(t[-1]))
    p, q = TEAMS[team]

    def between(a: float, b: float = np.inf) -> np.ndarray:
        return (t >= a) & (t < b)

    def rename(mask: np.ndarray) -> None:
        for arrays in (pos, box, who):
            first = arrays[p][mask].copy()
            arrays[p][mask] = arrays[q][mask]
            arrays[q][mask] = first

    def hide(a: float, b: float) -> None:
        mask = between(a, b)
        for pid in (p, q):
            pos[pid][mask] = np.nan
            box[pid][mask] = np.nan
            who[pid][mask] = -1

    def cross(weight: np.ndarray) -> None:
        if name in _KEEP_CROSSED:
            weight = np.where(crossed(track.positions, team), 0.0, weight)
        for pid in (p, q):
            pos[pid][:, 0] += weight * (COURT_WIDTH - 2 * pos[pid][:, 0])

    if name in ("start_seen", "start_doubt"):
        rename(between(i["a"], i["z"]))
        hide(i["z"] - 1.5, i["z"])
        if name == "start_doubt":
            hide(i["a"] - 1.5, i["a"])
    elif name in ("start_play", "lim_short", "lim_long_start", "lim_near", "lim_play_a", "lim_short_a"):
        cross(1.0 - _ramp(t, i["x"], i["x"] + 2.0))
        hide(i["z"], i["z"] + 1.5)
    elif name in ("lim_hidden", "lim_hidden_as_study", "lim_short_hidden"):
        cross(between(0.0, i["x"]).astype(float))
        hide(i["x"], i["x"] + 1.5)
    elif name == "lim_real_error":
        cross(_ramp(t, i["c"], i["c"] + 2.0))
        rename(between(i["z"]))
        hide(i["z"] - 1.5, i["z"])
    elif name == "lim_end":
        cross(_ramp(t, i["z"] - 2.0, i["z"]))
        hide(i["z"] - 8.5, i["z"] - 7.0)
    else:  # lim_between
        cross(_ramp(t, i["a"] - 2.0, i["a"]) - _ramp(t, i["b"], i["b"] + 2.0))
        hide(i["a"] - 8.5, i["a"] - 7.0)
        hide(i["b"] + 7.0, i["b"] + 8.5)
    out = PlayerTrack(times=track.times, frames=track.frames, positions=pos, side_changes=list(track.side_changes),
                      bboxes=box)
    return out, who


def long_match(seed: int, kinds: str) -> SideMatch:
    """Partidos de T-312 seguidos, uno por letra de `kinds`, de semillas `(seed + i) mod 20`. Los impares van girados
    180° (cada uno acaba con las mitades cambiadas) y entre uno y otro se anda `LONG_WALK_S` en línea recta."""
    times: list[np.ndarray] = []
    truth: dict[str, list[np.ndarray]] = {p: [] for p in PLAYER_IDS}
    observed: dict[str, list[np.ndarray]] = {p: [] for p in PLAYER_IDS}
    points, doubts, close = [], [], []
    changes: dict[str, list[float]] = {team: [] for team in TEAMS}
    frames = 0
    walk = round(LONG_WALK_S * MASTER_FPS)
    for i, kind in enumerate(kinds):
        m = side_match((seed + i) % 20, kind)
        here = {p: m.truth[p].copy() for p in PLAYER_IDS}
        seen = {p: m.observed[p].copy() for p in PLAYER_IDS}
        if i % 2:
            for values in (here, seen):
                for p in PLAYER_IDS:
                    values[p] = np.array([COURT_WIDTH, COURT_LENGTH]) - values[p]
        if i:
            step = (np.arange(1, walk + 1) / (walk + 1))[:, None]
            for p in PLAYER_IDS:
                last = truth[p][-1][-1]
                path = last + step * (here[p][0] - last)
                truth[p].append(path)
                observed[p].append(path.copy())
            times.append((frames + np.arange(walk)) / MASTER_FPS)
            frames += walk
        start = frames / MASTER_FPS
        times.append((frames + np.arange(len(m.t))) / MASTER_FPS)
        frames += len(m.t)
        for p in PLAYER_IDS:
            truth[p].append(here[p])
            observed[p].append(seen[p])
        points += [(a + start, b + start) for a, b in m.points]
        doubts += [(team, what, a + start, b + start) for team, what, a, b in m.doubts]
        close += [(team, a + start, b + start) for team, a, b in m.close]
        for team, ts in m.changes.items():
            changes[team] += [v + start for v in ts]
    return SideMatch(np.concatenate(times), {p: np.concatenate(v) for p, v in truth.items()},
                     {p: np.concatenate(v) for p, v in observed.items()}, points, doubts, changes, close)
