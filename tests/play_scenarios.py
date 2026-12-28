"""Verdad y escenas del mapa de juego (T-305, diseño `docs/designs/T-305.md`).

La verdad se calcula aquí con un bucle por fotograma que **no importa `play_map` ni `heatmap`**: peso 1/fps, celda con
`x // 0,5`, giro de la mitad lejana escrito a mano y zonas con 4 y 7 m a la red.
"""

from __future__ import annotations

import numpy as np
from rally_scenarios import SIDES_SIM, Match
from serve_detect_scenarios import degraded, match, observe_players

from padel.analytics.points import PointRules, detect_points
from padel.analytics.rallies import RallyRules, segment_rallies
from padel.analytics.serve_points import points_from_serves
from padel.analytics.serves import player_tracks, serves_from_tracks
from padel.tracking.smoothing import SmoothedTrack

FPS = 25.0
PIDS = ("P1", "P2", "P3", "P4")
ZONE_NAMES = ("net", "transition", "defense")
AUTO_SOURCES = ("rallies", "serves")


def truth_marks(mt: Match) -> list[tuple[float, float]]:
    """Puntos de la verdad: del primer saque de cada punto (`Match.serves`) a `RallyTruth.t_end`."""
    first: dict[int, float] = {}
    for s in mt.serves:
        first.setdefault(s.point, s.t)
    return [(first[k], r.t_end) for k, r in enumerate(mt.truth)]


def in_play(t: np.ndarray, intervals) -> list[bool]:
    out = []
    for tk in t.tolist():
        out.append(any(a <= tk <= b for a, b in intervals))
    return out


def truth_player(xy: np.ndarray, playing: list[bool], fps: float = FPS) -> dict:
    """Verdad de un jugador: celdas plegadas `{(ix, iy): s}`, zonas, dentro y fuera. NaN = sin posición."""
    w = 1.0 / fps
    cells: dict[tuple[int, int], int] = {}
    zones = dict.fromkeys(ZONE_NAMES, 0)
    inside = outside = 0
    for (x, y), on in zip(xy.tolist(), playing, strict=True):
        if np.isnan(x) or np.isnan(y):
            continue
        if not on:
            outside += 1
            continue
        inside += 1
        ix = min(max(int(x // 0.5), 0), 19)
        iy = min(max(int(y // 0.5), 0), 39)
        if iy >= 20:  # mitad lejana: giro de 180°
            ix, iy = 19 - ix, 39 - iy
        cells[ix, iy] = cells.get((ix, iy), 0) + 1
        d = abs(min(max(y, 0.0), 20.0) - 10.0)
        zones["net" if d <= 4.0 else "transition" if d <= 7.0 else "defense"] += 1
    return {
        "cells": {k: n * w for k, n in cells.items()},
        "zones": {z: n * w for z, n in zones.items()},
        "inside": inside * w,
        "outside": outside * w,
    }


def truth_play(t: np.ndarray, players: dict[str, np.ndarray], intervals, fps: float = FPS) -> dict:
    playing = in_play(t, intervals)
    return {
        "inside": sum(playing) / fps,
        "outside": (len(playing) - sum(playing)) / fps,
        "players": {pid: truth_player(xy, playing, fps) for pid, xy in players.items()},
    }


def deviation(got: dict, truth: dict) -> float:
    """Mayor diferencia en segundos entre `PlayOccupancyReport.to_dict()` (o lo mismo leído del informe) y la verdad:
    vídeo dentro y fuera y, por jugador, dentro, fuera, cada celda de la rejilla 20 × 20 y cada zona."""
    out = [abs(got["inside_s"] - truth["inside"]), abs(got["outside_s"] - truth["outside"])]
    for pid, want in truth["players"].items():
        p = got["players"][pid]
        out += [abs(p["inside_s"] - want["inside"]), abs(p["outside_s"] - want["outside"])]
        if p["map"] is None:
            out.append(want["inside"])
            continue
        grid = np.array(p["map"]["grid_s"], float)
        assert grid.shape == (20, 20)
        expected = np.zeros((20, 20))
        for (ix, iy), s in want["cells"].items():
            expected[iy, ix] = s
        out.append(float(np.abs(grid - expected).max()))
        out += [abs(p["map"]["zones_s"][z] - want["zones"][z]) for z in ZONE_NAMES]
    return float(max(out))


def sm_of(t, players: dict[str, np.ndarray]) -> SmoothedTrack:
    """`SmoothedTrack` a mano: un tramo por racha finita."""
    t = np.asarray(t, float)
    n = len(t)
    pos, interp, segs = {}, {}, {}
    for pid, xy in players.items():
        xy = np.array(xy, float).reshape(n, 2)
        ok = np.isfinite(xy).all(axis=1)
        starts = [k for k in range(n) if ok[k] and (k == 0 or not ok[k - 1])]
        ends = [k for k in range(n) if ok[k] and (k == n - 1 or not ok[k + 1])]
        pos[pid], interp[pid], segs[pid] = xy, np.zeros(n, bool), list(zip(starts, ends, strict=True))
    return SmoothedTrack(times=t, frames=np.arange(n), positions=pos, interpolated=interp, segments=segs,
                         noise_px=dict.fromkeys(players, 0.0))


def auto_points(m: int, rep: int, source: str, fps: float = FPS) -> tuple:
    """`(partido, eventos degradados, puntos emitidos)` de `rallies` (T-022/T-026) o `serves` (T-301)."""
    mt = match(m, fps)
    events = degraded(m, fps, rep)
    if source == "rallies":
        rules = RallyRules()
        rallies = segment_rallies(events, mt.t, mt.seen, rules)
        points = detect_points(rallies, events, mt.t, mt.seen, SIDES_SIM, PointRules(), rules)
    else:
        tracks = player_tracks(mt.t, observe_players(m, fps, rep))
        serves = serves_from_tracks(mt.t, tracks, events, mt.seen)
        assert serves.status == "ok", serves.reason
        points = [p.point for p in points_from_serves(serves, mt.t, tracks, events, mt.seen, SIDES_SIM).points]
    return mt, events, points
