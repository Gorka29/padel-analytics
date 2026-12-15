"""Golpes por jugador, velocidad horizontal media estimada y zonas de impacto (T-021).

Entrada: la lista de eventos de pelota (`padel.tracking.ball.BallEvent`, de `track_ball` o de quien llame) y un
`SmoothedTrack` (T-010) con P1-P4. De cada evento sólo se leen `t`, `kind` y `court_xy`; **nunca `player`**.
Significado de `kind`: `"hit"` (golpe), `"bounce"` (bote) y `"wall"` (pared). Cualquier otro (`"other"` de
`track_ball`, etc.) es una **barrera**: no es golpe, no da posición y corta la velocidad del golpe anterior.

- **Asignación**: el golpe es del jugador más cercano a su posición en su instante, en su misma mitad
  (`side_of`) y a no más de `radius_m`. Sin candidato queda «sin asignar» (`player=None`), se cuenta en
  `n_unassigned` y no entra en ningún jugador; nunca se reparte a la fuerza. No hay regla de alternancia.
- **Velocidad horizontal media estimada** (m/s y km/h) de un golpe asignado: distancia en el suelo entre la
  posición del jugador que golpea y el evento **inmediato** siguiente (la posición de un bote o pared, o la
  del jugador de un golpe siguiente asignado), dividida por el tiempo entre ambos. NO es la velocidad de salida
  de la pelota ni una velocidad 3D (ADR-002: con una cámara la pelota en el aire no tiene 3D observable). Si hay
  una pared entre medias que no se detectó, el recorrido se pliega y la velocidad se **subestima**. Un siguiente
  sin posición, sin asignar, de otro tipo, a menos de `min_dt_s` o inexistente da `None`, nunca 0. Los eventos
  posteriores al fin del punto (p. ej. un bote tras la red) generan una velocidad si quien llama no los recorta
  con los rallies de T-026.
- **Zona de impacto**: celda `(side, zone, lateral)` de la posición del jugador al golpear: `side_of`,
  `zone_of` de `padel.court` y `lateral` = `"left"` si x < `LATERAL_SPLIT_X` y `"right"` si no (vistos desde
  la cámara, como `REFERENCE_POINTS`; en la mitad lejana es al revés que la mano del jugador).

La posición de un jugador en un instante sale de `SmoothedTrack` sin cruzar cortes de tramo ni extrapolar.
Las posiciones no se recortan a la pista. Determinista, sin aleatoriedad. Sólo `numpy` y `padel.court`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from padel.court import COURT_WIDTH, ZONES, side_of, zone_of
from padel.tracking.ball import BallEvent
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS

SPEED_KIND = "velocidad horizontal media estimada"
LATERAL_SPLIT_X = COURT_WIDTH / 2
SIDES = ("near", "far")
LATERALS = ("left", "right")
_CONTACT_KINDS = ("bounce", "wall")


@dataclass(frozen=True)
class ShotRecord:
    """Un golpe (evento `"hit"`), en orden de `t`. `player=None` = sin asignar."""

    t: float
    player: str | None
    event_xy: tuple[float, float] | None
    player_xy: tuple[float, float] | None
    distance_m: float | None
    cell: tuple[str, str, str] | None
    next_kind: str | None
    dt_s: float | None
    speed_ms: float | None
    speed_kmh: float | None

    def to_dict(self) -> dict:
        def pt(p):
            return None if p is None else [float(p[0]), float(p[1])]

        def f(x):
            return None if x is None else float(x)

        return {
            "t": float(self.t),
            "player": self.player,
            "event_xy": pt(self.event_xy),
            "player_xy": pt(self.player_xy),
            "distance_m": f(self.distance_m),
            "cell": None if self.cell is None else list(self.cell),
            "next_kind": self.next_kind,
            "dt_s": f(self.dt_s),
            "speed_ms": f(self.speed_ms),
            "speed_kmh": f(self.speed_kmh),
        }


@dataclass(frozen=True)
class PlayerShotStats:
    """Golpes asignados a un jugador. `cells`: side -> zone -> lateral -> n (las 12 claves, con ceros)."""

    n_shots: int
    n_with_speed: int
    mean_speed_ms: float | None
    max_speed_ms: float | None
    mean_speed_kmh: float | None
    max_speed_kmh: float | None
    cells: dict[str, dict[str, dict[str, int]]]

    def to_dict(self) -> dict:
        def f(x):
            return None if x is None else float(x)

        return {
            "n_shots": int(self.n_shots),
            "n_with_speed": int(self.n_with_speed),
            "mean_speed_ms": f(self.mean_speed_ms),
            "max_speed_ms": f(self.max_speed_ms),
            "mean_speed_kmh": f(self.mean_speed_kmh),
            "max_speed_kmh": f(self.max_speed_kmh),
            "cells": {s: {z: {la: int(n) for la, n in zz.items()} for z, zz in ss.items()}
                      for s, ss in self.cells.items()},
        }


@dataclass(frozen=True)
class ShotReport:
    speed_kind: str
    radius_m: float
    min_dt_s: float
    lateral_split_x: float
    n_hits: int
    n_unassigned: int
    shots: tuple[ShotRecord, ...]
    players: dict[str, PlayerShotStats]

    def to_dict(self) -> dict:
        return {
            "speed_kind": self.speed_kind,
            "radius_m": float(self.radius_m),
            "min_dt_s": float(self.min_dt_s),
            "lateral_split_x": float(self.lateral_split_x),
            "n_hits": int(self.n_hits),
            "n_unassigned": int(self.n_unassigned),
            "shots": [s.to_dict() for s in self.shots],
            "players": {pid: p.to_dict() for pid, p in self.players.items()},
        }


def _empty_cells() -> dict[str, dict[str, dict[str, int]]]:
    return {s: {z: {la: 0 for la in LATERALS} for z in ZONES} for s in SIDES}


def _cell_of(xy: tuple[float, float]) -> tuple[str, str, str]:
    x, y = xy
    return (side_of(y), zone_of(y), "left" if x < LATERAL_SPLIT_X else "right")


class _Positions:
    """Posición de cada jugador en un instante, sin cruzar cortes ni extrapolar."""

    def __init__(self, sm: SmoothedTrack):
        self.times = np.asarray(sm.times, dtype=float)
        n = len(self.times)
        if n and (not np.all(np.isfinite(self.times)) or (n > 1 and not np.all(np.diff(self.times) > 0))):
            raise ValueError("sm.times debe ser finito y estrictamente creciente")
        self.tol = 1e-3 * float(np.median(np.diff(self.times))) if n > 1 else 0.0
        self.pos: dict[str, np.ndarray] = {}
        self.seg: dict[str, np.ndarray] = {}  # pid -> (N,) índice de tramo por fotograma, -1 fuera
        for pid in PLAYER_IDS:
            if pid not in sm.positions:
                continue
            self.pos[pid] = np.asarray(sm.positions[pid], dtype=float)
            seg = np.full(n, -1, dtype=int)
            for i, (k0, k1) in enumerate(sm.segments.get(pid, [])):
                seg[k0:k1 + 1] = i
            self.seg[pid] = seg

    def _frame(self, pid: str, k: int) -> np.ndarray:
        p = self.pos[pid][k]
        if not np.all(np.isfinite(p)):
            raise ValueError(f"posición no finita de {pid} en el fotograma {k} dentro de un tramo")
        return p

    def at(self, pid: str, t: float) -> tuple[float, float] | None:
        if pid not in self.pos or len(self.times) == 0:
            return None
        times, seg = self.times, self.seg[pid]
        k = int(np.searchsorted(times, t))  # primer fotograma con times[k] >= t
        for c in (k - 1, k):  # el más cercano a t, si está a <= tol
            if 0 <= c < len(times) and abs(times[c] - t) <= self.tol:
                if seg[c] < 0:
                    return None
                p = self._frame(pid, c)
                return float(p[0]), float(p[1])
        if k <= 0 or k >= len(times):
            return None
        if seg[k - 1] < 0 or seg[k - 1] != seg[k]:
            return None
        p0, p1 = self._frame(pid, k - 1), self._frame(pid, k)
        w = (t - times[k - 1]) / (times[k] - times[k - 1])
        p = p0 + w * (p1 - p0)
        return float(p[0]), float(p[1])


def _event_xy(e: BallEvent) -> tuple[float, float] | None:
    xy = e.court_xy
    if xy is None:
        return None
    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def shot_stats(events: Sequence[BallEvent], sm: SmoothedTrack, *, radius_m: float = 2.0,
               min_dt_s: float = 0.1) -> ShotReport:
    """Golpes por jugador, «velocidad horizontal media estimada» y zona de impacto de cada uno.

    Un golpe (`"hit"` con posición) es del jugador de `sm` más cercano a esa posición en su instante, en su
    misma mitad y a <= `radius_m`; si no hay ninguno queda sin asignar (`n_unassigned`). Su velocidad es la
    distancia en el suelo entre la posición de ese jugador y el evento inmediato siguiente (bote o pared con
    posición, o golpe siguiente asignado: la posición de su jugador) dividida por el tiempo entre ambos (si es
    >= `min_dt_s`). Es una velocidad horizontal media estimada: NO es velocidad de salida ni 3D (ADR-002); una
    pared sin detectar entre medias la subestima, y un evento posterior al fin del punto genera una velocidad
    si quien llama no lo recorta. Cualquier otro siguiente (sin posición, sin asignar, otro tipo, inexistente,
    `dt` < `min_dt_s`) da `None`, nunca 0. No lee `BallEvent.player`. Los eventos deben venir ordenados por `t`
    (no se reordenan: con instantes iguales el orden de entrada decide cuál es «el siguiente»).
    """
    if not (math.isfinite(radius_m) and radius_m > 0):
        raise ValueError(f"radius_m debe ser finito y > 0, no {radius_m!r}")
    if not (math.isfinite(min_dt_s) and min_dt_s >= 0):
        raise ValueError(f"min_dt_s debe ser finito y >= 0, no {min_dt_s!r}")
    ts = [float(e.t) for e in events]
    if not all(math.isfinite(t) for t in ts):
        raise ValueError("todo t de evento debe ser finito")
    if any(b < a for a, b in itertools.pairwise(ts)):
        raise ValueError("los eventos deben venir ordenados por t")
    pos = _Positions(sm)

    # 1) asignación de cada golpe
    assigned: dict[int, tuple[str, tuple[float, float], tuple[float, float], float]] = {}
    for i, e in enumerate(events):
        if e.kind != "hit":
            continue
        exy = _event_xy(e)
        if exy is None:
            continue
        best: tuple[str, tuple[float, float], float] | None = None
        for pid in PLAYER_IDS:
            p = pos.at(pid, ts[i])
            if p is None or side_of(p[1]) != side_of(exy[1]):
                continue
            d = math.hypot(p[0] - exy[0], p[1] - exy[1])
            if d <= radius_m and (best is None or d < best[2]):
                best = (pid, p, d)
        if best is not None:
            assigned[i] = (best[0], best[1], exy, best[2])

    # 2) registros con velocidad y celda
    records: list[ShotRecord] = []
    for i, e in enumerate(events):
        if e.kind != "hit":
            continue
        nxt = events[i + 1] if i + 1 < len(events) else None
        next_kind = None if nxt is None else nxt.kind
        if i not in assigned:
            records.append(ShotRecord(ts[i], None, _event_xy(e), None, None, None, next_kind, None, None, None))
            continue
        pid, pxy, exy, dist = assigned[i]
        end = None
        if nxt is not None:
            if nxt.kind in _CONTACT_KINDS:
                end = _event_xy(nxt)
            elif nxt.kind == "hit" and (i + 1) in assigned:
                end = assigned[i + 1][1]
        dt = speed = kmh = None
        if end is not None:
            d_t = ts[i + 1] - ts[i]
            if d_t >= min_dt_s and d_t > 0:
                dt = d_t
                speed = math.hypot(end[0] - pxy[0], end[1] - pxy[1]) / d_t
                kmh = speed * 3.6
        records.append(ShotRecord(ts[i], pid, exy, pxy, dist, _cell_of(pxy), next_kind, dt, speed, kmh))

    # 3) por jugador
    players: dict[str, PlayerShotStats] = {}
    for pid in PLAYER_IDS:
        mine = [r for r in records if r.player == pid]
        cells = _empty_cells()
        for r in mine:
            s, z, la = r.cell  # type: ignore[misc]
            cells[s][z][la] += 1
        sp = [r.speed_ms for r in mine if r.speed_ms is not None]
        players[pid] = PlayerShotStats(
            n_shots=len(mine),
            n_with_speed=len(sp),
            mean_speed_ms=float(np.mean(sp)) if sp else None,
            max_speed_ms=float(max(sp)) if sp else None,
            mean_speed_kmh=float(np.mean(sp)) * 3.6 if sp else None,
            max_speed_kmh=float(max(sp)) * 3.6 if sp else None,
            cells=cells,
        )
    return ShotReport(
        speed_kind=SPEED_KIND,
        radius_m=float(radius_m),
        min_dt_s=float(min_dt_s),
        lateral_split_x=float(LATERAL_SPLIT_X),
        n_hits=len(records),
        n_unassigned=sum(r.player is None for r in records),
        shots=tuple(records),
        players=players,
    )
