"""Colocación de golpes: dónde bota cada golpe de cada jugador (T-277).

Entrada: los eventos de pelota (`padel.tracking.ball.BallEvent`) y el `ShotReport` que `shot_stats` (T-021) devolvió
para **esos mismos eventos**. La asignación de jugador y su posición al golpear (`ShotRecord.player`, `player_xy`)
se copian tal cual: aquí no se reasigna nada. De cada evento sólo se leen `t`, `kind` y `court_xy`; **nunca
`player`, `side` ni `wall`** (la mitad sale de `court_xy` con `side_of`).

**Definición.** Para cada golpe asignado (jugador `p`, posición `(px, py)`, mitad `h = side_of(py)`) se recorren los
eventos siguientes en orden y el primero que decide manda:

| Evento siguiente | Resultado |
|---|---|
| `"hit"` (asignado o no) | sin colocación, motivo `volley` |
| `"wall"` (con o sin posición) | sin colocación, motivo `direct_wall` |
| `"bounce"` sin posición válida | se salta (primer bote **con posición**) |
| `"bounce"` con posición en la mitad `h` | sin colocación, motivo `net` |
| `"bounce"` con posición en la otra mitad | **colocación**: el bote |
| cualquier otro `kind` | sin colocación, motivo `other_contact` |
| fin de la lista | sin colocación, motivo `no_bounce` |

- **Celda** = `(zone_of(by), lateral)` del bote, con `lateral` = `"left"` si x < `LATERAL_SPLIT_X` y `"right"` si
  no. Es visto desde la cámara (como `REFERENCE_POINTS` y T-021): en la mitad lejana es el contrario de la mano del
  jugador. La mitad de la celda es siempre la contraria a la del golpeador (`bounce_half`).
- **Dirección**: `"parallel"` si el lateral del bote es el del jugador al golpear (misma regla x < 5), `"cross"` si
  no. Compara dos `x` en el mismo sistema, así que no depende del punto de vista.
- Un golpe sin asignar (`player is None`) no tiene colocación ni motivo: se cuenta en `n_unassigned`.
- No hay alturas, velocidades ni tiempos de vuelo. Nada se recorta a la pista ni se interpola.

**Límites declarados.** No se recorta por rallies de T-026: tras una bola fuera el saque del punto siguiente da
`volley`, y un bote de la cola del punto puede colocar el último golpe; un bote con `court_xy` fuera de la pista en
la mitad contraria sale como colocación. Quien llama puede recortar los eventos por rally antes. Una pared no
detectada antes del bote deja pasar el bote como colocación. Determinista, sin aleatoriedad. Sólo `padel.court`,
`padel.analytics.shots`, `padel.tracking.ball` y `padel.types`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from padel.analytics.shots import LATERAL_SPLIT_X, ShotReport, _event_xy
from padel.court import ZONES, side_of, zone_of
from padel.tracking.ball import BallEvent
from padel.types import PLAYER_IDS

NO_PLACEMENT_REASONS = ("volley", "direct_wall", "net", "other_contact", "no_bounce")
DIRECTIONS = ("cross", "parallel")
_LATERALS = ("left", "right")


def _lateral(x: float) -> str:
    return "left" if x < LATERAL_SPLIT_X else "right"


@dataclass(frozen=True)
class PlacementRecord:
    """Un golpe, en orden de `t`. `player=None` = sin asignar (todo lo demás `None`). Asignado: exactamente uno de
    `cell` y `reason` no es `None`; `bounce_*` y `direction` van con `cell`."""

    t: float
    player: str | None
    player_xy: tuple[float, float] | None
    bounce_t: float | None
    bounce_xy: tuple[float, float] | None
    bounce_half: str | None
    cell: tuple[str, str] | None  # (zone, lateral)
    direction: str | None
    reason: str | None

    def to_dict(self) -> dict:
        def pt(p):
            return None if p is None else [float(p[0]), float(p[1])]

        return {
            "t": float(self.t),
            "player": self.player,
            "player_xy": pt(self.player_xy),
            "bounce_t": None if self.bounce_t is None else float(self.bounce_t),
            "bounce_xy": pt(self.bounce_xy),
            "bounce_half": self.bounce_half,
            "cell": None if self.cell is None else list(self.cell),
            "direction": self.direction,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PlayerPlacementStats:
    """Golpes asignados a un jugador. `cells`: zona -> lateral -> n (6 claves con ceros)."""

    n_shots: int
    n_placed: int
    cells: dict[str, dict[str, int]]
    directions: dict[str, int]
    no_placement: dict[str, int]

    def to_dict(self) -> dict:
        return {
            "n_shots": int(self.n_shots),
            "n_placed": int(self.n_placed),
            "cells": {z: {la: int(n) for la, n in zz.items()} for z, zz in self.cells.items()},
            "directions": {d: int(n) for d, n in self.directions.items()},
            "no_placement": {r: int(n) for r, n in self.no_placement.items()},
        }


@dataclass(frozen=True)
class PlacementReport:
    lateral_split_x: float
    reasons: tuple[str, ...]
    n_hits: int
    n_unassigned: int
    records: tuple[PlacementRecord, ...]
    players: dict[str, PlayerPlacementStats]

    def to_dict(self) -> dict:
        return {
            "lateral_split_x": float(self.lateral_split_x),
            "reasons": list(self.reasons),
            "n_hits": int(self.n_hits),
            "n_unassigned": int(self.n_unassigned),
            "records": [r.to_dict() for r in self.records],
            "players": {pid: p.to_dict() for pid, p in self.players.items()},
        }


def _place(events: Sequence[BallEvent], i: int, pxy: tuple[float, float]):
    """Resultado del golpe `events[i]`: `("cell", t, xy)` o `("reason", motivo)`."""
    half = side_of(pxy[1])
    for e in events[i + 1:]:
        if e.kind == "hit":
            return ("reason", "volley")
        if e.kind == "wall":
            return ("reason", "direct_wall")
        if e.kind == "bounce":
            xy = _event_xy(e)
            if xy is None:
                continue
            if side_of(xy[1]) == half:
                return ("reason", "net")
            return ("cell", float(e.t), xy)
        return ("reason", "other_contact")
    return ("reason", "no_bounce")


def shot_placement(events: Sequence[BallEvent], shots: ShotReport) -> PlacementReport:
    """Colocación de cada golpe asignado de `shots` (el `ShotReport` de `shot_stats` para estos `events`).

    Ver el docstring del módulo para la definición. Falla cerrado (`ValueError`) si algún `t` no es finito, los
    eventos no vienen ordenados por `t` (no se reordenan: con instantes iguales decide el orden de entrada) o
    `shots` no corresponde a estos eventos (distinto número de golpes o distinto `t` en algún golpe).
    """
    ts = [float(e.t) for e in events]
    if not all(math.isfinite(t) for t in ts):
        raise ValueError("todo t de evento debe ser finito")
    if any(b < a for a, b in itertools.pairwise(ts)):
        raise ValueError("los eventos deben venir ordenados por t")
    hit_idx = [i for i, e in enumerate(events) if e.kind == "hit"]
    if not (shots.n_hits == len(shots.shots) == len(hit_idx)):
        raise ValueError(f"shots no corresponde a los eventos: {len(shots.shots)} golpes en shots "
                         f"(n_hits={shots.n_hits}) y {len(hit_idx)} en los eventos")
    for k, i in enumerate(hit_idx):
        if shots.shots[k].t != ts[i]:
            raise ValueError(f"shots no corresponde a los eventos: el golpe {k} tiene t={shots.shots[k].t} "
                             f"en shots y t={ts[i]} en los eventos")

    records: list[PlacementRecord] = []
    for k, i in enumerate(hit_idx):
        s = shots.shots[k]
        if s.player is None or s.player_xy is None:
            records.append(PlacementRecord(ts[i], None, None, None, None, None, None, None, None))
            continue
        pxy = (float(s.player_xy[0]), float(s.player_xy[1]))
        res = _place(events, i, pxy)
        if res[0] == "reason":
            records.append(PlacementRecord(ts[i], s.player, pxy, None, None, None, None, None, res[1]))
            continue
        _, bt, (bx, by) = res
        lat = _lateral(bx)
        direction = "parallel" if lat == _lateral(pxy[0]) else "cross"
        records.append(PlacementRecord(ts[i], s.player, pxy, bt, (bx, by), side_of(by), (zone_of(by), lat),
                                       direction, None))

    players: dict[str, PlayerPlacementStats] = {}
    for pid in PLAYER_IDS:
        mine = [r for r in records if r.player == pid]
        cells = {z: {la: 0 for la in _LATERALS} for z in ZONES}
        directions = {d: 0 for d in DIRECTIONS}
        no_pl = {r: 0 for r in NO_PLACEMENT_REASONS}
        for r in mine:
            if r.cell is not None:
                cells[r.cell[0]][r.cell[1]] += 1
                directions[r.direction] += 1  # type: ignore[index]
            else:
                no_pl[r.reason] += 1  # type: ignore[index]
        players[pid] = PlayerPlacementStats(
            n_shots=len(mine), n_placed=sum(r.cell is not None for r in mine), cells=cells,
            directions=directions, no_placement=no_pl)
    return PlacementReport(
        lateral_split_x=float(LATERAL_SPLIT_X),
        reasons=NO_PLACEMENT_REASONS,
        n_hits=len(records),
        n_unassigned=sum(r.player is None for r in records),
        records=tuple(records),
        players=players,
    )
