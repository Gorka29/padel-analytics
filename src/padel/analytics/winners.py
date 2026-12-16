"""Winners y errores por jugador a partir del fin de cada punto (T-267).

Es un **mapeo sobre salidas que ya existen**: los `Point` de T-022 (`detect_points`: causa, mitad que pierde, pareja
ganadora y su último golpe) y el `ShotReport` de T-021 (`shot_stats`: quién hizo cada golpe) **de los mismos eventos**.
Sin visión nueva ni física nueva; determinista; sólo `padel.analytics.points`, `padel.analytics.shots` y
`padel.types`. No importa `padel.sim`, no lee `sim_truth` ni `BallEvent.player`.

Mapeo exacto (igual que `winner_is_hitter` del simulador):

- `double_bounce` → **winner** del último golpeador (el rival dejó que botase dos veces);
- `net`, `out`, `direct_wall` → **error** del último golpeador.

Forzado / no forzado queda fuera. Un punto sólo se atribuye si se sabe de quién fue el último golpe; si no, queda
«sin atribuir» con un motivo de la lista cerrada `UNATTRIBUTED_REASONS` (nunca se elige un compañero ni se atribuye
un punto con ganador «unknown»). Los puntos sin atribuir no suman a nadie, ni a la pareja.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from padel.analytics.points import Point
from padel.analytics.shots import ShotReport
from padel.types import PLAYER_IDS, TEAMS, team_of

KINDS = ("winner", "error")
KIND_OF_CAUSE = {"double_bounce": "winner", "net": "error", "out": "error", "direct_wall": "error"}

# motivo → texto en español (lista cerrada)
UNATTRIBUTED_REASONS = {
    "point_unknown": "el punto no tiene causa, mitad que pierde o pareja ganadora conocidas (T-022)",
    "last_hit_inferred": "el último golpe del punto no se detectó (se infirió por cambio de mitad): se sabe la "
                         "mitad pero no el jugador",
    "hitter_half_mismatch": "el último golpe detectado es de la mitad contraria a la del golpeador esperado "
                            "(golpe del receptor perdido)",
    # también cuando uno de los dos golpes simultáneos no tiene jugador asignado
    "last_hit_ambiguous": "dos golpes en el mismo instante con jugadores distintos (o uno sin asignar)",
    "last_hit_unassigned": "el último golpe no tiene jugador asignado (T-021: sin posición o a más de radius_m)",
    "team_mismatch": "la pareja del jugador no es la que esperan la causa y `sides`",
}


def _other(half: str) -> str:
    return "far" if half == "near" else "near"


@dataclass(frozen=True)
class PointAttribution:
    """Atribución de un punto: `reason is None` ⇔ `player` y `kind` no son `None`."""

    point: Point
    player: str | None
    kind: str | None  # "winner" | "error"
    reason: str | None  # clave de `UNATTRIBUTED_REASONS`

    def to_dict(self) -> dict[str, Any]:
        return {"point": self.point.to_dict(), "player": self.player, "kind": self.kind, "reason": self.reason}


@dataclass(frozen=True)
class WinnersErrors:
    points: tuple[PointAttribution, ...]
    players: dict[str, dict[str, int]]  # P1..P4 -> {"winners": n, "errors": n}
    teams: dict[str, dict[str, int]]  # T1, T2 -> suma de sus dos jugadores
    n_points: int
    n_attributed: int
    unattributed: dict[str, int]  # todos los motivos de la lista, con ceros

    def to_dict(self) -> dict[str, Any]:
        return {"points": [a.to_dict() for a in self.points], "n_points": int(self.n_points),
                "n_attributed": int(self.n_attributed),
                "unattributed": {k: int(v) for k, v in self.unattributed.items()}}


def _attribute(p: Point, by_t: dict[float, set[str | None]]) -> tuple[str | None, str | None, str | None]:
    """`(jugador, tipo, motivo)` de un punto (ver el docstring del módulo)."""
    if p.cause not in KIND_OF_CAUSE or p.winner == "unknown" or p.loser_half is None:
        return None, None, "point_unknown"
    kind = KIND_OF_CAUSE[p.cause]
    half = _other(p.loser_half) if kind == "winner" else p.loser_half
    if p.last_hit_t is None:
        return None, None, "last_hit_inferred"
    if p.last_hit_half != half:
        return None, None, "hitter_half_mismatch"
    players = by_t.get(float(p.last_hit_t))
    if players is None:
        raise ValueError(f"el golpe de t={p.last_hit_t} del punto no está en `shots`: entradas de eventos distintos")
    if len(players) > 1:
        return None, None, "last_hit_ambiguous"
    player = next(iter(players))
    if player is None:
        return None, None, "last_hit_unassigned"
    expected = p.winner if kind == "winner" else ("T2" if p.winner == "T1" else "T1")
    if team_of(player) != expected:
        return None, None, "team_mismatch"
    return player, kind, None


def attribute_points(points: Sequence[Point], shots: ShotReport) -> WinnersErrors:
    """Atribuye cada punto a un jugador y a winner/error (o lo deja sin atribuir con motivo).

    `points` son los de `detect_points` y `shots` el de `shot_stats` **de los mismos eventos**; si el último golpe de
    un punto no está en `shots` (entradas de eventos distintos) `ValueError`. Salida en el orden de `points`.
    """
    by_t: dict[float, set[str | None]] = {}
    for s in shots.shots:
        by_t.setdefault(float(s.t), set()).add(s.player)
    atts: list[PointAttribution] = []
    players = {pid: {"winners": 0, "errors": 0} for pid in PLAYER_IDS}
    unattributed = {k: 0 for k in UNATTRIBUTED_REASONS}
    for p in points:
        player, kind, reason = _attribute(p, by_t)
        atts.append(PointAttribution(p, player, kind, reason))
        if reason is not None:
            unattributed[reason] += 1
        else:
            players[player]["winners" if kind == "winner" else "errors"] += 1  # type: ignore[index]
    teams = {t: {"winners": sum(players[q]["winners"] for q in ps), "errors": sum(players[q]["errors"] for q in ps)}
             for t, ps in TEAMS.items()}
    n_attr = sum(1 for a in atts if a.reason is None)
    return WinnersErrors(points=tuple(atts), players=players, teams=teams, n_points=len(atts), n_attributed=n_attr,
                         unattributed=unattributed)
