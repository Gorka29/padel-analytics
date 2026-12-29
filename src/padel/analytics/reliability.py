"""T-308: cuánto se puede fiar uno de las cifras de jugador (diseño `docs/designs/T-308.md`, D3).

Consume `SmoothedTrack` (T-010) y mide, por ámbito (partido entero o sólo el juego), con los pesos del vídeo:

- **Sin posición**: tiempo del ámbito fuera de los tramos del jugador (lo que rellena el suavizado tiene posición).
- **Parejas mezcladas**: en los fotogramas con los cuatro localizados, hay dos en cada mitad (`side_of`) y son uno de
  cada pareja. Una racha se mide sobre el vídeo entero, saltando los fotogramas sin los cuatro, y sólo cuenta si es
  **sostenida** (≥ `MIXED_RUN_S`). Un reparto 3-1, dos compañeros cambiados o las dos parejas enteras no se ven.

Los límites son decisiones de presentación fijadas antes de medir: no salen de datos. Sólo `numpy`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padel.analytics.heatmap import frame_weights
from padel.analytics.play_map import check_mask
from padel.court import side_of
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS, TEAMS

MIXED_RUN_S = 5.0  # una mezcla más corta no cuenta (cruces y visitas cortas)
MIXED_PCT = 5.0  # avisa si las parejas salen mezcladas más de este % del tiempo comprobado
NO_POSITION_PCT = 20.0  # avisa si un jugador está sin posición más de este % del ámbito
_EPS = 1e-9  # tolerancia de coma flotante: justo en el límite no avisa


def params() -> dict[str, float]:
    """Los tres límites, como van en `meta.params.reliability`."""
    return {"mixed_run_s": MIXED_RUN_S, "mixed_pct": MIXED_PCT, "no_position_pct": NO_POSITION_PCT}


@dataclass(frozen=True)
class PlayerReliability:
    no_position_s: float
    no_position_pct: float
    low: bool

    def to_dict(self) -> dict:
        return {
            "no_position_s": float(self.no_position_s),
            "no_position_pct": float(self.no_position_pct),
            "low": bool(self.low),
        }


@dataclass(frozen=True)
class ScopeReliability:
    total_s: float
    checked_s: float  # tiempo del ámbito con los cuatro localizados
    mixed_s: float  # de él, en rachas mezcladas sostenidas
    mixed_pct: float | None  # None = nunca están los cuatro a la vez
    mixed: bool
    players: dict[str, PlayerReliability]

    def to_dict(self) -> dict:
        return {
            "total_s": float(self.total_s),
            "checked_s": float(self.checked_s),
            "mixed_s": float(self.mixed_s),
            "mixed_pct": None if self.mixed_pct is None else float(self.mixed_pct),
            "mixed": bool(self.mixed),
            "players": {pid: p.to_dict() for pid, p in self.players.items()},
        }


@dataclass(frozen=True)
class Reliability:
    match: ScopeReliability
    play: ScopeReliability | None  # None = no se pasó máscara de juego o no tiene ningún fotograma

    def to_dict(self) -> dict:
        return {"match": self.match.to_dict(), "play": None if self.play is None else self.play.to_dict()}


def _located(sm: SmoothedTrack, pid: str) -> np.ndarray:
    out = np.zeros(len(sm.times), dtype=bool)
    if pid not in sm.positions:
        return out
    for k0, k1 in sm.segments.get(pid, []):
        out[k0 : k1 + 1] = True
    if not np.isfinite(sm.positions[pid][out]).all():
        raise ValueError(f"{pid}: posición no finita dentro de un tramo")
    return out


def _mixed_frames(sm: SmoothedTrack, located: dict[str, np.ndarray], weights: np.ndarray):
    """`(fotogramas con los cuatro, los de ellos en una racha mezclada sostenida)`."""
    checked = np.logical_and.reduce(list(located.values()))
    sustained = np.zeros(len(sm.times), dtype=bool)
    idx = np.flatnonzero(checked)
    if len(idx) == 0:
        return checked, sustained
    far = {pid: np.array([side_of(float(y)) == "far" for y in sm.positions[pid][idx, 1]]) for pid in PLAYER_IDS}
    mixed = np.logical_and.reduce([far[a] != far[b] for a, b in TEAMS.values()])
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mixed, [False])).astype(np.int8)))
    for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):  # sobre los fotogramas comprobados
        run = idx[a:b]
        if weights[run].sum() >= MIXED_RUN_S - _EPS:
            sustained[run] = True
    return checked, sustained


def _scope(mask, weights, located, checked, sustained) -> ScopeReliability:
    total = float(weights[mask].sum())
    checked_s = float(weights[mask & checked].sum())
    mixed_s = float(weights[mask & sustained].sum())
    players = {}
    for pid, ok in located.items():
        lost = float(weights[mask & ~ok].sum())
        players[pid] = PlayerReliability(
            lost, 100.0 * lost / total if total > 0 else 0.0, lost > NO_POSITION_PCT / 100.0 * total + _EPS
        )
    return ScopeReliability(
        total_s=total,
        checked_s=checked_s,
        mixed_s=mixed_s,
        mixed_pct=100.0 * mixed_s / checked_s if checked_s > 0 else None,
        mixed=mixed_s > MIXED_PCT / 100.0 * checked_s + _EPS,
        players=players,
    )


def reliability(sm: SmoothedTrack, play_mask=None) -> Reliability:
    """Fiabilidad del partido entero y, con `play_mask` (bool `(N,)`, `play_map.play_frames`), la del juego.

    `ValueError` con una máscara de otra forma o tipo, o una posición no finita dentro de un tramo."""
    n = len(sm.times)
    weights = frame_weights(sm.times, [(0, n - 1)]) if n else np.zeros(0)
    if play_mask is not None:
        play_mask = check_mask(play_mask, n)
    located = {pid: _located(sm, pid) for pid in PLAYER_IDS}
    checked, sustained = _mixed_frames(sm, located, weights)
    whole = _scope(np.ones(n, dtype=bool), weights, located, checked, sustained)
    play = None
    if play_mask is not None and play_mask.any():
        play = _scope(play_mask, weights, located, checked, sustained)
    return Reliability(whole, play)
