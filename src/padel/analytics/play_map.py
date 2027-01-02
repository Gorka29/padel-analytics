"""T-305: mapa de juego de cada jugador, sólo con el tiempo de los puntos y plegado en una mitad de la pista.

Consume `SmoothedTrack` (T-010) y una lista de intervalos `(start, end)` en segundos sobre `sm.times`; no sabe de dónde
salen los puntos (eso lo declara `PlayPoints.source`). Diseño: `docs/designs/T-305.md` (D1).

- **Juego**: el fotograma `k` cuenta, con todo su peso y una sola vez, si `start <= t[k] <= end` en algún intervalo
  (comparación exacta, sin tolerancia).
- **Pesos**: los de T-012 (`frame_weights` sobre los tramos del jugador), calculados antes de aplicar la máscara: dentro
  más fuera es el tiempo con posición del partido.
- **Plegado**: la celda `(ix, iy)` de la rejilla de T-012 con `iy >= 20` (mitad lejana) pasa a `(19 - ix, 39 - iy)`, un
  giro de 180° (la derecha del jugador sigue siendo su derecha). La rejilla es de 20 × 20: fila 0 = fondo, 19 = red.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from padel.analytics.heatmap import CELL_M, NX, frame_weights, zone_labels
from padel.analytics.heatmap import NY as COURT_NY
from padel.court import ZONES
from padel.tracking.smoothing import SmoothedTrack

PLAY_SOURCES = ("rallies", "serves", "marks")
NY = COURT_NY // 2  # filas del mapa plegado: media pista


@dataclass(frozen=True)
class PlayPoints:
    """De dónde salen los puntos y cuáles son."""

    source: str  # uno de PLAY_SOURCES
    intervals: tuple[tuple[float, float], ...]  # (start, end) en s sobre `sm.times`


@dataclass(frozen=True)
class PlayMap:
    grid_s: np.ndarray  # (NY, NX) s, [iy, ix]; fila 0 = fondo, fila NY - 1 = red
    zones_s: dict[str, float]  # {"net"|"transition"|"defense": s}

    def to_dict(self) -> dict:
        return {
            "grid_s": [[float(v) for v in row] for row in self.grid_s],
            "zones_s": {z: float(v) for z, v in self.zones_s.items()},
        }


@dataclass(frozen=True)
class PlayerPlay:
    inside_s: float  # tiempo con posición dentro de los puntos
    outside_s: float  # tiempo con posición fuera de los puntos
    map: PlayMap | None  # None = ningún fotograma con posición dentro de los puntos

    def to_dict(self) -> dict:
        return {
            "inside_s": float(self.inside_s),
            "outside_s": float(self.outside_s),
            "map": None if self.map is None else self.map.to_dict(),
        }


@dataclass(frozen=True)
class PlayOccupancyReport:
    cell_m: float
    nx: int
    ny: int
    n_points: int  # intervalos con al menos un fotograma dentro
    inside_s: float  # segundos de vídeo dentro de los puntos
    outside_s: float  # segundos de vídeo fuera de los puntos
    players: dict[str, PlayerPlay]

    def to_dict(self) -> dict:
        return {
            "cell_m": float(self.cell_m),
            "nx": int(self.nx),
            "ny": int(self.ny),
            "n_points": int(self.n_points),
            "inside_s": float(self.inside_s),
            "outside_s": float(self.outside_s),
            "players": {pid: p.to_dict() for pid, p in self.players.items()},
        }


def play_frames(times, intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    """Máscara `(N,)` de los fotogramas de juego (T-308): `start <= t[k] <= end` en algún intervalo. Es la única regla:
    la usan el mapa y las estadísticas de sólo juego. `ValueError` con un intervalo no válido."""
    return _play_mask(np.asarray(times, dtype=float), intervals)[0]


def check_mask(mask, n: int) -> np.ndarray:
    """`mask` como bool `(n,)`; `ValueError` si es de otra forma o de otro tipo."""
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != (n,):
        raise ValueError(f"mask debe ser bool de forma ({n},), no {m.dtype} {m.shape}")
    return m


def mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Rachas seguidas de `mask` como `(k0, k1)` inclusivos, en orden (T-321: cada una es un tramo aparte)."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _play_mask(times: np.ndarray, intervals: Sequence[tuple[float, float]]) -> tuple[np.ndarray, int]:
    """`(máscara de fotogramas de juego, intervalos con al menos un fotograma)`."""
    mask = np.zeros(len(times), dtype=bool)
    n_points = 0
    for start, end in intervals:
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            raise ValueError("intervalo de punto no válido: extremos finitos y fin no anterior al inicio")
        a = int(np.searchsorted(times, start, side="left"))
        b = int(np.searchsorted(times, end, side="right"))
        mask[a:b] = True
        n_points += b > a
    return mask, n_points


def _player_play(sm: SmoothedTrack, pid: str, mask: np.ndarray) -> PlayerPlay:
    w = frame_weights(sm.times, sm.segments.get(pid, []))
    labels = zone_labels(sm, pid)  # valida tramos y NaN
    with_pos = np.array([lab is not None for lab in labels], dtype=bool)
    idx = np.flatnonzero(with_pos & mask)
    outside_s = float(w[with_pos & ~mask].sum())
    if len(idx) == 0:
        return PlayerPlay(0.0, outside_s, None)
    pos = sm.positions[pid][idx]
    ix = np.clip(np.floor(pos[:, 0] / CELL_M), 0, NX - 1).astype(int)
    iy = np.clip(np.floor(pos[:, 1] / CELL_M), 0, COURT_NY - 1).astype(int)
    far = iy >= NY
    ix = np.where(far, NX - 1 - ix, ix)
    iy = np.where(far, COURT_NY - 1 - iy, iy)
    grid = np.bincount(iy * NX + ix, weights=w[idx], minlength=NX * NY).reshape(NY, NX)
    zones = {z: 0.0 for z in ZONES}
    for k in idx:
        zones[labels[int(k)][1]] += float(w[k])
    return PlayerPlay(float(grid.sum()), outside_s, PlayMap(grid, zones))


def play_occupancy(sm: SmoothedTrack, intervals: Sequence[tuple[float, float]]) -> PlayOccupancyReport:
    """Mapa de juego de cada jugador de `sm.positions` y segundos de vídeo dentro y fuera de `intervals`.

    `ValueError` si un extremo no es finito, `end < start` o `sm` rompe su contrato (NaN dentro de un tramo)."""
    times = np.asarray(sm.times, dtype=float)
    mask, n_points = _play_mask(times, intervals)
    video = frame_weights(times, [(0, len(times) - 1)])
    return PlayOccupancyReport(
        cell_m=CELL_M,
        nx=NX,
        ny=NY,
        n_points=n_points,
        inside_s=float(video[mask].sum()),
        outside_s=float(video[~mask].sum()),
        players={pid: _player_play(sm, pid, mask) for pid in sm.positions},
    )
