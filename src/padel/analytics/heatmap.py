"""T-012: mapas de calor individuales (rejilla de 0,5 m) y tiempo por zona red/transición/fondo.

Consume `SmoothedTrack` (T-010) tal cual. La posición de un jugador es su punto de apoyo suavizado en metros de
pista; sólo cuentan los fotogramas dentro de `sm.segments` (ausentes pesan 0). Las filas del mapa son `y`
(fila 0 = junto a la cámara) y las columnas `x`.

Recorte: toda posición finita fuera de `[0, 10] x [0, 20]` (según `padel.court.in_court`, margen 0) se recorta a la
celda de borde, no se pierde, y su peso se suma a `clipped_s`.

`occupied_s` es el tiempo con posición repartido entre celdas: regla del punto medio en `t` real, así que con `t`
uniforme vale (fotogramas con posición) x periodo. NO es el `time_s` de T-011 (`Σ (t_fin - t_ini)` por tramo, el
denominador de la velocidad media): con `t` uniforme `occupied_s - time_s = n_tramos x periodo`. No deben
compararse ni mezclarse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padel.court import COURT_LENGTH, COURT_WIDTH, ZONES, in_court, side_of, zone_of
from padel.tracking.smoothing import SmoothedTrack

CELL_M = 0.5
NX = round(COURT_WIDTH / CELL_M)  # 20
NY = round(COURT_LENGTH / CELL_M)  # 40
SIDES = ("near", "far")


def _check_segments(n: int, segments) -> None:
    for k0, k1 in segments:
        if not (0 <= k0 <= k1 < n):
            raise ValueError(f"tramo ({k0}, {k1}) fuera de [0, {n})")


def frame_weights(times, segments) -> np.ndarray:
    """Peso en segundos de cada fotograma: regla del punto medio en `t` real dentro de cada tramo.

    El fotograma `k` cubre de `(t[k-1]+t[k])/2` a `(t[k]+t[k+1])/2`; los extremos del tramo se alargan medio periodo
    hacia fuera (`period = median(diff(times))` de todo el partido). Cada tramo suma `t[k1] - t[k0] + period`.
    Fuera de los tramos el peso es 0. Con menos de 2 fotogramas no hay periodo y todo pesa 0."""
    t = np.asarray(times, dtype=float)
    n = len(t)
    w = np.zeros(n)
    if n < 2:
        return w
    _check_segments(n, segments)
    period = float(np.median(np.diff(t)))
    for k0, k1 in segments:
        tt = t[k0 : k1 + 1]
        lo = np.empty(len(tt))
        hi = np.empty(len(tt))
        lo[1:] = (tt[:-1] + tt[1:]) / 2
        hi[:-1] = lo[1:]
        lo[0] = tt[0] - period / 2
        hi[-1] = tt[-1] + period / 2
        w[k0 : k1 + 1] = hi - lo
    return w


def _in_segments(n: int, segments) -> np.ndarray:
    inside = np.zeros(n, dtype=bool)
    for k0, k1 in segments:
        inside[k0 : k1 + 1] = True
    return inside


def zone_labels(sm: SmoothedTrack, pid: str) -> list[tuple[str, str] | None]:
    """`(side_of(y), zone_of(y))` por fotograma sobre la `y` recortada a [0, 20]; `None` fuera de los tramos."""
    pos = sm.positions[pid]
    n = len(sm.times)
    segs = sm.segments.get(pid, [])
    _check_segments(n, segs)
    inside = _in_segments(n, segs)
    out: list[tuple[str, str] | None] = [None] * n
    for k in np.flatnonzero(inside):
        if not np.isfinite(pos[k]).all():
            raise ValueError(f"{pid}: posición no finita en el fotograma {int(k)} dentro de un tramo")
        y = float(pos[k, 1])
        yc = min(max(y, 0.0), COURT_LENGTH)
        out[int(k)] = (side_of(yc), zone_of(yc))
    return out


@dataclass(frozen=True)
class Occupancy:
    grid_s: np.ndarray  # (NY, NX) s, [iy, ix]; fila 0 = y en [0; 0,5)
    zones_s: dict[str, dict[str, float]]  # {"near"|"far": {"net"|"transition"|"defense": s}}
    occupied_s: float  # tiempo con posición = grid_s.sum() = Σ zones_s
    interpolated_s: float  # peso de los fotogramas interpolados
    clipped_s: float  # peso de los fotogramas fuera de la pista (recortados a la celda de borde)

    def to_dict(self) -> dict:
        return {
            "grid_s": [[float(v) for v in row] for row in self.grid_s],
            "zones_s": {s: {z: float(v) for z, v in zs.items()} for s, zs in self.zones_s.items()},
            "occupied_s": float(self.occupied_s),
            "interpolated_s": float(self.interpolated_s),
            "clipped_s": float(self.clipped_s),
        }


@dataclass(frozen=True)
class OccupancyReport:
    cell_m: float
    nx: int
    ny: int
    players: dict[str, Occupancy]

    def to_dict(self) -> dict:
        return {
            "cell_m": float(self.cell_m),
            "nx": int(self.nx),
            "ny": int(self.ny),
            "players": {pid: occ.to_dict() for pid, occ in self.players.items()},
        }


def _player_occupancy(sm: SmoothedTrack, pid: str) -> Occupancy:
    n = len(sm.times)
    segs = sm.segments.get(pid, [])
    w = frame_weights(sm.times, segs)
    zones = {s: {z: 0.0 for z in ZONES} for s in SIDES}
    labels = zone_labels(sm, pid)  # valida tramos y NaN
    inside = _in_segments(n, segs) if n else np.zeros(0, dtype=bool)
    idx = np.flatnonzero(inside)
    if len(idx) == 0:
        return Occupancy(np.zeros((NY, NX)), zones, 0.0, 0.0, 0.0)
    pos = sm.positions[pid][idx]
    ix = np.clip(np.floor(pos[:, 0] / CELL_M), 0, NX - 1).astype(int)
    iy = np.clip(np.floor(pos[:, 1] / CELL_M), 0, NY - 1).astype(int)
    wk = w[idx]
    grid = np.bincount(iy * NX + ix, weights=wk, minlength=NX * NY).reshape(NY, NX)
    for k, wi in zip(idx, wk, strict=True):
        side, zone = labels[int(k)]
        zones[side][zone] += float(wi)
    interp = np.asarray(sm.interpolated[pid], dtype=bool)[idx]
    outside = np.array([not in_court(p) for p in pos])
    return Occupancy(
        grid_s=grid,
        zones_s=zones,
        occupied_s=float(grid.sum()),
        interpolated_s=float(wk[interp].sum()),
        clipped_s=float(wk[outside].sum()),
    )


def player_occupancy(sm: SmoothedTrack) -> OccupancyReport:
    """Mapa de ocupación (s por celda de 0,5 m) y tiempo por mitad/zona de cada jugador de `sm.positions`.

    Un fotograma con posición no finita dentro de un tramo viola el contrato de `SmoothedTrack`: `ValueError`."""
    return OccupancyReport(
        cell_m=CELL_M,
        nx=NX,
        ny=NY,
        players={pid: _player_occupancy(sm, pid) for pid in sm.positions},
    )
