"""Separación entre compañeros y cobertura de pista por pareja (T-013).

Entrada: `SmoothedTrack` (T-010). Sólo cuentan los fotogramas dentro de `segments` (observados o interpolados).

- **Separación** de la pareja = distancia entre los dos compañeros (m) en los fotogramas con posición de **ambos**.
  Cada fotograma pesa igual (no hay conversión a tiempo). Sin fotogramas comunes, las estadísticas son `None`.
- **Cobertura** = área (m²) del casco convexo literal de las posiciones de los dos compañeros en el periodo (cada
  uno con sus fotogramas con posición). `area_by_side_m2` da la de cada mitad de la pista (`side_of`), útil cuando
  hay cambio de lado y el casco del periodo abarca las dos mitades.

**Cobertura aproximada.** Con ruido de detección el área del casco convexo **se sobrestima** (sesgo de un solo
signo: el casco toma el punto más exterior en cada dirección; a 2 px ≈ perímetro × 5 cm en la mitad cercana y
× 10 cm en la lejana, +4-7 % / +8-13 % en un rectángulo de 12 m²). En recorridos con extremos breves el suavizado
los recorta algo y el error neto puede quedar ligeramente por debajo (-0,6 % medido en `rally()`). Por eso el
informe lleva `area_bias = "overestimate"` y quien lo presente debe llamarla «cobertura aproximada». No se corrige
el sesgo ni se cambia la definición sin decisión del PO (docs/INVARIANTS.md, «Cobertura de pareja»).

Las posiciones no se recortan a la pista. Determinista y sin aleatoriedad. Sólo `numpy` y `scipy.spatial`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from padel.analytics.play_map import check_mask
from padel.court import side_of
from padel.tracking.smoothing import SmoothedTrack
from padel.types import TEAMS

AREA_BIAS = "overestimate"
_SIDES = ("near", "far")


@dataclass(frozen=True)
class SeparationStats:
    """Distancia entre compañeros (m) por fotograma con los dos presentes (cada fotograma pesa igual).
    Mínima y máxima son informativas (sensibles a bordes de tramo e intercambios de identidad)."""

    mean_m: float | None
    median_m: float | None
    min_m: float | None
    max_m: float | None
    n_frames: int  # fotogramas con posición de los dos
    n_interpolated: int  # de ellos, con al menos uno interpolado

    def to_dict(self) -> dict:
        def f(x):
            return None if x is None else float(x)

        return {
            "mean_m": f(self.mean_m),
            "median_m": f(self.median_m),
            "min_m": f(self.min_m),
            "max_m": f(self.max_m),
            "n_frames": int(self.n_frames),
            "n_interpolated": int(self.n_interpolated),
        }


@dataclass(frozen=True)
class PairStats:
    """Estadísticas de una pareja.

    `area_m2`: cobertura aproximada (casco convexo del periodo; 0.0 si degenerado). Con ruido de detección se
    sobrestima (sesgo de un solo signo, ver `AREA_BIAS`); en recorridos con extremos breves puede quedar algo por
    debajo."""

    players: tuple[str, str]
    separation: SeparationStats
    area_m2: float
    area_by_side_m2: dict[str, float]  # {"near": …, "far": …}
    n_points: int  # puntos que entran en el casco del periodo

    def to_dict(self) -> dict:
        return {
            "players": list(self.players),
            "separation": self.separation.to_dict(),
            "area_m2": float(self.area_m2),
            "area_by_side_m2": {k: float(v) for k, v in self.area_by_side_m2.items()},
            "n_points": int(self.n_points),
        }


@dataclass(frozen=True)
class PartnerReport:
    """Informe por pareja. `area_bias` declara el sesgo de `area_m2` (cobertura aproximada)."""

    area_bias: str
    teams: dict[str, PairStats]

    def to_dict(self) -> dict:
        return {"area_bias": str(self.area_bias), "teams": {k: v.to_dict() for k, v in self.teams.items()}}


def hull_area(pts) -> float:
    """Área (m²) del casco convexo de `pts` (n, 2). Descarta filas no finitas. Con menos de 3 puntos distintos o
    colineales devuelve 0.0. No depende del orden de entrada ni lanza con entrada finita."""
    a = np.asarray(pts, dtype=float).reshape(-1, 2)
    a = a[np.isfinite(a).all(axis=1)]
    if len(a) < 3:
        return 0.0
    u = np.unique(a, axis=0)
    if len(u) < 3:
        return 0.0
    s = np.linalg.svd(u - u.mean(axis=0), compute_uv=False)
    if s[1] <= 1e-9 * max(1.0, s[0]):
        return 0.0
    try:
        return float(ConvexHull(u).volume)  # en 2D `.volume` es el área (`.area` sería el perímetro)
    except QhullError:
        return 0.0


def _frame_mask(sm: SmoothedTrack, pid: str) -> np.ndarray:
    """Máscara (N,) de fotogramas dentro de los tramos de `pid`. ValueError si el contrato se viola."""
    n = len(sm.times)
    mask = np.zeros(n, dtype=bool)
    pos = sm.positions.get(pid)
    for k0, k1 in sm.segments.get(pid, []):
        if not (0 <= k0 <= k1 < n):
            raise ValueError(f"{pid}: tramo ({k0}, {k1}) fuera de [0, {n})")
        mask[k0 : k1 + 1] = True
    if mask.any() and (pos is None or not np.isfinite(pos[mask]).all()):
        raise ValueError(f"{pid}: posición no finita dentro de un tramo")
    return mask


def _pair(sm: SmoothedTrack, a: str, b: str, mask: np.ndarray | None) -> PairStats:
    ma, mb = _frame_mask(sm, a), _frame_mask(sm, b)
    if mask is not None:
        ma, mb = ma & mask, mb & mask
    both = ma & mb
    n_common = int(both.sum())
    if n_common:
        d = np.linalg.norm(sm.positions[a][both] - sm.positions[b][both], axis=1)
        ia = sm.interpolated.get(a)
        ib = sm.interpolated.get(b)
        interp = np.zeros(len(sm.times), dtype=bool)
        if ia is not None:
            interp |= np.asarray(ia, dtype=bool)
        if ib is not None:
            interp |= np.asarray(ib, dtype=bool)
        sep = SeparationStats(
            float(d.mean()), float(np.median(d)), float(d.min()), float(d.max()), n_common, int(interp[both].sum())
        )
    else:
        sep = SeparationStats(None, None, None, None, 0, 0)
    parts = [sm.positions[p][m] for p, m in ((a, ma), (b, mb)) if m.any()]
    pts = np.concatenate(parts) if parts else np.empty((0, 2))
    by_side = {}
    if len(pts):
        sides = np.array([side_of(float(y)) for y in pts[:, 1]])
    else:
        sides = np.array([], dtype=str)
    for s in _SIDES:
        by_side[s] = hull_area(pts[sides == s])
    return PairStats((a, b), sep, hull_area(pts), by_side, len(pts))


def partner_stats(sm: SmoothedTrack, mask=None) -> PartnerReport:
    """Separación y cobertura de cada pareja de `TEAMS` a partir de las trayectorias suavizadas.

    Separación: distancia media/mediana/mín./máx. (m, cada fotograma pesa igual) en los fotogramas con los dos
    compañeros presentes o interpolados. Cobertura: `area_m2` = casco convexo de las posiciones de los dos en el
    periodo. **Cobertura aproximada**: con ruido de detección el área del casco se sobrestima (sesgo de un solo
    signo, ≈ perímetro × 5 cm cerca y × 10 cm lejos a 2 px); en recorridos con extremos breves el suavizado los
    recorta y el error neto puede quedar ligeramente por debajo (-0,6 % medido en `rally()`). Se declara en
    `PartnerReport.area_bias`. `ValueError` si un tramo sale de `[0, N)` o contiene posiciones no finitas.

    `mask` (T-308): bool `(N,)`; con ella sólo cuentan esos fotogramas, también en el casco. `None` = todos."""
    if mask is not None:
        mask = check_mask(mask, len(sm.times))
    return PartnerReport(AREA_BIAS, {t: _pair(sm, a, b, mask) for t, (a, b) in TEAMS.items()})
