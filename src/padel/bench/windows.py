"""Métrica de ventanas uno a uno (T-141, B-05 audio): detecciones puntuales contra ventanas anotadas.

Una anotación es un intervalo `[start, end]` en segundos (Decorte: la ventana de cada golpe) y una detección es un
instante `t` en segundos. La ventana `i` es admisible para la detección `j` si `start_i - pad <= t_j <= end_i + pad`.
El emparejamiento es de **cardinalidad máxima** (`linear_sum_assignment`, no voraz) y **por rally**: el llamador pasa
las ventanas y detecciones de un solo rally, y nunca se empareja entre rallies. Con cardinalidad igual desempata hacia
la ventana más cercana (coste `|t_j - centro_i|`).

Resultado por rally: `(tp, fp, fn)`, que se suman con `bench.stats.group_sums` / `bootstrap_ci` (bloque = rally) y se
pasan a `bench.ball.prf`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# Holgura numérica para que un instante exactamente en el borde (p. ej. 1.0 - 0.05) cuente como dentro pese al
# redondeo binario; 1e-9 s es muy inferior a cualquier resolución del audio.
_EPS_S = 1e-9


@dataclass(frozen=True)
class WindowMatch:
    tp: int
    fp: int
    fn: int
    pairs: tuple[tuple[int, int], ...] = field(default=())  # (índice de ventana, índice de detección)

    @property
    def counts(self) -> tuple[int, int, int]:
        return (self.tp, self.fp, self.fn)


def match_windows(
    windows: Sequence[tuple[float, float]], dets: Sequence[float], pad_s: float
) -> WindowMatch:
    """Empareja (uno a uno, cardinalidad máxima) las detecciones `dets` (s) con las `windows` de UN rally."""
    if pad_s < 0:
        raise ValueError("pad_s debe ser >= 0")
    n_w, n_d = len(windows), len(dets)
    for s, e in windows:
        if not e >= s:
            raise ValueError(f"ventana con fin anterior al inicio: ({s}, {e})")
    if n_w == 0 or n_d == 0:
        return WindowMatch(0, n_d, n_w)
    w = np.asarray(windows, dtype=float)
    t = np.asarray(dets, dtype=float)
    start, end = w[:, 0], w[:, 1]
    admissible = (t[None, :] >= start[:, None] - pad_s - _EPS_S) & (t[None, :] <= end[:, None] + pad_s + _EPS_S)
    dist = np.abs(t[None, :] - ((start + end) / 2.0)[:, None])
    max_cost = float(dist[admissible].max()) if admissible.any() else 0.0
    # BIG > n·máx(coste admisible) + 1: un par admisible más siempre compensa cualquier suma de costes.
    big = max(n_w, n_d) * max_cost + 2.0
    cost = np.where(admissible, dist, big)
    rows, cols = linear_sum_assignment(cost)
    pairs = tuple(
        (int(i), int(j)) for i, j in zip(rows, cols, strict=True) if admissible[i, j]
    )
    tp = len(pairs)
    return WindowMatch(tp, n_d - tp, n_w - tp, pairs)


def center_windows(
    windows: Sequence[tuple[float, float]], half_s: float = 0.0
) -> list[tuple[float, float]]:
    """Referencia «centro ±pad»: cada ventana se reduce a `[c - half_s, c + half_s]` (con `half_s = 0`, `[c, c]`).

    Con `half_s = 0` y `pad_s = 0,05` en `match_windows` es la comparación «centro de la ventana ±50 ms».
    """
    if half_s < 0:
        raise ValueError("half_s debe ser >= 0")
    return [((s + e) / 2.0 - half_s, (s + e) / 2.0 + half_s) for s, e in windows]
