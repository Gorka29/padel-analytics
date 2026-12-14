"""T-012: reproduce las medidas M1 (zonas, SC2) y M2 (celda parada, SC3) del diseño.

Uso: .venv/bin/python scripts/experiments/heatmap_eval.py [semilla_ini semilla_fin]   (por defecto 0 5, fin excluido)
Reutiliza los escenarios de `tests/test_heatmap.py`; no escribe nada.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import test_heatmap as th

from padel.analytics.heatmap import CELL_M, player_occupancy
from padel.tracking.smoothing import smooth_tracks
from padel.types import PLAYER_IDS


def m1(seeds) -> None:
    print("M1 (b) SC2: peor |zones_s - verdad| por variante")
    for variant in th.SC2_PLANS:
        truth, sm = th._sc2(variant, 0.0, 0)
        rep = player_occupancy(sm)
        w0 = max(abs(rep.players[p].zones_s[s][z] - v) for p in PLAYER_IDS
                 for (s, z), v in th._truth_zones(truth[p]).items())
        worst = 0.0
        for seed in seeds:
            truth, sm = th._sc2(variant, 2.0, seed)
            rep = player_occupancy(sm)
            for p in PLAYER_IDS:
                occ = rep.players[p]
                for (s, z), v in th._truth_zones(truth[p]).items():
                    worst = max(worst, abs(occ.zones_s[s][z] - v) / occ.occupied_s)
        print(f"  {variant}: sin ruido {w0:.3f} s; 2 px peor {100 * worst:.2f} % del tiempo")


def m2(seeds) -> None:
    print("M2 (c) SC3: peor fraccion en la celda por (pid, fila, columna)")
    n = round(10 * th.FPS)
    t = th.times(10, th.FPS)
    overall = (100.0, None)
    for (yn, yf), (xl, xr) in th.SC3_CASES:
        centers = {"P1": (xl, yn), "P2": (xr, yn), "P3": (xl, yf), "P4": (xr, yf)}
        worst = {pid: 1.0 for pid in centers}
        for seed in seeds:
            for dx, dy in th.OFFSETS:
                truth = {pid: np.tile([cx + dx, cy + dy], (n, 1)) for pid, (cx, cy) in centers.items()}
                rep = player_occupancy(smooth_tracks(th.scene(truth, t, 2.0, seed), th.CALIB))
                for pid, (cx, cy) in centers.items():
                    o = rep.players[pid]
                    worst[pid] = min(worst[pid], o.grid_s[int(cy // CELL_M), int(cx // CELL_M)] / o.occupied_s)
        for pid, (cx, cy) in centers.items():
            print(f"  ({cx:5.2f}; {cy:5.2f}) {pid}: {100 * worst[pid]:.1f} %")
            if 100 * worst[pid] < overall[0]:
                overall = (100 * worst[pid], (cx, cy))
    print(f"  peor global {overall[0]:.1f} % en {overall[1]}")


if __name__ == "__main__":
    a, b = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (0, 5)
    m1(range(a, b))
    m2(range(a, b))
