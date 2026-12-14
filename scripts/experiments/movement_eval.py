"""T-011: tabla N1-N2 de distancia y velocidad con la configuración por defecto (peor jugador/semilla, con signo).

Uso: .venv/bin/python scripts/experiments/movement_eval.py
Reutiliza las escenas de `tests/test_movement.py` (se ejecuta desde la raíz del repositorio).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from test_movement import (
    CALIB,
    PLAYER_IDS,
    line_raw,
    player_movement,
    rally_scene,
    rel,
    seg_truth,
    smooth_tracks,
    still_scene,
    true_speed_stats,
)


def worst(vals: list[float]) -> float:
    return max(vals, key=abs) if vals else float("nan")


def rally_row(noise: float, seeds) -> tuple[float, float, float]:
    dist, vmax, p95 = [], [], []
    for seed in seeds:
        _, truth, _, sm = rally_scene(noise, seed)
        rep = player_movement(sm)
        for pid in PLAYER_IDS:
            st = rep.players[pid]
            d, tt = seg_truth(sm, pid, truth[pid])
            dist += [rel(st.distance_m, d), rel(st.mean_speed, d / tt)]
            m, p = true_speed_stats(sm, pid, truth[pid])
            vmax.append(rel(st.max_speed, m))
            p95.append(rel(st.p95_speed, p))
    return worst(dist), worst(vmax), worst(p95)


def main() -> None:
    for label, seeds in (("N1 semillas 0-4", range(5)), ("N2 semillas 5-19", range(5, 20))):
        print(f"== {label}")
        d, m, p = rally_row(0.0, [0]) if label.startswith("N1") else (float("nan"),) * 3
        if label.startswith("N1"):
            print(f"rally sin ruido   dist/v.media {d:+.2%}  vmax {m:+.2%}  p95 {p:+.2%}")
        d, m, p = rally_row(2.0, seeds)
        print(f"rally 2 px        dist/v.media {d:+.2%}  vmax {m:+.2%}  p95 {p:+.2%}")
        for who, pos in (("P2", (7.0, 6.5)), ("P4", (7.0, 14.0)), ("P4", (7.0, 18.0))):
            dd = [player_movement(still_scene(who, pos, s)).players[who].distance_m for s in seeds]
            print(f"parado {pos}  distancia máx {max(dd):.3f} m")
        for who in ("P1", "P4"):
            errs = []
            for s in seeds:
                _, raw = line_raw(who, 2.0, s)
                st = player_movement(smooth_tracks(raw, CALIB)).players[who]
                errs += [st.distance_m / 10.0 - 1, st.mean_speed - 1.0]
            print(f"línea {who}        dist/v.media {worst(errs):+.2%}")


if __name__ == "__main__":
    main()
