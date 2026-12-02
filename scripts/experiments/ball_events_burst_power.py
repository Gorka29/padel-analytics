"""Potencia de `_find_bursts` con una ráfaga inyectada (revisión de T-215).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_power.py power --drop 0.25 --px 15 --lengths 3,5,7,10
    .venv/bin/python scripts/experiments/ball_events_burst_power.py trim --frames 40 --px 60 --lengths 7,10,12 \
        --seeds 100-103 [--cap 0]

Caso base: el de `ball_events_burst_eval.py` (`simulate_ball([5,3,1],[1,14,3],2.0)` recortado a 0,4 s tras el último
evento; 60 fotogramas), ruido de 1 px, pérdidas `drop` y a L fotogramas consecutivos se les suma `px` píxeles (dirección
fija (0,8; -0,6)). Mismo camino que `track_ball`: `remove_outliers` -> `split_runs` -> `_find_bursts`.
  - `power`: 80 tiros por celda (semillas 0-79), ráfaga en el f12. Acierto = la unión de cajas anula >= 80 % de las
    observaciones válidas de la ráfaga; `bad` = cajas que no tocan la ráfaga.
  - `trim`: el tramo se recorta a `--frames` fotogramas sin pérdidas y la ráfaga se coloca en 20 inicios repartidos
    entre los fotogramas 3 y N-L-3 por semilla (4 semillas -> 80 tiros). Acierto = igual que arriba. `--cap` fija
    `burst_max_frac` (por defecto, el de `EventParams`; 0 = sin tope; ignorado si el campo no existe).
Para el «antes»: `PYTHONPATH=<worktree>/src` (se imprime `padel.__file__` y el SHA de git).
"""

import argparse
import dataclasses
import subprocess
from pathlib import Path

import numpy as np

import padel
from padel.sim import Camera, simulate_ball
from padel.tracking.ball import remove_outliers
from padel.tracking.ball_events import EventParams, _find_bursts, split_runs

FPS = 30.0
DIR = np.array([0.8, -0.6])


def _rng(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def _case():
    t, xyz, ev = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    keep = t <= ev[-1].t + 0.4
    return t[keep], xyz[keep]


def _trial(t, uv0, s0, L, px, drop, seed, prm):
    rng = np.random.default_rng(seed)
    uv = uv0 + rng.normal(0, 1.0, uv0.shape)
    if drop > 0:
        uv[rng.random(len(t)) < drop] = np.nan
    uv[s0:s0 + L] += px * DIR
    burst = np.zeros(len(t), bool)
    burst[s0:s0 + L] = True
    burst &= ~np.isnan(uv[:, 0])
    if not burst.any():
        return None
    uv = remove_outliers(uv)
    cut = np.zeros(len(t), bool)
    bad = 0
    for r in split_runs(uv, prm.split_gap_frames):
        for a, b in _find_bursts(t[r], uv[r], prm):
            lo = r.start + a + 1
            hi = r.start + b + 1
            cut[lo:hi] = True
            bad += not burst[lo:hi].any()
    return cut[burst].mean() >= 0.8, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["power", "trim"])
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--px", type=float, default=15.0)
    ap.add_argument("--lengths", default="3,5,7,10")
    ap.add_argument("--seeds", default="0-79")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--cap", type=float, default=None)
    a = ap.parse_args()
    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    prm = EventParams()
    if a.cap is not None and "burst_max_frac" in {f.name for f in dataclasses.fields(EventParams)}:
        prm = dataclasses.replace(prm, burst_max_frac=a.cap)
    print(f"padel.__file__ = {padel.__file__}  git={sha}  mode={a.mode} drop={a.drop} px={a.px} "
          f"frames={a.frames} cap={a.cap}")
    cam = Camera.default()
    t, xyz = _case()
    uv0 = cam.project(xyz)
    if a.mode == "trim":
        t, uv0 = t[:a.frames], uv0[:a.frames]
    for L in [int(x) for x in a.lengths.split(",")]:
        hits = bad = n = 0
        for seed in _rng(a.seeds):
            if a.mode == "power":
                starts = [12]
            else:
                starts = np.linspace(3, len(t) - L - 3, 20).round().astype(int)
            for s0 in starts:
                r = _trial(t, uv0, int(s0), L, a.px, a.drop, seed, prm)
                if r is None:
                    continue
                n += 1
                hits += r[0]
                bad += r[1]
        print(f"L={L:<3d} aciertos {hits}/{n}  bad {bad}")


if __name__ == "__main__":
    main()
