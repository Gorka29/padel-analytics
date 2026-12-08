"""Potencia de `_find_bursts` con una ráfaga inyectada en tiros aleatorios (revisión de T-215).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_power.py power [--drops 0,0.1,0.25] [--mags 15,25,40]
    .venv/bin/python scripts/experiments/ball_events_burst_power.py trim --frames 40 --mag 60 --drop 0 \
        [--where start|end|mid] [--cap 0]

Tiros de `tests/ball_scenarios.shots(20, seed=sd, drop=...)` con `sd` en 100-103 (80 tiros por celda; `--seeds LO-HI`
los cambia, T-228). Por tiro, con
`rng = default_rng(sd + 7)` (un solo rng por semilla, consumo en orden): inicio `st ~ integers(8, T-L-8)` y ángulo
`an ~ uniform(0, 2π)`; a `L` fotogramas desde `st` se les suma `mag` px en la dirección `an` (ángulo aleatorio por tiro,
sin dirección escogida). Mismo camino que `track_ball`: `remove_outliers` -> `split_runs` -> `_find_bursts` por tramo.
Acierto = la unión de cajas anula >= 80 % de las observaciones válidas de la ráfaga; `bad` = tiros con > 1 válida anulada
fuera de la ráfaga. Es el experimento original de la ronda de revisión de T-215 (`p.py`).
  - `power`: tiros completos; se descartan (no cuentan en `n`) los que miden < L+20 fotogramas.
  - `trim`: cada tiro se recorta a `--frames` fotogramas (`--where`: los primeros, los últimos o los centrales);
    se descartan (y no cuentan en `n`) los tiros que miden menos de N fotogramas y todos si N < L+20.
    `--cap` fija `burst_max_frac` (0 = sin tope) y `--deg` fija `burst_poly_deg`; ambas se ignoran si el campo
    no existe en la versión medida (d383107 no los tiene).
Para el «antes»: `PYTHONPATH=<worktree>/src` (se imprime `padel.__file__` y el SHA de git).
"""

import argparse
import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import shots

import padel
from padel.tracking.ball import remove_outliers
from padel.tracking.ball_events import EventParams, _find_bursts, split_runs


def _cell(prm, drop, mag, L, frames=None, where="start", seeds=range(100, 104)):
    hit = n = bad = skipped = 0
    for sd in seeds:
        rng = np.random.default_rng(sd + 7)
        for s in shots(20, seed=sd, drop=drop):
            t, uv0 = s.t, s.uv
            if frames is not None:
                if len(t) < frames or frames <= L + 16:
                    skipped += 1
                    continue
                a0 = {"start": 0, "end": len(t) - frames, "mid": (len(t) - frames) // 2}[where]
                t, uv0 = t[a0:a0 + frames], uv0[a0:a0 + frames]
            T = len(t)
            if T < L + 20:
                skipped += 1
                continue
            st = int(rng.integers(8, T - L - 8))
            an = rng.uniform(0, 2 * np.pi)
            uv = uv0.copy()
            uv[st:st + L] += mag * np.array([np.cos(an), np.sin(an)])
            uv = remove_outliers(uv)
            v = ~np.isnan(uv[:, 0])
            tr = np.zeros(T, bool)
            tr[st:st + L] = True
            cut = np.zeros(T, bool)
            for r in split_runs(uv, prm.split_gap_frames):
                for a, b in _find_bursts(t[r], uv[r], prm):
                    cut[r.start + a + 1:r.start + b + 1] = True
            n += 1
            hit += (cut & tr & v).sum() >= 0.8 * max(1, (tr & v).sum())
            bad += (cut & ~tr & v).sum() > 1
    return hit, n, bad, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["power", "trim"])
    ap.add_argument("--drops", default="0,0.1,0.25")
    ap.add_argument("--mags", default="15,25,40")
    ap.add_argument("--lengths", default="2,3,5,7,10,12")
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--mag", type=float, default=60.0)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--where", default="start", choices=["start", "end", "mid"])
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--deg", type=int, default=None)
    ap.add_argument("--seeds", default=None,
                    help="semillas de los tiros LO-HI (por defecto 100-103; golpes de reserva de T-228: 104-107)")
    a = ap.parse_args()
    seeds = range(100, 104)
    if a.seeds is not None:
        lo, _, hi = a.seeds.partition("-")
        seeds = range(int(lo), int(hi or lo) + 1)
    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    prm = EventParams()
    if a.cap is not None and "burst_max_frac" in {f.name for f in dataclasses.fields(EventParams)}:
        prm = dataclasses.replace(prm, burst_max_frac=a.cap)
    if a.deg is not None and "burst_poly_deg" in {f.name for f in dataclasses.fields(EventParams)}:
        prm = dataclasses.replace(prm, burst_poly_deg=a.deg)
    extra = f" seeds={a.seeds}" if a.seeds is not None else ""
    print(f"padel.__file__ = {padel.__file__}  git={sha}  mode={a.mode} cap={a.cap} deg={a.deg}{extra}")
    lengths = [int(x) for x in a.lengths.split(",")]
    if a.mode == "power":
        for drop in (float(x) for x in a.drops.split(",")):
            for mag in (float(x) for x in a.mags.split(",")):
                row = []
                for L in lengths:
                    h, n, b, _ = _cell(prm, drop, mag, L, seeds=seeds)
                    row.append(f"L{L}:{h}/{n}(bad {b})")
                print("drop", drop, "mag", mag, *row, flush=True)
    else:
        row = []
        for L in lengths:
            h, n, b, sk = _cell(prm, a.drop, a.mag, L, a.frames, a.where, seeds)
            row.append(f"L{L}:{h}/{n}(bad {b}, descartados {sk})")
        print("trim N", a.frames, a.where, "drop", a.drop, "mag", a.mag, *row)


if __name__ == "__main__":
    main()
