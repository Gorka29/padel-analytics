"""Barrido de ráfagas de outliers correlados (criterio de T-211).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_eval.py [--seeds 0-11] [--lengths 3,5,7,10]
        [--positions A,B] [--shift 20,-15] [clave=valor ...]

Caso: `simulate_ball([5,3,1], [1,14,3], 2.0, fps=30)` recortado a 0,4 s tras el último evento (60 fotogramas),
1 px de ruido y 10 % de pérdidas con `default_rng(semilla)`; la ráfaga suma `--shift` px a L fotogramas
consecutivos. Posiciones: A (inicio f12), B (≤ 2 f antes del primer bote), Bw (≤ 2 f antes de la pared),
edge (inicio en f0) y edge_end (acaba en el último fotograma). Acertado = evento real con uno predicho del
mismo tipo (y pared) a ±2 f. `clave=valor` sobreescribe campos de `EventParams` (p. ej. `burst_k=0`).
Para el «antes»: `PYTHONPATH=<worktree>/src` (la salida imprime `padel.__file__` y el SHA de git).
"""

import argparse
import ast
import subprocess
from pathlib import Path

import numpy as np

import padel
from padel.court import CourtCalibration
from padel.sim import Camera, simulate_ball
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import EventParams

FPS = 30.0


def _parse_range(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def _case():
    t, xyz, ev = simulate_ball([5, 3, 1], [1, 14, 3], 2.0, fps=FPS)
    keep = t <= ev[-1].t + 0.4
    return t[keep], xyz[keep], [e for e in ev if e.t <= t[keep][-1]]


def _hits(got, events):
    n = 0
    for e in events:
        k = "bounce" if e.kind == "bounce" else "wall"
        if any(p.kind == k and abs(p.t - e.t) * FPS <= 2 and (k == "bounce" or p.wall == e.wall) for p in got):
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-11")
    ap.add_argument("--lengths", default="3,5,7,10")
    ap.add_argument("--positions", default="A,B")
    ap.add_argument("--shift", default="20,-15")
    ap.add_argument("params", nargs="*")
    a = ap.parse_args()
    seeds, lengths = _parse_range(a.seeds), _parse_range(a.lengths)
    shift = np.array([float(x) for x in a.shift.split(",")])
    kv = {k: ast.literal_eval(v) for k, v in (p.split("=", 1) for p in a.params)}
    prm = EventParams(**kv) if kv else None

    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    print(f"padel.__file__ = {padel.__file__}  git={sha}  params={kv}")

    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    t, xyz, events = _case()
    fr = [int(np.floor(e.t * FPS)) for e in events]
    starts = {"A": 12, "B": fr[0] - 1, "Bw": fr[1] - 1, "edge": 0}
    total_big = 0
    for pos in a.positions.split(","):
        for L in lengths:
            s0 = len(t) - L if pos == "edge_end" else starts[pos]
            tot = extra = 0
            for seed in seeds:
                rng = np.random.default_rng(seed)
                uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
                uv[rng.random(len(t)) < 0.10] = np.nan
                uv[s0:s0 + L] += shift
                got = track_ball(t, uv, calib, params=prm).events
                h = _hits(got, events)
                tot += h
                extra += len(got) - h
            n = len(seeds) * len(events)
            print(f"{pos:8s} inicio f{s0:<3d} L={L:<3d} acertados {tot}/{n}  eventos de más {extra}")
            if L >= 5 and pos in ("A", "B"):
                total_big += tot
    print(f"suma L>=5 en A+B: {total_big}")


if __name__ == "__main__":
    main()
