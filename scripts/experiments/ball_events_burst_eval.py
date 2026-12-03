"""Barrido de ráfagas de outliers correlados (criterio de T-211).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_eval.py [--seeds 0-11] [--lengths 3,5,7,10]
        [--positions A,B] [--shift 20,-15] [--kind displaced|static|neigh|mirror] [--neigh-offset -12]
        [clave=valor ...]

Caso: `simulate_ball([5,3,1], [1,14,3], 2.0, fps=30)` recortado a 0,4 s tras el último evento (60 fotogramas),
1 px de ruido y 10 % de pérdidas con `default_rng(semilla)`; la ráfaga suma `--shift` px a L fotogramas
consecutivos. Posiciones: A (inicio f12), B (≤ 2 f antes del primer bote), Bw (≤ 2 f antes de la pared),
edge (inicio en f0), edge_end (acaba en el último fotograma) y W (acaba justo antes de la pared, T-216).
`--kind` (T-216): `displaced` (por defecto, suma `--shift` a L fotogramas), `static` (los L fotogramas valen la
proyección de f`s0` + `--shift` + N(0, 1 px): detector enganchado a un punto fijo), `neigh` (los L fotogramas
valen la proyección de una pelota de la pista vecina, `--neigh-offset` m en x, + ruido) y `mirror` (reflejo de
la pelota en el cristal del fondo, `(x, 40 - y, z)`). Los tres últimos sobrescriben el tramo sin pérdidas,
con NaN fuera de imagen. Orden de la RNG: ruido de la serie, máscara de pérdidas, ruido del tramo.
Acertado = evento real con uno predicho del mismo tipo (y pared) a ±2 f. `clave=valor` sobreescribe campos de
`EventParams` (p. ej. `burst_k=0`).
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


def _series(cam, t, xyz, other, kind, s0, L, shift, seed):
    """Serie de píxeles con la ráfaga; devuelve `(uv, fotogramas fuera de imagen)`. Orden de la RNG fijo."""
    rng = np.random.default_rng(seed)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < 0.10] = np.nan
    if kind == "displaced":
        uv[s0:s0 + L] += shift
        return uv, 0
    if kind == "static":
        val = np.tile(cam.project(xyz)[s0] + shift, (L, 1))
    else:
        val = cam.project(other[s0:s0 + L])
    val = val + rng.normal(0, 1.0, (L, 2))
    out = ~((val[:, 0] >= 0) & (val[:, 0] < cam.width) & (val[:, 1] >= 0) & (val[:, 1] < cam.height))
    val[out] = np.nan
    uv[s0:s0 + L] = val
    return uv, int(out.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-11")
    ap.add_argument("--lengths", default="3,5,7,10")
    ap.add_argument("--positions", default="A,B")
    ap.add_argument("--shift", default="20,-15")
    ap.add_argument("--kind", default="displaced", choices=["displaced", "static", "neigh", "mirror"])
    ap.add_argument("--neigh-offset", type=float, default=-12.0)
    ap.add_argument("params", nargs="*")
    a = ap.parse_args()
    seeds, lengths = _parse_range(a.seeds), _parse_range(a.lengths)
    shift = np.array([float(x) for x in a.shift.split(",")])
    kv = {k: ast.literal_eval(v) for k, v in (p.split("=", 1) for p in a.params)}
    prm = EventParams(**kv) if kv else None

    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    head = f"padel.__file__ = {padel.__file__}  git={sha}  params={kv}"
    if a.kind != "displaced":  # con `displaced` la cabecera es la de `main`, byte a byte
        head += f"  kind={a.kind}  neigh_offset={a.neigh_offset}  shift={shift.tolist()}"
    print(head)

    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    t, xyz, events = _case()
    fr = [int(np.floor(e.t * FPS)) for e in events]
    starts = {"A": 12, "B": fr[0] - 1, "Bw": fr[1] - 1, "edge": 0}
    other = None
    if a.kind == "neigh":
        _, xyz_n, _ = simulate_ball([5 + a.neigh_offset, 6, 1], [1, 10, 4], 2.0, fps=FPS)
        other = xyz_n[:len(t)]
    elif a.kind == "mirror":
        other = xyz * np.array([1.0, -1.0, 1.0]) + np.array([0.0, 40.0, 0.0])
    total_big = 0
    sums = {}
    for pos in a.positions.split(","):
        for L in lengths:
            if pos == "edge_end":
                s0 = len(t) - L
            elif pos == "W":
                s0 = fr[1] - L
            else:
                s0 = starts[pos]
            tot = extra = outside = 0
            for seed in seeds:
                uv, n_out = _series(cam, t, xyz, other, a.kind, s0, L, shift, seed)
                outside += n_out
                got = track_ball(t, uv, calib, params=prm).events
                h = _hits(got, events)
                tot += h
                extra += len(got) - h
            n = len(seeds) * len(events)
            fuera = f"  fuera de imagen {outside}" if a.kind in ("neigh", "mirror") else ""
            print(f"{pos:8s} inicio f{s0:<3d} L={L:<3d} acertados {tot}/{n}  eventos de más {extra}{fuera}")
            if L >= 5:
                s_ = sums.setdefault(pos, [0, 0])
                s_[0] += tot
                s_[1] += extra
                if pos in ("A", "B"):
                    total_big += tot
    print(f"suma L>=5 en A+B: {total_big}")
    for pos, (h, x) in sums.items():
        print(f"suma L>=5 en {pos}: acertados {h}  eventos de más {x}")
    if "edge" in sums and "edge_end" in sums:
        print(f"suma L>=5 de más en edge+edge_end: {sums['edge'][1] + sums['edge_end'][1]}")


if __name__ == "__main__":
    main()
