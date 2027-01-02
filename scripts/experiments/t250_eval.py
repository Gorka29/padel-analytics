"""T-250: el prototipo de un jugador mientras un rival está tapado detrás de él.

    .venv/bin/python scripts/experiments/t250_eval.py prototype     # 4 parejas x 4 duraciones, con y sin mezcla
    .venv/bin/python scripts/experiments/t250_eval.py fingerprint   # huella de `team_fix=True` por caso (SC9)

Mide el `padel` del árbol, sin parchear nada. `prototype`: baja máxima del coseno del prototipo con su latente y
semillas con baja > 0,05 (`player_scenarios.rival_hidden_at_net`), con el coseno al empezar y al acabar la oclusión
(rango por celda y valores por semilla de P2/P3 a 8 s). `fingerprint`: sha256 exacto de los nombres,
posiciones y cajas de cada `update()` y de `result()` en `d1_loss5` y `a_loss5`; sólo es comparable en la misma máquina
(entre plataformas hay diferencias de 1 ulp). Los casos se reparten entre procesos y el resultado no depende de cuántos.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from clothing_scenarios import CALIB, CAM
from player_scenarios import (
    DESC_CONTAM_W,
    mix_frames,
    prototype_cosines,
    rival_hidden_at_net,
    rival_hidden_frames,
    rival_hidden_trace,
)
from side_scenarios import burst_losses, side_match

from padel.tracking.players import PlayerTracker
from padel.types import PLAYER_IDS

PAIRS = (("P2", "P3"), ("P1", "P3"), ("P1", "P4"), ("P2", "P4"))  # la primera es la principal
DURATIONS = (3.5, 5.0, 8.0, 15.0)
MIXES = (DESC_CONTAM_W, 0.0)
MAX_DROP = 0.05
CONTAMINATED = {"appearance_sep_lo": 0.2, "swap_min_mean": 0.2}  # los valores de T-244
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def prototype_job(job) -> tuple[float, float]:
    me, rival, lost_s, mix_w, seed = job
    t, truth, observed, hidden = rival_hidden_at_net(seed, lost_s, me, rival)
    frames = rival_hidden_frames(CAM, t, truth, observed, seed, mix_w)
    tracker = PlayerTracker(CALIB, appearance=True, **CONTAMINATED)
    return prototype_cosines(rival_hidden_trace(tracker, frames, me, rival), hidden, me)


def _digest(m, names, positions, boxes) -> None:
    for name in names:
        m.update(name.encode())
        m.update(np.asarray(positions[name], float).tobytes())
        m.update(np.asarray(boxes[name], float).tobytes())


def fingerprint_job(job) -> str:
    kind, seed, noise = job
    match = side_match(seed, kind)
    observed = burst_losses(match.observed, match.t, seed, 0.05)
    tracker = PlayerTracker(CALIB, team_fix=True)
    m = hashlib.sha256()
    for fd in mix_frames(CAM, match.t, observed, seed, noise):
        out = tracker.update(fd)
        positions = {p: (np.nan, np.nan) if out[p] is None else out[p] for p in PLAYER_IDS}
        _digest(m, PLAYER_IDS, positions, {p: tracker._bb[p][-1] for p in PLAYER_IDS})
    track = tracker.result()
    _digest(m, track.positions, track.positions, track.bboxes)
    return m.hexdigest()


def run(function, jobs, workers: int) -> list:
    for var in THREAD_VARS:  # los procesos hijos lo heredan antes de cargar numpy
        os.environ[var] = "1"
    with ProcessPoolExecutor(max(1, min(workers, os.cpu_count() or 1))) as ex:
        return list(ex.map(function, jobs))


def cmd_prototype(seeds: range, workers: int) -> None:
    cells = [(me, rival, lost_s, mix_w) for me, rival in PAIRS for lost_s in DURATIONS for mix_w in MIXES]
    cosines = run(prototype_job, [(*cell, seed) for cell in cells for seed in seeds], workers)
    print(f"semillas {seeds.start}-{seeds.stop - 1}; baja máxima del coseno; semillas con baja > {MAX_DROP}; "
          "coseno al empezar y al acabar la oclusión (mínimo-máximo)")
    by_cell = [cosines[i * len(seeds) : (i + 1) * len(seeds)] for i in range(len(cells))]
    for (me, rival, lost_s, mix_w), pairs in zip(cells, by_cell, strict=True):
        starts, ends = zip(*pairs, strict=True)
        drops = [a - b for a, b in pairs]
        print(f"{me}/{rival} {lost_s:4.1f} s mix_w={mix_w:.2f}: máxima {max(drops):.3f}; "
              f"> {MAX_DROP}: {sum(v > MAX_DROP for v in drops)}/{len(drops)}; "
              f"inicio {min(starts):.3f}-{max(starts):.3f}; fin {min(ends):.3f}-{max(ends):.3f}")
    main_cell = cells.index((*PAIRS[0], 8.0, DESC_CONTAM_W))
    print(f"{PAIRS[0][0]}/{PAIRS[0][1]} 8 s, por semilla: coseno al empezar, al acabar y baja")
    for seed, (a, b) in zip(seeds, by_cell[main_cell], strict=True):
        print(f"semilla {seed:2d}: {a:.3f} {b:.3f} {a - b:.3f}")


def cmd_fingerprint(workers: int) -> None:
    jobs = [(kind, seed, noise) for kind in ("d1", "a") for seed in (0, 1) for noise in (0.0, 2.0)]
    for (kind, seed, noise), digest in zip(jobs, run(fingerprint_job, jobs, workers), strict=True):
        print(f"{kind}_loss5 s{seed} {noise:g}px {digest}")


def parse_seeds(text: str) -> range:
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    proto = sub.add_parser("prototype")
    proto.add_argument("--seeds", type=parse_seeds, default=range(20))
    for p in (proto, sub.add_parser("fingerprint")):
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.cmd == "prototype":
        cmd_prototype(a.seeds, a.workers)
    else:
        cmd_fingerprint(a.workers)
    print(f"tiempo {time.time() - t0:.0f} s, núcleos {os.cpu_count()}, procesos {a.workers}", file=sys.stderr)


if __name__ == "__main__":
    main()
