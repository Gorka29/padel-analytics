"""Tiempo de CPU por golpe del detector de eventos de pelota (criterio de T-028 y T-212).

Uso:
    .venv/bin/python scripts/experiments/ball_events_cpu.py [N] [SEMILLAS...] [clave=valor ...]
        [--repeat R] [--param clave=valor ...] [--profile]

Por defecto 20 golpes de cada semilla 0, 2, 5 y 7, en serie y en un solo proceso. El núcleo
compilado se calienta antes con un golpe aparte, así que la compilación de numba no cuenta.

- `clave=valor`: opciones de `tests/ball_scenarios.random_shot` (`friction`, `outliers`, `noise_px`,
  `drop`), como en `ball_events_eval.py`. Ej.: `20 0 2 5 7 friction=(0.7,0.9)`, `20 7 outliers=3`.
- `--repeat R`: R ejecuciones completas; imprime cada una y la mediana del total.
- `--param clave=valor`: campo de `EventParams` (p. ej. `cost_memo_max=0`).
- `--profile`: cProfile de una ejecución (10 funciones por `tottime`).

Imprime `padel.__file__` y el SHA de git del árbol importado (usa `PYTHONPATH=<worktree>/src` para medir
otro commit con este mismo script).
"""

import ast
import cProfile
import dataclasses
import pstats
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import shots

import padel
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import EventParams


def _parse(argv):
    pos, kw, params, repeat, profile = [], {}, {}, 1, False
    it = iter(argv)
    for a in it:
        if a == "--repeat":
            repeat = int(next(it))
        elif a == "--profile":
            profile = True
        elif a == "--param":
            k, v = next(it).split("=", 1)
            params[k] = ast.literal_eval(v)
        elif "=" in a:
            k, v = a.split("=", 1)
            kw[k] = ast.literal_eval(v)
        else:
            pos.append(int(a))
    n = pos[0] if pos else 20
    return n, pos[1:] or [0, 2, 5, 7], kw, params, repeat, profile


def _git_sha(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def run_once(n, seeds, kw, calib, track, verbose=True):
    total, count, worst = 0.0, 0, 0.0
    for seed in seeds:
        per = []
        for s in shots(n, seed=seed, **kw):
            t0 = time.process_time()
            track(s.t, s.uv, calib)
            per.append(time.process_time() - t0)
        total += sum(per)
        count += len(per)
        worst = max(worst, max(per))
        if verbose:
            print(f"semilla {seed}: {sum(per) / len(per):.3f} s CPU/golpe (máx. {max(per):.2f})")
    if verbose:
        print(f"total: {total / count:.3f} s CPU/golpe en {count} golpes; peor golpe {worst:.2f} s")
    return total / count


def main():
    n, seeds, kw, params, repeat, profile = _parse(sys.argv[1:])
    print(f"padel: {padel.__file__} (git {_git_sha(Path(padel.__file__).resolve().parents[2])})")
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    track = track_ball
    if params:
        prm = dataclasses.replace(EventParams(), **params)

        def track(t, uv, calib, _prm=prm):
            return track_ball(t, uv, calib, params=_prm)

        print(f"EventParams modificados: {params}")
    warm = shots(1, seed=99)[0]
    track(warm.t, warm.uv, calib)
    if profile:
        pr = cProfile.Profile()
        pr.enable()
        run_once(n, seeds, kw, calib, track)
        pr.disable()
        pstats.Stats(pr).sort_stats("tottime").print_stats(10)
        return
    totals = []
    for r in range(repeat):
        totals.append(run_once(n, seeds, kw, calib, track, verbose=repeat == 1))
        if repeat > 1:
            print(f"ejecución {r + 1}: {totals[-1]:.3f} s CPU/golpe")
    if repeat > 1:
        print(f"mediana de {repeat}: {statistics.median(totals):.3f} s CPU/golpe")


if __name__ == "__main__":
    main()
