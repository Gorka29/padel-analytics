"""Detector de saques en simulación (T-300): `tune` (partidos 10–19) y `eval` (partidos 0–9).

`tune` recorre la rejilla declarada en `docs/progress/T-300.md` y sólo imprime: no escribe parámetros. `eval` mide
(a), (b), (c) y SC4 con los parámetros por defecto de `ServeParams`. La salida no depende de `--jobs`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import serve_detect_scenarios as sc  # noqa: E402

from padel.analytics.serves import ServeParams  # noqa: E402

REPS = range(5)
TUNE, EVAL = range(10, 20), range(0, 10)
STAGE_A = {"still_min_s": (0.5, 0.8, 1.0), "still_radius_m": (0.3, 0.45, 0.6, 0.8), "set_s": (0.6, 1.2, 2.0),
           "set_frac": (0.7, 0.8, 0.9), "break_disp_m": (0.4, 0.5, 0.65, 0.8), "refractory_s": (2.0, 3.5),
           "break_delay_s": (0.1,)}
STAGE_B = {"break_delay_s": (0.0, 0.1, 0.2, 0.3, 0.4), "break_window_s": (0.6, 1.0, 1.5)}
STAGE_C = {"hit_window_s": (0.4, 0.6, 0.8), "hit_max_dist_m": (1.0, 1.5, 2.0), "seen_min": (0.1, 0.2, 0.35)}
_SHOWN = ("recall", "recall_first", "recall_second", "precision", "precision_first", "precision_second", "close",
          "half", "side", "faults", "merged")


def figures(args: tuple[range, ServeParams, bool, float]) -> dict[str, float]:
    matches, params, ball, fps = args
    return sc.mean_rates([sc.evaluate_set(matches, rep, ball, fps, params) for rep in REPS])


def _objective(rates: dict[str, float], ball: bool) -> tuple[float, float]:
    if ball:
        return min(rates["recall"], rates["precision"]), rates["close"]
    return min(rates["recall"], rates["precision"], rates["recall_second"]), 0.0


def _show(rates: dict[str, float]) -> str:
    return " ".join(f"{k}={100 * rates[k]:.1f}" for k in _SHOWN)


def tune(pool: ProcessPoolExecutor) -> None:
    params = ServeParams()
    for name, grid, ball in (("A", STAGE_A, False), ("B", STAGE_B, False), ("C", STAGE_C, True)):
        combos = [dict(zip(grid, v)) for v in product(*grid.values())]
        results = list(pool.map(figures, [(TUNE, replace(params, **c), ball, 25.0) for c in combos]))
        best = max(range(len(combos)), key=lambda i: (*_objective(results[i], ball), -i))
        params = replace(params, **combos[best])
        print(f"etapa {name} ({len(combos)} combinaciones, {'con' if ball else 'sin'} pelota): {combos[best]}")
        print(f"  {_show(results[best])}", flush=True)
    for ball in (False, True):
        r = figures((TUNE, params, ball, 25.0))
        print(f"10-19 {'(b) con pelota' if ball else '(a) sólo jugadores'}: {_show(r)}")
    print("parámetros elegidos:", asdict(params))


def evaluate(pool: ProcessPoolExecutor) -> None:
    p = ServeParams()
    cases = [("(a) 0-9 sólo jugadores", (EVAL, p, False, 25.0)), ("(b) 0-9 con pelota", (EVAL, p, True, 25.0)),
             ("SC5 (a) 0-2 a 30 fps", (range(3), p, False, 30.0)), ("SC5 (b) 0-2 a 30 fps", (range(3), p, True, 30.0))]
    for (name, _), rates in zip(cases, pool.map(figures, [c for _, c in cases])):
        print(f"{name}: {_show(rates)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("tune", "eval"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        (tune if args.command == "tune" else evaluate)(pool)
    print(f"{args.command}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
