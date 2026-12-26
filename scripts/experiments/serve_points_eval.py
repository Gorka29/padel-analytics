"""Puntos desde saques en simulación (T-301): `tune` (partidos 10–19) y `eval` (0–9, a 25 y 30 fps).

`tune` recorre `GRID` y sólo imprime: no escribe parámetros. Objetivo: máximo del mínimo de «% fin» (|fin − verdad| ≤
0,5 s sobre los puntos afectados) en sin alterar, hueco de pelota y saque siguiente quitado; desempate, sin pelota, y
luego el orden de la rejilla. `eval` mide SC1–SC7 con los valores por defecto de `ServePointParams` y SC8 (SC1, SC2,
SC5 y SC6 a 30 fps). Se reparte por partido y `rep`; la salida estándar no depende de `--jobs` (el tiempo va por la de
error).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import serve_points_scenarios as sc

TUNE, EVAL = range(10, 20), range(10)
GRID = {"stop_speed_ms": (3.0, 4.0, 5.0), "stop_s": (1.0, 1.5, 2.0, 3.0, 4.0)}
_COLUMNS = ("clean", "hole", "drop", "noball")
_SC8 = ("SC1", "SC2", "SC5", "SC6")


def tune(pool: ProcessPoolExecutor) -> bool:
    combos = [dict(zip(GRID, v)) for v in product(*GRID.values())]
    requests = [(replace(sc.DEFAULT, **c), _COLUMNS) for c in combos]
    results = sc.evaluate(TUNE, requests, pool=pool)
    scores = []
    for combo, res in zip(combos, results):
        ends = [sc.mean(res[v], "end_ok", "affected") for v in _COLUMNS]
        scores.append((min(ends[:3]), ends[3]))
        clean = res["clean"]
        print(f"{combo['stop_speed_ms']:g} m/s {combo['stop_s']:g} s | fin % sin alterar {100 * ends[0]:.1f} "
              f"hueco {100 * ends[1]:.1f} saque quitado {100 * ends[2]:.1f} sin pelota {100 * ends[3]:.1f} | "
              f"recall {100 * sc.mean(clean, 'tp', 'n'):.1f} precisión {100 * sc.precision(clean):.1f} "
              f"inicio {100 * sc.mean(clean, 'start_ok', 'n'):.1f}")
    best = max(range(len(combos)), key=lambda i: (*scores[i], -i))
    affected = {v: sum(c["affected"] for c in results[best][v]) for v in _COLUMNS}
    print("puntos afectados (suma de las 5 rep):", affected)
    print("elegido:", asdict(replace(sc.DEFAULT, **combos[best])))
    return True


def _show(f: dict) -> None:
    for key, value in f.items():
        print(f"  {key}: {value if isinstance(value, list) else f'{100 * value:.1f}'}")


def evaluate(pool: ProcessPoolExecutor) -> bool:
    found = {}
    for fps in (25.0, 30.0):
        f = sc.figures(sc.evaluate(EVAL, sc.REQUESTS, fps, pool))
        bad = sc.failures(f)
        if fps == 30.0:  # SC8
            bad = {k: v for k, v in bad.items() if k.split()[0] in _SC8}
        print(f"0-9 a {fps:g} fps ({'SC1-SC7' if fps == 25.0 else 'SC8: ' + ', '.join(_SC8)})")
        _show(f)
        print(f"  veredicto: {'cumple' if not bad else f'NO cumple {bad}'}")
        found[fps] = bad
    return not any(found.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("tune", "eval"))
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        ok = {"tune": tune, "eval": evaluate}[args.command](pool)
    print(f"{args.command}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
