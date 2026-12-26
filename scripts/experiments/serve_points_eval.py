"""Puntos desde saques en simulación (T-301): `tune`, `eval` (0–9) y `confirm` (300–339).

`tune` recorre `GRID` y sólo imprime: no escribe parámetros. Restricción (R3 del diseño): sólo compiten las
combinaciones con SC2 = 0 (ningún punto con primer saque fallado partido) en 10–19 y en 30–149, a 25 y a 30 fps.
Objetivo, en 10–19 a 25 fps: máximo del mínimo de «% fin» (|fin − verdad| ≤ 0,5 s sobre los puntos afectados) en sin
alterar, hueco de pelota y saque siguiente quitado; desempate, sin pelota, y luego el orden de la rejilla. `eval` mide
SC1–SC7 con los valores por defecto de `ServePointParams` y SC8 (SC1, SC2, SC5 y SC6 a 30 fps). `confirm` (SC17) mide
lo mismo en partidos sin usar, una sola vez: se niega con `serve_points.py` o `serves.py` sin commit y, al acabar,
deja `CONFIRM_RECORD` (se versiona) y con él presente no se repite. El trabajo se reparte por partido; la salida
estándar no depende de `--jobs` (el tiempo va por la de error).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import serve_points_scenarios as sc

TUNE, EVAL, CONFIRM = range(10, 20), range(10), range(300, 340)
CONSTRAINT = (*range(10, 20), *range(30, 150))
GRID = {"stop_speed_ms": (3.0, 4.0, 5.0), "stop_s": (1.0, 1.5, 2.0, 3.0, 4.0)}
DETECTORS = ("src/padel/analytics/serve_points.py", "src/padel/analytics/serves.py")
CONFIRM_RECORD = ROOT / "benchmarks/serves/t301_confirm.json"
_COLUMNS = ("clean", "hole", "drop", "noball")
_SC8 = ("SC1", "SC2", "SC5", "SC6")


def tune(pool: ProcessPoolExecutor) -> bool:
    combos = [dict(zip(GRID, v)) for v in product(*GRID.values())]
    params = [replace(sc.DEFAULT, **c) for c in combos]
    results = sc.evaluate(TUNE, [(p, _COLUMNS) for p in params], pool=pool)
    splits = {}
    for fps in (25.0, 30.0):
        rows = list(pool.map(sc.split_job, [(m, fps, params) for m in CONSTRAINT]))
        splits[fps] = [sum(sum(row[i]) for row in rows) for i in range(len(params))]
    scores, admissible = [], []
    for i, (combo, res) in enumerate(zip(combos, results)):
        ends = [sc.mean(res[v], "end_ok", "affected") for v in _COLUMNS]
        scores.append((min(ends[:3]), ends[3]))
        if not (splits[25.0][i] or splits[30.0][i]):
            admissible.append(i)
        clean = res["clean"]
        print(f"{combo['stop_speed_ms']:g} m/s {combo['stop_s']:g} s | fin % sin alterar {100 * ends[0]:.1f} "
              f"hueco {100 * ends[1]:.1f} saque quitado {100 * ends[2]:.1f} sin pelota {100 * ends[3]:.1f} | "
              f"recall {100 * sc.mean(clean, 'tp', 'n'):.1f} precisión {100 * sc.precision(clean):.1f} "
              f"inicio {100 * sc.mean(clean, 'start_ok', 'n'):.1f} | partidos (SC2) a 25/30 fps "
              f"{splits[25.0][i]}/{splits[30.0][i]}")
    affected = {v: sum(c["affected"] for c in results[0][v]) for v in _COLUMNS}
    print("puntos afectados (suma de las 5 rep):", affected)
    print(f"combinaciones con SC2 = 0 en 10-19 y 30-149: {len(admissible)} de {len(combos)}")
    if not admissible:
        return False
    best = max(admissible, key=lambda i: (*scores[i], -i))
    print("elegido:", asdict(params[best]))
    return True


def _show(f: dict) -> None:
    for key, value in f.items():
        print(f"  {key}: {value if isinstance(value, list) else f'{100 * value:.1f}'}")


def _measure(pool: ProcessPoolExecutor, matches: range, name: str) -> tuple[bool, dict]:
    ok, record = True, {}
    for fps in (25.0, 30.0):
        f = sc.figures(sc.evaluate(matches, sc.REQUESTS, fps, pool))
        bad = sc.failures(f)
        if fps == 30.0:  # SC8
            bad = {k: v for k, v in bad.items() if k.split()[0] in _SC8}
        print(f"{name} a {fps:g} fps ({'SC1-SC7' if fps == 25.0 else 'sólo ' + ', '.join(_SC8)})")
        _show(f)
        print(f"  veredicto: {'cumple' if not bad else f'NO cumple {bad}'}")
        record[f"{fps:g}"] = f
        ok = ok and not bad
    return ok, record


def evaluate(pool: ProcessPoolExecutor) -> bool:
    return _measure(pool, EVAL, "0-9")[0]


def confirm(pool: ProcessPoolExecutor) -> bool:
    ok, record = _measure(pool, CONFIRM, "SC17, 300-339")
    CONFIRM_RECORD.write_text(json.dumps({"schema": "padel.serve_points_confirm/1", "passed": ok, "figures": record},
                                         indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ok


def uncommitted(root: Path, paths: tuple[str, ...]) -> bool:
    """Alguno de `paths` tiene cambios sin commit (o no está versionado)."""
    res = subprocess.run(("git", "-C", str(root), "status", "--porcelain", "--", *paths), capture_output=True,
                         text=True, check=True)
    return bool(res.stdout.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("tune", "eval", "confirm"))
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    args = ap.parse_args(argv)
    if args.command == "confirm" and CONFIRM_RECORD.exists():
        print(f"confirm: ya se ejecutó (consta en {CONFIRM_RECORD.name}); no se repite", file=sys.stderr)
        return 2
    if args.command == "confirm" and uncommitted(ROOT, DETECTORS):
        print(f"confirm: hay cambios sin commit en {' o '.join(DETECTORS)}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        ok = {"tune": tune, "eval": evaluate, "confirm": confirm}[args.command](pool)
    print(f"{args.command}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
