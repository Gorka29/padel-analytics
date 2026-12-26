"""Detector de saques en simulación (T-300): `tune` (10–19), `eval` (0–9) y `confirm` (20–29 y 270–299).

`tune` recorre la rejilla declarada en `docs/progress/T-300.md` y sólo imprime: no escribe parámetros. `eval` mide
(a), (b), (c), SC4 y SC5 con los parámetros por defecto de `ServeParams`. `confirm` (SC18) se ejecuta una sola vez,
después de que `eval` cumpla, y se niega si `serves.py` tiene cambios sin commit. El trabajo se reparte por partido y
Al acabar deja `CONFIRM_RECORD` (se versiona) y con él presente se niega a repetirse. El trabajo se reparte por partido y
`rep`; lo que no depende de los umbrales (partido, observación y `player_tracks`) se calcula una vez por reparto. La
salida estándar no depende de `--jobs` (el tiempo va por la de error).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import serve_detect_scenarios as sc

from padel.analytics.serves import ServeParams, player_tracks, serves_from_tracks

REPS = range(5)
TUNE, EVAL = range(10, 20), range(10)
CONFIRM = (*range(20, 30), *range(270, 300))
DETECTOR = "src/padel/analytics/serves.py"
CONFIRM_RECORD = ROOT / "benchmarks/serves/t300_confirm.json"
STAGE_A = {"still_s": (0.5, 0.6, 0.8), "still_speed_ms": (0.3, 0.4, 0.5, 0.6), "break_disp_m": (0.5, 0.55, 0.6),
           "break_window_s": (0.6, 1.0), "return_disp_m": (0.6, 0.7), "calm_s": (3.0, 4.0),
           "calm_speed_ms": (4.5, 5.0, 6.0)}
STAGE_C = {"hit_window_s": (0.4, 0.6, 0.8), "hit_max_dist_m": (1.0, 1.5, 2.0)}
_SHOWN = (*sc.SIX, "close", "half", "side", "faults", "merged")
Case = tuple[ServeParams, bool, bool]  # parámetros, con pelota, sin golpes de saque


def _job(args: tuple[int, int, float, list[Case]]) -> list[dict[str, int]]:
    """Recuentos de un partido y una `rep` para cada caso."""
    m, rep, fps, cases = args
    mt = sc.match(m, fps)
    tracks = player_tracks(mt.t, sc.observe_players(m, fps, rep))
    out = []
    for params, ball, drop in cases:
        events = sc.degraded(m, fps, rep, drop) if ball else None
        result = serves_from_tracks(mt.t, tracks, events, mt.seen if ball else None, params)
        out.append(sc.evaluate_serves(mt, result))
    return out


def figures(pool: ProcessPoolExecutor, matches: Sequence[int], cases: list[Case],
            fps: float = 25.0) -> list[list[dict]]:
    """Por cada caso, los recuentos sumados de `matches` en cada `rep`."""
    res = list(pool.map(_job, [(m, rep, fps, cases) for m in matches for rep in REPS]))
    n = len(REPS)
    return [[sc.total([res[k * n + rep][i] for k in range(len(matches))]) for rep in REPS]
            for i in range(len(cases))]


def _show(rates: dict[str, float]) -> str:
    return " ".join(f"{k}={100 * rates[k]:.1f}" for k in _SHOWN)


def stage_c_score(rates: dict[str, float], per_rep: list[dict[str, int]]) -> tuple[float, float, int, float]:
    """Orden de la etapa C (mayor es mejor): min(recall, precisión), % a ≤ 0,2 s, menos puntos dobles y más
    fallados bien; a igualdad, decide el orden de la rejilla."""
    doubles = sum(c["double"] for c in per_rep)
    return min(rates["recall"], rates["precision"]), rates["close"], -doubles, rates["faults"]


def _best(pool, params: ServeParams, grid: dict, ball: bool) -> tuple[ServeParams, int]:
    combos = [dict(zip(grid, v)) for v in product(*grid.values())]
    res = figures(pool, TUNE, [(replace(params, **c), ball, False) for c in combos])
    rates = [sc.mean_rates(r) for r in res]
    if ball:
        score = [stage_c_score(r, per_rep) for r, per_rep in zip(rates, res)]
        passing = sum(s[0] >= 0.97 for s in score)
    else:
        score = [(min(r[k] for k in sc.SIX),) for r in rates]
        passing = sum(s[0] >= 0.95 for s in score)
    best = max(range(len(combos)), key=lambda i: (*score[i], -i))
    name = "C, con pelota, >= 97" if ball else "A, sólo jugadores, >= 95 en las seis"
    print(f"etapa {name}: {passing} de {len(combos)} combinaciones; mejor {combos[best]}")
    print(f"  {_show(rates[best])}", flush=True)
    return replace(params, **combos[best]), passing


def tune(pool: ProcessPoolExecutor) -> None:
    params = ServeParams()
    for grid, ball in ((STAGE_A, False), (STAGE_C, True)):
        params, _ = _best(pool, params, grid, ball)
    print("parámetros elegidos:", asdict(params))


def _report(name: str, per_rep: list[dict[str, int]]) -> None:
    print(f"{name}: {_show(sc.mean_rates(per_rep))}")
    print(f"    por rep: peor de las seis {[round(100 * min(sc.rates(c)[k] for k in sc.SIX), 1) for c in per_rep]}"
          f" | puntos dobles {[c['double'] for c in per_rep]} | fusiones {[c['merged'] for c in per_rep]}"
          f" de {per_rep[0]['points']} puntos")
    c = per_rep[0]
    print(f"    saques verdaderos {c['n']} ({c['n_first']} primeros, {c['n_second']} segundos, {c['faults']} fallados)")


def _verdict(name: str, a: list[dict[str, int]], b: list[dict[str, int]], ids: tuple[str, ...]) -> bool:
    found = {k: v for k, v in sc.failures(a, b).items() if k.split()[0] in ids}
    print(f"{name} ({', '.join(ids)}): {'cumple' if not found else f'NO cumple {found}'}")
    return not found


def evaluate(pool: ProcessPoolExecutor) -> bool:
    p = ServeParams()
    cases = [(p, False, False), (p, True, False), (p, True, True)]
    a, b, bi = figures(pool, EVAL, cases)
    for name, per_rep in (("(a) SC1 0-9 sólo jugadores", a), ("(b) SC2 0-9 con pelota", b),
                          ("SC2i 0-9 sin golpes de saque", bi)):
        _report(name, per_rep)
    a30, b30 = figures(pool, EVAL, cases[:2], 30.0)
    _report("SC5 (a) 0-9 a 30 fps", a30)
    _report("SC5 (b) 0-9 a 30 fps", b30)
    ok = [_verdict("0-9 a 25 fps", a, b, ("SC1", "SC2", "SC3", "SC3m", "SC4")),
          _verdict("SC5, 0-9 a 30 fps", a30, b30, ("SC1", "SC2", "SC3"))]
    return all(ok)


def confirm(pool: ProcessPoolExecutor) -> bool:
    p = ServeParams()
    ok = []
    for fps in (25.0, 30.0):
        a, b = figures(pool, CONFIRM, [(p, False, False), (p, True, False)], fps)
        _report(f"SC18 (a) a {fps:g} fps", a)
        _report(f"SC18 (b) a {fps:g} fps", b)
        ok.append(_verdict(f"SC18 a {fps:g} fps", a, b, ("SC1", "SC2", "SC3", "SC3m")))
    return all(ok)


def uncommitted(root: Path, path: str) -> bool:
    """`path` tiene cambios sin commit (o no está versionado)."""
    res = subprocess.run(("git", "-C", str(root), "status", "--porcelain", "--", path), capture_output=True,
                         text=True, check=True)
    return bool(res.stdout.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("tune", "eval", "confirm"))
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 9))
    args = ap.parse_args(argv)
    if args.command == "confirm" and CONFIRM_RECORD.exists():
        print(f"confirm: ya se ejecutó (consta en {CONFIRM_RECORD.name}); no se repite", file=sys.stderr)
        return 2
    if args.command == "confirm" and uncommitted(ROOT, DETECTOR):
        print(f"confirm: {DETECTOR} tiene cambios sin commit", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        ok = {"tune": tune, "eval": evaluate, "confirm": confirm}[args.command](pool)
    if args.command == "confirm":
        CONFIRM_RECORD.write_text(json.dumps({"schema": "padel.serves_confirm/1", "passed": bool(ok)}) + "\n",
                                  encoding="utf-8")
    print(f"{args.command}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return 1 if ok is False else 0


if __name__ == "__main__":
    sys.exit(main())
