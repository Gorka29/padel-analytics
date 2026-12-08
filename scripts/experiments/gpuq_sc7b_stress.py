"""Estrés de un test de `gpuq` bajo carga de CPU (T-232). Sólo stdlib; no es gate.

Lanza `--hogs K` procesos que ocupan CPU al 100 %, ejecuta `--runs N` veces el test indicado (por defecto
`test_sc7b_filas_de_ayer_no_cuentan`) con `--basetemp <dir>/run-<i>` y, tras cada ejecución, lee los
`result.json` que quedan bajo ese directorio. Imprime una línea por fallo y un resumen con la duración de los
trabajos ejecutados (`gpu_minutes x minute_s`). Sale con 0 sólo si todas las ejecuciones pasan.

    .venv/bin/python scripts/experiments/gpuq_sc7b_stress.py --runs 50 --hogs 4
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_NODEID = "tests/test_gpuq_worker.py::test_sc7b_filas_de_ayer_no_cuentan"


def read_results(base: Path) -> list[dict]:
    out = []
    for f in sorted(base.rglob("result.json")):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return out


def percentile(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--hogs", type=int, default=0)
    ap.add_argument("--nodeid", default=DEFAULT_NODEID)
    ap.add_argument("--minute-s", type=float, default=0.1, help="segundos por minuto de GPU en el test")
    ap.add_argument("--workdir", default=None, help="directorio de los --basetemp (por defecto, temporal)")
    args = ap.parse_args(argv)

    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="gpuq-stress-"))
    work.mkdir(parents=True, exist_ok=True)
    hogs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(args.hogs)]
    passed = 0
    durations: list[float] = []
    try:
        for i in range(args.runs):
            base = work / f"run-{i}"
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", args.nodeid,
                 "--basetemp", str(base)],
                capture_output=True, text=True, check=False)  # fmt: skip
            results = read_results(base)
            durations += [float(r["gpu_minutes"]) * args.minute_s for r in results if "gpu_minutes" in r]
            if proc.returncode == 0:
                passed += 1
                continue
            print(f"FAIL run-{i} rc={proc.returncode}")
            for r in results:
                tail = " | ".join(str(x) for x in (r.get("log_tail") or [])[-3:])
                print(f"  status={r.get('status')} reason={r.get('reason')} "
                      f"gpu_minutes={r.get('gpu_minutes')} log_tail={tail!r}")  # fmt: skip
            for jf in sorted(base.rglob("job.json")):
                extra = sorted(p.name for p in jf.parent.iterdir())
                print(f"  trabajo en {jf.parent.parent.name}/{jf.parent.name}: {extra}")
            if not results:
                print("  (sin result.json)  " + " ".join(proc.stdout.strip().splitlines()[-30:]))
    finally:
        for h in hogs:
            h.kill()
        for h in hogs:
            h.wait()

    print(f"runs={args.runs} passed={passed} hogs={args.hogs} cpu_count={os.cpu_count()} "
          f"platform={sys.platform} workdir={work}")  # fmt: skip
    if durations:
        print(f"duracion_s n={len(durations)} min={min(durations):.3f} "
              f"mediana={statistics.median(durations):.3f} p95={percentile(durations, 0.95):.3f} "
              f"max={max(durations):.3f}")  # fmt: skip
    else:
        print("duracion_s: sin result.json")
    return 0 if passed == args.runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
