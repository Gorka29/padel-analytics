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


FAKE_JOB = str(Path(__file__).resolve().parents[2] / "tests" / "fakes" / "fake_gpu_job.py")
TRACE_MARK = "@@GPUQ-TRACE@@"
TRACE_RC = 87


def legacy_child(root: Path) -> int:
    """Una ejecución con la fijación antigua de SC7b (7994af8), en este proceso (el hijo de `--legacy-sc7b`).

    Hace lo que `cli.main` en `worker --drain` (`Worker(q).run(drain=True)`) dentro de un `try/except`
    que imprime el traceback completo con un marcador. Código de salida: 0 ok, `TRACE_RC` con traza.
    """
    import time
    import traceback

    from padel.gpuq import Queue, QueueConfig, Worker
    from padel.gpuq.ledger import make_row

    empty = root.parent / "emptybin"
    empty.mkdir(parents=True, exist_ok=True)
    os.environ["PATH"] = str(empty)  # sin nvidia-smi
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
              "GPUQ_TOTAL_BUDGET_EUR"):
        os.environ.pop(k, None)
    q = Queue(QueueConfig(root=root, minute_s=0.1, grace_s=0.5, poll_s=0.02,
                          eur_per_gpu_hour=0.6, daily_budget_eur=4.0, total_budget_eur=1000.0))  # fmt: skip
    seeded = time.time() - 2 * 86400
    q.ledger.append(make_row("old", seeded, seeded + 1, 1.0, 0.6, "done", "monotonic", 3.99))
    q.submit({"command": [sys.executable, FAKE_JOB, "--sleep", "0.1"], "max_gpu_minutes": 2, "retries": 0})
    try:
        Worker(q).run(drain=True)
    except BaseException:  # noqa: BLE001 - se quiere cualquier traza
        print(TRACE_MARK, file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return TRACE_RC
    return 0


def last_frame(trace: str) -> str:
    """`fichero:línea función` del último frame de un traceback."""
    frames = [ln.strip() for ln in trace.splitlines() if ln.strip().startswith('File "')]
    if not frames:
        return "(sin frames)"
    parts = frames[-1].split('"')
    path, rest = parts[1], parts[2]  # rest: ', line N, in func'
    line = rest.split("line ")[1].split(",")[0]
    func = rest.split(" in ")[-1]
    return f"{Path(path).name}:{line} {func}"


def run_legacy(args, work: Path) -> int:
    from collections import Counter

    states: Counter[str] = Counter()
    frames: Counter[str] = Counter()
    sin_traza: Counter[str] = Counter()
    first_trace: str | None = None
    hogs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(args.hogs)]
    try:
        for i in range(args.runs):
            root = work / f"run-{i}" / "q"
            root.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legacy-child", str(root)],
                                  capture_output=True, text=True, check=False)  # fmt: skip
            trace = ""
            if TRACE_MARK in proc.stderr:
                trace = proc.stderr.split(TRACE_MARK, 1)[1].strip()
                frames[last_frame(trace)] += 1
                first_trace = first_trace or f"run-{i}\n{trace}"
            elif proc.returncode != 0:
                sin_traza[f"(rc={proc.returncode} sin traza) {proc.stderr.strip()[-200:]}"] += 1
            found = [p.parent.parent.name for p in root.glob("*/*/result.json")
                     if p.parent.parent.name in ("done", "failed", "cancelled")]  # fmt: skip
            running = [p.name for p in (root / "running").iterdir() if not p.name.startswith(".")]
            state = "running(sin cerrar)" if running else (found[0] if found else "sin_estado")
            states[state] += 1
            if state != "done" or trace:
                print(f"ANOMALIA run-{i} rc={proc.returncode} estado={state}")
    finally:
        for h in hogs:
            h.kill()
        for h in hogs:
            h.wait()
    print(f"runs={args.runs} hogs={args.hogs} cpu_count={os.cpu_count()} platform={sys.platform} workdir={work}")
    print(f"estados={dict(states)}")
    print(f"trazas={sum(frames.values())} por_ultimo_frame={dict(frames)}")
    print(f"sin_traza={sum(sin_traza.values())} detalle={dict(sin_traza)}")
    if first_trace:
        print("primera traza:\n" + first_trace)
    return 0 if set(states) <= {"done"} and not frames and not sin_traza else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--hogs", type=int, default=0)
    ap.add_argument("--nodeid", default=DEFAULT_NODEID)
    ap.add_argument("--minute-s", type=float, default=0.1, help="segundos por minuto de GPU en el test")
    ap.add_argument("--workdir", default=None, help="directorio de los --basetemp (por defecto, temporal)")
    ap.add_argument("--legacy-sc7b", action="store_true",
                    help="T-239: fijación antigua de SC7b en un subproceso por ejecución, con traceback")
    ap.add_argument("--legacy-child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.legacy_child:
        return legacy_child(Path(args.legacy_child))
    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="gpuq-stress-"))
    work.mkdir(parents=True, exist_ok=True)
    if args.legacy_sc7b:
        return run_legacy(args, work)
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
