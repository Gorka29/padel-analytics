"""T-029 (SC6-SC8): tiempo y memoria de la lectura de un partido entero de `detections.jsonl`.

Genera un fichero sintético de 162.000 fotogramas (90 min a 30 fps; 4 jugadores con 17 keypoints
float32; pelota en 4 de cada 5; sin descriptores) en `--workdir` y mide cada lector en un proceso
aparte: tiempo (`time.perf_counter`, mediana de `--repeats`), pico de `tracemalloc` (registra numpy
y `array.array`) y `ru_maxrss` (informativo; en macOS sale comprimido).

    .venv/bin/python -u scripts/experiments/detections_columns_perf.py --workdir /tmp/t029
    .venv/bin/python -u scripts/experiments/detections_columns_perf.py --workdir /tmp/t029 --rows
"""

from __future__ import annotations

import argparse
import gzip
import json
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from padel.detections_io import (
    DetectionsHeader,
    DetectionsWriter,
    read_detection_columns,
    read_detections,
)
from padel.types import BallDetection, FrameDetections, PlayerDetection

HEADER = DetectionsHeader(fps=30.0, image_size=(1920, 1080), meta={"detector": "sintético T-029"})


def generate(path: Path, n: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    with DetectionsWriter(path, HEADER) as w:
        for i in range(n):
            b = rng.uniform(0, 1900, (4, 4)).astype(np.float32)
            kp = np.c_[rng.uniform(0, 1900, (68, 2)), rng.uniform(0, 1, 68)].astype(np.float32).reshape(4, 17, 3)
            c = rng.uniform(0, 1, 4).astype(np.float32)
            players = [PlayerDetection(tuple(float(x) for x in b[j]), float(c[j]),
                                       keypoints=[tuple(float(x) for x in r) for r in kp[j]]) for j in range(4)]
            ball = (BallDetection(float(rng.uniform(0, 1900)), float(rng.uniform(0, 1000)),
                                  float(np.float32(rng.uniform()))) if i % 5 else None)
            w.write(FrameDetections(i, i / 30, players, ball))


def child(mode: str, path: Path) -> dict:
    """Un proceso, una medida: `time` (sin tracemalloc) o `mem` (con él), `cols` o `rows`."""
    kind, what = mode.split("-")
    read = read_detection_columns if kind == "cols" else read_detections
    if what == "mem":
        tracemalloc.start()
    t0, c0 = time.perf_counter(), time.process_time()
    out = read(path)
    dt, cpu = time.perf_counter() - t0, time.process_time() - c0
    peak = tracemalloc.get_traced_memory()[1] if what == "mem" else None
    n = len(out) if kind == "cols" else len(out[1])
    return {"mode": mode, "seconds": dt, "cpu_seconds": cpu, "tracemalloc_peak_mb": peak / 1e6 if peak else None, "frames": n,
            "ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)}


def measure(mode: str, path: Path) -> dict:
    r = subprocess.run([sys.executable, "-I", __file__, "--child", mode, str(path)], check=True,
                       capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=162_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rows", action="store_true", help="mide también `read_detections` (SC8; lento y ~2 GB)")
    ap.add_argument("--rows-mem", action="store_true", help="con --rows, mide también su memoria con tracemalloc")
    ap.add_argument("--child", nargs=2, metavar=("MODE", "PATH"))
    a = ap.parse_args()
    if a.child:
        print(json.dumps(child(a.child[0], Path(a.child[1]))))
        return
    work = a.workdir or Path(tempfile.mkdtemp(prefix="t029-"))
    work.mkdir(parents=True, exist_ok=True)
    plain = work / "detections.jsonl"
    if not plain.exists():
        t0 = time.perf_counter()
        generate(plain, a.frames)
        print(f"generado {plain} ({plain.stat().st_size / 1e6:.0f} MB) en {time.perf_counter() - t0:.0f} s", flush=True)
    gz = work / "detections.jsonl.gz"
    if not gz.exists():
        with open(plain, "rb") as f, gzip.open(gz, "wb") as g:
            shutil.copyfileobj(f, g)
    for path in (plain, gz):
        runs = [measure("cols-time", path) for _ in range(a.repeats)]
        times = [r["seconds"] for r in runs]
        cpus = [r["cpu_seconds"] for r in runs]
        mem = measure("cols-mem", path)
        print(f"{path.name}: columnar mediana {statistics.median(times):.2f} s "
              f"({', '.join(f'{s:.2f}' for s in times)}); CPU mediana {statistics.median(cpus):.2f} s "
              f"({', '.join(f'{s:.2f}' for s in cpus)}); tracemalloc pico {mem['tracemalloc_peak_mb']:.0f} MB; "
              f"ru_maxrss {mem['ru_maxrss_mb']:.0f} MB; N={mem['frames']}", flush=True)
    if a.rows:
        r = measure("rows-time", plain)
        print(f"{plain.name}: read_detections {r['seconds']:.1f} s; ru_maxrss {r['ru_maxrss_mb']:.0f} MB", flush=True)
        if a.rows_mem:
            m = measure("rows-mem", plain)
            print(f"{plain.name}: read_detections tracemalloc pico {m['tracemalloc_peak_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
