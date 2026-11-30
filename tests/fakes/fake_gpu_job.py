"""Trabajo de GPU simulado y determinista para los tests de `gpuq` (T-161)."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sleep", type=float, default=0.0)
ap.add_argument("--record")
ap.add_argument("--spawn-child")
ap.add_argument("--ignore-term", action="store_true")
ap.add_argument("--epochs", type=int, default=0)
ap.add_argument("--epoch-s", type=float, default=0.1)
ap.add_argument("--lines", type=int, default=0)
ap.add_argument("--exit", type=int, default=0)
ap.add_argument("--oom", action="store_true")
a = ap.parse_args()

if a.ignore_term:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
start = time.time()
print("ready", flush=True)

if a.spawn_child:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    Path(a.spawn_child).write_text(f"{os.getpid()} {child.pid}")

if a.oom:
    print("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
    sys.exit(1)

for i in range(1, a.lines + 1):
    print(f"line {i}")
sys.stdout.flush()

if a.epochs:
    ckpt = Path(os.environ["GPUQ_CKPT_DIR"])
    out = Path(os.environ["GPUQ_OUTPUT_DIR"])
    state, k0 = hashlib.sha256(b"init").hexdigest(), 0
    resume = os.environ.get("GPUQ_RESUME_FROM")
    if resume and Path(resume).is_dir():
        files = sorted(Path(resume).glob("epoch-*.json"),
                       key=lambda p: int(p.stem.split("-")[1]))
        if files:
            data = json.loads(files[-1].read_text())
            state, k0 = data["state"], data["epoch"]
    for k in range(k0 + 1, a.epochs + 1):
        time.sleep(a.epoch_s)
        state = hashlib.sha256((state + str(k)).encode()).hexdigest()
        print(f"epoch {k}", flush=True)
        tmp = ckpt / f".epoch-{k}.tmp"
        tmp.write_text(json.dumps({"epoch": k, "state": state}))
        os.replace(tmp, ckpt / f"epoch-{k}.json")
    (out / "metrics.json").write_text(json.dumps({"epochs": a.epochs, "state": state}))

if a.sleep:
    time.sleep(a.sleep)

if a.record:
    line = json.dumps({"id": os.environ.get("GPUQ_JOB_ID"), "start": start, "end": time.time()})
    fd = os.open(a.record, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.write(fd, (line + "\n").encode())
    os.close(fd)
sys.exit(a.exit)
