"""Utilidades compartidas por los tests de `gpuq` (T-161)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from padel.gpuq import Queue, QueueConfig

FAKE_JOB = str(Path(__file__).parent / "fakes" / "fake_gpu_job.py")
FAKE_SMI = str(Path(__file__).parent / "fakes" / "fake_nvidia_smi.py")


def make_cfg(root: Path, **kw) -> QueueConfig:
    base = {"root": root, "minute_s": 0.1, "grace_s": 0.5, "poll_s": 0.02,
            "eur_per_gpu_hour": 0.6, "daily_budget_eur": 4.0, "total_budget_eur": 1000.0}  # fmt: skip
    base.update(kw)
    return QueueConfig(**base)


def job(*args: str, minutes: float = 100, **kw) -> dict:
    spec = {"command": [sys.executable, FAKE_JOB, *args], "max_gpu_minutes": minutes}
    spec.update(kw)
    return spec


def lanzamiento_lento(monkeypatch, lag_s: float = 0.3) -> None:
    """Simula una máquina lenta: `spawn_gated` tarda `lag_s` s antes de devolver la compuerta."""
    import padel.gpuq.worker as w

    real = w.spawn_gated

    def lento(*a, **kw):
        gate = real(*a, **kw)
        time.sleep(lag_s)
        return gate

    monkeypatch.setattr(w, "spawn_gated", lento)


def reloj_adelantado(monkeypatch, lag_s: float) -> None:
    """Latencia de lanzamiento virtual: cada `spawn_gated` adelanta `lag_s` s el reloj monotónico del worker, sin esperar."""
    import padel.gpuq.worker as w

    offset = [0.0]

    class RelojAdelantado:
        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def monotonic() -> float:
            return time.monotonic() + offset[0]

    real = w.spawn_gated

    def adelantado(*a, **kw):
        gate = real(*a, **kw)
        offset[0] += lag_s
        return gate

    monkeypatch.setattr(w, "time", RelojAdelantado())
    monkeypatch.setattr(w, "spawn_gated", adelantado)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = subprocess.run(["/bin/ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                          text=True, check=False).stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def wait_for(cond, timeout: float = 10.0, step: float = 0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timeout esperando la condición")


def result(q: Queue, jid: str, state: str) -> dict:
    return json.loads((q.root / state / jid / "result.json").read_text())


def state_of(q: Queue, jid: str) -> str | None:
    f = q.find(jid)
    return f[0] if f else None
