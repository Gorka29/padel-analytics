"""Telemetría de GPU vía el binario `nvidia-smi` (sin `nvidia-ml-py`) y `gpuq top`."""

from __future__ import annotations

import csv
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from .procid import Gated, spawn_gated

HEADER = (
    "timestamp,index,memory.used [MiB],memory.total [MiB],utilization.gpu [%],"
    "temperature.gpu,power.draw [W]"
)
QUERY = "timestamp,index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"


def start_monitor(nvidia_smi: str, env: Mapping[str, str], csv_path: Path) -> Gated | None:
    """Prepara `nvidia-smi -l 1` (añade a `csv_path`) tras una compuerta: no arranca hasta
    `release()`. None si no existe o falla al lanzar."""
    exe = shutil.which(nvidia_smi, path=env.get("PATH"))
    if exe is None:
        return None
    try:
        csv_path.write_text(HEADER + "\n", encoding="utf-8")
        out = open(csv_path, "ab")  # noqa: SIM115
        try:
            return spawn_gated(
                [exe, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits", "-l", "1"],
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL, env=dict(env),
            )  # fmt: skip
        finally:
            out.close()
    except OSError:
        return None


def stop_pid(pid: int, wait_s: float = 2.0, proc: subprocess.Popen | None = None) -> None:
    """TERM → KILL a `wait_s`. Con `proc` lo cosecha."""
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if proc is not None:
            if proc.poll() is not None:
                return
        else:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
        time.sleep(0.02)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    if proc is not None:
        try:
            proc.wait(1)
        except subprocess.TimeoutExpired:
            pass


def _ts(s: str) -> float | None:
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(s.strip(), fmt).timestamp()
        except ValueError:
            pass
    return None


def top(csv_path: Path, window_s: float = 60.0) -> dict[str, dict[str, float]] | None:
    """Media y máximo de VRAM, utilización, temperatura y potencia en los últimos `window_s`
    de `gpu.csv` (relativos a su última fila). Filas no numéricas (`[N/A]`) se ignoran."""
    if not csv_path.exists():
        return None
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = [r for r in csv.reader(f)][1:]
    rows = [r for r in rows if len(r) >= 7]
    if not rows:
        return None
    last = _ts(rows[-1][0])
    if last is not None:
        rows = [r for r in rows if (t := _ts(r[0])) is not None and t >= last - window_s]
    else:
        rows = rows[-int(window_s):]
    cols = {"memory_mib": 2, "util_pct": 4, "temp_c": 5, "power_w": 6}
    out: dict[str, dict[str, float]] = {}
    for name, i in cols.items():
        vals = []
        for r in rows:
            try:
                vals.append(float(r[i]))
            except ValueError:
                pass
        if vals:
            out[name] = {"mean": sum(vals) / len(vals), "max": max(vals)}
    return out or None
