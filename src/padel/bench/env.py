"""Captura del entorno de un `bench run` (T-137, ADR-017, protocolo §5).

Lo que no se puede medir es `null` explícito (nunca un valor supuesto): sin GPU detectada no se consulta
nada más, y CUDA no se deduce de la cabecera de `nvidia-smi` (es la versión máxima del driver, no la del
runtime). Las sondas son inyectables (`EnvProbes`) para que los tests no dependan de la máquina.
"""

from __future__ import annotations

import hashlib
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from padel.bench import result as resm

LOCKFILES = ("uv.lock", "pylock.toml", "requirements.lock")
GPU_FIELDS = ("gpu", "driver", "cuda", "cudnn", "trt")
KNOWN_HOSTS = ("mac", "pc3080", "runpod")  # lista cerrada: un host desconocido no certifica (T-207)
GPU_HOSTS = ("pc3080", "runpod")  # hosts que declaran GPU: sin GPU detectada el resultado es `incomplete`


def _gpu_nvidia_smi() -> dict[str, str | None] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
    if not line:
        return None
    name, _, driver = (s.strip() for s in line.partition(","))
    return {"gpu": name or None, "driver": driver or None}


def _runtime() -> dict[str, Any]:
    from padel.detection.runtime import runtime_versions
    return runtime_versions()


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _deps(repo: Path) -> dict[str, Any] | None:
    for name in LOCKFILES:
        f = repo / name
        if f.is_file():
            return {"source": f"lockfile:{name}", "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    lines = sorted({f"{_norm(d.metadata['Name'])}=={d.version}" for d in metadata.distributions()
                    if d.metadata["Name"]})
    if not lines:
        return None
    text = "\n".join(lines) + "\n"
    return {"source": "pip-freeze", "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "count": len(lines)}


@dataclass(frozen=True)
class EnvProbes:
    gpu: Callable[[], dict[str, str | None] | None] = _gpu_nvidia_smi
    runtime: Callable[[], dict[str, Any]] = _runtime
    deps: Callable[[Path], dict[str, Any] | None] = _deps


DEFAULT_PROBES = EnvProbes()


def capture(host: str, repo: Path | None = None, probes: EnvProbes = DEFAULT_PROBES,
            seeds: dict[str, int] | None = None
            ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    """(env, host, git, missing). `missing` lista los obligatorios ausentes (→ `incomplete`)."""
    repo = Path(repo) if repo is not None else Path.cwd()
    git = resm.git_info(repo)
    deps = probes.deps(repo)
    gpu = probes.gpu()
    h: dict[str, Any] = {"name": host, **dict.fromkeys(GPU_FIELDS)}
    missing: list[str] = []
    if not git.get("sha"):
        missing.append("git.sha")
    if not deps or not deps.get("sha256"):
        missing.append("deps.sha256")
    if gpu:
        h["gpu"], h["driver"] = gpu.get("gpu"), gpu.get("driver")
        rt = probes.runtime()
        for k in ("cuda", "cudnn", "trt"):
            h[k] = rt.get(k)
        for k in ("gpu", "driver"):
            if not h[k]:
                missing.append(f"host.{k}")
    elif host in GPU_HOSTS:
        missing.append("host.gpu")
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "deps": deps if deps else {"source": None, "sha256": None}, "seeds": seeds or {}}
    return env, h, git, missing
