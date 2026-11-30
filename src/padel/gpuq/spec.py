"""Validación de `job.json`, identificadores y escritura atómica de JSON (sólo stdlib)."""

from __future__ import annotations

import json
import math
import os
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_KNOWN = {
    "command", "max_gpu_minutes", "priority", "commit", "dataset", "env",
    "resume_from", "retries", "retry_of",
}  # fmt: skip


class JobError(ValueError):
    """`job.json` inválido; el mensaje nombra el campo."""


def is_number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def new_id(now: float | None = None) -> str:
    """`<UTC YYYYmmddTHHMMSS>-<8 hex>`."""
    t = datetime.fromtimestamp(time.time() if now is None else now, UTC)
    return f"{t:%Y%m%dT%H%M%S}-{secrets.token_hex(4)}"


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, obj: Any) -> None:
    """Escritura atómica: fichero temporal en el mismo directorio + `os.replace`."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_spec(spec: Any) -> dict[str, Any]:
    """Valida y normaliza un trabajo (copia). Lanza `JobError` con el campo en el mensaje."""
    if not isinstance(spec, dict):
        raise JobError("job: debe ser un objeto JSON")
    for k in spec:
        if k not in _KNOWN:
            raise JobError(f"{k}: campo desconocido")
    out: dict[str, Any] = {}
    cmd = spec.get("command")
    if not (isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd)):
        raise JobError("command: lista no vacía de cadenas (argv sin shell)")
    out["command"] = list(cmd)
    mm = spec.get("max_gpu_minutes")
    if not is_number(mm) or mm <= 0:
        raise JobError("max_gpu_minutes: número finito > 0 obligatorio")
    out["max_gpu_minutes"] = mm
    pr = spec.get("priority", 0)
    if isinstance(pr, bool) or not isinstance(pr, int):
        raise JobError("priority: debe ser un entero")
    out["priority"] = pr
    for k in ("commit", "dataset", "resume_from", "retry_of"):
        if k in spec:
            if not isinstance(spec[k], str) or not spec[k]:
                raise JobError(f"{k}: debe ser una cadena no vacía")
            out[k] = spec[k]
    env = spec.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise JobError("env: debe ser dict[str, str]")
    bad = [k for k in env if k.startswith("GPUQ_")]
    if bad:
        raise JobError(f"env: no puede contener claves GPUQ_* ({bad[0]})")
    out["env"] = dict(env)
    rt = spec.get("retries", 1)
    if isinstance(rt, bool) or not isinstance(rt, int) or rt not in (0, 1):
        raise JobError("retries: 0 o 1 (como mucho un reintento automático)")
    out["retries"] = rt
    return out
