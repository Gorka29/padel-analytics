"""Agente de las medidas largas de CPU en el Linux del PC (T-319, ADR-050). Sólo stdlib, Python >= 3.11.

No importa `padel`. Reutiliza de `pc3080_agent.py` (que viaja a su lado) los cerrojos y la copia exacta del código.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCRIPT = "scripts/experiments/sides_eval.py"
MAX_SEED = 19


class Reject(Exception):
    """Orden o duración no permitidas: código 78, y no se ejecuta nada."""


def _valid_seeds(v: str) -> bool:
    m = re.fullmatch(r"(\d{1,2})(?:-(\d{1,2}))?", v, re.ASCII)
    return bool(m) and int(m[1]) <= int(m[2] or m[1]) <= MAX_SEED


OPTIONS = {
    "--scenario": lambda v: bool(re.fullmatch(r"[a-z0-9_]+", v)),
    "--seeds": _valid_seeds,
    "--fps": lambda v: bool(re.fullmatch(r"\d{1,4}(\.\d{1,4})?", v, re.ASCII)) and float(v) > 0,
    "--workers": lambda v: bool(re.fullmatch(r"[1-9]|1[0-6]", v)),
}


def check_measure(cmd) -> list[str]:
    """Lista cerrada: `sides_eval.py dev` y, después, sólo las opciones de desarrollo con nombre completo."""
    denied = (f"orden no permitida: sólo `{SCRIPT} dev` con --scenario, --seeds (0-{MAX_SEED}), --fps y "
              "--workers (1-16)")
    if not isinstance(cmd, list) or not all(isinstance(t, str) for t in cmd) or cmd[:2] != [SCRIPT, "dev"]:
        raise Reject(denied)
    seen: set[str] = set()
    i = 2
    while i < len(cmd):
        name = cmd[i]
        if name not in OPTIONS or name in seen:
            raise Reject(denied)
        seen.add(name)
        j = i + 1
        while j < len(cmd) and not cmd[j].startswith("--"):
            j += 1
        values = cmd[i + 1:j]
        if not values or (len(values) > 1 and name != "--scenario") or not all(map(OPTIONS[name], values)):
            raise Reject(denied)
        i = j
    return cmd
