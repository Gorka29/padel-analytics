#!/usr/bin/env python3
"""`claude` simulado y guionizado (sólo stdlib) para probar `dev_loop.sh` sin red (T-199; reutilizable por T-170).

Entorno:
  FAKE_CLAUDE_SCENARIO  ruta a un JSON con una lista de pasos; cada invocación consume el siguiente.
  FAKE_CLAUDE_STATE     directorio de estado: `counter` (invocaciones) y `calls.jsonl` (argv y cwd por llamada).

Campos de un paso (todos opcionales):
  result, is_error, subtype  evento `result` (texto, error, subtipo).
  num_turns, duration_ms, usage  metadatos del `result` (por defecto valores fijos); `usage` puede ser un
                             dict parcial (sólo se emiten las claves dadas).
  omit    lista de campos del `result` que no se emiten (`usage`, `num_turns`, `duration_ms`).
  touch   rutas a las que se añade una línea (rastreadas -> restos sin confirmar; nuevas -> sin seguimiento).
  no_result  sólo emite `system`/`assistant` (simula caída o timeout).
  before, after  listas de eventos `result` extra (dicts con los mismos campos) emitidos antes y después del
             principal: simulan una sesión que se reanuda al terminar subagentes en segundo plano.
  exit    código de salida.
Si se invoca más veces que pasos hay: no emite nada y sale 99.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def emit(ev: dict) -> None:
    sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    steps = json.loads(Path(os.environ["FAKE_CLAUDE_SCENARIO"]).read_text())
    state = Path(os.environ["FAKE_CLAUDE_STATE"])
    state.mkdir(parents=True, exist_ok=True)
    counter = state / "counter"
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    with (state / "calls.jsonl").open("a") as fh:
        fh.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd()}) + "\n")
    if n >= len(steps):
        return 99
    step = steps[n]
    emit({"type": "system", "subtype": "init", "session_id": f"fake-{n}"})
    emit({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "..."}]}})
    for rel in step.get("touch", []):
        p = Path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write("cambio del simulado\n")
    if not step.get("no_result"):
        for extra in step.get("before", []):
            emit(result_event(extra))
        emit(result_event(step))
        for extra in step.get("after", []):
            emit(result_event(extra))
    return int(step.get("exit", 0))


def result_event(step: dict) -> dict:
    ev = {
        "type": "result",
        "subtype": step.get("subtype", "success"),
        "is_error": bool(step.get("is_error", False)),
        "result": step.get("result", ""),
        "num_turns": step.get("num_turns", 3),
        "duration_ms": step.get("duration_ms", 1000),
        "usage": step.get("usage", {"input_tokens": 10, "output_tokens": 5}),
    }
    for field in step.get("omit", []):
        ev.pop(field, None)
    return ev


if __name__ == "__main__":
    sys.exit(main())
