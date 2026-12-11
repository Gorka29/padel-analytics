#!/usr/bin/env python3
"""`claude` simulado y guionizado (sólo stdlib) para probar `dev_loop.sh` sin red (T-199; reutilizable por T-170).

Entorno:
  FAKE_CLAUDE_SCENARIO  ruta a un JSON con una lista de pasos; cada invocación consume el siguiente. Si es un
                        dict, la clave es el valor que sigue a `--item` en el prompt (argumento de `-p`) y cada
                        clave tiene su propia lista y su propio contador (`counter-<clave>`).
  FAKE_CLAUDE_STATE     directorio de estado: `counter` (invocaciones) y `calls.jsonl` (argv, cwd, `start` y
                        `end` por llamada; una sola escritura en modo append, segura con llamadas concurrentes).

Campos de un paso (todos opcionales):
  result, is_error, subtype  evento `result` (texto, error, subtipo).
  num_turns, duration_ms, usage  metadatos del `result` (por defecto valores fijos); `usage` puede ser un
                             dict parcial (sólo se emiten las claves dadas).
  omit    lista de campos del `result` que no se emiten (`usage`, `num_turns`, `duration_ms`).
  touch   rutas a las que se añade una línea (rastreadas -> restos sin confirmar; nuevas -> sin seguimiento).
  no_result  sólo emite `system`/`assistant` (simula caída o timeout).
  before, after  listas de eventos `result` extra (dicts con los mismos campos) emitidos antes y después del
             principal: simulan una sesión que se reanuda al terminar subagentes en segundo plano.
  ignore_int  ignora SIGINT (simula una sesión que sólo muere con KILL).
  run     lista de órdenes de shell que se ejecutan en el directorio actual (p. ej. `git switch -c …`).
  ticks   {"every_s", "for_s"}: emite un evento `assistant` cada `every_s` durante `for_s` s (-1 = sin fin);
             simula una medición larga que sigue hablando (T-246).
  run_after  órdenes de shell tras `ticks` y antes de `sleep_s`/`result` (p. ej. comprometer el resultado).
  Orden: touch → run → ticks → run_after → sleep_s → result.
  sleep_s  segundos de espera antes de emitir el `result` (simula una sesión larga para ver el solape).
  exit    código de salida.
Si se invoca más veces que pasos hay: no emite nada y sale 99.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def emit(ev: dict) -> None:
    sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def item_of(argv: list[str]) -> str | None:
    """Elemento (`--item X`) del prompt que sigue a `-p`; None si no hay."""
    for i, a in enumerate(argv):
        if a == "-p" and i + 1 < len(argv):
            m = re.search(r"--item (\S+)", argv[i + 1])
            return m.group(1) if m else None
    return None


def main() -> int:
    start = time.time()
    scenario = json.loads(Path(os.environ["FAKE_CLAUDE_SCENARIO"]).read_text())
    state = Path(os.environ["FAKE_CLAUDE_STATE"])
    state.mkdir(parents=True, exist_ok=True)
    if isinstance(scenario, dict):
        key = item_of(sys.argv[1:]) or ""
        steps = scenario.get(key, [])
        counter = state / ("counter-" + re.sub(r"[^A-Za-z0-9._-]", "_", key))
    else:
        steps = scenario
        counter = state / "counter"
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    try:
        return run_step(steps, n)
    finally:
        line = json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "start": start, "end": time.time()}) + "\n"
        fd = os.open(state / "calls.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)


def run_step(steps: list, n: int) -> int:
    if n >= len(steps):
        return 99
    step = steps[n]
    if step.get("ignore_int"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    emit({"type": "system", "subtype": "init", "session_id": f"fake-{n}"})
    emit({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "..."}]}})
    for rel in step.get("touch", []):
        p = Path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write("cambio del simulado\n")
    for cmd in step.get("run", []):
        subprocess.run(cmd, shell=True, check=False)
    ticks = step.get("ticks")
    if ticks:
        every, total = float(ticks["every_s"]), float(ticks["for_s"])
        end = None if total < 0 else time.time() + total
        while end is None or time.time() < end:
            emit({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "."}]}})
            time.sleep(every)
    for cmd in step.get("run_after", []):
        subprocess.run(cmd, shell=True, check=False)
    if step.get("sleep_s"):
        time.sleep(float(step["sleep_s"]))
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
