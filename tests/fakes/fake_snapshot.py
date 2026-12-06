#!/usr/bin/env python3
"""`snapshot.py --json` simulado para probar `lanes.py run`: una secuencia de fotos en un fichero JSON.

Uso: fake_snapshot.py <fotos.json> <dir de estado> [<dir del claude simulado>]

Cada llamada imprime una foto de la lista. El índice avanza una posición por llamada y se queda en la última.
Una entrada puede llevar:
  after_calls  no se llega a ella hasta que `calls.jsonl` del claude simulado tenga al menos ese número de
               líneas (pasos terminados): así la secuencia sigue a los pasos y no al número de vueltas.
  exit         código de salida sin imprimir nada (foto fallida).
El resto de la entrada es la foto; el texto `@ORIGIN_MAIN@` se sustituye por el SHA de `main` en el origen
(`git ls-remote origin main` desde el directorio actual, sin tocar sus refs). Cada llamada añade `<índice> <hora>` a `snap.log` en el dir de estado.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    snaps = json.loads(Path(sys.argv[1]).read_text())
    state = Path(sys.argv[2])
    state.mkdir(parents=True, exist_ok=True)
    calls_file = Path(sys.argv[3]) / "calls.jsonl" if len(sys.argv) > 3 else None
    done = len(calls_file.read_text().splitlines()) if calls_file and calls_file.exists() else 0
    idx_file = state / "snap.idx"
    idx = int(idx_file.read_text()) if idx_file.exists() else -1
    # -1: aún no se ha mostrado ninguna; la primera llamada siempre muestra la 0.
    if idx < 0:
        idx = 0
    elif idx + 1 < len(snaps) and done >= snaps[idx + 1].get("after_calls", 0):
        idx += 1
    idx_file.write_text(str(idx))
    with (state / "snap.log").open("a") as fh:
        fh.write(f"{idx} {time.time()}\n")
    entry = dict(snaps[idx])
    entry.pop("after_calls", None)
    if "exit" in entry:
        return int(entry["exit"])
    text = json.dumps(entry)
    if "@ORIGIN_MAIN@" in text:
        out = subprocess.run(["git", "ls-remote", "origin", "main"], capture_output=True, text=True, check=False)
        text = text.replace("@ORIGIN_MAIN@", out.stdout.split()[0] if out.stdout.split() else "")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
