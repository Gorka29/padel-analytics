#!/usr/bin/env python3
"""`snapshot.py --json` simulado para probar `lanes.py run`: una secuencia de fotos en un fichero JSON.

Uso: fake_snapshot.py <fotos.json> <dir de estado>   (se ejecuta con cwd = carpeta principal)

Cada llamada imprime una foto de la lista. El índice avanza una posición por llamada y se queda en la última.
Una entrada puede llevar:
  after_steps  no se llega a ella hasta que `.harness/ledger.csv` tenga al menos ese número de filas, es
               decir, pasos ya RECOGIDOS por el repartidor. (`calls.jsonl` del simulado no sirve: se escribe
               antes de que el proceso salga, y una foto podía adelantarse a la recogida del paso.)
               Con varios carriles en paralelo, la foto siguiente debe llegar con el PRIMER paso recogido
               (`after_steps: 1`) salvo que el test quiera el relanzamiento: con N, el elemento que acabó
               antes se relanza mientras el otro sigue en curso (T-242).
  exit         código de salida sin imprimir nada (foto fallida).
El resto de la entrada es la foto; el texto `@ORIGIN_MAIN@` se sustituye por el SHA de `main` en el origen
(`git ls-remote origin main` desde el directorio actual, sin tocar sus refs) y `@LOCAL_ORIGIN_MAIN@` por el
`origin/main` local (`git rev-parse origin/main`). Cada llamada añade `<índice> <hora>` a `snap.log` en el dir de estado.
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
    ledger = Path(".harness") / "ledger.csv"
    done = max(len(ledger.read_text().splitlines()) - 1, 0) if ledger.exists() else 0
    idx_file = state / "snap.idx"
    idx = int(idx_file.read_text()) if idx_file.exists() else -1
    # -1: aún no se ha mostrado ninguna; la primera llamada siempre muestra la 0.
    if idx < 0:
        idx = 0
    elif idx + 1 < len(snaps) and done >= snaps[idx + 1].get("after_steps", 0):
        idx += 1
    idx_file.write_text(str(idx))
    with (state / "snap.log").open("a") as fh:
        fh.write(f"{idx} {time.time()}\n")
    entry = dict(snaps[idx])
    entry.pop("after_steps", None)
    if "exit" in entry:
        return int(entry["exit"])
    text = json.dumps(entry)
    if "@ORIGIN_MAIN@" in text:
        out = subprocess.run(["git", "ls-remote", "origin", "main"], capture_output=True, text=True, check=False)
        text = text.replace("@ORIGIN_MAIN@", out.stdout.split()[0] if out.stdout.split() else "")
    if "@LOCAL_ORIGIN_MAIN@" in text:
        out = subprocess.run(["git", "rev-parse", "origin/main"], capture_output=True, text=True, check=False)
        text = text.replace("@LOCAL_ORIGIN_MAIN@", out.stdout.strip())
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
