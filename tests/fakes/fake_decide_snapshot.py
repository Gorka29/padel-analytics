"""Foto simulada con la tabla de decisión DE VERDAD (`snapshot.assemble`), para probar `lanes.py run` (T-322).

Uso: fake_decide_snapshot.py <mundo.json> <dir de estado> [argumentos de snapshot.py]   (cwd = carpeta principal)

El mundo lleva:
  facts      hechos de partida (los que recogería `snapshot.collect`).
  when       cuándo se marca la foto: {"parked": [T-XXX…], "blocked": bool, "nth": N}. La marca es la N-ésima foto
             cuyo `--parked` trae todas esas tareas (con `blocked`, además con `.harness/BLOCKED.md` presente).
             Sin `when`, la primera foto.
  then       {"<k>": acción} se aplica en la foto marca + k. La acción puede llevar `facts` (sustituye claves),
             `ref` ({refname: sha}, con `git update-ref`), `flag` (crea el fichero) y `unflag` (lo borra).
  fail       lista de k: esas fotos (marca + k) salen con error sin imprimir nada.
  stop_after crea `.harness/STOP` en la foto marca + stop_after.
  stop_at    tope absoluto de fotos, por si la marca no llega.

Cada llamada añade a `photos.jsonl` su número, hora, `--parked`, filas ofrecidas, si existía `BLOCKED.md`, si es la
marca y los lanzamientos que `lanes.log` llevaba al tomarla (así se cuentan las vueltas sin mirar el reloj).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "harness"))
import harnesslib as hl
import snapshot

LAUNCH = re.compile(r" lanza \S+ fila (\S+) .*?(\S+) → ")


def arg(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else ""


def main() -> int:
    world_path, state, argv = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    world = json.loads(world_path.read_text())
    state.mkdir(parents=True, exist_ok=True)
    log = state / "photos.jsonl"
    photos = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    n = len(photos)
    parked = arg(argv, "--parked")
    blocked = Path(".harness/BLOCKED.md").exists()

    when = world.get("when") or {}

    def matches(photo_parked: str, photo_blocked: bool) -> bool:
        return (set(when.get("parked", [])) <= set(photo_parked.split(","))
                and (photo_blocked or not when.get("blocked")))

    mark = next((p["n"] for p in photos if p["mark"]), None)
    is_mark = (mark is None and matches(parked, blocked)
               and 1 + sum(matches(p["parked"], p["blocked"]) for p in photos) >= when.get("nth", 1))
    if is_mark:
        mark = n
    offset = None if mark is None else n - mark

    action = world.get("then", {}).get(str(offset), {})
    if "facts" in action:
        world["facts"].update(action["facts"])
        world_path.write_text(json.dumps(world))
    for ref, sha in action.get("ref", {}).items():
        subprocess.run(["git", "update-ref", ref, sha], check=True)
    if "flag" in action:
        Path(action["flag"]).touch()
    if "unflag" in action:
        Path(action["unflag"]).unlink()

    if (offset is not None and offset >= world.get("stop_after", 10)) or n + 1 >= world.get("stop_at", 80):
        Path(".harness/STOP").touch()

    failed = offset is not None and offset in world.get("fail", [])
    snap = None if failed else snapshot.assemble(world["facts"], arg(argv, "--allow"), parked, hl.load_config(Path.cwd()))
    lanes_log = Path(".harness/lanes.log")
    launches = LAUNCH.findall(lanes_log.read_text()) if lanes_log.exists() else []
    with log.open("a") as fh:
        fh.write(json.dumps({"n": n, "time": time.time(), "parked": parked, "blocked": blocked, "mark": is_mark,
                             "failed": failed, "launches": launches,
                             "suggested": snap["suggested"]["row"] if snap else None,
                             "rows": [[a["row"], a["items"]] for a in snap["actions"]] if snap else []}) + "\n")
    if failed:
        print("foto simulada rota", file=sys.stderr)
        return 1
    print(json.dumps(snap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
