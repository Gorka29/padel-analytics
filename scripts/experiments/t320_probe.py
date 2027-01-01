"""Temporal (T-320), se borra antes de la cabeza final. Muestreador: `python t320_probe.py -- ORDEN…`.

Mientras corre la orden, cada 10 ms intenta leer el `environ` de los procesos del usuario nacidos después que él y
resume los que no se dejan leer. No imprime entornos ni líneas de órdenes: sólo `errno`, estado y `comm`.
"""

from __future__ import annotations

import collections
import errno
import os
import subprocess
import sys
import time
from pathlib import Path

PERIOD_S = 0.01
PF_EXITING = 0x4
PROC = Path("/proc")


def stat(entry: Path) -> tuple[str, int, int, int]:
    """`(estado, padre, indicadores, arranque)`."""
    fields = (entry / "stat").read_text().rpartition(")")[2].split()
    return fields[0], int(fields[1]), int(fields[6]), int(fields[19])


def comm(pid: int | str) -> str:
    try:
        return (PROC / str(pid) / "comm").read_text().strip()
    except OSError:
        return "?"


class Samples:
    def __init__(self, since: int):
        self.since, self.rounds = since, 0
        self.command = 0  # la orden lanzada: si termina durante `look`, es un zombi del propio muestreador
        self.seen: set = set()
        self.open: dict = {}  # (pid, arranque) -> episodio ilegible en curso
        self.closed: list = []
        self.empty: dict = {}  # (pid, arranque) -> (estado, quién)

    def close(self, key, now: float) -> None:
        episode = self.open.pop(key, None)
        if episode:
            episode["seconds"] = now - episode["first"]
            self.closed.append(episode)

    def look(self) -> None:
        self.rounds += 1
        alive = set()
        for entry in PROC.glob("[0-9]*"):
            try:
                if int(entry.name) in (os.getpid(), self.command) or entry.stat().st_uid != os.getuid():
                    continue
                _state, parent, _flags, start = stat(entry)
                if start < self.since:
                    continue
                key = (entry.name, start)
                alive.add(key)
                self.seen.add(key)
                data = (entry / "environ").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError as e:
                self.unreadable(entry, e)
                continue
            except (OSError, ValueError, IndexError) as e:
                print(f"muestra perdida: {type(e).__name__}", file=sys.stderr)
                continue
            self.close(key, time.monotonic())
            if not data:
                try:
                    state = stat(entry)[0]  # el estado después de leer
                except (OSError, ValueError, IndexError):
                    continue
                self.empty[key] = (state, f"{comm(entry.name)} <- {comm(parent)}")
        for key in [k for k in self.open if k not in alive]:
            self.close(key, time.monotonic())

    def unreadable(self, entry: Path, error: OSError) -> None:
        try:
            state, parent, flags, start = stat(entry)
        except (OSError, ValueError, IndexError):
            return
        key = (entry.name, start)
        episode = self.open.get(key)
        if episode is None:
            episode = self.open[key] = {"first": time.monotonic(), "errno": errno.errorcode.get(error.errno, "?"),
                                        "states": [], "exiting": False, "who": f"{comm(entry.name)} <- {comm(parent)}"}
        if state not in episode["states"]:
            episode["states"].append(state)
        episode["exiting"] |= bool(flags & PF_EXITING)

    def show(self) -> None:
        for key in list(self.open):
            self.close(key, time.monotonic())
        print(f"muestreador: {self.rounds} vueltas, {len(self.seen)} procesos vistos, {len(self.closed)} ilegibles")
        classes = collections.defaultdict(list)
        for e in self.closed:
            classes[(e["errno"], ">".join(e["states"]), e["exiting"])].append(e)
        for (error, states, exiting), episodes in sorted(classes.items()):
            who = collections.Counter(e["who"] for e in episodes).most_common(5)
            print(f"  {error} estado {states}{' saliendo' if exiting else ''}: {len(episodes)}, "
                  f"máximo {max(e['seconds'] for e in episodes):.3f} s; {who}")
        for name, group in (("vivos", [w for s, w in self.empty.values() if s not in "ZX"]),
                            ("zombis", [w for s, w in self.empty.values() if s in "ZX"])):
            print(f"  procesos {name} con environ vacío: {len(group)} {collections.Counter(group).most_common(5)}")


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "--":
        print("uso: t320_probe.py -- ORDEN…", file=sys.stderr)
        return 2
    samples = None
    if (PROC / "self" / "stat").exists():
        samples = Samples(stat(PROC / "self")[3])
    else:
        print("muestreador: sin /proc, NO SE MUESTREA NADA")
    proc = subprocess.Popen(argv[1:])
    if samples:
        samples.command = proc.pid
    while proc.poll() is None:
        if samples:
            samples.look()
        time.sleep(PERIOD_S)
    if samples:
        samples.show()
    print(f"muestreador: la orden salió con {proc.returncode}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
