"""Temporal (T-320), se borra antes de la cabeza final. Dos usos:

- muestreador, `python t320_probe.py -- ORDEN…`: mientras corre la orden, cada 10 ms intenta leer el `environ` de
  los procesos del usuario nacidos después que él y resume los que no se dejan leer y los que se leen vacíos;
- `python t320_probe.py exec`: lee el `environ` de un proceso marcado recién lanzado (H4).

No imprime entornos ni líneas de órdenes: sólo `errno`, estado y `comm`.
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
        self.empty: dict = {}  # (pid, arranque) -> vacío en curso de un proceso vivo
        self.emptied: list = []
        self.empty_zombies: set = set()

    def close_empty(self, key, now: float) -> None:
        episode = self.empty.pop(key, None)
        if episode:
            episode["seconds"] = now - episode["first"]
            self.emptied.append(episode)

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
                self.close_empty(key, time.monotonic())
                self.unreadable(entry, e)
                continue
            except (OSError, ValueError, IndexError) as e:
                print(f"muestra perdida: {type(e).__name__}", file=sys.stderr)
                continue
            self.close(key, time.monotonic())
            if data:
                self.close_empty(key, time.monotonic())
                continue
            try:
                state = stat(entry)[0]  # el estado después de leer
            except (OSError, ValueError, IndexError):
                continue
            if state in "ZX":
                self.close_empty(key, time.monotonic())
                self.empty_zombies.add(key)
            elif key not in self.empty:
                self.empty[key] = {"first": time.monotonic(), "who": f"{comm(entry.name)} <- {comm(parent)}"}
        for key in [k for k in self.open if k not in alive]:
            self.close(key, time.monotonic())
        for key in [k for k in self.empty if k not in alive]:
            self.close_empty(key, time.monotonic())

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
        for key in list(self.empty):
            self.close_empty(key, time.monotonic())
        who = collections.Counter(e["who"] for e in self.emptied).most_common(5)
        longest = max((e["seconds"] for e in self.emptied), default=0.0)
        print(f"  procesos vivos con environ vacío: {len(self.emptied)}, máximo {longest:.3f} s; {who}")
        print(f"  zombis con environ vacío: {len(self.empty_zombies)}")
        print(f"  de 1 s o más: {sum(e['seconds'] >= 1 for e in self.closed)} ilegibles y "
              f"{sum(e['seconds'] >= 1 for e in self.emptied)} vacíos vivos")


# --- `exec`: el entorno de un proceso recién lanzado ---------------------------------------------------------

MARK = "T320_EXEC_MARK"
LIMIT_S = 1.0
FIRST, LATER = "marca a la primera", "vacío y luego la marca"


def launch_once(number: int, listing: bool, cpu: int | None = None) -> tuple[str, float]:
    """Lanza un proceso marcado, como el test medido, y clasifica lo que se lee de su `environ`.

    Devuelve además cuánto tardó en verse la marca desde la primera lectura.
    """
    value = f"{os.getpid()}-{number}"
    want = f"{MARK}={value}".encode()
    nap = subprocess.Popen([sys.executable, "-S", "-c", "import time; time.sleep(60)"],
                           env={**os.environ, MARK: value})
    try:
        if cpu is not None and os.sched_getaffinity(nap.pid) != {cpu}:
            raise SystemExit("NO VÁLIDO: el hijo no ha quedado fijado a la CPU")
        entry = PROC / str(nap.pid)
        if listing and entry not in set(PROC.glob("[0-9]*")):
            return "no listado", 0.0
        if entry.stat().st_uid != os.getuid():
            return "otro usuario", 0.0
        data, begin = (entry / "environ").read_bytes(), time.monotonic()
        start = stat(entry)[3]
        if want in data.split(b"\0"):
            return FIRST, 0.0
        while not data:
            if time.monotonic() - begin >= LIMIT_S:
                return "vacío hasta el tope", LIMIT_S
            data = (entry / "environ").read_bytes()
            if want in data.split(b"\0"):
                waited = time.monotonic() - begin
                if nap.poll() is not None or stat(entry)[3] != start:
                    return "vacío y luego la marca de un proceso muerto o distinto", waited
                return LATER, waited
        return "no vacío sin la marca", 0.0
    except OSError as e:
        return f"errno {errno.errorcode.get(e.errno, '?')}", 0.0
    finally:
        nap.kill()
        nap.wait()


def exec_mode(name: str, launches: int, cpu: int | None) -> tuple[int, int, int]:
    """Devuelve `(hechos, vacío y luego la marca, de otra clase)`."""
    seen, longest = collections.Counter(), 0.0
    for number in range(launches):
        outcome, waited = launch_once(number, listing=cpu is None, cpu=cpu)
        seen[outcome] += 1
        longest = max(longest, waited if outcome == LATER else 0.0)
    print(f"exec {name}: {sum(seen.values())} lanzamientos; {FIRST}: {seen[FIRST]}; "
          f"{LATER}: {seen[LATER]} (máximo {longest * 1000:.1f} ms)")
    for outcome, times in sorted(seen.items()):
        if outcome not in (FIRST, LATER):
            print(f"  {outcome}: {times}")
    return sum(seen.values()), seen[LATER], sum(seen.values()) - seen[FIRST] - seen[LATER]


def run_exec(launches: int) -> int:
    if not (PROC / "self" / "environ").exists():
        print("exec: sin /proc, NO SE EJECUTA NADA")
        return 1
    free = exec_mode("libre", launches, None)
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed)
    try:
        os.sched_setaffinity(0, {cpu})  # el hijo la hereda
        pinned = exec_mode("una CPU", launches, cpu)
    finally:
        os.sched_setaffinity(0, allowed)
    done, later, other = (a + b for a, b in zip(free, pinned, strict=True))
    print(f"exec total: {done} lanzamientos; {LATER}: {later}; de otra clase: {other}", flush=True)
    if done != 2 * launches or not launches:
        print("NO VÁLIDO: faltan lanzamientos")
        return 1
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["exec"]:
        return run_exec(int(argv[1]) if argv[1:] else 5000)
    if len(argv) < 2 or argv[0] != "--":
        print("uso: t320_probe.py -- ORDEN… | exec [LANZAMIENTOS]", file=sys.stderr)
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
