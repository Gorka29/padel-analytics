"""Temporal (T-320), se borra antes de la cabeza final. Dos usos:

- muestreador, `python t320_probe.py -- ORDEN…`: mientras corre la orden, cada 10 ms intenta leer el `environ` de
  los procesos del usuario nacidos después que él y resume los que no se dejan leer y los que se leen vacíos;
- `python t320_probe.py exec [N]`: lee el `environ` de procesos marcados recién lanzados, en cuatro modos (N, 2N,
  2N y N lanzamientos), y sale con 1 si no se cumplen SC20, SC21 o SC22 o faltan lanzamientos.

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

MARK, VALUE = "T320_EXEC_MARK", "medida"  # el mismo valor para el padre marcado y sus hijos, como en una medida
CHILD = "T320_CHILD"  # distingue el entorno del hijo del de su padre
LIMIT_S = 1.0
EXPECTED = {"padre", "vacío", "completo"}  # cualquier otra cosa en una secuencia es un resultado que no se esperaba


def classify(data: bytes, child: bytes, parent: bytes) -> str:
    """Qué es una lectura, comparando bytes: el contenido no sale de aquí."""
    if not data:
        return "vacío"
    if data == child:
        return "completo"
    if data == parent:
        return "padre"
    if child.startswith(data) or parent.startswith(data):
        return "trozo"
    return "otro"


class Tally:
    """Lo visto en un modo: secuencias de lecturas, su tiempo máximo y las lecturas no vacías sin la marca."""

    def __init__(self, name: str):
        self.name, self.unmarked = name, 0
        self.sequences: collections.Counter = collections.Counter()
        self.longest: dict = {}
        self.sizes: dict = collections.defaultdict(set)  # sólo de `trozo` y `otro`

    def add(self, sequence: list[str], seconds: float) -> None:
        key = tuple(sequence)
        self.sequences[key] += 1
        self.longest[key] = max(seconds, self.longest.get(key, 0.0))

    def show(self) -> None:
        print(f"exec {self.name}: {sum(self.sequences.values())} lanzamientos; "
              f"lecturas no vacías sin la marca: {self.unmarked}")
        for key, times in sorted(self.sequences.items()):
            print(f"  {' > '.join(key)}: {times} (máximo {self.longest[key] * 1000:.1f} ms)")
        for kind, sizes in sorted(self.sizes.items()):
            print(f"  tamaños de «{kind}»: {sorted(sizes)[:20]} ({len(sizes)} distintos)")
        sys.stdout.flush()


def launch_once(tally: Tally, number: int, parent: bytes, listing: bool = False, cpu: int | None = None,
                ready: bool = False) -> None:
    """Lanza un proceso marcado, como el test medido, y apunta la secuencia de lo que se lee de su `environ`.

    Relee sin pausa hasta ver su entorno completo, como mucho `LIMIT_S`. Con `ready`, antes de la primera lectura
    espera a que el hijo diga que está en marcha.
    """
    env = {CHILD: str(number), **os.environ, MARK: VALUE}
    child = b"".join(os.fsencode(k) + b"=" + os.fsencode(v) + b"\0" for k, v in env.items())
    want = f"{MARK}={VALUE}".encode()
    code = "import time; time.sleep(60)"
    if ready:
        code = "import time; print('ya', flush=True); time.sleep(60)"
    nap = subprocess.Popen([sys.executable, "-S", "-c", code], env=env, stdout=subprocess.PIPE if ready else None)
    sequence: list[str] = []
    begin = time.monotonic()
    try:
        if cpu is not None and os.sched_getaffinity(nap.pid) != {cpu}:
            raise SystemExit("NO VÁLIDO: el hijo no ha quedado fijado a la CPU")
        if ready and nap.stdout.readline() != b"ya\n":
            sequence.append("no ha avisado")
            return
        entry = PROC / str(nap.pid)
        if listing and entry not in set(PROC.glob("[0-9]*")):
            sequence.append("no listado")
            return
        if entry.stat().st_uid != os.getuid():
            sequence.append("otro usuario")
            return
        begin, start = time.monotonic(), None
        while True:
            data = (entry / "environ").read_bytes()
            if start is None:
                start = stat(entry)[3]
            kind = classify(data, child, parent)
            if data and want not in data.split(b"\0"):
                tally.unmarked += 1
            if kind in ("trozo", "otro"):
                tally.sizes[kind].add(len(data))
            if sequence[-1:] != [kind]:
                sequence.append(kind)
            if kind == "completo":
                break
            if time.monotonic() - begin >= LIMIT_S:
                sequence.append("tope")
                break
        if nap.poll() is not None or stat(entry)[3] != start:
            sequence.append("muerto o distinto")
    except OSError as e:
        sequence.append(f"errno {errno.errorcode.get(e.errno, '?')}")
    finally:
        if sequence:
            tally.add(sequence, time.monotonic() - begin)
        nap.kill()
        nap.wait()
        if nap.stdout:
            nap.stdout.close()


def exec_mode(name: str, launches: int, parent: bytes, **how) -> Tally:
    tally = Tally(name)
    for number in range(launches):
        launch_once(tally, number, parent, **how)
    tally.show()
    return tally


def on_one_cpu(name: str, launches: int, parent: bytes, **how) -> Tally:
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed)
    try:
        os.sched_setaffinity(0, {cpu})  # el hijo la hereda
        return exec_mode(name, launches, parent, cpu=cpu, **how)
    finally:
        os.sched_setaffinity(0, allowed)


# --- `exec`: los umbrales del diseño -------------------------------------------------------------------------


def unexpected(tally: Tally) -> int:
    """Lanzamientos que no acaban en `completo` o que ven algo fuera de `EXPECTED`."""
    return sum(n for s, n in tally.sequences.items() if s[-1] != "completo" or not set(s) <= EXPECTED)


def saw_parent(*tallies: Tally) -> int:
    return sum(n for t in tallies for s, n in t.sequences.items() if "padre" in s)


def not_only_complete(tally: Tally) -> int:
    return sum(n for s, n in tally.sequences.items() if s != ("completo",))


def missing(tally: Tally, launches: int) -> list[str]:
    done = sum(tally.sequences.values())
    if done == launches and launches:
        return []
    return [f"NO VÁLIDO: faltan lanzamientos en «{tally.name}»: {done} de {launches}"]


def sc20(free: Tally, pinned: Tally) -> list[str]:
    why = [f"ROJO SC20: {unexpected(t)} secuencias inesperadas en «{t.name}»" for t in (free, pinned)
           if unexpected(t)]
    if not saw_parent(free, pinned):
        why.append("ROJO SC20: ninguna secuencia con «padre»: el hueco no se ha observado")
    return why


def sc21(inherited: Tally) -> list[str]:
    why = []
    if inherited.unmarked:
        why.append(f"ROJO SC21: {inherited.unmarked} lecturas no vacías sin la marca")
    if unexpected(inherited):
        why.append(f"ROJO SC21: {unexpected(inherited)} secuencias inesperadas")
    if not saw_parent(inherited):
        why.append("ROJO SC21: ninguna secuencia con «padre»: el hueco no se ha observado")
    return why


def sc22(ready: Tally, pinned: Tally) -> list[str]:
    why = []
    if not_only_complete(ready):
        why.append(f"ROJO SC22: {not_only_complete(ready)} secuencias que no son sólo «completo» en «{ready.name}»")
    if not not_only_complete(pinned):
        why.append(f"ROJO SC22: sin control: en «{pinned.name}» todas son sólo «completo»")
    return why


def verdict(why: list[str], passed: str) -> int:
    for line in why:
        print(f"::error::{line}")
    if not why:
        print(passed)
    sys.stdout.flush()
    return 1 if why else 0


def parent_environ(marked: bool) -> bytes | None:
    """El entorno con el que arrancó el sondeo, sólo si lleva la marca cuando toca."""
    try:
        parent = (PROC / "self" / "environ").read_bytes()
    except OSError:
        print("exec: sin /proc, NO SE EJECUTA NADA")
        return None
    if (f"{MARK}={VALUE}".encode() in parent.split(b"\0")) != marked:
        print(f"::error::NO VÁLIDO: el sondeo tenía que arrancar {'con' if marked else 'sin'} la marca")
        return None
    return parent


def run_inherited(launches: int) -> int:
    """El padre lleva la marca, como en una medida: el sondeo se vuelve a ejecutar con ella, como `_mark_self`."""
    if os.environ.get(MARK) != VALUE:
        os.execve(sys.executable, sys.orig_argv, {**os.environ, MARK: VALUE})
    parent = parent_environ(marked=True)
    if parent is None:
        return 1
    inherited = on_one_cpu("heredada, una CPU", 2 * launches, parent)
    return verdict(missing(inherited, 2 * launches) + sc21(inherited), "exec: se cumple SC21")


def run_exec(launches: int) -> int:
    parent = parent_environ(marked=False)
    if parent is None:
        return 1
    free = exec_mode("sin marcar, libre", launches, parent, listing=True)
    pinned = on_one_cpu("sin marcar, una CPU", 2 * launches, parent)
    code = subprocess.run([sys.executable, __file__, "exec-heredada", str(launches)], check=False).returncode
    ready = on_one_cpu("en marcha, una CPU", launches, parent, ready=True)
    why = missing(free, launches) + missing(pinned, 2 * launches) + missing(ready, launches)
    why += sc20(free, pinned) + sc22(ready, pinned)
    if code:
        why.append(f"ROJO SC21: el modo «heredada» salió con {code}")
    return verdict(why, "exec: se cumplen SC20, SC21 y SC22")


def main(argv: list[str]) -> int:
    if argv[:1] == ["exec"]:
        return run_exec(int(argv[1]) if argv[1:] else 5000)
    if argv[:1] == ["exec-heredada"]:
        return run_inherited(int(argv[1]))
    if len(argv) < 2 or argv[0] != "--":
        print("uso: t320_probe.py -- ORDEN… | exec [N]", file=sys.stderr)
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
