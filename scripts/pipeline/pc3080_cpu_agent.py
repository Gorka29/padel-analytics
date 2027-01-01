"""Agente de las medidas largas de CPU en el Linux del PC (T-319, ADR-050). Sólo stdlib, Python >= 3.11.

No importa `padel`. Reutiliza de `pc3080_agent.py` (que viaja a su lado) los cerrojos y la copia exacta del código.
Acciones (`python pc3080_cpu_agent.py ACCIÓN job.json`), con `job.json` en la carpeta de la ejecución:

  launch     en Windows, desde `ssh`: arranca el supervisor desacoplado y espera a saber si la medida arrancó.
  supervise  en Windows: dueño de `agent.lock`, `run.lock`, el reloj y `result.json`.
  status     en Windows (`status NONCE`): en qué quedó la ejecución de su carpeta.
  diag       en Windows (`diag RUN_ID NONCE`): sólo lectura de lo que dejó una ejecución hermana.
  linux en el Linux, bajo `wsl.exe`: versiones, copia del código y medida. Habla en líneas JSON y vive mientras
         su entrada estándar siga abierta.
  sweep  en el Linux: mata lo que quede de la medida y dice cuántos procesos siguen vivos.
  count  en el Linux (`count RUN_ID`): cuántos procesos de esa medida hay; sólo lectura, para `diag`.
"""

from __future__ import annotations

import errno
import getpass
import hashlib
import json
import os
import platform
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pc3080_agent as pa

SCRIPT = "scripts/experiments/sides_eval.py"
MAX_SEED = 19
LIBS = ("numpy", "scipy", "numba", "llvmlite")
OUTPUTS = ("stdout.txt", "stderr.txt")
RUN_VAR, BASE_VAR = "PADEL_CPU_RUN", "PADEL_CPU_BASE"
POLL_S, CUT_GRACE_S = 0.5, 5.0
START_TIMEOUT_S = 300.0  # lo que el lanzador espera a saber si arrancó
PROC = Path("/proc")
# El nombre de usuario de Windows puede llevar espacios: se coge todo lo que puede formar parte de un nombre.
WIN_NAME = r'[^\\/:*?"<>|\r\n]+'
HOMES = (rf"/mnt/[a-z]/Users/{WIN_NAME}", rf"[A-Za-z]:[\\/]+Users[\\/]+{WIN_NAME}")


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


# --- versiones y rutas ------------------------------------------------------------------------------------


def versions() -> dict:
    """Python y las librerías del cálculo, sin importarlas; None si no está instalada."""
    import importlib.metadata  # aquí: cuesta unos 35 ms y casi ninguna acción del agente lo necesita

    found = {"python": platform.python_version()}
    for name in LIBS:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def version_diff(mac: dict, here: dict) -> list[str]:
    return [f"{k}: Mac {mac.get(k) or 'ausente'}, PC {here.get(k) or 'ausente'}"
            for k in ("python", *LIBS) if mac.get(k) != here.get(k)]


def to_wsl(path) -> str:
    """`C:\\x\\y` -> `/mnt/c/x/y`; una ruta de POSIX se queda igual."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", str(path))
    if not m:
        return str(path)
    rest = m[2].replace("\\", "/")
    return f"/mnt/{m[1].lower()}/{rest}"


# --- privacidad -------------------------------------------------------------------------------------------


def private_rules(run: Path, base_dir: str) -> list[tuple[re.Pattern, bytes]]:
    """Lo que no puede salir del PC: carpeta personal, rutas de la ejecución, usuario y nombre del equipo."""
    home = str(Path.home())
    base = to_wsl(base_dir)
    paths = {home: b"<HOME>", os.path.realpath(home): b"<HOME>", str(run): b"<PC_RUN>",
             os.path.realpath(run): b"<PC_RUN>", base: b"<PC_DIR>", os.path.realpath(base): b"<PC_DIR>"}
    rules = [(re.compile(re.escape(p.encode())), label)
             for p, label in sorted(paths.items(), key=lambda kv: -len(kv[0])) if len(p) > 3]
    rules += [(re.compile(rx.encode(), re.IGNORECASE), b"<PC_HOME>") for rx in HOMES]
    host = socket.gethostname()
    words = {getpass.getuser(): b"<PC_USER>", host: b"<PC_NAME>", host.split(".")[0]: b"<PC_NAME>"}
    edge = rb"[A-Za-z0-9_\x80-\xff-]"
    for word, label in sorted(words.items(), key=lambda kv: -len(kv[0])):
        if len(word) > 1:
            rx = rb"(?<!" + edge + rb")" + re.escape(word.encode()) + rb"(?!" + edge + rb")"
            rules.append((re.compile(rx), label))
    return rules


def redact(data: bytes, rules) -> tuple[bytes, int]:
    total = 0
    for rx, label in rules:
        data, n = rx.subn(lambda _m, to=label: to, data)
        total += n
    return data, total


def seal_outputs(run: Path, rules) -> dict:
    """`raw/` (se queda en el PC) -> `out/` sin datos privados, con tamaño y SHA-256 de lo que viaja."""
    (run / "out").mkdir(exist_ok=True)
    meta = {}
    for name in OUTPUTS:
        data, n = redact((run / "raw" / name).read_bytes(), rules)
        (run / "out" / name).write_bytes(data)
        meta[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "redactions": n}
    return meta


# --- procesos (en el Linux) -------------------------------------------------------------------------------


def _marked(var: str, value: str) -> list[int]:
    """Procesos con `var=value` en su entorno (sólo donde hay `/proc`)."""
    want = f"{var}={value}".encode()
    found = []
    for entry in PROC.glob("[0-9]*"):
        try:
            if int(entry.name) != os.getpid() and want in (entry / "environ").read_bytes().split(b"\0"):
                found.append(int(entry.name))
        except OSError:
            pass
    return found


def _signal_group(pgid: int, sig: int) -> bool:
    """True si el grupo existía."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):  # macOS da EPERM si sólo quedan zombis
        return False
    return True


def _pgid_of(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def kill_marked(var: str, value: str, pgid: int = 0, wait_s: float = 3.0) -> int:
    """Mata lo marcado y su grupo; devuelve cuántos procesos siguen vivos.

    El número de grupo sale de un fichero y el sistema los reutiliza: con `/proc`, el grupo sólo se mata si dentro hay
    algún proceso marcado. Sin `/proc` (macOS) no se puede comprobar.
    """
    end = time.monotonic() + wait_s
    owned = not PROC.is_dir()
    while True:
        marked = _marked(var, value)
        owned = owned or any(_pgid_of(pid) == pgid for pid in marked)  # antes de matarlos
        for pid in marked:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        group = owned and pgid > 1 and _signal_group(pgid, signal.SIGKILL)
        if not marked and not group:
            return 0
        if time.monotonic() >= end:
            return len(marked) or 1
        time.sleep(0.05)


def sweep(run: Path, run_id: str) -> int:
    try:
        pgid = int((run / "pgid").read_text())
    except (OSError, ValueError):
        pgid = 0
    left = kill_marked(RUN_VAR, run_id, pgid)
    # el ayudante de una medida cortada no llega a borrar su bytecode
    shutil.rmtree(Path.home() / ".padel-cpu" / "pycache" / run_id, ignore_errors=True)
    return left


class Uncountable(Exception):
    """No se puede saber cuántos hay. El texto es el motivo, con palabras fijas: sin rutas ni nombres privados."""


# nombres del sistema que se pueden decir; cualquier otro proceso es «otro»
SYSTEM_NAMES = ("(sd-pam)", "systemd", "init", "dbus-daemon", "ssh-agent", "gpg-agent")


def _stat_fields(entry: Path) -> list[str]:
    """Los campos de `stat` desde el 3 (el estado). Se deja leer aunque el entorno no."""
    _, closed, fields = (entry / "stat").read_text().rpartition(")")  # el nombre puede llevar espacios y paréntesis
    if not closed:
        raise ValueError("stat")
    return fields.split()


def _starttime(entry: Path) -> int:
    """Tics desde el arranque del núcleo (campo 22 de `stat`)."""
    return int(_stat_fields(entry)[19])


def _boot() -> dict:
    """Identifica el arranque del Linux: `boot_id` del núcleo y el proceso 1, por si sólo se reinicia la distribución."""
    boot = (PROC / "sys" / "kernel" / "random" / "boot_id").read_text().strip()
    return {"boot_id": boot, "init": _starttime(PROC / "1")}


def _note_linux(run: Path) -> None:
    """Referencia para `count`. Si no se puede escribir, la medida sigue, pero no se podrá contar."""
    try:
        _write_json(run / "linux.json", {**_boot(), "helper": _starttime(PROC / str(os.getpid()))})
    except (OSError, ValueError, IndexError):
        pass


def _helper_start(run: Path) -> int:
    """El `starttime` del ayudante de `run`, sólo si el Linux sigue siendo el mismo que entonces."""
    note = _read_json(run / "linux.json") or {}
    boot = note.get("boot_id")
    if not (isinstance(boot, str) and boot and all(type(note.get(k)) is int for k in ("init", "helper"))):
        raise Uncountable("falta linux.json de la ejecución o no se puede leer")
    try:
        now = _boot()
    except (OSError, ValueError, IndexError):
        raise Uncountable("no se puede leer el arranque del Linux") from None
    if (now["boot_id"], now["init"]) != (boot, note["init"]):
        raise Uncountable("el Linux se reinició desde la medida")
    return note["helper"]


def _may_be_of_the_measure(entry: Path, helper: int) -> tuple[bool, int | None]:
    """Un proceso ilegible sólo se ignora si es anterior al ayudante: la medida entera es él o desciende de él.

    Devuelve además su arranque, o None si no se pudo leer.
    """
    try:
        started = _starttime(entry)
    except (FileNotFoundError, ProcessLookupError):  # ya no existe
        return False, None
    except (OSError, ValueError, IndexError):
        return True, None
    return started >= helper, started


PF_EXITING = 0x4  # indicador del núcleo (campo 9 de `stat`): el proceso está saliendo
DETAILED = 2  # con más, el mensaje no cabe en los 300 caracteres de `_wsl_noise`


def _now(entry: Path, started: int | None) -> str:
    """Qué es del proceso ilegible al escribir el mensaje."""
    try:
        fields = _stat_fields(entry)
        if started is not None and int(fields[19]) != started:  # el número lo tiene ya otro proceso
            return "ya no existe"
        state, exiting = fields[0], int(fields[6]) & PF_EXITING
    except (FileNotFoundError, ProcessLookupError):
        return "ya no existe"
    except (OSError, ValueError, IndexError):
        return "no se pudo releer"
    return f"sigue: estado {state[:1]}" + (" saliendo" if exiting else "")


def _unreadable(denied: list[tuple[Path, str, int | None]], helper: int) -> str:
    """Motivo con palabras fijas: sin números de proceso, rutas, entornos ni nombres fuera de `SYSTEM_NAMES`."""
    names, details = set(), []
    for entry, error, started in denied:
        try:
            name = (entry / "comm").read_text().strip()
        except OSError:
            name = ""
        names.add(name if name in SYSTEM_NAMES else "otro")
        if len(details) < DETAILED:
            if started is None:
                since = "arranque desconocido"
            elif started == helper:
                since = "arrancó en el mismo tic"
            else:
                since = f"arrancó {started - helper} tics después"
            details.append(f"{error}, {since}, {_now(entry, started)}")
    if len(denied) > DETAILED:
        details.append(f"y {len(denied) - DETAILED} más")
    return (f"entornos ilegibles de procesos no anteriores al ayudante: {len(denied)} "
            f"(nombres: {', '.join(sorted(names))}; {'; '.join(details)})")


REREADS, REREAD_S = 20, 0.1  # 21 pasadas como mucho y 2 s de espera, dentro de `COUNT_TIMEOUT_S`


def _scan(entries, want: bytes, helper: int) -> tuple[int, list[tuple[Path, str, int | None]]]:
    """Cuántos de `entries` llevan la marca, y los propios que no se dejan leer y pueden ser de la medida.

    Un entorno vacío no es una lectura válida (puede estar a medio `exec`): cuenta como ilegible.
    """
    found, later = 0, []
    for entry in entries:
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            data = (entry / "environ").read_bytes()
        except (FileNotFoundError, ProcessLookupError):  # desapareció durante la lectura
            continue
        except OSError as e:  # nunca `str(e)`: lleva la ruta
            why = errno.errorcode.get(e.errno, "error sin errno")
        else:
            if data:
                found += want in data.split(b"\0")
                continue
            why = "vacío"
        may, started = _may_be_of_the_measure(entry, helper)
        if may:
            later.append((entry, why, started))
    return found, later


def count_processes(run: Path) -> int:
    """Segunda consulta, sólo lectura (no envía señales): procesos del usuario marcados con la ejecución `run`.

    A diferencia de `_marked`, un proceso propio que no se deja leer (o cuyo entorno se lee vacío) y puede ser de la
    medida es un error: no puede contar como ausente. Si una pasada encuentra alguno, se repite entera (listar y
    leer), un número fijo de veces: sólo vale el número de una pasada sin ilegibles, y sin ninguna es un error. No se
    releen sólo los ilegibles porque el que desaparece puede haber dejado hijos que no estaban en la lista.

    Cuenta los procesos que llevan la marca en el momento de leerlos. Uno lanzado por un proceso sin la marca puede no
    verse hasta que termina su `exec`. En una medida no ocurre: la referencia se escribe con el ayudante ya marcado, y
    todo desciende de él.
    """
    if not PROC.is_dir():
        raise Uncountable("no hay /proc")
    helper = _helper_start(run)
    want = f"{RUN_VAR}={run.name}".encode()
    for attempt in range(REREADS + 1):
        if attempt:
            time.sleep(REREAD_S)
        entries = list(PROC.glob("[0-9]*"))  # desde cero: de la pasada anterior no se arrastra nada
        if str(os.getpid()) not in {e.name for e in entries}:  # vacío o sin poder listarse: un 0 no diría nada
            raise Uncountable("/proc no lista el propio proceso")
        found, denied = _scan(entries, want, helper)
        if not denied:
            return found
    raise Uncountable(_unreadable(denied, helper))


# --- ayudante de Linux ------------------------------------------------------------------------------------


class _Helper:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.closed = False

    def watch(self) -> None:
        """Fin de la entrada (lo corta el supervisor, o ha muerto): mata la medida y sale."""
        try:
            while os.read(0, 4096):
                pass
        except OSError:
            pass
        with self.lock:
            self.closed = True
            if self.proc is not None:
                _signal_group(self.proc.pid, signal.SIGKILL)
        os._exit(1)

    @staticmethod
    def say(event: str, **data) -> None:
        try:
            print(json.dumps({"event": event, **data}), flush=True)
        except OSError:
            pass  # el supervisor ya no escucha


def _measure_env(repo: Path, pycache: Path, run_id: str, base: Path) -> dict:
    keep = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
    return {**keep, "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(repo / "src"),
            "PYTHONPYCACHEPREFIX": str(pycache), RUN_VAR: run_id, BASE_VAR: str(base)}


def _check_import(repo: Path, env: dict) -> None:
    p = subprocess.run([sys.executable, "-c", "import padel; print(padel.__file__)"], cwd=repo, env=env,
                       capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
    if p.returncode != 0 or not Path(p.stdout.strip()).resolve().is_relative_to((repo / "src").resolve()):
        raise pa.Prepare("`import padel` no carga la copia sincronizada")


def _sync(sync: dict) -> Path:
    repo = pa.sync_repo(sync)
    pa._git(sync, repo, "clean", "-ffdqx")
    return repo


def _linux(job: dict, run: Path, helper: _Helper, rules) -> None:
    run_id = job["run_id"]
    base = Path.home() / ".padel-cpu"
    base.mkdir(exist_ok=True)
    kill_marked(BASE_VAR, str(base))  # restos de medidas anteriores: con el cerrojo no hay otra legítima
    shutil.rmtree(base / "pycache", ignore_errors=True)  # de medidas que no llegaron a terminar
    diff = version_diff(job["versions"], versions())
    if diff:
        helper.say("versions", diff=diff)
        return
    sync = {"base_dir": str(base), "run_dir": str(run), "sha": job["sha"]}
    try:
        repo = _sync(sync)
    except pa.Prepare:
        # Un git muerto a medias o un apagón dejan `index.lock` u objetos rotos. La copia es sólo nuestra y el
        # supervisor tiene `agent.lock`: se rehace entera, una vez.
        shutil.rmtree(base / "repo", ignore_errors=True)
        repo = _sync(sync)
    sha = pa._git(sync, repo, "rev-parse", "HEAD")
    pycache = base / "pycache" / run_id
    env = _measure_env(repo, pycache, run_id, base)
    _check_import(repo, env)
    (run / "raw").mkdir(exist_ok=True)
    with open(run / "raw" / "stdout.txt", "wb") as out, open(run / "raw" / "stderr.txt", "wb") as err:
        with helper.lock:
            if helper.closed:
                return
            helper.proc = subprocess.Popen([sys.executable, *job["cmd"]], cwd=repo, env=env,
                                           stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                           start_new_session=True)
            (run / "pgid").write_text(str(helper.proc.pid))
        helper.say("started", sha=sha)
        rc = helper.proc.wait()
    after = pa._git(sync, repo, "rev-parse", "HEAD")
    changed = after != sha or bool(pa._git(sync, repo, "status", "--porcelain", "--untracked-files=all"))
    shutil.rmtree(pycache, ignore_errors=True)
    helper.say("finished", rc=rc, sha=after, changed=changed, versions=versions(),
               outputs=seal_outputs(run, rules))


def _mark_self(run_id: str) -> None:
    """`sweep` mira el entorno con el que arrancó cada proceso, que `os.environ` no cambia: el ayudante se vuelve a
    ejecutar con sus marcas (mismo proceso y mismas tuberías). Los heredan git y la medida."""
    marks = {RUN_VAR: run_id, BASE_VAR: str(Path.home() / ".padel-cpu")}
    if any(os.environ.get(k) != v for k, v in marks.items()):
        os.execve(sys.executable, sys.orig_argv, {**os.environ, **marks})


def linux(jobf: Path) -> int:
    run = jobf.parent
    job = json.loads(jobf.read_text(encoding="utf-8"))
    _mark_self(job["run_id"])
    _note_linux(run)  # antes de lanzar ningún proceso
    helper = _Helper()
    threading.Thread(target=helper.watch, daemon=True).start()
    rules = private_rules(run, job["base_dir"])
    try:
        _linux(job, run, helper, rules)
    except Exception as e:  # noqa: BLE001 - todo fallo llega al supervisor como mensaje, sin datos privados
        text = str(e) if isinstance(e, pa.Prepare) else f"{type(e).__name__}: {e}"
        helper.say("error", reason=redact(text.encode(), rules)[0].decode(errors="replace")[:600])
    return 0


# --- supervisor (en el Windows del PC) --------------------------------------------------------------------


def check_job(job: dict) -> None:
    check_measure(job.get("cmd"))
    limit = job.get("limit_s")
    if type(limit) is not int or limit < 1:
        raise Reject("falta la duración máxima: limit_s tiene que ser un entero >= 1")


def _read_json(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _write_json(path: Path, doc: dict) -> None:
    """Entero o nada: temporal, `fsync` y cambio de nombre."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _wsl_noise(data: bytes, run: Path, base_dir: str) -> str:
    """Lo que no es un mensaje del ayudante (`wsl.exe` escribe en UTF-16), sin datos privados y recortado."""
    enc = "utf-16-le" if b"\x00" in data else "utf-8"
    text = data.decode(enc, errors="replace").strip()
    paths = {str(run): "<PC_RUN>", to_wsl(run): "<PC_RUN>", base_dir: "<PC_DIR>", to_wsl(base_dir): "<PC_DIR>"}
    for path, label in sorted(paths.items(), key=lambda kv: -len(kv[0])):
        if len(path) > 3:  # con cualquier separador, también doblado como en un `repr`
            rx = r"[\\/]+".join(map(re.escape, re.split(r"[\\/]+", path)))
            text = re.sub(rx, lambda _m, to=label: to, text, flags=re.IGNORECASE)
    text = redact(text.encode(), private_rules(run, base_dir))[0].decode(errors="replace")
    text = re.sub(r"/(home|Users)/[^/\s\"']+", "<HOME>", text)
    return text[-300:]


def _flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _wsl_argv(job: dict, action: str, jobf: Path) -> list[str]:
    return ["wsl.exe", "--cd", "~", "--exec", job["wsl_python"], to_wsl(Path(__file__).resolve()), action,
            to_wsl(jobf)]


def _cut(proc: subprocess.Popen, grace: float = CUT_GRACE_S) -> None:
    """Cierra la entrada del ayudante (él mata la medida); si no sale a tiempo, mata `wsl.exe`."""
    try:
        proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _remote_sweep(job: dict, jobf: Path) -> int | None:
    """Procesos de la medida que siguen vivos; None si no se pudo comprobar."""
    try:
        p = subprocess.run(_wsl_argv(job, "sweep", jobf), stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=60, check=False, creationflags=_flags())
        return int(json.loads(p.stdout.decode().strip().splitlines()[-1])["leftover"])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError, TypeError):
        return None


COUNT_TIMEOUT_S = 30.0


def _remote_count(job: dict, run: Path) -> tuple[int | None, str | None]:
    """`(cuántos, None)` según `count` en el Linux, o `(None, motivo)` si no se puede fiar (nunca 0 por defecto)."""
    try:
        argv = _wsl_argv(job, "count", run)
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=COUNT_TIMEOUT_S,
                           check=False, creationflags=_flags())
    except subprocess.TimeoutExpired:
        return None, f"venció el plazo de {COUNT_TIMEOUT_S:g} s de wsl.exe"
    except (OSError, subprocess.SubprocessError, KeyError, TypeError) as e:
        return None, f"wsl.exe no se pudo ejecutar ({type(e).__name__})"
    if p.returncode != 0:
        said = _wsl_noise(p.stderr or p.stdout, run, str(job.get("base_dir", "")))
        return None, f"código {p.returncode} de wsl.exe" + (f": {said.strip()}" if said.strip() else "")
    try:
        found = json.loads(p.stdout.decode().strip())
    except ValueError:
        found = None
    if type(found) is int and found >= 0:
        return found, None
    return None, "la respuesta no es un entero >= 0"


def _pump(stream, events: queue.Queue, noise: list[bytes]) -> None:
    for line in stream:
        try:
            doc = json.loads(line)
        except ValueError:
            doc = None
        if isinstance(doc, dict) and "event" in doc:
            events.put(doc)
        else:
            noise.append(line)
    events.put(None)


def _trace(run: Path, mark: str, **data) -> None:
    """Un hito por línea, al momento. Si no se puede escribir, la medida sigue."""
    try:
        with open(run / "trace.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"m": mark, "at": time.time(), **data}) + "\n")
    except OSError:
        pass


def _touch(path: Path) -> None:
    try:
        path.touch()
    except OSError:
        pass


# --- el *job* de Windows en el que está el supervisor ------------------------------------------------------


def _job_limits_type():
    """`JOBOBJECT_EXTENDED_LIMIT_INFORMATION`."""
    import ctypes as c

    class Basic(c.Structure):
        _fields_ = [("PerProcessUserTimeLimit", c.c_int64), ("PerJobUserTimeLimit", c.c_int64),
                    ("LimitFlags", c.c_uint32), ("MinimumWorkingSetSize", c.c_size_t),
                    ("MaximumWorkingSetSize", c.c_size_t), ("ActiveProcessLimit", c.c_uint32),
                    ("Affinity", c.c_size_t), ("PriorityClass", c.c_uint32), ("SchedulingClass", c.c_uint32)]

    class Extended(c.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", c.c_uint64 * 6), ("ProcessMemoryLimit", c.c_size_t),
                    ("JobMemoryLimit", c.c_size_t), ("PeakProcessMemoryUsed", c.c_size_t),
                    ("PeakJobMemoryUsed", c.c_size_t)]

    return Extended


def job_info() -> dict:
    """Si este proceso está en un *job* y los indicadores del más interno (Windows no enseña los demás)."""
    if sys.platform != "win32":
        return {"in_job": None}
    try:
        import ctypes as c
        from ctypes import wintypes as w

        k32 = c.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = w.HANDLE
        k32.IsProcessInJob.argtypes = [w.HANDLE, w.HANDLE, c.POINTER(w.BOOL)]
        k32.QueryInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p]
        inside = w.BOOL()
        if not k32.IsProcessInJob(k32.GetCurrentProcess(), None, c.byref(inside)):
            return {"in_job": None}
        if not inside.value:
            return {"in_job": False}
        limits = _job_limits_type()()
        if not k32.QueryInformationJobObject(None, 9, c.byref(limits), c.sizeof(limits), None):
            return {"in_job": True}
        flags = limits.Basic.LimitFlags
        return {"in_job": True, "kill_on_close": bool(flags & 0x2000), "breakaway_ok": bool(flags & 0x0800),
                "silent_breakaway_ok": bool(flags & 0x1000)}
    except (OSError, AttributeError, ValueError):
        return {"in_job": None}


CREATE_NEW_PROCESS_GROUP, CREATE_BREAKAWAY_FROM_JOB, CREATE_NO_WINDOW = 0x200, 0x01000000, 0x08000000


def spawn_supervisor(jobf: Path, log, platform_name: str = sys.platform, popen=subprocess.Popen):
    """Arranca el supervisor desacoplado. Las salidas, a `DEVNULL` o a fichero: si heredara las de `ssh`, éste no
    terminaría. En Windows, con el Python base (el del venv es un lanzador que mete al real en un *job* suyo) y fuera
    del *job* de la sesión; si Windows no deja salir, un solo segundo intento sin pedirlo."""
    win = platform_name == "win32"
    python = os.path.join(sys.base_prefix, "python.exe") if win else sys.executable
    argv = [python, str(Path(__file__).resolve()), "supervise", str(jobf)]
    kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": log, "close_fds": True}
    if not win:
        return popen([*argv, "popen"], start_new_session=True, **kw)
    flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    try:
        return popen([*argv, "popen-breakaway"], creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **kw)
    except PermissionError:  # acceso denegado: el *job* no permite salir
        return popen([*argv, "popen"], creationflags=flags, **kw)


def _drive(job: dict, jobf: Path) -> dict:
    """Lleva el reloj y al ayudante hasta el final; devuelve lo que irá a `result.json`."""
    run = jobf.parent
    limit = job["limit_s"]
    begin = time.monotonic()
    started, final, cut = None, None, False
    events: queue.Queue = queue.Queue()
    noise: list[bytes] = []
    with open(run / "wsl.err", "wb") as err:
        try:
            proc = subprocess.Popen(_wsl_argv(job, "linux", jobf), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=err, creationflags=_flags())
        except OSError:
            return {"state": "prepare", "reason": "no se pudo ejecutar wsl.exe", "limit_s": limit}
        threading.Thread(target=_pump, args=(proc.stdout, events, noise), daemon=True).start()
        beaten = 0.0
        try:
            while True:
                if time.monotonic() >= beaten:  # latido: hasta cuándo seguía vivo
                    _touch(run / "beat")
                    beaten = time.monotonic() + 1.0
                left = begin + limit - time.monotonic()
                try:  # la cola antes que el reloj: lo que ya terminó no consta como cortado
                    event = events.get(timeout=max(0.0, min(POLL_S, left)))
                except queue.Empty:
                    if left <= 0:
                        cut = True
                        break
                    continue
                if event is None or event["event"] != "started":
                    final = event
                    break
                started = event
                _write_json(run / "launch.json", {"code": 0, "sha": event["sha"]})
                _trace(run, "started")
            duration = time.monotonic() - begin
            if cut:
                _trace(run, "cut")
            else:
                try:
                    proc.wait(CUT_GRACE_S)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            _cut(proc)  # también si algo falla aquí: `wsl.exe` y la medida no se quedan sueltos
    _trace(run, "helper_end", code=proc.returncode)
    out = {"limit_s": limit, "duration_s": round(duration, 3), "leftover": _remote_sweep(job, jobf)}
    _trace(run, "swept", leftover=out["leftover"])
    if started:
        out.update(sha=started["sha"], versions=job["versions"])
    if cut:
        if started:
            return {**out, "state": "cut"}
        return {**out, "state": "prepare", "reason": "la duración declarada se agotó antes de arrancar"}
    kind = final and final["event"]
    if kind == "finished" and started:
        if final["rc"] < 0:  # muerta por una señal (p. ej. sin memoria): su salida está a medias
            return {**out, "state": "broken", "reason": f"la medida murió por la señal {-final['rc']}"}
        moved = final["changed"] or final["sha"] != job["sha"]
        return {**out, "state": "incomplete" if moved else "done",
                **{k: final[k] for k in ("rc", "sha", "versions", "outputs")}}
    if kind == "versions":
        return {**out, "state": "versions", "diff": final["diff"]}
    if kind == "error":
        reason = final["reason"]
    else:
        data = b"".join(noise) or (run / "wsl.err").read_bytes()
        reason = _wsl_noise(data, run, job["base_dir"]) or "el ayudante terminó sin avisar"
    return {**out, "state": "broken" if started else "prepare", "reason": reason}


def _lock_retry(path: Path, seconds: float = 3.0):
    """`status` toma `run.lock` un instante para mirar: se insiste."""
    end = time.monotonic() + seconds
    while (fh := pa._lock(path)) is None and time.monotonic() < end:
        time.sleep(0.05)
    return fh


FAILED_CODES = {"prepare": 70, "versions": 79}


def supervise(jobf: Path, mode: str = "popen") -> int:
    """Dueño de la medida: cerrojos, reloj y resultado. No tiene a quién hablar: escribe en la carpeta."""
    run = jobf.parent
    job = _read_json(jobf)
    note = run / "launch.json"
    try:
        check_job(job)
    except Reject as e:
        _write_json(note, {"code": 78, "reason": str(e)})
        return 0
    where = job_info()
    _trace(run, "boot", mode=mode, **where)
    if where.get("kill_on_close"):  # moriría al cerrarse la sesión: mejor no empezar
        _write_json(note, {"code": 70, "reason": "el supervisor está en un job de Windows que mata al cerrar la sesión"})
        return 0
    base = Path(job["base_dir"])
    base.mkdir(parents=True, exist_ok=True)
    agent_lock = pa._lock(base / "agent.lock")  # el mismo del runner de T-272: una cosa a la vez
    if agent_lock is None:
        _write_json(note, {"code": 76})
        return 0
    result = {"state": "prepare", "reason": "no se pudo tomar el cerrojo de la ejecución"}
    try:
        run_lock = _lock_retry(run / "run.lock")
        if run_lock is not None:
            try:
                (run / "supervisor.pid").write_text(str(os.getpid()))
                _trace(run, "locks")
                try:
                    result = _drive(job, jobf)
                except Exception as e:  # noqa: BLE001 - el resultado se escribe siempre
                    result = {"state": "broken" if note.exists() else "prepare",
                              "reason": _wsl_noise(f"{type(e).__name__}: {e}".encode(), run, job["base_dir"]),
                              "leftover": _remote_sweep(job, jobf)}
                    _trace(run, "error", reason=result["reason"])
                _write_json(run / "result.json", result)
                _trace(run, "result", state=result["state"])
            finally:
                pa._unlock(run_lock)
    finally:
        pa._unlock(agent_lock)
    if not note.exists():
        _write_json(note, {"code": FAILED_CODES[result["state"]], **{k: result[k] for k in ("reason", "diff")
                                                                    if k in result}})
    return 0


# --- lanzador y estado (lo que llama `ssh`) ----------------------------------------------------------------


def launch(jobf: Path) -> int:
    """Arranca el supervisor desacoplado y espera a saber si la medida ha arrancado."""
    run = jobf.parent
    job = _read_json(jobf)
    try:
        check_job(job)
    except Reject as e:
        pa._emit(job["nonce"], {"code": 78, "reason": str(e)})
        return 0
    try:
        with open(run / "supervisor.err", "ab") as log:
            proc = spawn_supervisor(jobf, log)
    except OSError:
        pa._emit(job["nonce"], {"code": 70, "reason": "no se pudo arrancar el supervisor"})
        return 0
    end = time.monotonic() + START_TIMEOUT_S
    while True:
        dead = proc.poll() is not None
        note = _read_json(run / "launch.json")
        if note is None and dead:
            note = {"code": 70, "reason": "el supervisor terminó sin decir nada"}
        elif note is None and time.monotonic() >= end:
            note = {"code": 75, "reason": "la medida no ha confirmado que arrancara"}
        if note is not None:
            _touch(run / "launcher.bye")
            pa._emit(job["nonce"], note)
            return 0
        time.sleep(0.05)


def read_status(run: Path) -> dict:
    """No guarda nada: se deduce de `result.json`, del cerrojo y de si constaba arrancada."""

    def result() -> dict | None:
        doc = _read_json(run / "result.json")
        if doc is None or "state" not in doc:
            return None
        if doc["state"] == "done" and not verify_outputs(run / "out", doc.get("outputs")):
            return {"state": "broken", "leftover": doc.get("leftover"),
                    "reason": "hay resultado, pero las salidas no casan con él"}
        return doc

    if doc := result():
        return doc
    lock = run / "run.lock"
    if lock.exists():
        fh = pa._lock(lock)
        if fh is None:
            return {"state": "running"}
        pa._unlock(fh)
    # Pudo terminar entre las dos miradas: el resultado se escribe antes de soltar el cerrojo.
    if doc := result():
        return doc
    started = (_read_json(run / "launch.json") or {}).get("code") == 0
    return {"state": "broken" if started else "unknown", "result": False}


# --- diagnóstico (sólo lectura) ----------------------------------------------------------------------------

RUN_ID = re.compile(r"\d{8}T\d{6}-[0-9a-f]{8}", re.ASCII)
DIAG_FILES = ("wsl.err", "supervisor.err", "raw/stdout.txt", "raw/stderr.txt", "out/stdout.txt", "out/stderr.txt",
              "beat", "launcher.bye")


def _last_line(path: Path, run: Path, base_dir: str) -> str | None:
    try:
        data = path.read_bytes()[-4000:]
    except OSError:
        return None
    # `wsl.exe` escribe en UTF-16: el corte puede dejar la cola desalineada
    wide = b"\x00" in data
    text = data[len(data) % 2 if wide else 0:].decode("utf-16-le" if wide else "utf-8", errors="replace")
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return _wsl_noise(lines[-1].encode(), run, base_dir) if lines else None


def _read_state(path: Path, key: str):
    if not path.exists():
        return "ausente", {}
    doc = _read_json(path)
    if doc is None or key not in doc:
        return "ilegible", {}
    return doc[key], doc


def _lock_state(path: Path) -> str:
    if not path.exists():
        return "ausente"
    fh = pa._lock(path)
    if fh is None:
        return "tomado"
    pa._unlock(fh)
    return "libre"


def diagnose(run: Path) -> dict:
    """Qué dejó una ejecución. No escribe nada en su carpeta ni toma `agent.lock`; en el Linux sólo cuenta procesos."""
    if not run.is_dir():
        return {"exists": False}
    job = _read_json(run / "job.json") or {}
    base_dir = str(job.get("base_dir") or run.parent.parent)
    note, _ = _read_state(run / "launch.json", "code")
    state, result = _read_state(run / "result.json", "state")
    matches = verify_outputs(run / "out", result.get("outputs")) if state == "done" else None
    try:
        zero = (run / "launch.json").stat().st_mtime
    except OSError:
        zero = None
    files = {}
    for name in DIAG_FILES:
        try:
            st = (run / name).stat()
        except OSError:
            continue
        files[name] = {"bytes": st.st_size, "t": None if zero is None else round(st.st_mtime - zero, 1)}
    trace = []
    try:
        lines = (run / "trace.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines[:40]:
        try:
            step = json.loads(line)
            at = step.pop("at")
            step["t"] = None if zero is None else round(at - zero, 1)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        trace.append(_wsl_noise(json.dumps(step, ensure_ascii=False).encode(), run, base_dir))
    reason = result.get("reason")
    # `wsl_python` y el identificador salen de su `job.json`, que tiene que ser el de esta carpeta
    count, why = None, "job.json ausente o no casa con la carpeta"
    if job.get("run_id") == run.name and job.get("wsl_python"):
        count, why = _remote_count(job, run)
    return {"exists": True, "processes": count, "processes_reason": why, "launch": note,"result": state, "leftover": result.get("leftover"),
            "outputs_match": matches, "run_lock": _lock_state(run / "run.lock"), "files": files, "trace": trace,
            "reason": _wsl_noise(str(reason).encode(), run, base_dir) if reason else None,
            "wsl_err": _last_line(run / "wsl.err", run, base_dir),
            "supervisor_err": _last_line(run / "supervisor.err", run, base_dir)}


def verify_outputs(folder: Path, outputs) -> bool:
    """Las dos salidas están y tienen el tamaño y el SHA-256 que dice el resultado."""
    try:
        for name in OUTPUTS:
            data = (folder / name).read_bytes()
            if len(data) != outputs[name]["bytes"] or hashlib.sha256(data).hexdigest() != outputs[name]["sha256"]:
                return False
    except (OSError, KeyError, TypeError):
        return False
    return True


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):  # en Windows no son UTF-8 y los mensajes llevan tildes
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if argv[0] == "status":
        pa._emit(argv[1], {"code": 0, "status": read_status(Path(__file__).resolve().parent)})
        return 0
    if argv[0] == "diag":  # sobre una ejecución hermana: la carpeta propia es nueva y sólo lleva los agentes
        if not RUN_ID.fullmatch(argv[1]):
            pa._emit(argv[2], {"code": 78})
            return 0
        pa._emit(argv[2], {"code": 0, "diag": diagnose(Path(__file__).resolve().parent.parent / argv[1])})
        return 0
    if argv[0] == "count":  # en el Linux: si no se puede contar, sale con error y sin número
        run = Path(argv[1])  # la carpeta de la ejecución consultada, no la del agente
        if not RUN_ID.fullmatch(run.name):
            return 2
        try:
            print(count_processes(run), flush=True)
        except Uncountable as e:
            print(f"count: {e}", file=sys.stderr, flush=True)
            return 3
        except Exception as e:  # noqa: BLE001 - sólo el tipo: su texto puede llevar rutas
            print(f"count: error {type(e).__name__}", file=sys.stderr, flush=True)
            return 3
        return 0
    action, jobf = argv[0], Path(argv[1]).resolve()
    if action == "launch":
        return launch(jobf)
    if action == "supervise":
        return supervise(jobf, *argv[2:3])
    if action == "linux":
        return linux(jobf)
    if action == "sweep":
        job = json.loads(jobf.read_text(encoding="utf-8"))
        print(json.dumps({"leftover": sweep(jobf.parent, job["run_id"])}), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
