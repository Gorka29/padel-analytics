"""Agente de las medidas largas de CPU en el Linux del PC (T-319, ADR-050). Sólo stdlib, Python >= 3.11.

No importa `padel`. Reutiliza de `pc3080_agent.py` (que viaja a su lado) los cerrojos y la copia exacta del código.
Acciones (`python pc3080_cpu_agent.py ACCIÓN job.json`), con `job.json` en la carpeta de la ejecución:

  linux  en el Linux, bajo `wsl.exe`: versiones, copia del código y medida. Habla en líneas JSON y vive mientras
         su entrada estándar siga abierta.
  sweep  en el Linux: mata lo que quede de la medida y dice cuántos procesos siguen vivos.
"""

from __future__ import annotations

import getpass
import hashlib
import importlib.metadata
import json
import os
import platform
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
    rules.append((re.compile(rb"/mnt/[a-z]/Users/[^/\s\"']+"), b"<PC_HOME>"))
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
    for entry in Path("/proc").glob("[0-9]*"):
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


def kill_marked(var: str, value: str, pgid: int = 0, wait_s: float = 3.0) -> int:
    """Mata el grupo y lo marcado; devuelve cuántos procesos siguen vivos."""
    end = time.monotonic() + wait_s
    while True:
        marked = _marked(var, value)
        for pid in marked:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        group = pgid > 1 and _signal_group(pgid, signal.SIGKILL)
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
    return kill_marked(RUN_VAR, run_id, pgid)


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


def _linux(job: dict, run: Path, helper: _Helper, rules) -> None:
    run_id = job["run_id"]
    base = Path.home() / ".padel-cpu"
    base.mkdir(exist_ok=True)
    kill_marked(BASE_VAR, str(base))  # restos de medidas anteriores: con el cerrojo no hay otra legítima
    os.environ[RUN_VAR] = run_id  # lo heredan git y compañía: `sweep` también los encuentra
    diff = version_diff(job["versions"], versions())
    if diff:
        helper.say("versions", diff=diff)
        return
    sync = {"base_dir": str(base), "run_dir": str(run), "sha": job["sha"]}
    repo = pa.sync_repo(sync)
    pa._git(sync, repo, "clean", "-ffdqx")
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


def linux(jobf: Path) -> int:
    helper = _Helper()
    threading.Thread(target=helper.watch, daemon=True).start()
    run = jobf.parent
    job = json.loads(jobf.read_text(encoding="utf-8"))
    rules = private_rules(run, job["base_dir"])
    try:
        _linux(job, run, helper, rules)
    except Exception as e:  # noqa: BLE001 - todo fallo llega al supervisor como mensaje, sin datos privados
        text = str(e) if isinstance(e, pa.Prepare) else f"{type(e).__name__}: {e}"
        helper.say("error", reason=redact(text.encode(), rules)[0].decode(errors="replace")[:600])
    return 0


def main(argv: list[str]) -> int:
    action, jobf = argv[0], Path(argv[1]).resolve()
    if action == "linux":
        return linux(jobf)
    if action == "sweep":
        job = json.loads(jobf.read_text(encoding="utf-8"))
        print(json.dumps({"leftover": sweep(jobf.parent, job["run_id"])}), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
