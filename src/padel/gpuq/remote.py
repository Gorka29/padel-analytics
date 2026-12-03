"""`gpuq remote`: opera la cola del pod desde el Mac por SSH/rsync (ADR-020). Sólo stdlib.

Invariante «Transporte remoto sin shell local»: `ssh`/`rsync` se llaman con argv en lista y `shell=False`;
la orden remota se construye SIEMPRE con `shlex.join`/`shlex.quote` (ssh la pasa a un shell remoto); una
llamada por orden, sin reintentos. Los valores de `remote.env` no se imprimen nunca.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from .spec import JobError, new_id, validate_spec

ID_RE = re.compile(r"^\d{8}T\d{6}-[0-9a-f]{8}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
REQUIRED = ("RUNPOD_HOST", "RUNPOD_USER", "REMOTE_DIR")
FINAL_STATES = ("done", "failed", "cancelled")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3"]
RSYNC_CONN_CODES = (255, 12, 30, 35)
CONTROL_TIMEOUT_S = 60.0
TRANSFER_TIMEOUT_S = 6 * 3600.0
RSYNC_CHECK_TIMEOUT_S = 10.0
RSYNC_VERSION_RE = re.compile(r"(?m)^rsync\s+version\s+v?(\d+)\.")
RSYNC_MIN_MAJOR = 3  # `-s` (protect-args) no existe en el `openrsync` de macOS
EXIT_CONFIG, EXIT_CONN = 4, 3


class RemoteError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def parse_env_file(path: Path) -> dict[str, str]:
    """Parser `KEY=VALUE` propio (sin shell): comentarios, comillas envolventes y `~`.

    Imita a `source` sólo en lo anterior; NO soporta expansiones, escapes ni varios segmentos citados.
    """
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.lstrip(" \t")
        if val[:1] in ("'", '"') and val.count(val[0]) >= 2:
            end = val.index(val[0], 1)
            rest = re.split(r"\s#", val[end + 1:], maxsplit=1)[0].rstrip()
            val = val[1:end] + rest  # `'p'#q` → `p#q`, como el shell
        else:  # `#` abre comentario tras un espacio; `KEY=#x` (pegado) es el valor «#x», como en el shell
            val = re.split(r"\s#", val, maxsplit=1)[0].strip()
            if raw.partition("=")[2][:1] in ("", " ", "\t") and val.startswith("#"):
                val = ""
        if val.startswith("~"):
            val = os.path.expanduser(val)
        out[key] = val
    return out


def default_env_path(environ=os.environ) -> Path:
    given = environ.get("PADEL_REMOTE_ENV")
    return Path(given) if given else Path(__file__).resolve().parents[3] / "configs" / "remote.env"


class Remote:
    def __init__(self, env: dict[str, str], timeout_s: float = CONTROL_TIMEOUT_S):
        for k in REQUIRED:
            if not env.get(k):
                raise RemoteError(f"falta la variable {k} en remote.env", EXIT_CONFIG)
        self.host, self.user = env["RUNPOD_HOST"], env["RUNPOD_USER"]
        self.remote_dir = env["REMOTE_DIR"].rstrip("/") or "/"
        self.queue_dir = f"{self.remote_dir}/queue"
        self.key = env.get("RUNPOD_SSH_KEY") or None
        self.gpuq = shlex.split(env.get("REMOTE_GPUQ") or "gpuq")
        self.timeout_s = timeout_s

    @classmethod
    def load(cls, path: Path | None = None, timeout_s: float = CONTROL_TIMEOUT_S) -> Remote:
        p = path or default_env_path()
        if not p.is_file():
            raise RemoteError(f"falta {p} (copia configs/remote.env.example)", EXIT_CONFIG)
        return cls(parse_env_file(p), timeout_s)

    # -- construcción de argv -------------------------------------------------
    def ssh_args(self) -> list[str]:
        return [*SSH_OPTS, *(["-i", self.key] if self.key else [])]

    def ssh_argv(self, remote_cmd: str) -> list[str]:
        return [self._bin("ssh"), *self.ssh_args(), f"{self.user}@{self.host}", "--", remote_cmd]

    def gpuq_cmd(self, sub: str, *rest: str) -> str:
        """Orden remota de la CLI de la cola, con cada argumento citado."""
        return shlex.join([*self.gpuq, sub, "--root", self.queue_dir, *rest])

    @staticmethod
    def _bin(name: str) -> str:
        found = shutil.which(name)
        if found is None:
            raise RemoteError(f"gpuq: ERROR no se puede conectar: no se encuentra '{name}' en PATH",
                              EXIT_CONN)
        return found

    # -- ejecución -------------------------------------------------------------
    def _conn_error(self, what: str, rc: int | str, stderr: str) -> RemoteError:
        last = next((ln for ln in reversed(stderr.strip().splitlines()) if ln.strip()), "")
        return RemoteError(f"no se puede conectar con {self.host} ({what} salió con {rc}): "
                           f"¿pod parado? ¿Tailscale caído? {last}".strip(), EXIT_CONN)

    def _run(self, argv: list[str], what: str, input_: bytes | None = None,
             timeout: float | None = None, conn_codes=(255,)) -> subprocess.CompletedProcess:
        try:
            cp = subprocess.run(argv, input=input_, capture_output=True, shell=False, check=False,
                                timeout=timeout if timeout is not None else self.timeout_s)
        except subprocess.TimeoutExpired:
            raise self._conn_error(what, "timeout", "") from None
        except OSError as e:
            raise self._conn_error(what, "error", str(e)) from None
        if cp.returncode in conn_codes:
            raise self._conn_error(what, cp.returncode, cp.stderr.decode("utf-8", "replace"))
        return cp

    def ssh(self, remote_cmd: str, input_: bytes | None = None) -> subprocess.CompletedProcess:
        return self._run(self.ssh_argv(remote_cmd), "ssh", input_)

    def _check_rsync(self) -> None:
        """Falla con código 4 si el `rsync` local no es el de Homebrew (≥ 3): el de macOS no admite `-s`.

        Lista blanca: sólo vale una salida de `--version` que case con «rsync version N.» y N ≥ 3. Comprobación
        local (sin red ni reintentos), antes de abrir `ssh` para no dejar un `mkdir` a medias en el pod.
        """
        path = self._bin("rsync")
        hint = (f"el rsync de {path} no es compatible (hace falta rsync >= {RSYNC_MIN_MAJOR}, con `-s`): "
                "instala rsync con Homebrew: brew install rsync")
        try:
            cp = subprocess.run([path, "--version"], capture_output=True, shell=False, check=False,
                                timeout=RSYNC_CHECK_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired):
            raise RemoteError(hint, EXIT_CONFIG) from None
        m = RSYNC_VERSION_RE.search(cp.stdout.decode("utf-8", "replace"))
        if cp.returncode != 0 or not m or int(m.group(1)) < RSYNC_MIN_MAJOR:
            raise RemoteError(hint, EXIT_CONFIG)

    def rsync(self, src: list[str], dst: str, check_code: bool = True,
              safe_links: bool = False) -> subprocess.CompletedProcess:
        """`safe_links` (T-218): no crea los enlaces simbólicos que apuntan fuera del árbol recibido. Sólo lo usa
        `fetch` (lo que llega del pod); la subida no, porque omitiría sin error un vídeo dado como enlace."""
        ssh_e = shlex.join([self._bin("ssh"), *self.ssh_args()])
        argv = [self._bin("rsync"), "-a", "--partial", "--timeout=60", "-s", "-e", ssh_e,
                *(["--safe-links"] if safe_links else []), "--", *src, dst]
        cp = self._run(argv, "rsync", timeout=TRANSFER_TIMEOUT_S, conn_codes=RSYNC_CONN_CODES)
        if check_code and cp.returncode != 0:
            raise RemoteError(cp.stderr.decode("utf-8", "replace").strip()
                              or f"rsync salió con {cp.returncode}", 1)
        return cp

    def _remote_path(self, path: str) -> str:
        return f"{self.user}@{self.host}:{path}"

    # -- órdenes ---------------------------------------------------------------
    def forward(self, sub: str, *rest: str, input_: bytes | None = None) -> int:
        cp = self.ssh(self.gpuq_cmd(sub, *rest), input_)
        sys.stdout.write(cp.stdout.decode("utf-8", "replace"))
        sys.stderr.write(cp.stderr.decode("utf-8", "replace"))
        return cp.returncode

    def submit(self, job_file: str) -> int:
        raw = _read_job(job_file)
        try:
            spec = validate_spec(raw)
        except JobError as e:
            raise RemoteError(str(e), 1) from None
        sha = spec.get("commit")
        if not isinstance(sha, str) or not SHA_RE.match(sha):
            raise RemoteError("commit: hace falta el SHA completo de 40 hex (no una rama ni un SHA corto)", 1)
        return self.forward("submit", "-", input_=json.dumps(raw).encode("utf-8"))

    def fetch(self, job_id: str, dest: str | None) -> int:
        self._check_rsync()
        cp = self.ssh(self.gpuq_cmd("status", "--json"))
        if cp.returncode != 0:
            sys.stderr.write(cp.stderr.decode("utf-8", "replace"))
            return cp.returncode
        try:
            jobs = json.loads(cp.stdout.decode("utf-8"))["jobs"]
        except (ValueError, KeyError, TypeError):
            raise RemoteError("respuesta de `status --json` ilegible", 1) from None
        state = next((j.get("state") for j in jobs if j.get("id") == job_id), None)
        if state is None:
            raise RemoteError(f"{job_id}: trabajo inexistente", 1)
        if state not in FINAL_STATES:
            raise RemoteError(f"{job_id}: aún no ha terminado ({state})", 1)
        out = Path(os.path.abspath(dest if dest else Path("runs") / "gpuq" / job_id))
        (out / "job").mkdir(parents=True, exist_ok=True)
        (out / "out").mkdir(parents=True, exist_ok=True)
        self.rsync([self._remote_path(f"{self.queue_dir}/{state}/{job_id}/")], f"{out}/job/",
                   safe_links=True)
        cp = self.rsync([self._remote_path(f"{self.queue_dir}/runs/{job_id}/out/")], f"{out}/out/",
                        check_code=False, safe_links=True)
        if cp.returncode == 23:
            print(f"gpuq: AVISO {job_id} no tiene resultados derivados (out/)", file=sys.stderr)
        elif cp.returncode != 0:
            raise RemoteError(cp.stderr.decode("utf-8", "replace").strip(), 1)
        print(out)
        return 0

    def push(self, files: list[str]) -> int:
        self._check_rsync()
        paths = [Path(os.path.abspath(f)) for f in files]  # absolutas: `a:b` o `-x` no son opciones/hosts
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise RemoteError(f"no existe: {missing[0]}", 1)
        names = [p.name for p in paths]
        if len(set(names)) != len(names):
            raise RemoteError("dos ficheros con el mismo nombre se pisarían en el pod: renómbralos", 1)
        upload_id = new_id()
        rdir = f"{self.remote_dir}/data/own/{upload_id}"
        # La subida cuenta como actividad para la parada por inactividad (T-217): marcador antes del rsync.
        st = self.ssh(self.gpuq_cmd("activity", "start", upload_id))
        if st.returncode != 0:
            msg = st.stderr.decode("utf-8", "replace").strip()
            raise RemoteError(f"{msg} (¿imagen del pod sin `gpuq activity`?)".strip(), st.returncode)
        try:
            mk = self.ssh(shlex.join(["mkdir", "-p", rdir]))
            if mk.returncode != 0:
                raise RemoteError(mk.stderr.decode("utf-8", "replace").strip(), 1)
            self.rsync([str(p) for p in paths], self._remote_path(f"{rdir}/"))
            cp = self.ssh(self.gpuq_cmd("retention", "--register", upload_id))
            if cp.returncode != 0:
                sys.stderr.write(cp.stderr.decode("utf-8", "replace"))
                return cp.returncode
            for p in paths:
                print(f"{rdir}/{p.name}")
            return 0
        finally:
            self._activity_end(upload_id)

    def _activity_end(self, upload_id: str) -> None:
        """Retira el marcador (una vez, sin reintento). Si falla sólo avisa: caducará solo."""
        try:
            cp = self.ssh(self.gpuq_cmd("activity", "end", upload_id))
            failed = cp.returncode != 0
            why = cp.stderr.decode("utf-8", "replace").strip() if failed else ""
        except (RemoteError, OSError) as e:  # nunca cambia el código ni el error del cuerpo
            failed, why = True, str(e)
        if failed:
            print(f"gpuq: AVISO no se pudo retirar el marcador de actividad {upload_id} "
                  f"(caducará solo): {why}", file=sys.stderr)


def _read_job(job_file: str) -> object:
    try:
        text = sys.stdin.read() if job_file == "-" else Path(job_file).read_text(encoding="utf-8")
        return json.loads(text)
    except (OSError, ValueError) as e:
        raise RemoteError(f"{job_file}: {e}", 1) from None


def _id(value: str) -> str:
    if not ID_RE.match(value):
        raise argparse.ArgumentTypeError(f"id de trabajo inválido: {value!r}")
    return value


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpuq remote", description="Cola de GPU del pod por SSH/rsync")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("submit").add_argument("job")
    sub.add_parser("status").add_argument("--json", action="store_true")
    s = sub.add_parser("logs")
    s.add_argument("id", type=_id)
    s.add_argument("-n", type=int, default=200)
    s = sub.add_parser("cancel")
    s.add_argument("id", type=_id)
    s.add_argument("--wait", action="store_true")
    sub.add_parser("resume").add_argument("id", type=_id)
    s = sub.add_parser("fetch")
    s.add_argument("id", type=_id)
    s.add_argument("--dest")
    sub.add_parser("push").add_argument("files", nargs="+")
    return p


def main(argv: list[str], remote: Remote | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        r = remote or Remote.load()
        if args.cmd == "submit":
            return r.submit(args.job)
        if args.cmd == "status":
            return r.forward("status", *(["--json"] if args.json else []))
        if args.cmd == "logs":
            return r.forward("logs", args.id, "-n", str(args.n))
        if args.cmd == "cancel":
            return r.forward("cancel", args.id, *(["--wait"] if args.wait else []))
        if args.cmd == "resume":
            return r.forward("resume", args.id)
        if args.cmd == "fetch":
            return r.fetch(args.id, args.dest)
        return r.push(args.files)
    except RemoteError as e:
        prefix = "" if str(e).startswith("gpuq:") else "gpuq: ERROR "
        print(f"{prefix}{e}", file=sys.stderr)
        return e.code
