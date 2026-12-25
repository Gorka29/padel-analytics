"""Runner del PC `pc3080` (T-272, ADR-032): ejecuta `padel bench …`/`padel detect …` en el PC con Windows
nativo desde el Mac, sin `ssh` ni `scp` a mano.

    .venv/bin/python scripts/pipeline/pc3080.py check
    .venv/bin/python scripts/pipeline/pc3080.py run [--install] [--fetch-to DIR] -- padel bench env --host pc3080 --json
    .venv/bin/python scripts/pipeline/pc3080.py fetch RUN_ID [--fetch-to DIR]
    .venv/bin/python scripts/pipeline/pc3080.py fetch-data --dest REL [--url URL [--unzip]]
    .venv/bin/python scripts/pipeline/pc3080.py send-data --src FICHERO --dest REL
    .venv/bin/python scripts/pipeline/pc3080.py get-data --src REL --dest runs/… --sha256 HEX [--timeout-s N]

`get-data` (T-294) trae un fichero de PC3080_DATA con un solo `scp`: sólo lee del PC (no ejecuta nada allí), escribe
en `<dest>.part`, comprueba el SHA-256 y renombra; nunca sobrescribe un fichero distinto.

Lee `configs/remote.env` (PC3080_HOST, PC3080_USER, PC3080_DIR, PC3080_PYTHON; opcionales PC3080_SSH_KEY,
PC3080_DATA, PC3080_GIT) por su ruta por defecto (`PADEL_REMOTE_ENV` en los tests): nunca por argumento.

Como mucho 4 llamadas, sin reintentos (argv en lista, `shell=False`). La orden remota sólo lleva fichas seguras
(`SAFE`): cmd.exe y PowerShell las leen igual. Lo demás viaja en `job.json` al agente (`pc3080_agent.py`).
Toda línea impresa se redacta: host, usuario y rutas del PC nunca salen. Códigos: 0..N de la orden; 75 PC
inaccesible u ocupado (`blocked:`); 70 fallo de preparación; 78 configuración.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from padel.gpuq.remote import default_env_path, parse_env_file

SAFE = re.compile(r"^[A-Za-z0-9_.:\\/=+@-]+$")
RUN_ID = re.compile(r"^\d{8}T\d{6}-[0-9a-f]{8}$")
ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|/)")
ALLOWED = {"bench", "detect"}
MARKER = "PC3080-AGENT"
LOGICAL_HOST = "pc3080"
EXIT_BLOCKED, EXIT_PREPARE, EXIT_CONFIG = 75, 70, 78
EXIT_OUT_OF_RANGE = 1  # rc remoto fuera de 0-255 (nunca 0); la última línea dice el real
CONTROL_TIMEOUT_S, TRANSFER_TIMEOUT_S = 60.0, 1800.0
GET_DATA_TIMEOUT_S, GET_DATA_MAX_TIMEOUT_S = 1800, 7200
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
# ruta que `get-data` le da a `scp` (por SFTP el espacio es literal): sin comillas, comodines ni metacaracteres
SCP_SOURCE = re.compile(r"[\w.:/=+@ -]+")
SCAN_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".csv", ".log"}
SCAN_MAX_BYTES = 50 * 1024 * 1024
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEYS = ("PC3080_HOST", "PC3080_USER", "PC3080_DIR", "PC3080_PYTHON", "PC3080_DATA", "PC3080_GIT",
        "PC3080_SSH_KEY")


class Fail(Exception):
    """Termina con `code`; `message` ya es seguro de imprimir (nombra claves, nunca valores)."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class Config:
    host: str
    user: str
    dir: str
    python: str
    data: str = ""
    git: str = ""
    key: str = ""

    def values(self) -> dict[str, str]:
        return {"PC3080_HOST": self.host, "PC3080_USER": self.user, "PC3080_DIR": self.dir,
                "PC3080_PYTHON": self.python, "PC3080_DATA": self.data, "PC3080_GIT": self.git,
                "PC3080_SSH_KEY": self.key}

    def secrets(self) -> dict[str, str]:
        """Valores a redactar: los de `values()` salvo el nombre lógico `pc3080` (alias de ssh), que no es un
        dato del PC y es literal de los mensajes del runner, de `pc3080.py fetch …` y de `--host pc3080`."""
        return {k: v for k, v in self.values().items() if v.lower() != LOGICAL_HOST}


def load_config(env: dict[str, str]) -> Config:
    for k in ("PC3080_HOST", "PC3080_USER", "PC3080_DIR", "PC3080_PYTHON"):
        if not env.get(k):
            raise Fail(EXIT_CONFIG, f"falta {k} en remote.env")
    host, user = env["PC3080_HOST"], env["PC3080_USER"]
    if host.startswith("-") or re.search(r"\s", host):
        raise Fail(EXIT_CONFIG, "PC3080_HOST inválido")
    if re.search(r'["\\\x00-\x1f\x7f]', user):
        raise Fail(EXIT_CONFIG, 'PC3080_USER inválido (no puede llevar `"`, `\\` ni caracteres de control)')
    for k in ("PC3080_DIR", "PC3080_PYTHON"):
        v = env[k]
        if not ABS.match(v) or not SAFE.fullmatch(v):
            raise Fail(EXIT_CONFIG, f"{k} tiene que ser una ruta absoluta sin espacios ni comillas")
    raw_dir = env["PC3080_DIR"]
    trimmed = raw_dir.rstrip("\\/")
    # La raíz (`C:\` o `/`) conserva su barra: `C:` sería «el directorio actual de la unidad C».
    keep = trimmed == "" or re.fullmatch(r"[A-Za-z]:", trimmed)
    return Config(host=host, user=user, dir=raw_dir if keep else trimmed,
                  python=env["PC3080_PYTHON"], data=env.get("PC3080_DATA", ""),
                  git=env.get("PC3080_GIT", ""), key=env.get("PC3080_SSH_KEY", ""))


def remote_cmd(*tokens: str) -> str:
    for t in tokens:
        if not SAFE.fullmatch(t):
            raise ValueError("ficha de la orden remota no segura")
    return " ".join(tokens)


def scp_path(p: str) -> str:
    return p.replace("\\", "/")


def _opts(cfg: Config) -> list[str]:
    o = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
         "-o", "ServerAliveCountMax=3", "-o", f'User="{cfg.user}"']
    return o + (["-i", cfg.key] if cfg.key else [])


def ssh_argv(cfg: Config, command: str) -> list[str]:
    return ["ssh", *_opts(cfg), "--", cfg.host, command]


def scp_argv(cfg: Config, sources: list[str], dest: str, recursive: bool = False) -> list[str]:
    return ["scp", "-q", *(["-r"] if recursive else []), *_opts(cfg), "--", *sources, dest]


class Redactor:
    def __init__(self, cfg: Config):
        variants: dict[str, str] = {}
        for key, val in cfg.secrets().items():
            if len(val) < 3:
                continue
            for v in {val, val.replace("\\", "/"), val.replace("/", "\\")}:
                variants[v.lower()] = f"<{key}>"
        self._map = variants
        self._rx = (re.compile("|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True)),
                               re.IGNORECASE) if variants else None)
        self._home = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\r\n]+")

    def __call__(self, text: str) -> str:
        if self._rx:
            text = self._rx.sub(self._label, text)
        return self._home.sub("<PC_HOME>", text)

    def _label(self, m: re.Match) -> str:
        found = m.group(0)
        hit = self._map.get(found.lower())
        if hit:
            return hit
        # IGNORECASE casa caracteres (p. ej. `ſ` con `s`) que `lower()` no lleva a la clave: se busca por la regex.
        for variant, label in self._map.items():
            if re.fullmatch(re.escape(variant), found, re.IGNORECASE):
                return label
        return "<PC3080>"

    def leaks(self, text: str) -> bool:
        return self(text) != text


def parse_marker(line: str, nonce: str) -> dict | None:
    prefix = f"{MARKER} {nonce} "
    if not line.startswith(prefix):
        return None
    try:
        doc = json.loads(line[len(prefix):])
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def check_cmd(cmd: list[str]) -> None:
    if len(cmd) < 2 or cmd[0] != "padel" or cmd[1] not in ALLOWED:
        raise Fail(EXIT_CONFIG, "orden no permitida: tras `--` tiene que ir `padel bench …` o `padel detect …`")


class Session:
    def __init__(self, cfg: Config, root: Path, control_timeout: float, transfer_timeout: float):
        self.cfg, self.root = cfg, root
        self.red = Redactor(cfg)
        self.control_timeout, self.transfer_timeout = control_timeout, transfer_timeout

    def say(self, msg: str, *, out: bool = False) -> None:
        print(self.red(msg), file=sys.stdout if out else sys.stderr, flush=True)

    def blocked(self, why: str) -> Fail:
        return Fail(EXIT_BLOCKED, f"blocked: {why}")

    def call(self, argv: list[str], timeout: float) -> tuple[int, str]:
        try:
            p = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            raise self.blocked(f"pc3080 no responde (sin respuesta en {timeout:g} s)") from None
        except OSError as e:
            raise Fail(EXIT_CONFIG, f"no se pudo lanzar {argv[0]}: {e.strerror or type(e).__name__}") from e
        return p.returncode, (p.stderr + p.stdout).strip()

    def control(self, argv: list[str], what: str, timeout: float) -> str:
        rc, out = self.call(argv, timeout)
        if rc == 255:
            raise self.blocked(f"pc3080 no responde ({self.red(out.splitlines()[-1] if out else what)})")
        if rc != 0:
            raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: {what} falló (código {rc}): "
                                     f"{self.red(out)[:300]}")
        return out

    def stream(self, argv: list[str], nonce: str) -> tuple[int, dict | None]:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        marker = None
        held_blank = False  # el agente antepone `\n` al marcador: esa línea vacía no es de la orden
        try:
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                m = parse_marker(line, nonce)
                if m is not None:
                    marker, held_blank = m, False
                    continue
                if held_blank:
                    self.say("", out=True)
                held_blank = line == ""
                if not held_blank:
                    self.say(line, out=True)
            if held_blank:
                self.say("", out=True)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        return rc, marker


def _sep(d: str) -> str:
    return "\\" if ("\\" in d or re.match(r"^[A-Za-z]:", d)) else "/"


def new_run_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(4)}"


def _git(root: Path, *args: str) -> str:
    try:
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
    except OSError as e:
        raise Fail(EXIT_CONFIG, "no se encuentra git") from e
    if p.returncode != 0:
        raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: git {args[0]} falló")
    return p.stdout.strip()


def _scan_leaks(s: Session, fetch_dir: Path) -> None:
    base = fetch_dir / "out"
    if not base.is_dir():
        return
    vals = [v for v in s.cfg.secrets().values() if len(v) >= 3]
    for f in sorted(base.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in SCAN_SUFFIXES or f.stat().st_size > SCAN_MAX_BYTES:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        low = text.lower()
        if any(v.lower() in low or v.replace("\\", "/").lower() in low or v.replace("/", "\\").lower() in low
               for v in vals) or s.red._home.search(text):
            s.say(f"aviso: {f.relative_to(fetch_dir).as_posix()} contiene un dato del PC; "
                  "no lo versiones sin limpiarlo")


def _fetch(s: Session, run: str, fetch_dir: Path, run_id: str) -> None:
    fetch_dir.mkdir(parents=True, exist_ok=True)
    rc, out = s.call(scp_argv(s.cfg, [f"{s.cfg.host}:{scp_path(run)}/out"], str(fetch_dir) + "/", True),
                     s.transfer_timeout)
    if rc != 0:
        code = EXIT_BLOCKED if rc == 255 else EXIT_PREPARE
        pre = "blocked: pc3080 no responde" if rc == 255 else "pc3080: ERROR preparación: no se pudieron traer"
        raise Fail(code, f"{pre} los resultados ({s.red(out)[:200]}); recupéralos con: "
                         f"pc3080.py fetch {run_id}")
    try:
        shown = fetch_dir.relative_to(s.root).as_posix()
    except ValueError:
        shown = fetch_dir.name
    s.say(f"pc3080: resultados en {shown}/out")
    _scan_leaks(s, fetch_dir)


def _paths(cfg: Config, run_id: str) -> tuple[str, str, str]:
    sep = _sep(cfg.dir)
    prefix = cfg.dir if cfg.dir[-1] in "\\/" else cfg.dir + sep  # la raíz ya lleva su barra
    run = f"{prefix}runs{sep}{run_id}"
    return run, f"{run}{sep}pc3080_agent.py", f"{run}{sep}job.json"


def _upload_and_run(s: Session, job: dict, files: list[Path], run: str, agent: str, jobf: str,
                    run_id: str, fetch_dir: Path | None) -> int:
    cfg = s.cfg
    s.control(ssh_argv(cfg, remote_cmd("mkdir", run)), "mkdir", s.control_timeout)
    rc, out = s.call(scp_argv(cfg, [str(f) for f in files], f"{cfg.host}:{scp_path(run)}/"),
                     s.transfer_timeout)
    if rc != 0:
        if rc == 255:
            raise s.blocked(f"pc3080 no responde ({s.red(out.splitlines()[-1] if out else 'scp')})")
        raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: scp de subida falló: {s.red(out)[:300]}")
    rc, marker = s.stream(ssh_argv(cfg, remote_cmd(cfg.python, agent, jobf)), job["nonce"])
    if marker is None:
        if rc == 255:
            raise s.blocked(f"pc3080 no responde (conexión cortada durante la orden; run_id={run_id}, "
                            f"recupera con: pc3080.py fetch {run_id})")
        raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: el agente terminó sin resultado (ssh {rc})")
    phase = marker.get("phase")
    if phase == "busy":
        raise s.blocked("pc3080 ocupado con otro trabajo")
    if phase == "prepare":
        raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: {s.red(str(marker.get('reason', '')))}")
    if phase != "done" or not isinstance(marker.get("rc"), int):
        raise Fail(EXIT_PREPARE, "pc3080: ERROR preparación: resultado del agente ilegible")
    cmd_rc = marker["rc"]
    if fetch_dir is not None:
        _fetch(s, run, fetch_dir, run_id)
    if 0 <= cmd_rc <= 255:
        s.say(f"pc3080: la orden terminó con código {cmd_rc}")
        return cmd_rc
    # Windows devuelve códigos de 32 bits (p. ej. 0xC0000005): `sys.exit` los truncaría a 0 en el 256.
    s.say(f"pc3080: la orden terminó con código {cmd_rc} (fuera de 0-255; el runner sale {EXIT_OUT_OF_RANGE})")
    return EXIT_OUT_OF_RANGE


def _cmd_run(s: Session, a: argparse.Namespace, cmd: list[str]) -> int:
    check_cmd(cmd)
    if any("{data}" in t for t in cmd) and not s.cfg.data:
        raise Fail(EXIT_CONFIG, "falta PC3080_DATA en remote.env (la orden usa {data})")
    for tool in ("ssh", "scp", "git"):
        if not shutil.which(tool):
            raise Fail(EXIT_CONFIG, f"no se encuentra `{tool}` en el PATH")
    sha = _git(s.root, "rev-parse", "HEAD")
    if _git(s.root, "status", "--porcelain"):
        s.say("aviso: sólo viaja HEAD; los cambios sin commit no")
    run_id = new_run_id()
    run, agent, jobf = _paths(s.cfg, run_id)
    nonce = secrets.token_hex(8)
    job = {"action": "run", "nonce": nonce, "run_dir": run, "base_dir": s.cfg.dir, "python": s.cfg.python,
           "data": s.cfg.data, "git": s.cfg.git or "git", "sha": sha, "install": bool(a.install), "cmd": cmd}
    # Absoluta: `evil:dir/` lo tomaría `scp` por un host remoto.
    fetch_dir = Path(a.fetch_to).resolve() if a.fetch_to else s.root / "runs" / "pc3080" / run_id
    staging = Path(tempfile.mkdtemp(prefix="pc3080-"))
    try:
        (staging / "job.json").write_text(json.dumps(job), encoding="utf-8")
        shutil.copyfile(HERE / "pc3080_agent.py", staging / "pc3080_agent.py")
        _git(s.root, "bundle", "create", str(staging / "repo.bundle"), "HEAD")
        s.say(f"pc3080: bundle de {(staging / 'repo.bundle').stat().st_size} bytes, run_id={run_id}")
        files = [staging / "pc3080_agent.py", staging / "job.json", staging / "repo.bundle"]
        return _upload_and_run(s, job, files, run, agent, jobf, run_id, fetch_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _data_rel(s: Session, dest: str, option: str = "--dest") -> str:
    """Ruta relativa a `PC3080_DATA` (`fetch-data`, `send-data` y `get-data`), comprobada antes de conectar."""
    if not s.cfg.data:
        raise Fail(EXIT_CONFIG, "falta PC3080_DATA en remote.env")
    rel = dest.replace("\\", "/")
    if not rel or rel.startswith("/") or ".." in rel.split("/") or re.match(r"^[A-Za-z]:", rel):
        raise Fail(EXIT_CONFIG, f"{option} tiene que ser relativo y sin `..`")
    return rel


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _cmd_get_data(s: Session, a: argparse.Namespace) -> int:
    rel = _data_rel(s, a.src, "--src")
    if rel.split("/")[-1] in ("", "."):
        raise Fail(EXIT_CONFIG, "--src tiene que ser el nombre de un fichero")
    if not SHA256_HEX.fullmatch(a.sha256):
        raise Fail(EXIT_CONFIG, "--sha256 tiene que ser de 64 dígitos hexadecimales en minúscula")
    if not 1 <= a.timeout_s <= GET_DATA_MAX_TIMEOUT_S:
        raise Fail(EXIT_CONFIG, f"--timeout-s tiene que estar entre 1 y {GET_DATA_MAX_TIMEOUT_S}")
    remote = f"{scp_path(s.cfg.data).rstrip('/')}/{rel}"
    if not SCP_SOURCE.fullmatch(remote):
        raise Fail(EXIT_CONFIG, "PC3080_DATA y --src no pueden llevar comillas, comodines ni metacaracteres")
    runs = (s.root / "runs").resolve()
    dest = (s.root / a.dest).resolve()  # una ruta absoluta sustituye a la raíz
    if runs not in dest.parents or a.dest.endswith(("/", "\\")):
        raise Fail(EXIT_CONFIG, "--dest tiene que ser un fichero bajo runs/")
    shown = dest.relative_to(runs.parent).as_posix()
    if dest.exists():
        if dest.is_file() and _sha256(dest) == a.sha256:
            s.say(f"pc3080: {shown} ya está (sha256={a.sha256})")
            return 0
        raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: {shown} ya existe y es distinto; no se toca")
    if not shutil.which("scp"):
        raise Fail(EXIT_CONFIG, "no se encuentra `scp` en el PATH")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)  # de una copia cortada: no se reanuda
    try:
        rc, out = s.call(scp_argv(s.cfg, [f"{s.cfg.host}:{remote}"], str(part)), a.timeout_s)
        if rc == 255:
            raise s.blocked(f"pc3080 no responde ({s.red(out.splitlines()[-1] if out else 'scp')})")
        if rc != 0 or not part.is_file():
            raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: scp de bajada falló: {s.red(out)[:300]}")
        got = _sha256(part)
        if got != a.sha256:
            raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: SHA-256 distinto del esperado ({got})")
        os.link(part, dest)  # falla si `dest` ha aparecido entretanto: nunca sobrescribe
    finally:
        part.unlink(missing_ok=True)
    s.say(f"pc3080: {shown} traído ({dest.stat().st_size} bytes, sha256={a.sha256})")
    return 0


def _cmd_send_data(s: Session, a: argparse.Namespace) -> int:
    rel = _data_rel(s, a.dest)
    if rel.split("/")[-1] in ("", "."):
        raise Fail(EXIT_CONFIG, "--dest tiene que ser el nombre de un fichero")
    src = Path(a.src)
    if not src.is_file():
        raise Fail(EXIT_CONFIG, "--src tiene que ser un fichero que exista")
    for tool in ("ssh", "scp"):
        if not shutil.which(tool):
            raise Fail(EXIT_CONFIG, f"no se encuentra `{tool}` en el PATH")
    run_id = new_run_id()
    run, agent, jobf = _paths(s.cfg, run_id)
    nonce = secrets.token_hex(8)
    staging = Path(tempfile.mkdtemp(prefix="pc3080-"))
    try:
        payload = staging / "payload.bin"
        try:
            shutil.copyfile(src, payload)
            h, size = hashlib.sha256(), 0
            with open(payload, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
                    size += len(chunk)
        except OSError as e:
            raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: no se pudo copiar --src ({e.strerror})") from e
        job = {"action": "send-data", "nonce": nonce, "run_dir": run, "base_dir": s.cfg.dir, "python": s.cfg.python,
               "data": s.cfg.data, "git": s.cfg.git or "git", "dest": rel, "sha256": h.hexdigest(), "bytes": size}
        (staging / "job.json").write_text(json.dumps(job), encoding="utf-8")
        shutil.copyfile(HERE / "pc3080_agent.py", staging / "pc3080_agent.py")
        s.say(f"pc3080: envío de {size} bytes, sha256={h.hexdigest()}, run_id={run_id}")
        return _upload_and_run(s, job, [staging / "pc3080_agent.py", staging / "job.json", payload], run, agent,
                               jobf, run_id, None)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _cmd_fetch_data(s: Session, a: argparse.Namespace) -> int:
    rel = _data_rel(s, a.dest)
    if a.url and not a.url.startswith("https://"):
        raise Fail(EXIT_CONFIG, "--url tiene que ser https://")
    if a.unzip and not a.url and not rel.lower().endswith(".zip"):
        raise Fail(EXIT_CONFIG, "--unzip espera un .zip")
    for tool in ("ssh", "scp"):
        if not shutil.which(tool):
            raise Fail(EXIT_CONFIG, f"no se encuentra `{tool}` en el PATH")
    run_id = new_run_id()
    run, agent, jobf = _paths(s.cfg, run_id)
    nonce = secrets.token_hex(8)
    job = {"action": "fetch-data", "nonce": nonce, "run_dir": run, "base_dir": s.cfg.dir,
           "python": s.cfg.python, "data": s.cfg.data, "git": s.cfg.git or "git", "dest": rel,
           "url": a.url or "", "unzip": bool(a.unzip)}
    staging = Path(tempfile.mkdtemp(prefix="pc3080-"))
    try:
        (staging / "job.json").write_text(json.dumps(job), encoding="utf-8")
        shutil.copyfile(HERE / "pc3080_agent.py", staging / "pc3080_agent.py")
        return _upload_and_run(s, job, [staging / "pc3080_agent.py", staging / "job.json"], run, agent,
                               jobf, run_id, None)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _cmd_check(s: Session) -> int:
    if not shutil.which("ssh"):
        raise Fail(EXIT_CONFIG, "no se encuentra `ssh` en el PATH")
    out = s.control(ssh_argv(s.cfg, remote_cmd(s.cfg.python, "--version")), "python --version",
                    s.control_timeout)
    m = re.search(r"Python (\d+)\.(\d+)\.(\d+)", out)
    if not m:
        raise Fail(EXIT_PREPARE, "pc3080: ERROR preparación: respuesta de Python ilegible")
    if (int(m[1]), int(m[2])) < (3, 11):
        raise Fail(EXIT_PREPARE, f"pc3080: ERROR preparación: Python {m[1]}.{m[2]}.{m[3]} < 3.11")
    s.say(f"pc3080: ok (Python {m[1]}.{m[2]}.{m[3]})")
    return 0


def _cmd_fetch(s: Session, a: argparse.Namespace) -> int:
    if not RUN_ID.fullmatch(a.run_id):
        raise Fail(EXIT_CONFIG, "run_id inválido")
    if not shutil.which("scp"):
        raise Fail(EXIT_CONFIG, "no se encuentra `scp` en el PATH")
    run, _, _ = _paths(s.cfg, a.run_id)
    fetch_dir = Path(a.fetch_to).resolve() if a.fetch_to else s.root / "runs" / "pc3080" / a.run_id
    _fetch(s, run, fetch_dir, a.run_id)
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pc3080.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="comprueba que el PC responde y su Python")
    r = sub.add_parser("run", help="ejecuta `padel bench|detect …` en el PC (tras `--`)")
    r.add_argument("--install", action="store_true", help="pip install -e .[gpu] en el PC antes de la orden")
    r.add_argument("--fetch-to", help="carpeta local de resultados (por defecto runs/pc3080/<run_id>)")
    f = sub.add_parser("fetch", help="trae los resultados de una ejecución")
    f.add_argument("run_id")
    f.add_argument("--fetch-to")
    d = sub.add_parser("fetch-data", help="descarga/hashea un fichero de datos en el PC")
    d.add_argument("--dest", required=True, help="ruta relativa a PC3080_DATA")
    d.add_argument("--url", help="https:// (si el destino ya existe sólo se hashea)")
    d.add_argument("--unzip", action="store_true")
    u = sub.add_parser("send-data", help="sube un fichero del Mac a PC3080_DATA (nunca sobrescribe uno distinto)")
    u.add_argument("--src", required=True, help="fichero local")
    u.add_argument("--dest", required=True, help="ruta relativa a PC3080_DATA")
    g = sub.add_parser("get-data", help="trae un fichero de PC3080_DATA a runs/ comprobando su SHA-256")
    g.add_argument("--src", required=True, help="ruta relativa a PC3080_DATA")
    g.add_argument("--dest", required=True, help="fichero local bajo runs/")
    g.add_argument("--sha256", required=True, help="SHA-256 esperado")
    g.add_argument("--timeout-s", type=int, default=GET_DATA_TIMEOUT_S,
                   help=f"plazo de la copia (máximo {GET_DATA_MAX_TIMEOUT_S})")
    return p


def main(argv: list[str] | None = None, *, root: Path | None = None, environ=os.environ,
         control_timeout: float = CONTROL_TIMEOUT_S, transfer_timeout: float = TRANSFER_TIMEOUT_S) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    a = _parser().parse_args(argv)
    cfg = None
    try:
        path = default_env_path(environ)
        if not path.is_file():
            raise Fail(EXIT_CONFIG, "falta remote.env (copia configs/remote.env.example)")
        cfg = load_config(parse_env_file(path))
        s = Session(cfg, root or ROOT, control_timeout, transfer_timeout)
        if a.cmd == "run":
            return _cmd_run(s, a, cmd)
        if cmd:
            raise Fail(EXIT_CONFIG, "sobran argumentos tras `--`")
        if a.cmd == "check":
            return _cmd_check(s)
        if a.cmd == "fetch":
            return _cmd_fetch(s, a)
        if a.cmd == "send-data":
            return _cmd_send_data(s, a)
        if a.cmd == "get-data":
            return _cmd_get_data(s, a)
        return _cmd_fetch_data(s, a)
    except Fail as e:
        msg = Redactor(cfg)(e.message) if cfg else e.message
        if e.code == EXIT_CONFIG and not msg.startswith("pc3080:"):
            msg = f"pc3080: ERROR configuración: {msg}"
        print(msg, file=sys.stderr, flush=True)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
