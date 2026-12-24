"""Agente del PC `pc3080` (T-272, ADR-032). Corre EN el PC (Windows nativo), sólo stdlib, Python >= 3.11.

No importa `padel`: tiene que funcionar aunque la instalación editable esté rota. Lo lanza el runner del Mac
(`scripts/pipeline/pc3080.py`) con `<python del venv> pc3080_agent.py job.json`; viaja en cada ejecución, así
que el del mismo `HEAD` es siempre el que corre.

`job.json` (todo lo que no sea ficha segura de shell viaja aquí, nunca en la orden remota):
  action    "run" | "fetch-data" | "send-data"
  nonce     16 hex por ejecución (la línea final lo lleva: la salida de la orden no puede falsificarla)
  run_dir   carpeta de esta ejecución (<DIR>/runs/<run_id>); `out/` cuelga de ella
  base_dir  PC3080_DIR (cerrojo `agent.lock`, `installed.json`, `repo/`)
  python    intérprete del venv; data = PC3080_DATA; git = ejecutable de git
  run:        sha, install (bool), cmd (lista; lista cerrada `padel bench|detect …`)
  fetch-data: dest (relativo a data), url (https, opcional), unzip (bool)
  send-data:  dest (relativo a data), sha256 y bytes de `payload.bin` (en run_dir)

Termina siempre con una línea `PC3080-AGENT <nonce> <json>`:
  {"phase": "done", "rc": N} | {"phase": "prepare", "reason": "…"} | {"phase": "busy"}
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

MARKER = "PC3080-AGENT"
ALLOWED = {"bench", "detect"}
CHUNK = 1 << 20
DOWNLOAD_TIMEOUT_S = 60


class Prepare(Exception):
    """Fallo de preparación: se informa como `phase: prepare` y la orden no se ejecuta."""


def _emit(nonce: str, payload: dict) -> None:
    # `\n` previo: si la orden acabó sin salto de línea, el marcador no se pega a su última línea. El runner
    # descarta la línea vacía que queda justo antes del marcador.
    print(f"\n{MARKER} {nonce} {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _lock(path: Path):
    """Cerrojo no bloqueante de proceso: el sistema lo suelta si el proceso muere. None si está tomado."""
    fh = open(path, "a+b")  # noqa: SIM115 - se mantiene abierto hasta el final del trabajo
    try:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def _unlock(fh) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    fh.close()


def check_cmd(cmd) -> list[str]:
    if (not isinstance(cmd, list) or len(cmd) < 2 or not all(isinstance(t, str) for t in cmd)
            or cmd[0] != "padel" or cmd[1] not in ALLOWED):
        raise Prepare("orden no permitida: tiene que empezar por `padel bench` o `padel detect`")
    return cmd


def _git(job: dict, repo: Path, *args: str, check: bool = True) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        p = subprocess.run([job.get("git") or "git", "-C", str(repo), *args], check=False,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=1800)
    except (OSError, subprocess.SubprocessError) as e:
        raise Prepare(f"git no se pudo ejecutar: {e}") from e
    if check and p.returncode != 0:
        raise Prepare(f"git {args[0]} falló: {(p.stderr or p.stdout).strip()[:300]}")
    return p.stdout.strip()


def _inside(path: Path, parent: Path) -> bool:
    a, b = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(parent))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def sync_repo(job: dict) -> Path:
    base, sha = Path(job["base_dir"]), job.get("sha", "")
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise Prepare("sha inválido")
    repo = base / "repo"
    data = job.get("data") or ""
    if data and _inside(Path(data), repo):
        # `git clean -ffd` borraría los datos: PC3080_DATA no puede colgar de <PC3080_DIR>\repo.
        raise Prepare("PC3080_DATA no puede estar dentro de <PC3080_DIR>/repo (git clean lo borraría)")
    bundle = Path(job.get("bundle") or Path(job["run_dir"]) / "repo.bundle")
    if not bundle.is_file():
        raise Prepare("falta repo.bundle")
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        _git(job, repo, "init", "-q")
    _git(job, repo, "config", "core.autocrlf", "false")
    _git(job, repo, "fetch", "-q", "--no-tags", str(bundle), "+HEAD:refs/padel/sync")
    if _git(job, repo, "rev-parse", "refs/padel/sync") != sha:
        raise Prepare("el bundle no contiene el SHA pedido")
    _git(job, repo, "checkout", "-q", "--force", "--detach", sha)
    _git(job, repo, "clean", "-ffdq")
    if _git(job, repo, "rev-parse", "HEAD") != sha or _git(job, repo, "status", "--porcelain"):
        raise Prepare("el repo del PC no quedó limpio en el SHA pedido")
    bundle.unlink(missing_ok=True)
    return repo


EXTRAS = "gpu,mlops"  # T-140: `train` registra en MLflow; cambiar los extras pide --install igual que pyproject


def ensure_install(job: dict, repo: Path, pip_cmd) -> None:
    pyproject = repo / "pyproject.toml"
    if not pyproject.is_file():
        raise Prepare("falta pyproject.toml en el repo sincronizado")
    digest = hashlib.sha256(pyproject.read_bytes()).hexdigest()
    state = Path(job["base_dir"]) / "installed.json"
    if job.get("install"):
        cmd = [*(pip_cmd or [job["python"], "-m", "pip"]), "install", "-e", f"{repo}[{EXTRAS}]"]
        sys.stdout.flush()
        try:
            rc = subprocess.run(cmd, check=False).returncode
        except OSError as e:
            raise Prepare(f"pip no se pudo ejecutar: {e}") from e
        if rc != 0:
            raise Prepare(f"pip install falló (código {rc})")
        state.write_text(json.dumps({"pyproject_sha256": digest, "extras": EXTRAS}), encoding="utf-8")
        return
    try:
        saved = json.loads(state.read_text(encoding="utf-8"))
        have, extras = saved.get("pyproject_sha256"), saved.get("extras")
    except (OSError, ValueError, AttributeError):
        have = extras = None
    if have != digest or extras != EXTRAS:
        raise Prepare(
            "pyproject.toml o los extras instalados cambiaron (o no hay instalación registrada): relanza con --install"
        )


def _padel_exe(job: dict) -> list[str]:
    py = Path(job["python"])
    return [str(py.parent / ("padel.exe" if py.suffix.lower() == ".exe" else "padel"))]


def run_job(job: dict, padel_cmd, pip_cmd) -> int:
    cmd = check_cmd(job.get("cmd"))
    repo = sync_repo(job)
    ensure_install(job, repo, pip_cmd)
    out = Path(job["run_dir"]) / "out"
    out.mkdir(parents=True, exist_ok=True)
    data = job.get("data") or ""
    argv = [t.replace("{out}", str(out)).replace("{data}", data) for t in cmd[1:]]
    full = [*(padel_cmd or _padel_exe(job)), *argv]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    sys.stdout.flush()
    try:
        return subprocess.run(full, cwd=repo, env=env, check=False).returncode
    except OSError as e:
        raise Prepare(f"no se pudo lanzar padel: {e}") from e


# --- fetch-data -------------------------------------------------------------------------------------------


def _safe_rel(rel: str) -> PurePosixPath:
    """`dest` relativo y sin `..` ni letra de unidad, se mire como ruta de Windows o de POSIX."""
    if not rel or "\x00" in rel:
        raise Prepare("dest inválido")
    for cls in (PureWindowsPath, PurePosixPath):
        p = cls(rel)
        if p.is_absolute() or p.anchor or ".." in p.parts or (cls is PureWindowsPath and p.drive):
            raise Prepare("dest tiene que ser relativo y sin `..`")
    if rel.startswith(("/", "\\")):
        raise Prepare("dest tiene que ser relativo y sin `..`")
    return PurePosixPath(rel.replace("\\", "/"))


def _hash_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _download(url: str, target: Path, opener) -> None:
    import urllib.request
    # Timeout de socket por operación (conexión y cada lectura): una descarga parada no retiene el cerrojo.
    opener = opener or (lambda u: urllib.request.urlopen(u, timeout=DOWNLOAD_TIMEOUT_S))
    part = target.with_name(target.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    h, n, nxt = hashlib.sha256(), 0, 1 << 30
    try:
        with opener(url) as resp:
            final = resp.geturl() if hasattr(resp, "geturl") else url
            if not final.startswith("https://"):
                raise Prepare("la descarga terminó en una URL que no es https (redirección)")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype.startswith("text/html"):
                raise Prepare("la respuesta es HTML (página intermedia): usa el enlace con dl=1")
            with open(part, "wb") as f:
                while chunk := resp.read(CHUNK):
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
                    if n >= nxt:
                        print(f"descargados {n >> 20} MiB", flush=True)
                        nxt += 1 << 30
        announced = resp.headers.get("Content-Length")
        if announced and announced.isdigit() and int(announced) != n:
            raise Prepare(f"descarga incompleta: {n} bytes de {int(announced)} anunciados")
        part.replace(target)
    except Prepare:
        raise
    except Exception as e:  # red, disco lleno, …: sin reintento
        raise Prepare(f"descarga fallida: {type(e).__name__}: {e}") from e
    finally:
        part.unlink(missing_ok=True)


def _unzip(zpath: Path, dest_dir: Path) -> None:
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            _safe_rel(name.rstrip("/") or "x")  # rechaza absolutas y `..` antes de extraer nada
        z.extractall(dest_dir)


def fetch_data(job: dict, opener) -> None:
    data = Path(job.get("data") or "")
    if not str(data):
        raise Prepare("falta PC3080_DATA")
    rel = _safe_rel(job.get("dest", ""))
    target = data.joinpath(*rel.parts)
    url = job.get("url")
    if url and not target.exists():
        if not url.startswith("https://"):
            raise Prepare("la URL tiene que ser https://")
        _download(url, target, opener)
    if not target.exists():
        raise Prepare("el destino no existe y no se dio URL")
    files = [target]
    if job.get("unzip"):
        dest_dir = target.with_suffix("") if target.suffix.lower() == ".zip" else target.with_name(target.name + ".d")
        try:
            _unzip(target, dest_dir)
        except zipfile.BadZipFile as e:
            raise Prepare(f"zip inválido: {e}") from e
        files = sorted(p for p in dest_dir.rglob("*") if p.is_file())
    elif target.is_dir():
        files = sorted(p for p in target.rglob("*") if p.is_file())
    for p in files:
        digest, size = _hash_file(p)
        print(f"{digest}  {size}  {p.relative_to(data).as_posix()}", flush=True)


# --- send-data --------------------------------------------------------------------------------------------
PAYLOAD = "payload.bin"  # lo que sube el runner junto al agente; se borra al acabar


def send_data(job: dict) -> None:
    """Deja `payload.bin` en `{data}/<dest>` comprobando su SHA-256. Nunca sobrescribe un fichero distinto."""
    if not job.get("data"):
        raise Prepare("falta PC3080_DATA")
    data = Path(job["data"])
    rel = _safe_rel(job.get("dest", ""))
    if str(job.get("dest", "")).replace("\\", "/").split("/")[-1] in ("", "."):
        raise Prepare("dest tiene que ser el nombre de un fichero")
    target = data.joinpath(*rel.parts)
    want = job.get("sha256", "")
    # el temporal lleva el run_id: uno ajeno (de otra ejecución cortada) ni se toca ni bloquea este envío
    part = target.with_name(f"{target.name}.{Path(job['run_dir']).name}.part")
    try:
        if target.exists():
            if target.is_file() and _hash_file(target)[0] == want:
                print(f"ya existe con el mismo SHA-256, no se escribe: {want}  {rel.as_posix()}", flush=True)
                return
            raise Prepare("el destino ya existe con otro contenido: no se sobrescribe")
        part.parent.mkdir(parents=True, exist_ok=True)
        h, n = hashlib.sha256(), 0
        try:
            with open(Path(job["run_dir"]) / PAYLOAD, "rb") as src, open(part, "wb") as out:
                while chunk := src.read(CHUNK):
                    out.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
            if h.hexdigest() != want:
                raise Prepare("el fichero llegó alterado (SHA-256 distinto del enviado)")
            part.replace(target)
        finally:
            with contextlib.suppress(OSError):
                part.unlink()
    except OSError as e:  # disco lleno, permisos, …: sin la ruta del PC
        raise Prepare(f"no se pudo escribir el destino: {type(e).__name__}: {e.strerror}") from e
    print(f"{want}  {n}  {rel.as_posix()}", flush=True)


def main(argv: list[str], *, padel_cmd=None, pip_cmd=None, opener=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass  # capturada por pytest o sin reconfigure
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    nonce = job["nonce"]
    base = Path(job["base_dir"])
    try:
        base.mkdir(parents=True, exist_ok=True)
        lock = _lock(base / "agent.lock")
    except OSError as e:
        _emit(nonce, {"phase": "prepare", "reason": f"no se pudo tomar el cerrojo: {e}"})
        return 0
    payload = Path(job["run_dir"]) / PAYLOAD if job.get("action") == "send-data" else None
    if lock is None:
        if payload is not None:
            payload.unlink(missing_ok=True)  # es de esta ejecución: no se queda en el disco del PC
        _emit(nonce, {"phase": "busy"})
        return 0
    try:
        if job.get("action") == "fetch-data":
            fetch_data(job, opener)
            rc = 0
        elif payload is not None:
            try:
                send_data(job)
            finally:
                payload.unlink(missing_ok=True)
            rc = 0
        elif job.get("action") == "run":
            rc = run_job(job, padel_cmd, pip_cmd)
        else:
            raise Prepare("acción desconocida")
        _emit(nonce, {"phase": "done", "rc": rc})
    except Prepare as e:
        _emit(nonce, {"phase": "prepare", "reason": str(e)})
    except Exception as e:  # noqa: BLE001 - nada se escapa sin marcador: el runner lo trataría como corte
        _emit(nonce, {"phase": "prepare", "reason": f"{type(e).__name__}: {e}"})
    finally:
        _unlock(lock)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
