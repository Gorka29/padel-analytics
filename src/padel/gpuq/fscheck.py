"""`gpuq fscheck` (T-226): ¿el sistema de ficheros de la cola soporta lo que la cola necesita?

Tres pruebas con resultado verificable, en un directorio propio `<raíz>/.fscheck-XXXX` que se borra siempre:
`flock` exclusivo entre dos procesos, `os.rename` dentro del directorio y `os.replace` sobre un fichero existente.
No abre `gpu.lock`, `ledger.csv` ni los directorios de estado: puede ejecutarse con el worker en marcha.
Un `fscheck` OK no autoriza dos pods: ADR-016 sólo acepta un pod y un worker, y la prueba de `flock` es entre dos
procesos del mismo pod.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from .config import fs_warning

CHILD_TIMEOUT_S = 10.0  # tope del proceso hijo: unos ms medidos en disco local; >= 100x

# El hijo responde `busy` ante cualquier OSError; si no era un flock ocupado, la comprobación `got` posterior
# (tras soltarlo) no lo obtiene y lo convierte en FALLO.
_CHILD = (
    "import fcntl, sys\n"
    "f = open(sys.argv[1], 'a+')\n"
    "try:\n"
    "    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "    print('got')\n"
    "except OSError:\n"
    "    print('busy')\n"
)


def _child(path: Path, timeout: float) -> str:
    """Respuesta del hijo (`got`/`busy`); agotado el tope o con otro resultado, lanza OSError con el motivo."""
    try:
        r = subprocess.run([sys.executable, "-c", _CHILD, str(path)], capture_output=True, text=True,
                           timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise OSError(f"el proceso hijo no respondió en {timeout:g} s") from None
    out = r.stdout.strip()
    if r.returncode != 0 or out not in ("got", "busy"):
        raise OSError(f"respuesta inesperada del hijo (rc={r.returncode}): {out[:40]!r}")
    return out


def _check_flock(work: Path, flock: Callable, timeout: float) -> None:
    path = work / "flock"
    with open(path, "a+") as f:
        flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = _child(path, timeout)
        if held != "busy":
            raise OSError("el segundo proceso obtuvo el flock mientras el primero lo tenía")
        flock(f, fcntl.LOCK_UN)
        freed = _child(path, timeout)
        if freed != "got":
            raise OSError("el flock no se liberó al soltarlo")


def _check_rename(work: Path, rename: Callable) -> None:
    d = work / "rename"
    (d / "b").mkdir(parents=True)
    (d / ".tmp-x").mkdir()
    (d / ".tmp-x" / "f").write_text("contenido-1")
    rename(d / ".tmp-x", d / "x")
    if (d / ".tmp-x").exists() or (d / "x" / "f").read_text() != "contenido-1":
        raise OSError("rename de .tmp-x a x no dejó el resultado esperado")
    (d / "a" / "x").mkdir(parents=True)
    (d / "a" / "x" / "f").write_text("contenido-2")
    rename(d / "a" / "x", d / "b" / "x")
    if (d / "a" / "x").exists() or (d / "b" / "x" / "f").read_text() != "contenido-2":
        raise OSError("rename de a/x a b/x no dejó el resultado esperado")


def _check_replace(work: Path, replace: Callable) -> None:
    dst, tmp = work / "replace.txt", work / "replace.txt.tmp"
    dst.write_text("viejo")
    tmp.write_text("nuevo")
    replace(tmp, dst)
    if tmp.exists() or dst.read_text() != "nuevo":
        raise OSError("replace no dejó el contenido nuevo o conservó el temporal")


def run(root: Path, *, flock: Callable = fcntl.flock, rename: Callable = os.rename,
        replace: Callable = os.replace, child_timeout: float = CHILD_TIMEOUT_S) -> int:
    """Ejecuta las tres pruebas en `root`. 0 sólo con las tres OK; 1 si no. Los argumentos permiten inyectar fallos."""
    if not root.is_dir():
        print(f"gpuq: ERROR la raíz {root} no es un directorio", file=sys.stderr)
        return 1
    try:
        work = Path(tempfile.mkdtemp(prefix=".fscheck-", dir=root))
    except OSError as e:
        print(f"gpuq: ERROR no se puede escribir en {root}: {e}", file=sys.stderr)
        return 1
    print(f"raíz: {root}")
    warn = fs_warning(root)
    if warn:
        print(f"AVISO: {warn}")
    checks: list[tuple[str, Callable[[], None]]] = [
        ("flock", lambda: _check_flock(work, flock, child_timeout)),
        ("rename", lambda: _check_rename(work, rename)),
        ("replace", lambda: _check_replace(work, replace)),
    ]
    ok = True
    try:
        for name, fn in checks:
            try:
                fn()
                print(f"{name}: OK")
            except (OSError, ValueError) as e:  # ValueError: UnicodeDecodeError con bytes no UTF-8
                ok = False
                print(f"{name}: FALLO ({e})")
    finally:
        try:
            shutil.rmtree(work)
        except OSError as e:
            print(f"AVISO: no se pudo borrar {work}: {e}; bórralo a mano")
    print("fscheck: " + ("OK" if ok else "FALLO"))
    return 0 if ok else 1
