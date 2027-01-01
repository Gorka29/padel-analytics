"""`wsl.exe` falso (T-319): sólo `--cd ~ --exec programa args…`, sobre la carpeta `$FAKE_WSL_HOME`.

Como el real, no hereda el entorno de Windows: el programa recibe uno propio, con el usuario de Linux `FAKE_USER`.
Se sustituye a sí mismo por el programa (misma entrada estándar). Para los tests, sólo en la acción `linux`:
`$FAKE_WSL_DELAY` tarda esos segundos en arrancar (sale antes si se cierra la entrada) y `$FAKE_WSL_ABSENT` es una
librería que el programa no encuentra instalada.
"""

import os
import select
import sys

FAKE_USER = "pingu_linux"
ABSENT = """
import importlib.metadata as m, runpy, sys
real, gone = m.version, sys.argv[1]
def version(name):
    if name == gone:
        raise m.PackageNotFoundError(name)
    return real(name)
m.version = version
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

# `count` en un Mac: el `/proc` es el de `$FAKE_PROC`
FAKE_PROC = """
import importlib.util, os, pathlib, sys
spec = importlib.util.spec_from_file_location("agente", sys.argv[2])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.PROC = pathlib.Path(sys.argv[1])
if mod.PROC.is_dir():  # como el real, lista al propio proceso
    own = mod.PROC / str(os.getpid())
    own.mkdir(exist_ok=True)
    (own / "environ").write_bytes(b"A=1")
sys.exit(mod.main(sys.argv[3:]))
"""

args = sys.argv[1:]
if args[:3] != ["--cd", "~", "--exec"]:
    print("fake_wsl: orden no esperada", file=sys.stderr)
    sys.exit(1)
program, *rest = args[3:]
home = os.environ["FAKE_WSL_HOME"]
os.chdir(home)
if "linux" in rest:
    delay = float(os.environ.get("FAKE_WSL_DELAY") or 0)
    if delay and select.select([0], [], [], delay)[0]:
        sys.exit(1)
    if os.environ.get("FAKE_WSL_ABSENT"):
        rest = ["-c", ABSENT, os.environ["FAKE_WSL_ABSENT"], *rest]
if "count" in rest and os.environ.get("FAKE_PROC"):
    rest = ["-c", FAKE_PROC, os.environ["FAKE_PROC"], *rest]
if "count" in rest or "sweep" in rest:
    rest = ["-S", *rest]  # sólo biblioteca estándar: arrancan antes (SC14)
env = {"HOME": home, "PATH": os.environ["PATH"], "LANG": "C.UTF-8", "USER": FAKE_USER, "LOGNAME": FAKE_USER}
os.execve(program, [program, *rest], env)
