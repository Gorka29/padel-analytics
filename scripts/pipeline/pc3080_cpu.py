"""Medidas largas de CPU en el Linux (WSL) del PC `pc3080`, lanzadas desde el Mac (T-319, ADR-050).

    .venv/bin/python scripts/pipeline/pc3080_cpu.py launch --minutes 90 -- scripts/experiments/sides_eval.py dev …

Lee `configs/remote.env` como `pc3080.py`, más PC3080_WSL_PYTHON. La página de uso es `docs/harness/PC_MEASURES.md`.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from padel.gpuq.remote import default_env_path, parse_env_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import pc3080 as pc
import pc3080_cpu_agent as agent

CONTROL_TIMEOUT_S = 45.0  # es lo que detecta el PC apagado: nunca más de 60 s


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # un argumento mal escrito es configuración (78), no el 2 de argparse
        raise pc.Fail(pc.EXIT_CONFIG, message)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="pc3080_cpu.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch", help="lanza una medida (tras `--`) y sale cuando ha arrancado")
    la.add_argument("--minutes", help="duración máxima, obligatoria: al cumplirse la corta el propio PC")
    return p


def _load(environ) -> tuple[pc.Config, str]:
    path = default_env_path(environ)
    if not path.is_file():
        raise pc.Fail(pc.EXIT_CONFIG, "falta remote.env (copia configs/remote.env.example)")
    env = parse_env_file(path)
    cfg = pc.load_config(env)
    wsl = env.get("PC3080_WSL_PYTHON", "")
    if not wsl:
        raise pc.Fail(pc.EXIT_CONFIG, "falta PC3080_WSL_PYTHON en remote.env")
    if (not pc.SAFE.fullmatch(wsl) or wsl.startswith("/") or "\\" in wsl or ":" in wsl
            or ".." in wsl.split("/")):
        raise pc.Fail(pc.EXIT_CONFIG, "PC3080_WSL_PYTHON tiene que ser relativo a la carpeta personal de Linux, "
                                      "sin `..` ni espacios")
    return cfg, wsl if "/" in wsl else f"./{wsl}"


def _cmd_launch(a: argparse.Namespace, cmd: list[str], root: Path, environ) -> int:
    try:
        agent.check_measure(cmd)
    except agent.Reject as e:
        raise pc.Fail(pc.EXIT_CONFIG, str(e)) from None
    if a.minutes is None or not re.fullmatch(r"[1-9]\d{0,6}", a.minutes, re.ASCII):
        raise pc.Fail(pc.EXIT_CONFIG, "falta --minutes N (entero >= 1): la duración máxima es obligatoria")
    _load(environ)
    if pc._git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise pc.Fail(pc.EXIT_CONFIG, "hay cambios sin commit o ficheros sin seguimiento: haz commit antes de lanzar")
    raise pc.Fail(pc.EXIT_PREPARE, "lanzamiento sin implementar")


def main(argv: list[str] | None = None, *, root: Path | None = None, environ=os.environ) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    try:
        a = _parser().parse_args(argv)
        return _cmd_launch(a, cmd, root or ROOT, environ)
    except pc.Fail as e:
        print(f"pc3080-cpu: {e.message}", file=sys.stderr, flush=True)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
