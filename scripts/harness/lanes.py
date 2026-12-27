#!/usr/bin/env python3
"""Carriles paralelos: worktrees de git en HEAD separado, fuera del repo, cada uno con su `.venv`.

  lanes.py [--root RUTA] setup [--count N] [--skip-install]   -> crea o repara los carriles
  lanes.py [--root RUTA] status                               -> una línea por carril
  lanes.py [--root RUTA] run [--count N] [--allow TAGS]       -> repartidor (ver lanes_run.py)

`setup` nunca borra nada: un carril sucio (cambios rastreados) se aparca en el stash, una rama abierta
se suelta con `git switch --detach origin/main` y lo no rastreado no se toca. `run` reparte pasos de
`/sprint next --item X --row R` entre los carriles; su bucle vive en `lanes_run.py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import harnesslib as hl


def lanes_root(root: Path, cfg: dict) -> Path:
    """Carpeta que contiene los carriles: `lanes.root` o, vacío, `<padre>/<nombre>-lanes`.

    El valor de la configuración admite `~` y, si es relativo, se resuelve contra `root`.
    """
    custom = hl.lanes_config(cfg)["root"]
    if not custom:
        return root.parent / f"{root.name}-lanes"
    path = Path(custom).expanduser()
    return path if path.is_absolute() else root / path


def lane_path(root: Path, cfg: dict, k: int) -> Path:
    return lanes_root(root, cfg) / f"lane-{k}"


def venv_commands(lane: Path) -> list[list[str]]:
    """Órdenes (con `cwd=lane`) que (re)crean el venv del carril e instalan el proyecto.

    Usa el intérprete que ejecuta `lanes.py` (el del `.venv` del proyecto, >=3.11), no el `python3` del PATH, que
    en macOS puede ser 3.9. `--clear` rehace un venv roto en lugar de mezclarlo.
    """
    return [
        [sys.executable, "-m", "venv", "--clear", str(lane / ".venv")],
        [str(lane / ".venv/bin/pip"), "install", "-q", "-e", ".[dev]"],
    ]


# xdist: el gate corre con `-n auto` (T-257); pytest_timeout: sin él no hay tope por test (T-304)
_VENV_PROBE = "import padel, pytest, xdist, pytest_timeout; print(padel.__file__)"


def venv_ok(lane: Path) -> bool:
    """El venv del carril vale: su python importa `padel`, `pytest`, `xdist` y `pytest_timeout`, y `padel` sale de
    `<carril>/src`.

    Se ejecuta sin `PYTHONPATH`/`PYTHONHOME`/`VIRTUAL_ENV` heredados, para medir sólo la instalación del carril.
    """
    py = lane / ".venv" / "bin" / "python"
    if not py.exists():
        return False
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    try:
        p = subprocess.run([str(py), "-c", _VENV_PROBE], cwd=lane, env=env, check=False, capture_output=True,
                           text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    lines = (p.stdout or "").strip().splitlines()
    if p.returncode != 0 or not lines:
        return False
    return Path(lines[-1]).resolve().is_relative_to((lane / "src").resolve())


def _git(path: Path, *args: str, code: str = "git") -> str:
    """Ejecuta git en `path`; un fallo sale como `Refusal` con su stderr, sin traza."""
    try:
        return subprocess.run(["git", "-C", str(path), *args], check=True, text=True,
                              capture_output=True).stdout
    except subprocess.CalledProcessError as e:
        raise hl.Refusal(code, (e.stderr or "").strip() or f"git {' '.join(args)} falló") from None


def fetch_origin(root: Path) -> None:
    _git(root, "fetch", "-q", "origin", "main", code="fetch")


def _is_dirty(lane: Path) -> bool:
    return bool(_git(lane, "status", "--porcelain", "--untracked-files=no").strip())


def _common_dir(path: Path) -> Path:
    return Path(_git(path, "rev-parse", "--path-format=absolute", "--git-common-dir",
                     code="lane-path").strip()).resolve()


def _install_venv(lane: Path, commands: list[list[str]] | None) -> None:
    """Ejecuta las órdenes de instalación y exige que el venv quede válido (`venv_ok`)."""
    for cmd in commands if commands is not None else venv_commands(lane):
        try:
            subprocess.run(cmd, cwd=lane, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise hl.Refusal("venv", (e.stderr or "").strip() or f"{cmd[0]} falló") from None
        except OSError as e:
            raise hl.Refusal("venv", f"{cmd[0]}: {e}") from None
    if not venv_ok(lane):
        raise hl.Refusal("venv", f"tras instalar, {lane}/.venv/bin/python no importa padel, pytest, xdist y "
                                 f"pytest_timeout desde {lane}/src")


def ensure_lane(root: Path, lane: Path, install: bool, fetch: bool = True,
                commands: list[list[str]] | None = None) -> str:
    """Deja el carril en `origin/main` y separado. Devuelve `created`, `repaired` u `ok`.

    `fetch=False` si el llamante ya actualizó `origin/main`; `commands` sustituye a `venv_commands`.
    """
    if fetch:
        fetch_origin(root)
    if not (lane / ".git").exists():
        lane.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["git", "-C", str(root), "worktree", "add", "--detach", str(lane), "origin/main"],
                           check=True, text=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            raise hl.Refusal("lane-path", f"{lane} existe y no es un worktree: {(e.stderr or '').strip()}") from None
        if install:
            _install_venv(lane, commands)
        return "created"
    if _common_dir(lane) != _common_dir(root):
        raise hl.Refusal("lane-path", f"{lane} es un repositorio ajeno a {root}: no se toca")
    state = "ok"
    # Commits que sólo alcanza HEAD (carril separado): se salvan en una rama antes de moverlo.
    if _git(lane, "rev-list", "-n1", "HEAD", "--not", "--exclude=HEAD", "--all").strip():
        rescue = f"rescue/{lane.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        _git(lane, "branch", rescue, "HEAD")
        print(f"{lane.name}: commits sin rama salvados en {rescue}")
        state = "repaired"
    if _is_dirty(lane):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        _git(lane, "stash", "push", "-m", f"harness: carril {lane.name} sucio {stamp}")
        state = "repaired"
    if _git(lane, "branch", "--show-current").strip():
        state = "repaired"
    _git(lane, "switch", "-q", "--detach", "origin/main")
    if install and not venv_ok(lane):
        _install_venv(lane, commands)
        state = "repaired"
    return state


def status_line(root: Path, cfg: dict, k: int) -> str:
    lane = lane_path(root, cfg, k)
    if not (lane / ".git").exists():
        return f"lane-{k}  (no creado)"
    sha = _git(lane, "rev-parse", "--short=7", "HEAD").strip()
    branch = _git(lane, "branch", "--show-current").strip() or "detached"
    return f"lane-{k}  {sha}  {branch}  {'sucio' if _is_dirty(lane) else 'limpio'}"


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=hl.ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_setup = sub.add_parser("setup", help="crea o repara los carriles")
    p_setup.add_argument("--count", type=int)
    p_setup.add_argument("--skip-install", action="store_true")
    sub.add_parser("status", help="estado de cada carril")
    p_run = sub.add_parser("run", help="reparte pasos de /sprint next entre los carriles")
    p_run.add_argument("--count", type=int)
    p_run.add_argument("--allow", default=None, help="etiquetas bloqueantes permitidas, p. ej. gpu,data")
    a = ap.parse_args()
    root = a.root.resolve()
    cfg = hl.load_config(root)
    count = getattr(a, "count", None)
    if count is None and os.environ.get("LANES", ""):
        if not os.environ["LANES"].isdigit():
            raise hl.Refusal("usage", f"LANES debe ser un entero (recibido «{os.environ['LANES']}»)")
        count = int(os.environ["LANES"])
    if count is None:
        count = hl.lanes_config(cfg)["count"]
    if count < 1:
        raise hl.Refusal("usage", f"--count debe ser >= 1 (recibido {count})")
    if a.cmd == "run":
        import lanes_run

        allow = a.allow if a.allow is not None else os.environ.get("ALLOW_TAGS", "")
        return lanes_run.run(root, cfg, count, allow)
    if a.cmd == "setup":
        fetch_origin(root)
        for k in range(1, count + 1):
            lane = lane_path(root, cfg, k)
            print(f"lane-{k}: {ensure_lane(root, lane, not a.skip_install, fetch=False)} ({lane})")
    else:
        for k in range(1, count + 1):
            print(status_line(root, cfg, k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
