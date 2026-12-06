#!/usr/bin/env python3
"""Carriles paralelos: worktrees de git en HEAD separado, fuera del repo, cada uno con su `.venv`.

  lanes.py [--root RUTA] setup [--count N] [--skip-install]   -> crea o repara los carriles
  lanes.py [--root RUTA] status                               -> una línea por carril

`setup` nunca borra nada: un carril sucio (cambios rastreados) se aparca en el stash, una rama abierta
se suelta con `git switch --detach origin/main` y lo no rastreado no se toca. La orden `run` (reparto de
pasos de `/sprint next` entre carriles) se añade en la tarea 7.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import harnesslib as hl


def lanes_root(root: Path, cfg: dict) -> Path:
    """Carpeta que contiene los carriles: `lanes.root` o, vacío, `<padre>/<nombre>-lanes`."""
    custom = hl.lanes_config(cfg)["root"]
    return Path(custom) if custom else root.parent / f"{root.name}-lanes"


def lane_path(root: Path, cfg: dict, k: int) -> Path:
    return lanes_root(root, cfg) / f"lane-{k}"


def venv_commands(lane: Path) -> list[list[str]]:
    """Órdenes (con `cwd=lane`) que crean el venv del carril e instalan el proyecto."""
    return [
        ["python3", "-m", "venv", str(lane / ".venv")],
        [str(lane / ".venv/bin/pip"), "install", "-q", "-e", ".[dev]"],
    ]


def _git(path: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(path), *args], check=True, text=True,
                          capture_output=True).stdout


def _is_dirty(lane: Path) -> bool:
    return bool(_git(lane, "status", "--porcelain", "--untracked-files=no").strip())


def ensure_lane(root: Path, lane: Path, install: bool) -> str:
    """Deja el carril en `origin/main` y separado. Devuelve `created`, `repaired` u `ok`."""
    _git(root, "fetch", "-q", "origin", "main")
    if not (lane / ".git").exists():
        lane.parent.mkdir(parents=True, exist_ok=True)
        try:
            _git(root, "worktree", "add", "--detach", str(lane), "origin/main")
        except subprocess.CalledProcessError as e:
            raise hl.Refusal("lane-path", f"{lane} existe y no es un worktree: {e.stderr.strip()}") from None
        if install:
            for cmd in venv_commands(lane):
                subprocess.run(cmd, cwd=lane, check=True)
        return "created"
    state = "ok"
    if _is_dirty(lane):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        _git(lane, "stash", "push", "-m", f"harness: carril {lane.name} sucio {stamp}")
        state = "repaired"
    if _git(lane, "branch", "--show-current").strip():
        state = "repaired"
    _git(lane, "switch", "-q", "--detach", "origin/main")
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
    a = ap.parse_args()
    root = a.root.resolve()
    cfg = hl.load_config(root)
    count = getattr(a, "count", None) or hl.lanes_config(cfg)["count"]
    if a.cmd == "setup":
        for k in range(1, count + 1):
            lane = lane_path(root, cfg, k)
            print(f"lane-{k}: {ensure_lane(root, lane, not a.skip_install)} ({lane})")
    else:
        for k in range(1, count + 1):
            print(status_line(root, cfg, k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
