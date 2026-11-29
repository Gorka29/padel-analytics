"""Ayudas para probar los scripts del harness en cajas negras: repo git temporal y órdenes simuladas.

Todo el entorno del subproceso se construye desde cero (no se hereda `os.environ`): sin API key, sin token
y sin red posible por accidente. `gh` simulado falla con 97 y anota la llamada.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE_CLAUDE = ROOT / "tests/fakes/fake_claude.py"
DEV_LOOP = ROOT / "scripts/harness/dev_loop.sh"
LEDGER_HEADER = ["timestamp", "step", "verdict", "num_turns", "duration_ms", "input_tokens",
                 "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]
LEDGER = ROOT / "scripts/harness/ledger.py"


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def fake_bin(tmp: Path) -> Path:
    """`bin/` con `claude`, `python3`, `sleep` (anota y no espera) y `gh` (falla con 97)."""
    b = tmp / "bin"
    _script(b / "claude", f'exec "{sys.executable}" "{FAKE_CLAUDE}" "$@"\n')
    _script(b / "python3", f'exec "{sys.executable}" "$@"\n')
    _script(b / "sleep", f'echo "$@" >> "{tmp}/sleep.log"\nexit 0\n')
    _script(b / "gh", f'echo "$@" >> "{tmp}/gh.log"\nexit 97\n')
    return b


def harness_env(tmp: Path, **extra: str) -> dict:
    home = tmp / "home"
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    git_dir = str(Path(shutil.which("git")).parent)
    env = {
        "PATH": os.pathsep.join([str(tmp / "bin"), git_dir, "/usr/bin", "/bin"]),
        "HOME": str(home),
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x",
        "LANG": "en_US.UTF-8",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    env.update(extra)
    return env


def git(repo: Path, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, env=env, check=True)


def init_repo(repo: Path, files: dict[str, str], env: dict | None = None) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    env = env or harness_env(repo.parent)
    git(repo, "init", "-q", "-b", "main", env=env)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    git(repo, "add", "-A", env=env)
    git(repo, "commit", "-qm", "base", env=env)


def run_dev_loop(tmp: Path, scenario: list[dict], ledger_rows: list[list[str]] | None = None,
                 **env_extra: str):
    """Ejecuta una copia de `dev_loop.sh` en `tmp/repo`. Devuelve (proceso, llamadas a claude, esperas).

    `ledger_rows` siembra `.harness/ledger.csv` (con la cabecera fija) antes de lanzar.
    """
    fake_bin(tmp)
    repo = tmp / "repo"
    scenario_file = tmp / "scenario.json"
    scenario_file.write_text(json.dumps(scenario))
    state = tmp / "state"
    knobs = {"MAX_ITERS": "5", "WAIT_SLEEP": "7", "LIMIT_SLEEP": "11", "ITER_TIMEOUT": "60", "MAX_FAILS": "2"}
    knobs.update(env_extra)
    env = harness_env(tmp, FAKE_CLAUDE_SCENARIO=str(scenario_file), FAKE_CLAUDE_STATE=str(state), **knobs)
    init_repo(repo, {"a.txt": "a\n"}, env)
    sh = repo / "scripts/harness"
    sh.mkdir(parents=True)
    shutil.copy(DEV_LOOP, sh / "dev_loop.sh")
    shutil.copy(LEDGER, sh / "ledger.py")
    (sh / "doctor.py").write_text("import sys\nsys.exit(0)\n")
    _script(sh / "backlog.py", "echo resumen simulado\n")
    _script(repo / ".venv/bin/pytest", 'exit 0\n')
    _script(repo / ".venv/bin/python", f'exec "{sys.executable}" "$@"\n')
    git(repo, "add", "-A", "scripts", env=env)
    git(repo, "commit", "-qm", "harness", env=env)
    if ledger_rows is not None:
        (repo / ".harness").mkdir(exist_ok=True)
        with (repo / ".harness/ledger.csv").open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(LEDGER_HEADER)
            w.writerows(ledger_rows)
    proc = subprocess.run(["bash", str(sh / "dev_loop.sh")], cwd=repo, env=env, text=True,
                          capture_output=True, timeout=120, check=False)
    calls_file = state / "calls.jsonl"
    calls = [json.loads(line) for line in calls_file.read_text().splitlines()] if calls_file.exists() else []
    sleep_log = tmp / "sleep.log"
    sleeps = sleep_log.read_text().split() if sleep_log.exists() else []
    return proc, calls, sleeps
