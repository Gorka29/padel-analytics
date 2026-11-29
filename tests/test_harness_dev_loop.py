"""Regresiones de `scripts/harness/dev_loop.sh` vistas en macOS (bash 3.2, sin `timeout` de GNU).

Se extraen las funciones del script y se ejecutan en bash: sin red y sin `claude`.
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_LOOP = ROOT / "scripts/harness/dev_loop.sh"


def function_source(name: str) -> str:
    text = DEV_LOOP.read_text()
    start = text.index(f"{name}() {{")
    return text[start:text.index("\n}\n", start) + 3]


def bash(script: str, cwd: Path = ROOT, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], cwd=cwd, text=True, capture_output=True, env=env,
                          timeout=60, check=False)


def test_no_variable_glued_to_non_ascii_in_shell_scripts():
    """bash 3.2 (macOS) toma los bytes de `«` como parte del nombre: `$name«` es otra variable."""
    bad = []
    for sh in ROOT.glob("scripts/**/*.sh"):
        for n, line in enumerate(sh.read_text().splitlines(), 1):
            if re.search(r"\$[A-Za-z_][A-Za-z0-9_]*[^\x00-\x7F]", line):
                bad.append(f"{sh.relative_to(ROOT)}:{n}")
    assert not bad, f"usa ${{var}} delante de caracteres no ASCII: {bad}"


def test_perl_timeout_passes_exit_code_and_kills_on_deadline():
    fn = function_source("run_with_timeout")
    env = {"PATH": "/usr/bin:/bin", "RWT_FORCE_PERL": "1"}
    r = bash(fn + "run_with_timeout 5 sh -c 'exit 3'", env=env)
    assert r.returncode == 3, r.stderr
    t0 = time.monotonic()
    r = bash(fn + "run_with_timeout 1 sleep 30", env=env)
    assert r.returncode == 124, r.stderr
    assert time.monotonic() - t0 < 8
    r = bash(fn + "run_with_timeout 5 no-existe-esta-orden", env=env)
    assert r.returncode == 127


def test_leftovers_stash_tracked_changes_and_never_touch_untracked(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x"}
    setup = ("git init -q -b main && echo a > a.txt && git add a.txt && git commit -qm base && "
             "mkdir -p clon && (cd clon && git init -q && echo x > x && git add x && git commit -qm x) && "
             "echo notas > notas.md && echo cambio >> a.txt")
    assert bash(setup, cwd=tmp_path, env=env).returncode == 0
    script = 'log() { echo "$*"; }\n' + function_source("save_leftovers") + "save_leftovers 1"
    r = bash(script, cwd=tmp_path, env=env)
    assert r.returncode == 0, r.stderr
    assert "unbound variable" not in r.stderr
    assert (tmp_path / "notas.md").exists() and (tmp_path / "clon/x").exists()
    assert (tmp_path / "a.txt").read_text() == "a\n"
    stashes = bash("git stash list", cwd=tmp_path, env=env).stdout
    assert "harness: paso 1 interrumpido" in stashes
    shown = bash("git stash show --include-untracked --name-only stash@{0}", cwd=tmp_path, env=env).stdout
    assert shown.split() == ["a.txt"]
