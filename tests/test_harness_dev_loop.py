"""Regresiones de `scripts/harness/dev_loop.sh` vistas en macOS (bash 3.2, sin `timeout` de GNU).

Unas pruebas extraen funciones sueltas del script y las ejecutan en bash; las DL1-DL7 ejecutan el bucle
completo con un `claude` simulado (sin red ni `claude` real).
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from harness_fakes import run_dev_loop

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


# ---------------------------------------------------------------- bucle completo con `claude` simulado

def _res(verdict: str) -> dict:
    return {"result": f"hecho\nRESULT: tl T-001 — {verdict}"}


def _log(tmp_path: Path) -> str:
    return (tmp_path / "repo/.harness/dev_loop.log").read_text()


def _check_argv(calls: list[dict]) -> None:
    for c in calls:
        assert "-p" in c["argv"] and any(a.startswith("/sprint next") for a in c["argv"])
        assert "--output-format" in c["argv"] and "stream-json" in c["argv"]


def _no_gh(tmp_path: Path) -> None:
    assert not (tmp_path / "gh.log").exists()


def test_dl1_idle_ends_loop(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1
    assert "Nada accionable" in _log(tmp_path)
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl2_locked_ends_loop(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("locked")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 1
    assert "bloqueo del sprint" in _log(tmp_path)
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl3_waiting_sleeps_then_continues(tmp_path):
    p, calls, sleeps = run_dev_loop(tmp_path, [_res("waiting"), _res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    assert sleeps == ["7"]
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl4_too_many_failures_stops_with_2(tmp_path):
    p, calls, _ = run_dev_loop(tmp_path, [_res("failed"), _res("failed"), _res("idle")])
    assert p.returncode == 2, p.stderr
    assert len(calls) == 2
    assert "Demasiados fallos" in _log(tmp_path)
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl5_usage_limit_without_reset_waits_and_repeats_step(tmp_path):
    limit = {"result": "Claude AI usage limit reached", "is_error": True}
    p, calls, sleeps = run_dev_loop(tmp_path, [limit, _res("idle")], MAX_ITERS="1")
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    assert sleeps == ["11"]
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl6_usage_limit_with_reset_waits_until_reset_plus_60(tmp_path):
    # Reinicio lejano: la espera esperada es (reset - ahora) + 60. Se admiten hasta 30 s de retraso del runner
    # (init_repo + commits + arranque) y aun así un sleep sin el +60 (<= 3000) o con otro margen falla.
    reset = int(time.time()) + 3000
    limit = {"result": f"Claude AI usage limit reached|{reset}", "is_error": True}
    p, calls, sleeps = run_dev_loop(tmp_path, [limit, _res("idle")], MAX_ITERS="1")
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    assert len(sleeps) == 1 and 3030 <= int(sleeps[0]) <= 3061, sleeps
    _check_argv(calls)
    _no_gh(tmp_path)


def test_dl7_leftovers_tracked_are_stashed_untracked_stay(tmp_path):
    dirty = {"result": "sin veredicto", "touch": ["a.txt", "notas.md"]}
    p, calls, _ = run_dev_loop(tmp_path, [dirty, _res("idle")])
    assert p.returncode == 0, p.stderr
    assert len(calls) == 2
    repo = tmp_path / "repo"
    stashes = bash("git stash list", cwd=repo).stdout
    assert "harness: paso 1 interrumpido" in stashes
    shown = bash("git stash show --name-only stash@{0}", cwd=repo).stdout
    assert shown.split() == ["a.txt"]
    assert (repo / "notas.md").exists()
    assert (repo / "a.txt").read_text() == "a\n"
    _check_argv(calls)
    _no_gh(tmp_path)
