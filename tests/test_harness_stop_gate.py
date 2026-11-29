"""Hook `stop_gate.sh` en caja negra: repo git temporal con pytest/ruff simulados (T-199)."""

from __future__ import annotations

import json
import stat
import subprocess
import uuid
from pathlib import Path

import pytest
from harness_fakes import ROOT, git, harness_env, init_repo

HOOK = ROOT / "scripts/harness/hooks/stop_gate.sh"


@pytest.fixture
def sessions():
    ids: list[str] = []
    yield ids
    for s in ids:
        Path(f"/tmp/padel-stop-gate-{s}").unlink(missing_ok=True)


@pytest.fixture
def repo(tmp_path):
    env = harness_env(tmp_path)
    r = tmp_path / "repo"
    init_repo(r, {"src/x.py": "x = 1\n", "tests/t.py": "", "README.md": "a\n"}, env)
    # El último commit sólo toca README.md: `git diff HEAD~1 -- src tests` queda vacío.
    (r / "README.md").write_text("b\n")
    git(r, "commit", "-qam", "docs", env=env)
    for tool, var in (("pytest", "FAKE_PYTEST_RC"), ("ruff", "FAKE_RUFF_RC")):
        f = r / ".venv/bin" / tool
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f'#!/bin/sh\necho "{tool}" >> "{tmp_path}/{tool}.log"\nexit "${{{var}:-0}}"\n')
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    return r


def new_session(sessions) -> str:
    s = str(uuid.uuid4())
    sessions.append(s)
    return s


def change(repo: Path) -> None:
    (repo / "src/x.py").write_text("x = 2\n")


def call(repo: Path, session: str, **extra: str) -> subprocess.CompletedProcess:
    env = harness_env(repo.parent, CLAUDE_PROJECT_DIR=str(repo), **extra)
    return subprocess.run(["bash", str(HOOK)], input=json.dumps({"session_id": session}), env=env,
                          text=True, capture_output=True, timeout=60, check=False)


def runs(repo: Path, tool: str) -> int:
    f = repo.parent / f"{tool}.log"
    return len(f.read_text().splitlines()) if f.exists() else 0


def test_sg1_red_gate_blocks_three_times_then_lets_finish(repo, sessions):
    change(repo)
    s = new_session(sessions)
    rs = [call(repo, s, FAKE_PYTEST_RC="1") for _ in range(4)]
    assert [r.returncode for r in rs] == [2, 2, 2, 0]
    assert all("GATE ROJO" in r.stderr for r in rs[:3])
    assert "máximo de reintentos" in rs[3].stderr
    assert runs(repo, "pytest") == 3


def test_sg2_green_gate_removes_counter(repo, sessions):
    change(repo)
    s = new_session(sessions)
    assert call(repo, s, FAKE_PYTEST_RC="1").returncode == 2
    assert Path(f"/tmp/padel-stop-gate-{s}").read_text().strip() == "1"
    assert call(repo, s, FAKE_PYTEST_RC="0").returncode == 0
    assert not Path(f"/tmp/padel-stop-gate-{s}").exists()


def test_sg3_no_code_changes_skips_pytest(repo, sessions):
    r = call(repo, new_session(sessions), FAKE_PYTEST_RC="1")
    assert r.returncode == 0
    assert runs(repo, "pytest") == 0


def test_sg4_counter_is_per_session(repo, sessions):
    change(repo)
    a, b = new_session(sessions), new_session(sessions)
    assert [call(repo, a, FAKE_PYTEST_RC="1").returncode for _ in range(3)] == [2, 2, 2]
    assert call(repo, a, FAKE_PYTEST_RC="1").returncode == 0
    r = call(repo, b, FAKE_PYTEST_RC="1")
    assert r.returncode == 2 and "GATE ROJO" in r.stderr


def test_sg5_no_tests_collected_is_not_a_failure(repo, sessions):
    change(repo)
    r = call(repo, new_session(sessions), FAKE_PYTEST_RC="5", FAKE_RUFF_RC="0")
    assert r.returncode == 0
    assert runs(repo, "pytest") == 1
