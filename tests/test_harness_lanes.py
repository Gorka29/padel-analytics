"""Tests del repartidor de carriles (`scripts/harness/lanes.py`) y de su `claude` simulado."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from harness_fakes import FAKE_CLAUDE, ROOT, git, harness_env, init_repo

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl
import lanes

LANES_PY = ROOT / "scripts" / "harness" / "lanes.py"


def _run_fake(tmp_path, item: str, extra: str = "") -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["FAKE_CLAUDE_SCENARIO"] = str(tmp_path / "scenario.json")
    env["FAKE_CLAUDE_STATE"] = str(tmp_path / "state")
    prompt = f"/sprint next --item {item} --row 21 {extra}".strip()
    return subprocess.run(
        [sys.executable, str(FAKE_CLAUDE), "-p", prompt],
        env=env, cwd=tmp_path, capture_output=True, text=True, check=False,
    )


def test_fake_claude_keyed_scenario(tmp_path):
    """Guion por elemento: cada `--item` consume su propia lista; `sleep_s` y `start`/`end` quedan registrados."""
    scenario = {
        "T-1": [{"result": "uno-a"}, {"result": "uno-b"}],
        "T-2": [{"result": "dos-a", "sleep_s": 0.2}],
        "T-3,T-4": [{"result": "par"}],
    }
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))

    def result_of(p):
        evs = [json.loads(line) for line in p.stdout.splitlines()]
        return next(e["result"] for e in evs if e["type"] == "result")

    assert result_of(_run_fake(tmp_path, "T-1")) == "uno-a"
    assert result_of(_run_fake(tmp_path, "T-2", "--allow gpu")) == "dos-a"
    assert result_of(_run_fake(tmp_path, "T-1")) == "uno-b"
    assert result_of(_run_fake(tmp_path, "T-3,T-4")) == "par"
    # T-2 sólo tenía un paso: la segunda llamada se agota (99), sin tocar el contador de T-1.
    assert _run_fake(tmp_path, "T-2").returncode == 99

    state = tmp_path / "state"
    assert (state / "counter-T-1").read_text() == "2"
    assert (state / "counter-T-2").read_text() == "2"
    assert (state / "counter-T-3_T-4").read_text() == "1"

    calls = [json.loads(line) for line in (state / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 5
    assert all({"argv", "cwd", "start", "end"} <= set(c) for c in calls)
    t2 = calls[1]
    assert t2["end"] - t2["start"] >= 0.2


def _clone_with_origin(tmp_path: Path):
    """Origen bare + clon `<tmp>/repo` con `main` publicada y la config del harness copiada."""
    env = harness_env(tmp_path)
    seed = tmp_path / "seed"
    init_repo(seed, {"a.txt": "uno\n"}, env=env)
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(tmp_path / "origin.git"), env=env)
    git(tmp_path, "clone", "-q", str(tmp_path / "origin.git"), str(tmp_path / "repo"), env=env)
    repo = tmp_path / "repo"
    (repo / ".claude").mkdir(exist_ok=True)
    shutil.copy(ROOT / ".claude" / "harness.json", repo / ".claude" / "harness.json")
    return repo, env


def _lanes(repo: Path, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(LANES_PY), "--root", str(repo), *args],
                          env=env, cwd=repo, capture_output=True, text=True, check=False)


def _setup(repo, env, count=2):
    p = _lanes(repo, env, "setup", "--count", str(count), "--skip-install")
    assert p.returncode == 0, p.stderr
    return repo.parent / "repo-lanes"


def test_setup_creates_detached_lanes_outside_repo(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    base = _setup(repo, env)
    head = git(repo, "rev-parse", "origin/main", env=env).stdout.strip()
    for k in (1, 2):
        lane = base / f"lane-{k}"
        assert lane.is_dir()
        assert git(lane, "rev-parse", "HEAD", env=env).stdout.strip() == head
        assert git(lane, "branch", "--show-current", env=env).stdout.strip() == ""
    st = _lanes(repo, env, "status")
    assert st.returncode == 0
    assert f"lane-1  {head[:7]}  detached  limpio" in st.stdout


def test_setup_repairs_dirty_lane(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    base = _setup(repo, env)
    lane = base / "lane-1"
    git(lane, "switch", "-q", "-c", "task/T-1", env=env)
    (lane / "a.txt").write_text("sucio\n")
    assert "sucio" in _lanes(repo, env, "status").stdout
    p = _lanes(repo, env, "setup", "--count", "2", "--skip-install")
    assert p.returncode == 0, p.stderr
    assert git(lane, "branch", "--show-current", env=env).stdout.strip() == ""
    assert (lane / "a.txt").read_text() == "uno\n"
    stash = git(lane, "stash", "list", env=env).stdout
    assert "harness: carril lane-1 sucio" in stash
    assert "task/T-1" in git(repo, "branch", env=env).stdout  # la rama no se borra


def test_setup_never_touches_untracked(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    base = _setup(repo, env)
    extra = base / "lane-2" / "notas.txt"
    extra.write_text("mío\n")
    _setup(repo, env)
    assert extra.read_text() == "mío\n"


def test_setup_refuses_existing_non_worktree_path(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    squat = tmp_path / "repo-lanes" / "lane-1"
    squat.mkdir(parents=True)
    (squat / "x").write_text("x")
    p = _lanes(repo, env, "setup", "--count", "1", "--skip-install")
    assert p.returncode == 1
    assert (squat / "x").read_text() == "x"


def test_status_missing_lane(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    p = _lanes(repo, env, "status")
    assert p.returncode == 0
    assert "lane-1  (no creado)" in p.stdout


def test_venv_commands_use_lane_paths(tmp_path):
    lane = tmp_path / "lane-1"
    cmds = lanes.venv_commands(lane)
    assert cmds[0] == ["python3", "-m", "venv", str(lane / ".venv")]
    assert cmds[1] == [str(lane / ".venv/bin/pip"), "install", "-q", "-e", ".[dev]"]


def test_lanes_root_from_config(tmp_path):
    root = tmp_path / "repo"
    assert lanes.lanes_root(root, {}) == tmp_path / "repo-lanes"
    assert lanes.lanes_root(root, {"lanes": {"root": str(tmp_path / "otro")}}) == tmp_path / "otro"
    assert lanes.lane_path(root, {}, 2) == tmp_path / "repo-lanes" / "lane-2"


def test_detached_commits_are_rescued(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    base = _setup(repo, env)
    lane = base / "lane-1"
    (lane / "b.txt").write_text("b\n")
    git(lane, "add", "b.txt", env=env)
    git(lane, "commit", "-qm", "huerfano", env=env)
    sha = git(lane, "rev-parse", "HEAD", env=env).stdout.strip()
    p = _lanes(repo, env, "setup", "--count", "2", "--skip-install")
    assert p.returncode == 0, p.stderr
    assert "rescue/lane-1-" in p.stdout
    branches = git(repo, "branch", "--list", "rescue/lane-1-*", "--format=%(objectname)", env=env).stdout
    assert sha in branches
    assert not (lane / "b.txt").exists()


def test_venv_failure_is_refusal(tmp_path, monkeypatch):
    repo, env = _clone_with_origin(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    lane = tmp_path / "repo-lanes" / "lane-1"
    bad = [[sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]]
    with pytest.raises(hl.Refusal) as ei:
        lanes.ensure_lane(repo, lane, True, commands=bad)
    assert "venv" in str(ei.value) and "boom" in str(ei.value)
    # carril ya existente y sin pip: también se intenta instalar el venv
    with pytest.raises(hl.Refusal):
        lanes.ensure_lane(repo, lane, True, commands=bad)


def test_setup_without_origin_refuses_cleanly(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    git(repo, "remote", "remove", "origin", env=env)
    p = _lanes(repo, env, "setup", "--count", "1", "--skip-install")
    assert p.returncode == 1
    assert "Traceback" not in p.stderr
    assert "fetch" in p.stderr


def test_foreign_repo_at_lane_path_refused(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    foreign = tmp_path / "repo-lanes" / "lane-1"
    git(tmp_path, "clone", "-q", str(tmp_path / "origin.git"), str(foreign), env=env)
    (foreign / "a.txt").write_text("mío\n")
    p = _lanes(repo, env, "setup", "--count", "1", "--skip-install")
    assert p.returncode == 1
    assert "Traceback" not in p.stderr
    assert (foreign / "a.txt").read_text() == "mío\n"


def test_count_must_be_positive(tmp_path):
    repo, env = _clone_with_origin(tmp_path)
    p = _lanes(repo, env, "setup", "--count", "0", "--skip-install")
    assert p.returncode == 1
    assert not (tmp_path / "repo-lanes").exists()


def test_lanes_root_expands_user_and_relative(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    root = tmp_path / "repo"
    assert lanes.lanes_root(root, {"lanes": {"root": "~/carriles"}}) == tmp_path / "h" / "carriles"
    assert lanes.lanes_root(root, {"lanes": {"root": "x"}}) == root / "x"
