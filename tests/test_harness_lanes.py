"""Tests del repartidor de carriles (`scripts/harness/lanes.py`) y de su `claude` simulado."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from harness_fakes import FAKE_CLAUDE, ROOT, fake_bin, git, harness_env, init_repo

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl
import lanes
import sprint_lock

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
    """El venv se crea con el mismo intérprete que ejecuta lanes.py (>=3.11), no con el `python3` del PATH."""
    lane = tmp_path / "lane-1"
    cmds = lanes.venv_commands(lane)
    assert cmds[0] == [sys.executable, "-m", "venv", "--clear", str(lane / ".venv")]
    assert cmds[1] == [str(lane / ".venv/bin/pip"), "install", "-q", "-e", ".[dev]"]


def _fake_python(lane: Path, target: Path) -> None:
    """`.venv/bin/python` simulado: a cualquier orden responde con `target` como ruta de `padel`."""
    py = lane / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f'#!/bin/sh\necho "{target}/padel/__init__.py"\n')
    py.chmod(0o755)


def _writer(lane: Path, target: Path) -> list[str]:
    """Orden de «instalación» inyectada: escribe un python simulado que resuelve `padel` a `target`."""
    code = ("import pathlib, sys; p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
            "p.write_text('#!/bin/sh\\necho \"' + sys.argv[2] + '/padel/__init__.py\"\\n'); p.chmod(0o755)")
    return [sys.executable, "-c", code, str(lane / ".venv/bin/python"), str(target)]


def test_venv_ok_requires_padel_from_lane_src(tmp_path):
    lane = tmp_path / "lane-1"
    assert not lanes.venv_ok(lane)  # sin venv
    _fake_python(lane, tmp_path / "otra" / "src")
    assert not lanes.venv_ok(lane)  # padel de otra carpeta
    _fake_python(lane, lane / "src")
    assert lanes.venv_ok(lane)
    bad = lane / ".venv" / "bin" / "python"
    bad.write_text("#!/bin/sh\nexit 1\n")  # p. ej. python 3.9 sin el proyecto instalado
    assert not lanes.venv_ok(lane)


def test_t257_sc7_venv_without_xdist_is_not_ok(tmp_path):
    """SC7 (T-257): el gate corre con `-n auto`; un venv anterior sin `xdist` no vale (se reinstala)."""
    lane = tmp_path / "lane-1"
    py = lane / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    ok_out = f'echo "{lane / "src"}/padel/__init__.py"'
    # venv viejo: `-c <código>` falla si el código importa xdist (ModuleNotFoundError)
    py.write_text(f'#!/bin/sh\ncase "$2" in *xdist*) exit 1;; esac\n{ok_out}\n')
    py.chmod(0o755)
    assert not lanes.venv_ok(lane)
    py.write_text(f"#!/bin/sh\n{ok_out}\n")  # venv nuevo: todo se importa
    py.chmod(0o755)
    assert lanes.venv_ok(lane)


def test_t304_sc14_venv_without_pytest_timeout_is_not_ok(tmp_path):
    """SC14 (T-304): sin `pytest-timeout` el tope por test no corta (SC5 falla); ese venv no vale."""
    lane = tmp_path / "lane-1"
    py = lane / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    ok_out = f'echo "{lane / "src"}/padel/__init__.py"'
    py.write_text(f'#!/bin/sh\ncase "$2" in *pytest_timeout*) exit 1;; esac\n{ok_out}\n')
    py.chmod(0o755)
    assert not lanes.venv_ok(lane)
    py.write_text(f"#!/bin/sh\n{ok_out}\n")
    py.chmod(0o755)
    assert lanes.venv_ok(lane)


def test_invalid_venv_is_reinstalled(tmp_path, monkeypatch):
    """Un venv con `pip` pero que no importa `padel` desde el carril se reinstala; uno válido no se toca."""
    repo, env = _clone_with_origin(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    lane = _setup(repo, env, count=1) / "lane-1"
    pip = lane / ".venv" / "bin" / "pip"
    _fake_python(lane, repo / "src")  # venv roto: padel de la carpeta principal
    pip.write_text("#!/bin/sh\n")
    assert lanes.ensure_lane(repo, lane, True, fetch=False, commands=[_writer(lane, lane / "src")]) == "repaired"
    assert lanes.venv_ok(lane)
    never = [[sys.executable, "-c", "import sys; sys.exit(9)"]]
    assert lanes.ensure_lane(repo, lane, True, fetch=False, commands=never) == "ok"
    # una instalación que acaba sin dejar el venv válido es un error, no un carril «bueno»
    _fake_python(lane, repo / "src")
    with pytest.raises(hl.Refusal) as ei:
        lanes.ensure_lane(repo, lane, True, fetch=False, commands=[_writer(lane, repo / "src")])
    assert "venv" in str(ei.value)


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


# ---------------------------------------------------------------- lanes.py run (tarea 7)

FAKE_SNAPSHOT = ROOT / "tests" / "fakes" / "fake_snapshot.py"


def _ok(row: str, item: str, **extra) -> dict:
    return {"result": f"hecho\nRESULT: {row} paso {item} — ok", **extra}


def _verdict(row: str, item: str, verdict: str, **extra) -> dict:
    return {"result": f"hecho\nRESULT: {row} paso {item} — {verdict}", **extra}


def _snap(actions: list[tuple], tasks=("T-1", "T-2"), in_progress=False, prs=None, head=None, **extra) -> dict:
    """Foto mínima: `actions` es una lista de (fila, elementos); la 21 lleva también `allItems`.

    `head` es `base.headSha` (`@ORIGIN_MAIN@` = el `main` del origen en el momento de la foto).
    """
    acts = []
    for row, items in actions:
        a = {"row": row, "action": f"accion-{row}", "items": list(items)[:1] if row == "21" else list(items)}
        if row == "21":
            a["allItems"] = list(items)
        acts.append(a)
    snap = {"facts": {"sprint": {"tasks": list(tasks)}, "roadmap": [{"id": t, "status": "[ ]"} for t in tasks],
                      "designs": {}, "prs": prs or [], "base": {"inProgress": in_progress}, "trackedChanges": False},
            "actions": acts, "suggested": acts[0] if acts else None}
    if head:
        snap["facts"]["base"]["headSha"] = head
    snap.update(extra)
    return snap


IDLE = _snap([("23", [])])


def _notifier(tmp: Path) -> Path:
    p = tmp / "notify.sh"
    p.write_text(f'#!/bin/sh\nprintf "%s|%s\\n" "$1" "$2" >> "{tmp}/notify.log"\n')
    p.chmod(0o755)
    return p


def _rig(tmp_path: Path, scenario: dict, snaps: list[dict], count: int = 2, **knobs: str):
    """Repo con origen y `count` carriles, claude simulado con guion por elemento y fotos en secuencia."""
    repo, env = _clone_with_origin(tmp_path)
    fake_bin(tmp_path)
    base = _setup(repo, env, count=count)
    for k in range(1, count + 1):  # venv simulado y válido: `run` comprueba el de cada carril al arrancar
        _fake_python(base / f"lane-{k}", base / f"lane-{k}" / "src")
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))
    (tmp_path / "snaps.json").write_text(json.dumps(snaps))
    state = tmp_path / "state"
    env.update({
        "FAKE_CLAUDE_SCENARIO": str(tmp_path / "scenario.json"),
        "FAKE_CLAUDE_STATE": str(state),
        "SNAPSHOT_CMD": f'"{sys.executable}" "{FAKE_SNAPSHOT}" "{tmp_path / "snaps.json"}" '
                        f'"{tmp_path / "snapstate"}"',
        "POLL": "0.05", "PARK_SLEEP": "0.05", "PARK_MAX_CHECKS": "1", "MAX_FAILS": "2",
        "ITER_TIMEOUT": "30", "LIMIT_SLEEP": "0.2", "AUTH_PROBE_CMD": "true",
        "NOTIFY_CMD": str(_notifier(tmp_path)),
    })
    env.update(knobs)
    return repo, env


def _run(repo: Path, env: dict, *args: str, count: int = 2, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(LANES_PY), "--root", str(repo), "run", "--count", str(count), *args],
                          env=env, cwd=repo, capture_output=True, text=True, check=False, timeout=timeout)


def _calls(tmp_path: Path) -> list[dict]:
    f = tmp_path / "state" / "calls.jsonl"
    calls = [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []
    return sorted(calls, key=lambda c: c["start"])


def _prompt(call: dict) -> str:
    return call["argv"][call["argv"].index("-p") + 1]


def _notes(tmp_path: Path) -> list[str]:
    f = tmp_path / "notify.log"
    return f.read_text().splitlines() if f.exists() else []


def _titles(tmp_path: Path) -> list[str]:
    return [n.split("|")[0] for n in _notes(tmp_path)]


def _ledger(repo: Path) -> list[dict]:
    import csv
    f = repo / ".harness" / "ledger.csv"
    with f.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _lanes_log(repo: Path) -> str:
    f = repo / ".harness" / "lanes.log"
    return f.read_text() if f.exists() else ""


def _wait_snapshot_after_first_step(repo: Path, tmp_path: Path) -> str:
    """Orden de shell para un paso simulado: bloquea hasta que el repartidor tome una foto tras recoger el
    primer paso (ledger con cabecera + 1 fila). Sondea cada 0,02 s; tope de 20 s (sale con 3)."""
    code = (
        "import sys, time, pathlib\n"
        "led, log = map(pathlib.Path, sys.argv[1:3])\n"
        "def n(p): return len(p.read_text().splitlines()) if p.exists() else 0\n"
        "def wait(p, k):\n"
        "    end = time.time() + 20\n"
        "    while n(p) < k:\n"
        "        if time.time() > end: sys.exit(3)\n"
        "        time.sleep(0.02)\n"
        "wait(led, 2)\n"
        "wait(log, n(log) + 1)\n"
    )
    return (f'"{sys.executable}" -c "{code}" "{repo / ".harness" / "ledger.csv"}" '
            f'"{tmp_path / "snapstate" / "snap.log"}"')


# Fotos de dos tareas en paralelo: la de reposo llega al recoger el primer paso, termine el que termine.
# 45a1e8f: {**IDLE, "after_steps": 2} (relanzaba la que acabó primero si la otra seguía en curso; T-242).
PARALLEL_SNAPS = [_snap([("21", ["T-1", "T-2"])]), {**IDLE, "after_steps": 1}]


def test_parallel_snaps_survive_skewed_finish(tmp_path):
    """T-1 acaba y se recoge mientras T-2 sigue vivo y se toma una foto: no se relanza T-1 (T-242)."""
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")], "T-2": [_ok("21", "T-2")]}, PARALLEL_SNAPS)
    scenario = {"T-1": [_ok("21", "T-1")],
                "T-2": [_ok("21", "T-2", run=[_wait_snapshot_after_first_step(repo, tmp_path)])]}
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))
    p = _run(repo, env)
    snap_log = (tmp_path / "snapstate" / "snap.log").read_text()
    calls = [(_prompt(c), Path(c["cwd"]).name) for c in _calls(tmp_path)]
    assert p.returncode == 4, p.stdout + p.stderr + f"\nllamadas: {calls}\nsnap.log:\n{snap_log}"
    assert len(calls) == 2, f"llamadas: {calls}\nsnap.log:\n{snap_log}"
    assert (tmp_path / "state" / "counter-T-1").read_text() == "1"
    assert [r["verdict"] for r in _ledger(repo)] == ["ok", "ok"]


def test_two_tasks_run_in_parallel(tmp_path):
    scenario = {"T-1": [_ok("21", "T-1", sleep_s=0.5)], "T-2": [_ok("21", "T-2", sleep_s=0.5)]}
    snaps = PARALLEL_SNAPS
    repo, env = _rig(tmp_path, scenario, snaps)  # T-242: fotos coherentes con el primer paso recogido
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    a, b = _calls(tmp_path)
    assert a["start"] < b["end"] and b["start"] < a["end"]
    assert a["cwd"] != b["cwd"]
    assert {Path(a["cwd"]).name, Path(b["cwd"]).name} == {"lane-1", "lane-2"}


def test_prompt_carries_item_and_row(tmp_path):
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")]}, snaps, MODEL="opus")
    p = _run(repo, env, "--allow", "gpu")
    assert p.returncode == 4, p.stdout + p.stderr
    (call,) = _calls(tmp_path)
    assert _prompt(call) == "/sprint next --item T-1 --row 21 --allow gpu"
    argv = call["argv"]
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert argv[argv.index("--permission-mode") + 1] == "acceptEdits"
    assert argv[argv.index("--model") + 1] == "opus"
    assert "--verbose" in argv
    logs = sorted((repo / ".harness" / "logs").glob("*-lane1-21-T-1.jsonl"))
    assert len(logs) == 1


def test_barrier_waits_for_running_lane(tmp_path):
    scenario = {"T-1": [_ok("19", "T-1", sleep_s=0.4)], "": [_ok("22", "-")]}
    snaps = [_snap([("19", ["T-1"])]), _snap([("22", [])]), {**IDLE, "after_steps": 2}]
    repo, env = _rig(tmp_path, scenario, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    t1, po = _calls(tmp_path)
    assert "--row 19" in _prompt(t1)
    assert _prompt(po) == "/sprint next --row 22"
    assert po["start"] >= t1["end"]


# El merge simulado publica un commit en el origen bare temporal del test.
MERGE_PUSH = ["git commit -q --allow-empty -m merge", "git push -q origin HEAD:main"]


def test_merge_holds_new_launches_while_base_ci(tmp_path):
    prs = [{"number": 7, "task": "T-9"}]
    tasks = ("T-1", "T-9")
    busy = _snap([("21", ["T-1"])], tasks=tasks, in_progress=True)
    snaps = [
        _snap([("15", [7]), ("21", ["T-1"])], tasks=tasks, prs=prs),
        {**busy, "after_steps": 1}, busy, busy,
        _snap([("21", ["T-1"])], tasks=tasks, head="@ORIGIN_MAIN@"),
        {**_snap([("23", [])], tasks=tasks), "after_steps": 2},
    ]
    scenario = {"7": [_ok("15", "7", sleep_s=0.3, run=MERGE_PUSH)], "T-1": [_ok("21", "T-1")]}
    repo, env = _rig(tmp_path, scenario, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    merge, t1 = _calls(tmp_path)
    assert "--row 15" in _prompt(merge) and "--item T-1" in _prompt(t1)
    assert t1["start"] >= merge["end"]
    shown = [line.split() for line in (tmp_path / "snapstate" / "snap.log").read_text().splitlines()]
    last_busy = max(float(t) for i, t in shown if i in ("1", "2", "3"))
    assert sum(1 for i, _ in shown if i in ("1", "2", "3")) == 3
    assert t1["start"] > last_busy


def test_stuck_item_parked_others_continue(tmp_path):
    scenario = {"T-1": [_verdict("21", "T-1", "blocked"), _verdict("21", "T-1", "blocked")],
                "T-2": [_ok("21", "T-2", sleep_s=0.2)] * 3}
    snaps = [_snap([("21", ["T-1", "T-2"])]), {**IDLE, "after_steps": 5}]
    repo, env = _rig(tmp_path, scenario, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    state = tmp_path / "state"
    assert (state / "counter-T-1").read_text() == "2"
    assert (state / "counter-T-2").read_text() == "3"
    parked = [n for n in _notes(tmp_path) if n.startswith("Harness: tarea apartada")]
    assert len(parked) == 1 and "T-1" in parked[0] and "blocked" in parked[0]
    blocked = (repo / ".harness" / "BLOCKED.md").read_text()
    assert "T-1" in blocked and "apartada" in blocked


def test_all_waiting_parks_and_resumes(tmp_path):
    snaps = [IDLE, IDLE, _snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")]}, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert len(_calls(tmp_path)) == 1
    assert _titles(tmp_path) == ["Harness parado: necesita tu ayuda", "Harness reanudado",
                                 "Harness parado: necesita tu ayuda"]
    assert (repo / ".harness" / "BLOCKED.md").exists()
    log = _lanes_log(repo)
    assert "aparcado" in log.lower() and "reanudo" in log.lower()


def test_merge_hold_waits_for_new_base_head(tmp_path):
    """Tras el merge, `inProgress=False` con el `headSha` anterior (run aún sin crear) no suelta el freno."""
    prs = [{"number": 7, "task": "T-9"}]
    tasks = ("T-1", "T-9")
    stale = _snap([("21", ["T-1"])], tasks=tasks, head="0" * 40)
    snaps = [
        _snap([("15", [7]), ("21", ["T-1"])], tasks=tasks, prs=prs),
        {**stale, "after_steps": 1}, stale, stale,
        _snap([("21", ["T-1"])], tasks=tasks, head="@ORIGIN_MAIN@"),
        {**_snap([("23", [])], tasks=tasks), "after_steps": 2},
    ]
    scenario = {"7": [_ok("15", "7", run=MERGE_PUSH)], "T-1": [_ok("21", "T-1")]}
    repo, env = _rig(tmp_path, scenario, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    _merge, t1 = _calls(tmp_path)
    shown = [line.split() for line in (tmp_path / "snapstate" / "snap.log").read_text().splitlines()]
    assert sum(1 for i, _ in shown if i in ("1", "2", "3")) == 3
    assert t1["start"] > max(float(t) for i, t in shown if i in ("1", "2", "3"))
    assert "CI de la base terminado" in _lanes_log(repo)


def test_usage_limit_pauses_launches(tmp_path):
    limit = {"result": "Claude AI usage limit reached", "is_error": True}
    scenario = {"T-1": [limit, _ok("21", "T-1")], "T-2": [_ok("21", "T-2")]}
    snaps = [_snap([("21", ["T-1"])]), {**_snap([("21", ["T-1", "T-2"])]), "after_steps": 1},
             {**IDLE, "after_steps": 2}]
    repo, env = _rig(tmp_path, scenario, snaps, LIMIT_SLEEP="1.0")
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    first, *rest = _calls(tmp_path)
    assert len(rest) == 2
    assert all(c["start"] - first["end"] >= 0.7 for c in rest)
    assert next(r["verdict"] for r in _ledger(repo)) == "limit"
    assert not [t for t in _titles(tmp_path) if t == "Harness: tarea apartada"]


def test_auth_expired_parks_until_probe_ok(tmp_path):
    probe = tmp_path / "probe.sh"  # sale 1 la primera vez y 0 la segunda
    probe.write_text(
        "#!/bin/sh\n"
        f'n=$(cat "{tmp_path}/probe.n" 2>/dev/null || echo 0)\n'
        f'echo $((n + 1)) > "{tmp_path}/probe.n"\n'
        '[ "$n" -ge 1 ]\n'
    )
    probe.chmod(0o755)
    expired = {"result": "Failed to authenticate: this login reached its time limit", "is_error": True}
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 2}]
    repo, env = _rig(tmp_path, {"T-1": [expired, _ok("21", "T-1")]}, snaps,
                     AUTH_PROBE_CMD=str(probe), PARK_MAX_CHECKS="2")
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert len(_calls(tmp_path)) == 2
    assert (tmp_path / "probe.n").read_text().strip() == "2"
    assert _titles(tmp_path)[:2] == ["Harness parado: inicia sesión", "Harness reanudado"]
    assert "claude auth login o CLAUDE_CODE_OAUTH_TOKEN" in _notes(tmp_path)[0]
    assert [r["verdict"] for r in _ledger(repo)] == ["auth", "ok"]


def test_lock_held_refuses_to_start(tmp_path):
    import time as _t
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")]}, [_snap([("21", ["T-1"])])])
    lock = repo / ".harness" / "sprint.lock"
    lock.parent.mkdir(exist_ok=True)
    held = json.dumps({"token": "otro", "started": _t.time(), "heartbeat": _t.time(), "pid": 1})
    lock.write_text(held)
    p = _run(repo, env)
    assert p.returncode == 6
    assert _calls(tmp_path) == []
    assert lock.read_text() == held


def test_snapshot_failure_does_not_crash(tmp_path):
    snaps = [{"exit": 1}, {"exit": 1}, _snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")]}, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert "Traceback" not in p.stderr
    assert len(_calls(tmp_path)) == 1
    assert "foto fallida" in _lanes_log(repo)


def test_sigint_forwards_and_releases_lock(tmp_path):
    import signal
    import time as _t
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1", sleep_s=5)]}, [_snap([("21", ["T-1"])])])
    proc = subprocess.Popen([sys.executable, str(LANES_PY), "--root", str(repo), "run", "--count", "2"],
                            env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    counter = tmp_path / "state" / "counter-T-1"
    deadline = _t.time() + 15
    while not counter.exists() and _t.time() < deadline:
        _t.sleep(0.05)
    assert counter.exists()
    _t.sleep(0.5)  # el simulado ya está dentro de su espera
    sent = _t.time()
    proc.send_signal(signal.SIGINT)
    proc.communicate(timeout=20)
    assert proc.returncode in (130, 0)
    assert _t.time() - sent < 4
    (call,) = _calls(tmp_path)
    assert call["end"] - call["start"] < 4  # el hijo recibió INT y no completó su espera
    assert not (repo / ".harness" / "sprint.lock").exists()
    assert (tmp_path / "repo-lanes" / "lane-1" / ".git").exists()


def test_timeout_frees_lane(tmp_path):
    import time as _t
    scenario = {"T-1": [_ok("21", "T-1", sleep_s=5), _ok("21", "T-1")]}
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 2}]
    repo, env = _rig(tmp_path, scenario, snaps, count=1, ITER_TIMEOUT="1")
    t0 = _t.time()
    p = _run(repo, env, count=1)
    assert p.returncode == 4, p.stdout + p.stderr
    assert _t.time() - t0 < 5
    assert (tmp_path / "state" / "counter-T-1").read_text() == "2"
    assert [r["verdict"] for r in _ledger(repo)] == ["failed", "ok"]
    assert "timeout" in _lanes_log(repo)


def test_run_detaches_main_folder(tmp_path):
    repo, env = _rig(tmp_path, {}, [IDLE])
    git(repo, "switch", "-q", "-c", "task/T-1", env=env)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert git(repo, "branch", "--show-current", env=env).stdout.strip() == ""
    (repo / "a.txt").write_text("cambio\n")
    p = _run(repo, env)
    assert p.returncode == 1
    assert "Traceback" not in p.stderr
    assert not (repo / ".harness" / "sprint.lock").exists()
    assert _calls(tmp_path) == []


def test_lane_back_to_detached_after_step(tmp_path):
    step = _ok("21", "T-1", run=["git switch -q -c task/T-1-algo", "echo x >> a.txt"])
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [step]}, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    lane = tmp_path / "repo-lanes" / "lane-1"
    assert git(lane, "branch", "--show-current", env=env).stdout.strip() == ""
    assert git(lane, "rev-parse", "HEAD", env=env).stdout == git(repo, "rev-parse", "origin/main", env=env).stdout
    assert "task/T-1-algo" in git(repo, "branch", env=env).stdout
    assert "harness: paso L1:1" in git(lane, "stash", "list", env=env).stdout
    # el stash (común a todos los worktrees) sale del carril: la carpeta principal queda intacta
    assert (repo / "a.txt").read_text() == "uno\n"
    assert git(repo, "status", "--porcelain", "--untracked-files=no", env=env).stdout == ""


def test_ledger_rows_per_lane_step(tmp_path):
    scenario = {"T-1": [_ok("21", "T-1", num_turns=4)], "T-2": [_verdict("21", "T-2", "waiting", sleep_s=0.3)]}
    snaps = [_snap([("21", ["T-1", "T-2"])]), {**IDLE, "after_steps": 1}]  # T-1 acaba antes: no se relanza
    repo, env = _rig(tmp_path, scenario, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    rows = {(r["step"], r["verdict"], r["num_turns"]) for r in _ledger(repo)}
    assert rows == {("L1:1", "ok", "4"), ("L2:2", "waiting", "3")}
    log = _lanes_log(repo)
    assert "L1 RESULT: 21 paso T-1 — ok" in log
    assert "L2 RESULT: 21 paso T-2 — waiting" in log


def test_weekly_budget_stops_after_running_lanes(tmp_path):
    snaps = [_snap([("21", ["T-1", "T-2"])])]
    scenario = {"T-1": [_ok("21", "T-1", num_turns=5)], "T-2": [_ok("21", "T-2", sleep_s=0.3)]}
    repo, env = _rig(tmp_path, scenario, snaps, WEEKLY_TURN_BUDGET="4")
    p = _run(repo, env)
    assert p.returncode == 3, p.stdout + p.stderr
    assert len(_calls(tmp_path)) == 2  # T-2 en curso termina; no se lanza nada más
    assert not (repo / ".harness" / "sprint.lock").exists()


def test_stop_file_waits_and_exits_zero(tmp_path):
    step = _ok("21", "T-1", sleep_s=0.3, run=[f'touch "{tmp_path}/repo/.harness/STOP"'])
    repo, env = _rig(tmp_path, {"T-1": [step]}, [_snap([("21", ["T-1", "T-2"])])], count=1)
    p = _run(repo, env, count=1)
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(_calls(tmp_path)) == 1
    assert [r["verdict"] for r in _ledger(repo)] == ["ok"]
    assert not (repo / ".harness" / "sprint.lock").exists()


def test_passthrough_rows_run_pr_labels(tmp_path):
    snaps = [_snap([("4", [7]), ("13b", [8]), ("23", [])])]
    repo, env = _rig(tmp_path, {}, snaps)
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/labels.log"\nexit 97\n')
    py.chmod(0o755)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    labels = (tmp_path / "labels.log").read_text()
    assert "pr_labels.py 7 --add needs-human" in labels
    assert "pr_labels.py 8 --ready" in labels
    assert "falló" in _lanes_log(repo)
    assert _calls(tmp_path) == []


def _logging_python(repo: Path, tmp_path: Path, code: int) -> None:
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/labels.log"\nexit {code}\n')
    py.chmod(0o755)


def _row4_snap(why: str) -> dict:
    pr = {"number": 7, "task": "T-1", "headSha": "ab" * 20, "labels": [], "checks": "green",
          "url": "https://github.com/o/r/pull/7"}
    snap = _snap([("4", [7]), ("23", [])], prs=[pr])
    snap["actions"][0]["why"] = why
    return snap


def test_t260_sc9_row4_comments_the_reason_and_how_to_continue(tmp_path):
    repo, env = _rig(tmp_path, {}, [_row4_snap("3 fallos de QA")])
    _logging_python(repo, tmp_path, 0)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    labels = (tmp_path / "labels.log").read_text()
    assert "pr_labels.py 7 --add needs-human" in labels
    body_file = repo / ".harness" / "tmp" / f"needs-human-7-{'ab' * 6}.md"
    assert f"post_pr_comment.py sprint 7 {body_file}" in labels
    body = body_file.read_text()
    assert "3 fallos de QA" in body and "`HUMAN-DECISION <sha>`" in body
    # el propio post_pr_comment.py no lo rechazaría: el marcador va entre comillas a media línea
    hl.validate_comment("sprint", body, "c" * 40)


def test_t260_sc9_failed_label_means_no_comment_and_the_loop_goes_on(tmp_path):
    repo, env = _rig(tmp_path, {}, [_row4_snap("3 fallos de QA")])
    _logging_python(repo, tmp_path, 97)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert "post_pr_comment.py" not in (tmp_path / "labels.log").read_text()


def test_t260_sc9_blocked_md_lists_who_is_awaited(tmp_path):
    pr = {"number": 64, "task": "T-1", "headSha": "h1", "labels": ["needs-human"], "checks": "green",
          "url": "https://github.com/o/r/pull/64"}
    repo, env = _rig(tmp_path, {}, [_snap([("23", [])], prs=[pr]), _snap([("23", [])], prs=[pr])])
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    blocked = (repo / ".harness" / "BLOCKED.md").read_text()
    assert "PR que esperan a una persona" in blocked and "https://github.com/o/r/pull/64" in blocked


def test_t260_sc9_parked_tasks_travel_in_lane_prompt_and_snapshot_command(tmp_path):
    scenario = {"T-1": [_verdict("21", "T-1", "blocked"), _verdict("21", "T-1", "blocked")],
                "T-2": [_ok("21", "T-2", sleep_s=0.2)] * 3}
    repo, env = _rig(tmp_path, scenario, [_snap([("21", ["T-1", "T-2"])]), {**IDLE, "after_steps": 5}])
    assert _run(repo, env).returncode == 4
    prompts = [_prompt(c) for c in _calls(tmp_path)]
    assert any("--parked T-1" in pr for pr in prompts)
    assert not any("--parked" in pr for pr in prompts[:2])
    import lanes_core
    import lanes_run
    d = object.__new__(lanes_run.Dispatcher)
    d.root, d.allow = Path("/r"), "gpu"
    d.st = lanes_core.DispatchState(running={}, parked={"T-2": "x", "T-1": "y", "fila-22": "z"})
    argv = d.snapshot_argv()
    assert argv[-4:] == ["--allow", "gpu", "--parked", "T-1,T-2"]
    d.st.parked.clear()
    assert "--parked" not in d.snapshot_argv()


def test_inherited_lane_lock_parks_task_after_max_fails(tmp_path):
    """`locked` (y `idle`) cuentan como fallo: con un `sprint.lock` heredado la tarea acaba apartada."""
    snaps = [_snap([("21", ["T-1"])])]
    repo, env = _rig(tmp_path, {"T-1": [_verdict("21", "T-1", "locked")] * 5}, snaps)
    lane_lock = tmp_path / "repo-lanes" / "lane-1" / ".harness" / "sprint.lock"
    lane_lock.parent.mkdir(parents=True)
    lane_lock.write_text('{"token": "viejo", "started": 0, "heartbeat": 9999999999}')
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "2"
    assert [r["verdict"] for r in _ledger(repo)] == ["locked", "locked"]
    assert [t for t in _titles(tmp_path) if t == "Harness: tarea apartada"] == ["Harness: tarea apartada"]


def test_waiting_row_without_items_is_not_relaunched_until_state_changes(tmp_path):
    """Fila global sin elementos que responde `waiting` (p. ej. la 2 con el arreglo en un PR): no se relanza
    en bucle con la misma huella global; vuelve sólo cuando cambia el estado."""
    waiting = [_verdict("2", "-", "waiting")] * 6
    pr = {"number": 5, "task": None, "headSha": "h1", "labels": [], "checks": "pending"}
    snaps = [_snap([("2", [])], prs=[pr]), {**_snap([("2", [])], prs=[{**pr, "checks": "green"}]), "after_steps": 1}]
    repo, env = _rig(tmp_path, {"": waiting}, snaps, PARK_MAX_CHECKS="2")
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    # Una vez con la primera huella y otra tras el cambio de estado; nunca más con la misma.
    assert (tmp_path / "state" / "counter-").read_text() == "2"
    assert "fila-2 espera" in _lanes_log(repo)
    assert not [n for n in _notes(tmp_path) if n.startswith("Harness: tarea apartada")]


def test_needs_human_pr_is_notified_once_per_head(tmp_path):
    """Un PR con `needs-human` avisa en cuanto aparece, con su enlace; una vez por cabeza, no en cada foto."""
    pr = {"number": 64, "task": "T-1", "headSha": "h1", "labels": ["needs-human"], "checks": "green",
          "url": "https://github.com/o/r/pull/64"}
    snaps = [_snap([("23", [])], prs=[pr]), _snap([("23", [])], prs=[pr]),
             _snap([("23", [])], prs=[{**pr, "headSha": "h2"}])]
    repo, env = _rig(tmp_path, {}, snaps, PARK_MAX_CHECKS="3")
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    notes = [n for n in _notes(tmp_path) if n.startswith("Harness: PR #64 te necesita")]
    assert len(notes) == 2, _notes(tmp_path)
    assert all("https://github.com/o/r/pull/64" in n for n in notes)


def test_pending_pr_checks_wait_instead_of_parking(tmp_path):
    """Sólo queda esperar el CI de un PR (fila 23 con elementos): no aparca ni avisa; sigue mirando cada POLL y
    lanza en cuanto la foto cambia, aunque pasen más vueltas que STALL_ROUNDS con la misma huella."""
    pr = {"number": 71, "task": "T-1", "headSha": "h1", "labels": ["dev-done"], "checks": "pending"}
    ci = _snap([("23", [71])], prs=[pr])
    snaps = [ci, ci, ci, ci, ci, _snap([("21", ["T-2"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-2": [_ok("21", "T-2")]}, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert len(_calls(tmp_path)) == 1
    # El único aparcamiento es el del final (IDLE), no la espera del CI.
    assert _titles(tmp_path) == ["Harness parado: necesita tu ayuda"]
    log = _lanes_log(repo)
    assert log.count("espero el CI del PR #71") == 1
    assert log.count("APARCADO:") == 1


def test_pending_pr_checks_park_after_hold_max(tmp_path):
    """Un CI de PR que no termina nunca no deja el repartidor esperando para siempre: tras HOLD_MAX aparca con
    el número del PR en el motivo."""
    pr = {"number": 71, "task": "T-1", "headSha": "h1", "labels": [], "checks": "pending"}
    repo, env = _rig(tmp_path, {}, [_snap([("23", [71])], prs=[pr])], HOLD_MAX="0.3")
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert _titles(tmp_path) == ["Harness parado: necesita tu ayuda"]
    blocked = (repo / ".harness" / "BLOCKED.md").read_text()
    assert "CI del PR #71" in blocked and "HOLD_MAX" in blocked


def test_idle_counts_as_failure(tmp_path):
    repo, env = _rig(tmp_path, {"T-1": [_verdict("21", "T-1", "idle")] * 5}, [_snap([("21", ["T-1"])])])
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "2"


def test_lane_lock_removed_after_timeout(tmp_path):
    step = _ok("21", "T-1", sleep_s=5, run=["mkdir -p .harness", 'echo "{\\"pid\\": $$}" > .harness/sprint.lock'])
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [step]}, snaps, count=1, ITER_TIMEOUT="0.5")
    p = _run(repo, env, count=1)
    assert p.returncode == 4, p.stdout + p.stderr
    assert not (tmp_path / "repo-lanes" / "lane-1" / ".harness" / "sprint.lock").exists()
    assert [r["verdict"] for r in _ledger(repo)] == ["failed"]


def test_kill_after_grace_when_int_ignored(tmp_path):
    import time as _t
    step = _ok("21", "T-1", sleep_s=8, ignore_int=True)
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [step]}, snaps, count=1, ITER_TIMEOUT="0.5", KILL_GRACE="0.3",
                     MAX_FAILS="1")
    t0 = _t.time()
    p = _run(repo, env, count=1)
    # El KILL no deja fila en calls.jsonl; con MAX_FAILS=1 la tarea queda apartada y sale aparcado.
    assert p.returncode == 4, p.stdout + p.stderr
    assert _t.time() - t0 < 6
    assert _calls(tmp_path) == []
    assert (tmp_path / "state" / "counter-T-1").read_text() == "1"
    assert "KILL" in _lanes_log(repo)
    assert [r["verdict"] for r in _ledger(repo)] == ["failed"]


def _start(repo, env):
    return subprocess.Popen([sys.executable, str(LANES_PY), "--root", str(repo), "run", "--count", "2"],
                            env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _wait_for(path: Path, timeout: float = 15) -> None:
    import time as _t
    deadline = _t.time() + timeout
    while not path.exists() and _t.time() < deadline:
        _t.sleep(0.05)
    assert path.exists()


def test_sigterm_forwards_and_releases_lock(tmp_path):
    import signal
    import time as _t
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1", sleep_s=5)]}, [_snap([("21", ["T-1"])])])
    proc = _start(repo, env)
    _wait_for(tmp_path / "state" / "counter-T-1")
    _t.sleep(0.5)
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=20)
    assert proc.returncode == 143
    (call,) = _calls(tmp_path)
    assert call["end"] - call["start"] < 4
    assert not (repo / ".harness" / "sprint.lock").exists()


def test_heartbeat_not_owner_exits_6_keeping_lock(tmp_path):
    import time as _t
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1", sleep_s=5)]}, [_snap([("21", ["T-1"])])])
    proc = _start(repo, env)
    _wait_for(tmp_path / "state" / "counter-T-1")
    _t.sleep(0.5)
    foreign = json.dumps({"token": "otro", "started": _t.time(), "heartbeat": _t.time(), "pid": 1})
    lock = repo / ".harness" / "sprint.lock"
    with sprint_lock.exclusive(lock):  # como otra ejecución: bajo la exclusión y de forma atómica
        sprint_lock.write_atomic(lock, foreign)
    proc.communicate(timeout=20)
    assert proc.returncode == 6
    assert (repo / ".harness" / "sprint.lock").read_text() == foreign
    (call,) = _calls(tmp_path)
    assert call["end"] - call["start"] < 4  # el paso en curso se cortó


def test_running_barrier_blocks_other_tasks(tmp_path):
    scenario = {"": [_ok("22", "-", sleep_s=0.4)], "T-1": [_ok("21", "T-1")]}
    snaps = [_snap([("22", [])]), _snap([("21", ["T-1"])]), {**IDLE, "after_steps": 2}]
    repo, env = _rig(tmp_path, scenario, snaps)
    p = _run(repo, env)
    assert p.returncode == 4, p.stdout + p.stderr
    po, t1 = _calls(tmp_path)
    assert "--row 22" in _prompt(po) and "--item T-1" in _prompt(t1)
    assert t1["start"] >= po["end"]


def test_lanes_env_must_be_integer(tmp_path):
    repo, env = _rig(tmp_path, {}, [IDLE])
    env["LANES"] = "tres"
    p = subprocess.run([sys.executable, str(LANES_PY), "--root", str(repo), "run"], env=env, cwd=repo,
                       capture_output=True, text=True, check=False, timeout=30)
    assert p.returncode == 1
    assert "FAIL usage" in p.stderr and "Traceback" not in p.stderr


def _record_lock(tmp_path: Path, name: str) -> str:
    """Orden de shell del paso simulado: anota si el carril tiene `sprint.lock` al empezar."""
    return f'if [ -e .harness/sprint.lock ]; then echo si > "{tmp_path}/{name}"; else echo no > "{tmp_path}/{name}"; fi'


def test_lane_lock_left_by_finished_session_is_removed(tmp_path):
    """Una sesión que acaba (sin cortarla) dejando un `sprint.lock` fresco, con pid vivo, no bloquea el siguiente paso."""
    fresh = json.dumps({"token": "x", "started": 9999999999, "heartbeat": 9999999999, "pid": os.getpid()})
    leave = _ok("21", "T-1", run=["mkdir -p .harness", f"echo '{fresh}' > .harness/sprint.lock"])
    check = _ok("21", "T-1", run=[_record_lock(tmp_path, "seen")])
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 2}]
    repo, env = _rig(tmp_path, {"T-1": [leave, check]}, snaps, count=1)
    p = _run(repo, env, count=1, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "seen").read_text().strip() == "no"
    assert [r["verdict"] for r in _ledger(repo)] == ["ok", "ok"]
    assert not (tmp_path / "repo-lanes" / "lane-1" / ".harness" / "sprint.lock").exists()


def test_lane_lock_present_before_launch_is_removed(tmp_path):
    """El repartidor tiene el carril en exclusiva: borra su `sprint.lock` antes de lanzar, sea de quien sea."""
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1", run=[_record_lock(tmp_path, "seen")])]}, snaps, count=1)
    lane_lock = tmp_path / "repo-lanes" / "lane-1" / ".harness" / "sprint.lock"
    lane_lock.parent.mkdir(parents=True)
    lane_lock.write_text(json.dumps({"token": "ajeno", "heartbeat": 9999999999, "pid": os.getpid()}))
    p = _run(repo, env, count=1, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "seen").read_text().strip() == "no"


def test_parked_barrier_with_items_is_not_relaunched(tmp_path):
    """Una barrera con elementos (fila 5) que falla MAX_FAILS veces queda apartada y el repartidor acaba aparcado."""
    snaps = [_snap([("5", ["T-1"])])]
    repo, env = _rig(tmp_path, {"T-1": [_verdict("5", "T-1", "blocked")] * 5}, snaps)
    p = _run(repo, env, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "2"
    assert "vuelve al reparto" not in _lanes_log(repo)
    assert [t for t in _titles(tmp_path) if t == "Harness: tarea apartada"] == ["Harness: tarea apartada"]


def test_launch_keeps_parked_when_fingerprint_unchanged(tmp_path, monkeypatch):
    """`launch()` sólo devuelve al reparto (y borra la racha de fallos) si la huella cambió de verdad."""
    import lanes_core
    import lanes_run
    root = tmp_path / "repo"
    (tmp_path / "repo-lanes" / "lane-1").mkdir(parents=True)
    monkeypatch.setattr(lanes, "ensure_lane", lambda *a, **k: "ok")
    knobs = lanes_run.Knobs.from_env({"CLAUDE_BIN": "true"}, {})
    d = lanes_run.Dispatcher(root, {}, 1, "", knobs, {}, "tok")
    cand = lanes_core.Candidate("5", "po groom", "T-1", frozenset({"T-1"}))
    d.st.parked["T-1"] = "a"
    d.fails["T-1"] = (2, "a")
    assert d.launch(1, cand, {"T-1": "a"})
    d.procs[1].popen.wait()
    assert d.st.parked == {"T-1": "a"} and d.fails["T-1"] == (2, "a")
    del d.procs[1]
    assert d.launch(1, cand, {"T-1": None})  # huella desconocida: cuenta como la misma
    d.procs[1].popen.wait()
    assert "T-1" in d.st.parked
    del d.procs[1]
    assert d.launch(1, cand, {"T-1": "b"})
    d.procs[1].popen.wait()
    assert "T-1" not in d.st.parked and "T-1" not in d.fails


def test_run_detaches_main_folder_at_fresh_origin_main(tmp_path):
    """La carpeta principal queda separada en el `origin/main` recién traído, no en su HEAD de antes."""
    repo, env = _rig(tmp_path, {}, [IDLE])
    seed = tmp_path / "seed"
    (seed / "b.txt").write_text("nuevo\n")
    git(seed, "add", "b.txt", env=env)
    git(seed, "commit", "-qm", "nuevo en el origen", env=env)
    git(seed, "push", "-q", str(tmp_path / "origin.git"), "HEAD:main", env=env)
    new = git(seed, "rev-parse", "HEAD", env=env).stdout.strip()
    p = _run(repo, env, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert git(repo, "rev-parse", "HEAD", env=env).stdout.strip() == new
    assert git(repo, "branch", "--show-current", env=env).stdout.strip() == ""


def test_repeated_stale_with_same_fingerprint_parks_task(tmp_path):
    """`stale` MAX_FAILS veces seguidas con la misma huella aparta el elemento (no se relanza sin fin)."""
    snaps = [_snap([("21", ["T-1"])])]
    repo, env = _rig(tmp_path, {"T-1": [_verdict("21", "T-1", "stale")] * 5}, snaps)
    p = _run(repo, env, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "2"
    parked = [n for n in _notes(tmp_path) if n.startswith("Harness: tarea apartada")]
    assert len(parked) == 1 and "stale" in parked[0]


def test_stale_then_ok_does_not_park(tmp_path):
    scenario = {"T-1": [_verdict("21", "T-1", "stale"), _ok("21", "T-1"), _verdict("21", "T-1", "stale")]}
    snaps = [_snap([("21", ["T-1"])]), {**IDLE, "after_steps": 3}]
    repo, env = _rig(tmp_path, scenario, snaps, count=1)
    p = _run(repo, env, count=1, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert (tmp_path / "state" / "counter-T-1").read_text() == "3"
    assert "Harness: tarea apartada" not in _titles(tmp_path)


def test_merge_hold_parks_after_hold_max(tmp_path):
    """Si el freno del merge dura más de HOLD_MAX, el repartidor aparca con aviso y el motivo en BLOCKED.md."""
    prs = [{"number": 7, "task": "T-9"}]
    tasks = ("T-1", "T-9")
    stale = _snap([("21", ["T-1"])], tasks=tasks, head="0" * 40)  # la base nunca llega al nuevo head
    snaps = [_snap([("15", [7]), ("21", ["T-1"])], tasks=tasks, prs=prs), {**stale, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"7": [_ok("15", "7", run=MERGE_PUSH)], "T-1": [_ok("21", "T-1")]}, snaps,
                     HOLD_MAX="0.5")
    p = _run(repo, env, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert [_prompt(c) for c in _calls(tmp_path)] == ["/sprint next --item 7 --row 15"]
    blocked = (repo / ".harness" / "BLOCKED.md").read_text()
    assert "freno del merge" in blocked and "0" * 40 in blocked
    assert "Harness parado: necesita tu ayuda" in _titles(tmp_path)


def test_run_refuses_lane_without_valid_venv(tmp_path):
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")]}, [_snap([("21", ["T-1"])])])
    shutil.rmtree(tmp_path / "repo-lanes" / "lane-2" / ".venv")
    p = _run(repo, env, timeout=30)
    assert p.returncode == 1
    assert "lane-2" in p.stderr and "lanes.py setup --count 2" in p.stderr
    assert "Traceback" not in p.stderr
    assert _calls(tmp_path) == []
    assert not (repo / ".harness" / "sprint.lock").exists()


def test_garbage_snapshot_is_a_failed_snapshot(tmp_path):
    garbage = {"actions": [{"row": "21", "action": "dev"}], "facts": {"prs": [{"task": "T-1"}]}}
    snaps = [garbage, _snap([("21", ["T-1"])]), {**IDLE, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"T-1": [_ok("21", "T-1")]}, snaps)
    p = _run(repo, env, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    assert "Traceback" not in p.stderr
    assert len(_calls(tmp_path)) == 1
    assert "foto fallida" in _lanes_log(repo)


def test_blocked_reason_carries_last_snapshot_error(tmp_path):
    repo, env = _rig(tmp_path, {}, [{"exit": 3}])
    p = _run(repo, env, timeout=30)
    assert p.returncode == 4, p.stdout + p.stderr
    blocked = (repo / ".harness" / "BLOCKED.md").read_text()
    assert "foto" in blocked and "sale con 3" in blocked
    assert any("sale con 3" in n for n in _notes(tmp_path))


def test_config_poll_has_the_same_minimum_as_env():
    import lanes_run
    with pytest.raises(hl.Refusal):
        lanes_run.Knobs.from_env({}, {"lanes": {"poll": 0}})
    assert lanes_run.Knobs.from_env({}, {"lanes": {"poll": 5}}).poll == 5
    assert lanes_run.Knobs.from_env({}, {}).hold_max == 2 * 3600


def test_merge_hold_kept_when_fetch_fails(tmp_path):
    """Si el `fetch` falla tras el merge, el `origin/main` local es el viejo: el freno no se suelta (falla cerrado)."""
    import time as _t
    origin = tmp_path / "origin.git"
    merge_run = ["git commit -q --allow-empty -m merge",
                 f'git push -q "{origin}" HEAD:main',  # sin mover el origin/main local
                 "git remote set-url origin /no/existe/origin.git"]
    prs = [{"number": 7, "task": "T-9"}]
    tasks = ("T-1", "T-9")
    stale = _snap([("21", ["T-1"])], tasks=tasks, head="@LOCAL_ORIGIN_MAIN@")
    snaps = [_snap([("15", [7]), ("21", ["T-1"])], tasks=tasks, prs=prs), {**stale, "after_steps": 1}]
    repo, env = _rig(tmp_path, {"7": [_ok("15", "7", run=merge_run)], "T-1": [_ok("21", "T-1")]}, snaps)
    proc = _start(repo, env)
    log = tmp_path / "snapstate" / "snap.log"
    deadline = _t.time() + 20
    while _t.time() < deadline:
        shown = log.read_text().split("\n") if log.exists() else []
        if sum(1 for line in shown if line.startswith("1 ")) >= 5:
            break
        _t.sleep(0.05)
    (repo / ".harness" / "STOP").write_text("")
    proc.communicate(timeout=20)
    assert proc.returncode == 0
    assert [_prompt(c) for c in _calls(tmp_path)] == ["/sprint next --item 7 --row 15"]
    text = _lanes_log(repo)
    assert "git fetch falló" in text and "mantengo el freno" in text
    assert "CI de la base terminado" not in text
