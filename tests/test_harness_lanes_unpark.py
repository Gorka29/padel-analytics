"""T-322: el repartidor retoma solo una tarea apartada cuando cambia su huella (SC1–SC8b).

El repartidor es el de verdad y las acciones las calcula `decide` de verdad (`fake_decide_snapshot.py`). Las vueltas
se cuentan en `photos.jsonl`, nunca con el reloj.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from harness_fakes import ROOT, git
from test_harness_lanes import _calls, _lanes_log, _ok, _prompt, _rig, _run, _verdict

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl
import lanes_core as core
import lanes_run
import snapshot

FAKE = ROOT / "tests" / "fakes" / "fake_decide_snapshot.py"
A, B, C = "T-001", "T-002", "T-003"
REF_A = f"refs/heads/task/{A}-a"


def _task(tid: str, title: str = "tarea", tags=()) -> dict:
    return {"id": tid, "status": " ", "title": title, "deps": [], "tags": list(tags), "body": None}


def _facts(tasks, roadmap=None, designs=None, prs=()) -> dict:
    return {"currentBranch": None, "trackedChanges": False, "today": "2027-01-01",
            "sprint": {"id": 1, "goal": "g", "start": "2027-01-01", "end": "2099-01-01", "tasks": list(tasks)},
            "roadmap": roadmap if roadmap is not None else [_task(t) for t in tasks],
            "designs": {t: "listo" for t in tasks} if designs is None else designs,
            "prs": list(prs), "base": {"conclusion": "success", "inProgress": False}}


def _blocked(item: str, n: int = 2, row: str = "21") -> list[dict]:
    return [_verdict(row, item, "blocked") for _ in range(n)]


def _world_rig(tmp_path: Path, scenario: dict, world: dict, branches=(A, B), **knobs: str):
    """`_rig` sin `SNAPSHOT_CMD`: el repartidor llama a `.venv/bin/python snapshot.py`, que aquí es el simulado."""
    knobs = {"PARK_MAX_CHECKS": "40", "STALL_ROUNDS": "1000", **knobs}
    repo, env = _rig(tmp_path, scenario, [], **knobs)
    del env["SNAPSHOT_CMD"]
    for tid in branches:
        git(repo, "branch", f"task/{tid}-a", "origin/main", env=env)
    (tmp_path / "world.json").write_text(json.dumps(world))
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "{tmp_path / "world.json"}" '
                  f'"{tmp_path / "decide"}" "$@"\n')
    py.chmod(0o755)
    return repo, env


def _new_commit(repo: Path, env: dict) -> str:
    return git(repo, "commit-tree", "-p", "origin/main", "-m", "avance", "origin/main^{tree}",
               env=env).stdout.strip()


def _move_branch(tmp_path: Path, repo: Path, env: dict, offset: int = 0) -> None:
    """La rama de A avanza en la foto marca + `offset`."""
    path = tmp_path / "world.json"
    world = json.loads(path.read_text())
    world.setdefault("then", {})[str(offset)] = {"ref": {REF_A: _new_commit(repo, env)}}
    path.write_text(json.dumps(world))


def _photos(tmp_path: Path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "decide" / "photos.jsonl").read_text().splitlines()]


def _mark(photos: list[dict]) -> int:
    return next(p["n"] for p in photos if p["mark"])


def _launch_round(photos: list[dict], item: str, nth: int) -> int | None:
    """Vuelta (número de foto) cuyo reparto hizo el lanzamiento `nth` (desde 1) de `item`."""
    for p in photos:
        if sum(i == item for _, i in p["launches"]) >= nth:
            return p["n"] - 1
    return None


def _calls_of(tmp_path: Path, item: str) -> list[str]:
    return [_prompt(c) for c in _calls(tmp_path) if f"--item {item} " in _prompt(c)]


def _parked_arg(prompt: str) -> set[str]:
    words = prompt.split()
    return set(words[words.index("--parked") + 1].split(",")) if "--parked" in words else set()


# ---------------------------------------------------------------- SC1 y SC2


SC1_VARIANTS = {
    "en-marcha": ({"parked": [A, B], "nth": 2}, {}, 0),
    "aparcado": ({"parked": [A, B], "blocked": True, "nth": 2}, {"STALL_ROUNDS": "2"}, 1),
    "aparcado-stall1": ({"parked": [A, B], "blocked": True, "nth": 2}, {"STALL_ROUNDS": "1"}, 1),
}


@pytest.mark.parametrize("variant", list(SC1_VARIANTS))
def test_t322_sc1_sc2_parked_task_with_new_commit_is_relaunched(tmp_path, variant):
    """SC1/SC2: dos apartadas, la rama de una avanza; se lanza en ≤ 2 vueltas, sin reiniciar y viéndose."""
    when, knobs, delay = SC1_VARIANTS[variant]  # `delay`: aparcado, lo hecho dentro de la foto k se ve en la k+1
    scenario = {A: _blocked(A) + [_ok("21", A, sleep_s=0.5)] * 3, B: _blocked(B)}
    repo, env = _world_rig(tmp_path, scenario, {"facts": _facts([A, B]), "when": when, "stop_after": 8}, **knobs)
    _move_branch(tmp_path, repo, env)
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    first_seeing = _mark(photos) + delay
    launched = _launch_round(photos, A, 3)
    assert launched is not None, f"{A} no se vuelve a lanzar\n{log}"
    assert 1 <= launched - first_seeing + 1 <= 2, f"vueltas: {launched - first_seeing + 1}\n{log}"
    assert log.count("Repartidor:") == 1
    assert len(_calls_of(tmp_path, B)) == 2
    relaunch = _calls_of(tmp_path, A)[2]
    assert "--row 21" in relaunch
    after = log[log.index(f"{A} vuelve al reparto"):]
    assert "APARCADO" not in after[:after.index(" lanza ")]
    # SC2: la sesión recibe en `--parked` sólo la que sigue apartada, y con eso su foto sí la ofrece.
    assert _parked_arg(relaunch) == {B}
    facts = json.loads((tmp_path / "world.json").read_text())["facts"]
    snap = snapshot.assemble(facts, "", ",".join(_parked_arg(relaunch)), hl.load_config())
    assert A in next(a for a in snap["actions"] if a["row"] == "21")["allItems"]


# ---------------------------------------------------------------- SC3 y SC4


def _released(log: str) -> list[str]:
    return [line.split("] ", 1)[1].split()[0] for line in log.splitlines() if "vuelve al reparto" in line]


def test_t322_sc3_unchanged_parked_tasks_are_never_relaunched(tmp_path):
    scenario = {A: _blocked(A, 3), B: _blocked(B, 3)}
    repo, env = _world_rig(tmp_path, scenario, {"facts": _facts([A, B]), "when": {"parked": [A, B]}, "stop_after": 11})
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    assert len([ph for ph in photos[_mark(photos) + 1:] if ph["parked"] == f"{A},{B}"]) >= 10
    assert len(_calls(tmp_path)) == 4, log
    assert _released(log) == []


def test_t322_sc4_failed_photo_releases_nothing(tmp_path):
    scenario = {A: _blocked(A, 3), B: _blocked(B, 3)}
    world = {"facts": _facts([A, B]), "when": {"parked": [A, B]}, "fail": [1, 2, 3], "stop_after": 7}
    repo, env = _world_rig(tmp_path, scenario, world)
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    assert sum(ph["failed"] for ph in photos) == 3
    assert log.count("foto fallida") == 3
    assert len(_calls(tmp_path)) == 4, log
    assert _released(log) == []
    assert photos[-1]["parked"] == f"{A},{B}"


def _breakable_git(tmp_path: Path, flag: Path) -> None:
    """`git` primero en el PATH: mientras exista `flag`, sólo falla la lectura de las ramas de tarea."""
    wrapper = tmp_path / "bin" / "git"
    wrapper.write_text(f'#!/bin/sh\nif [ -e "{flag}" ]; then\n  case "$*" in\n'
                       f'    *"%(refname:short) %(objectname) refs/heads/task/"*) echo roto >&2; exit 128;;\n'
                       f'  esac\nfi\nexec "{shutil.which("git")}" "$@"\n')
    wrapper.chmod(0o755)


def test_t322_git_broken_for_stall_rounds_resumes_when_it_recovers(tmp_path):
    """Aparcado sólo porque git no lee las ramas: al recuperarse, sin más cambios, reanuda y lanza lo listo."""
    flag = tmp_path / "git-roto"
    flag.touch()
    world = {"facts": _facts([A]), "when": {"blocked": True}, "then": {"2": {"unflag": str(flag)}}, "stop_after": 6}
    repo, env = _world_rig(tmp_path, {A: [_ok("21", A, sleep_s=0.5)] * 10}, world, branches=(A,), STALL_ROUNDS="2")
    _breakable_git(tmp_path, flag)
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    assert all(ph["launches"] == [] for ph in photos[:_mark(photos) + 3]), log
    assert _calls_of(tmp_path, A), f"no reanuda al recuperarse git\n{log}"
    assert log.count("Reanudo:") == 1, log  # ni un falso «Reanudo» mientras git seguía roto y aparcado
    assert log.index("APARCADO") < log.index("Reanudo:") < log.index(" lanza "), log


def test_t322_git_breaking_while_parked_releases_and_launches_nothing(tmp_path):
    flag = tmp_path / "git-roto"
    world = {"facts": _facts([B]), "when": {"parked": [B], "blocked": True},
             "then": {"0": {"flag": str(flag)}, "3": {"unflag": str(flag)}}, "stop_after": 8}
    repo, env = _world_rig(tmp_path, {B: _blocked(B, 3)}, world, branches=(B,), STALL_ROUNDS="2")
    _breakable_git(tmp_path, flag)
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    assert log.count("] foto fallida: git no pudo leer las ramas (128) roto") == 3, log
    assert log.count("Reanudo:") == 2, log  # al romperse y al recuperarse, como con una foto fallida
    assert len(_calls(tmp_path)) == 2, log
    assert _released(log) == []
    assert _photos(tmp_path)[-1]["parked"] == B


def test_t322_sc4_git_failing_to_read_branches_releases_nothing(tmp_path):
    flag = tmp_path / "git-roto"
    scenario = {A: _blocked(A, 3), B: _blocked(B, 3)}
    world = {"facts": _facts([A, B]), "when": {"parked": [A, B]},
             "then": {"0": {"flag": str(flag)}, "3": {"unflag": str(flag)}}, "stop_after": 7}
    repo, env = _world_rig(tmp_path, scenario, world)
    _breakable_git(tmp_path, flag)
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    assert log.count("foto fallida: git no pudo leer las ramas (128) roto") == 3, log
    assert len(_calls(tmp_path)) == 4, log
    assert _released(log) == []
    assert _photos(tmp_path)[-1]["parked"] == f"{A},{B}"


def _dispatcher(tmp_path, monkeypatch, parked: dict, shas: dict):
    """Repartidor de verdad sin procesos: las ramas salen de `shas` y `launch` sólo anota el candidato."""
    cfg = hl.load_config()
    d = lanes_run.Dispatcher(tmp_path, cfg, 2, "", lanes_run.Knobs.from_env({}, cfg), {}, "token")
    d.st.parked.update(parked)
    launched: list = []
    monkeypatch.setattr(d, "branch_shas", lambda: dict(shas))
    monkeypatch.setattr(d, "launch", lambda k, c, fps: launched.append(c) or True)
    monkeypatch.setattr(lanes_run.lanes, "fetch_origin", lambda root: None)
    return d, snapshot.assemble(_facts([A]), "", A, cfg), launched


def test_t322_sc4_unknown_fingerprint_releases_nothing(tmp_path, monkeypatch):
    d, snap, launched = _dispatcher(tmp_path, monkeypatch, {A: "huella"}, {A: "1" * 40})
    monkeypatch.setattr(lanes_run.core, "item_fingerprints", lambda *a, **k: {})
    assert d.dispatch(snap, "g") is False
    assert d.st.parked == {A: "huella"} and launched == []


def test_t322_sc4_empty_stored_fingerprint_takes_the_first_known_one(tmp_path, monkeypatch):
    shas = {A: "1" * 40}
    d, snap, launched = _dispatcher(tmp_path, monkeypatch, {A: ""}, shas)
    for _ in range(2):
        assert d.dispatch(snap, "g") is False
        assert d.st.parked[A] and launched == []
    shas[A] = "2" * 40  # ahora sí cambia
    assert d.dispatch(snap, "g") is True  # soltar es movimiento, aunque no se lance nada en esta vuelta
    assert d.st.parked == {} and launched == []  # la 22b de esta foto ya no vale


def test_t322_changed_parked_only_known_changes_without_open_pr():
    parked = {B: "viejo", A: "viejo", C: "viejo", "T-004": "", "T-005": "igual", "T-006": "viejo",
              "PR-7": "viejo", "fila-2": "viejo"}
    st = core.DispatchState(running={}, parked=parked)
    fps = {k: "nuevo" for k in parked} | {"T-005": "igual"}
    del fps["T-006"]  # huella desconocida
    assert core.changed_parked(st, {"prs": [{"number": 9, "task": C}]}, fps) == [A, B]  # dos a la vez, ordenadas


def test_t322_item_fingerprints_extra_adds_keys_without_changing_the_rest():
    facts = _facts([A])
    base = core.item_fingerprints(facts, {C: "1" * 40})
    more = core.item_fingerprints(facts, {C: "1" * 40}, extra=[C, A])
    assert C not in base and more[C] != core.item_fingerprints(facts, {C: "2" * 40}, extra=[C])[C]
    assert {k: more[k] for k in base} == base


# ---------------------------------------------------------------- SC5


def test_t322_sc5_release_only_one_with_fresh_counters_and_park_it_again(tmp_path, monkeypatch):
    """El repartidor entero, en este proceso, para mirar su estado justo antes y después de soltar."""
    scenario = {A: _blocked(A, 5), B: _blocked(B, 3)}
    world = {"facts": _facts([A, B]), "when": {"parked": [A, B]}, "stop_after": 1000}
    repo, env = _world_rig(tmp_path, scenario, world, STALL_ROUNDS="3", PARK_MAX_CHECKS="3")
    _move_branch(tmp_path, repo, env)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    seen: list = []
    real = lanes_run.Dispatcher.unpark_if_changed

    def spy(self, key, new):
        parked_before = dict(self.st.parked)
        had_streak = key in self.fails or key in self.stales or key in self.cuts
        out = real(self, key, new)
        if out:
            counters = (self.fails.get(key), self.stales.get(key), self.cuts.get(key))
            seen.append((self, key, parked_before, had_streak, dict(self.st.parked), counters))
        return out

    monkeypatch.setattr(lanes_run.Dispatcher, "unpark_if_changed", spy)
    assert lanes_run.run(repo, hl.load_config(repo), 2, "", env) == 4  # acaba aparcado, ya sin nada que soltar
    log = _lanes_log(repo)
    ((d, key, parked_before, had_streak, parked_after, counters),) = seen
    assert key == A and had_streak  # antes de soltar sí tenía racha
    assert counters == (None, None, None)
    assert parked_after == {B: parked_before[B]}
    assert d.st.parked[B] == parked_before[B] and d.st.parked[A] != parked_before[A]
    assert len(_calls_of(tmp_path, A)) == 4 and len(_calls_of(tmp_path, B)) == 2, log
    assert log.count(f"{A} apartada tras") == 2 and log.count(f"{B} apartada tras") == 1
    assert log.count(f"{A}: blocked 1/2") == 2


# ---------------------------------------------------------------- SC6 y SC7


def _pr(number: int, tid: str, **over) -> dict:
    """PR en la fila 19 (borrador entregado, checks en verde, sin QA)."""
    pr = {"number": number, "kind": "task", "task": tid, "draft": True, "mergeable": "MERGEABLE",
          "labels": ["dev-done"], "checks": "green", "checksDetail": [], "qaRequired": True, "qaPassAtHead": False,
          "qaFailAtHead": False, "qaFailures": 0, "humanDecision": None, "verdictAtHead": None,
          "metaChangedAfterVerdict": False, "reviewRounds": 0, "specialists": [], "headSha": "h1",
          "url": f"https://github.com/o/r/pull/{number}"}
    return {**pr, **over}


def _retitled(tasks, changed: str) -> dict:
    return {"facts": {"roadmap": [{**t, "title": "reescrita"} if t["id"] == changed else t for t in tasks]}}


def _sc6_no_design():
    tasks = [_task(A), _task(B)]
    lot = f"{A},{B}"
    world = {"facts": _facts([A, B], roadmap=tasks, designs={}), "when": {"parked": [A, B]},
             "then": {"0": _retitled(tasks, A)}, "stop_after": 6}
    return world, {lot: _blocked(lot, row="20"), A: [_ok("20", A, sleep_s=0.5)] * 3}, A, 1, "20"


def _sc6_extend_candidate():
    tasks = [_task(A, tags=["human"]), _task(C)]
    world = {"facts": _facts([A], roadmap=tasks, designs={}), "when": {"parked": [A, C]},
             "then": {"0": _retitled(tasks, C)}, "stop_after": 6}
    scenario = {C: _blocked(C, row="22c") + [_ok("22c", C, sleep_s=0.5)] * 3, A: _blocked(A, row="22b")}
    return world, scenario, C, 3, "22c"


def _sc6_with_pr():
    world = {"facts": _facts([A], prs=[_pr(11, A)]), "when": {"parked": [A]},
             "then": {"0": {"facts": {"prs": [_pr(11, A, headSha="h2")]}}}, "stop_after": 6}
    return world, {A: _blocked(A, row="19") + [_ok("19", A, sleep_s=0.5)] * 3}, A, 3, "19"


@pytest.mark.parametrize("case", [_sc6_no_design, _sc6_extend_candidate, _sc6_with_pr],
                         ids=["fila20", "fila22c", "con-pr"])
def test_t322_sc6_changed_parked_item_is_relaunched_and_visible_to_its_session(tmp_path, case):
    world, scenario, item, nth, row = case()
    repo, env = _world_rig(tmp_path, scenario, world, branches=())
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    launched = _launch_round(photos, item, nth)
    assert launched is not None, f"{item} no se vuelve a lanzar\n{log}"
    assert 1 <= launched - _mark(photos) + 1 <= 2, log
    relaunch = _calls_of(tmp_path, item)[nth - 1]
    assert f"--row {row}" in relaunch
    assert item not in _parked_arg(relaunch), relaunch


def test_t322_sc7_pr_mergeable_going_unknown_and_back_does_not_relaunch(tmp_path):
    """Con PR no se suelta en `dispatch`: mientras ninguna fila lo ofrezca, un `UNKNOWN` pasajero no cuenta.

    B tiene un PR con checks pendientes: así el sprint no está «todo bloqueado» y no sale la 22b.
    """
    other = _pr(12, B, checks="pending", labels=[])
    unknown = _pr(11, A, checks="pending", mergeable="UNKNOWN")
    world = {"facts": _facts([A, B], prs=[_pr(11, A), other]), "when": {"parked": [A]},
             "then": {"0": {"facts": {"prs": [unknown, other]}}, "3": {"facts": {"prs": [_pr(11, A), other]}}},
             "stop_after": 7}
    repo, env = _world_rig(tmp_path, {A: _blocked(A, 3, row="19")}, world, branches=())
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    between = photos[_mark(photos):_mark(photos) + 3]
    assert [[row for row, _ in ph["rows"]] for ph in between] == [["23", "24"]] * 3  # nadie la ofrece mientras cambia
    assert any(row == "19" for row, _ in photos[-1]["rows"])  # y al volver se ofrece con su huella de antes
    assert len(_calls(tmp_path)) == 2, log
    assert _released(log) == []


# ---------------------------------------------------------------- SC8


@pytest.mark.parametrize("candidate", [True, False], ids=["con-elegibles", "sin-elegibles"])
def test_t322_sc8_everything_waiting_for_people_is_as_before(tmp_path, candidate):
    tasks = [_task(A, tags=["human"]), _task(B, tags=["human"])] + ([_task(C)] if candidate else [])
    item, row = (C, "22c") if candidate else (f"{A},{B}", "22b")
    world = {"facts": _facts([A, B], roadmap=tasks, designs={}), "stop_after": 3}
    repo, env = _world_rig(tmp_path, {item: [_ok(row, item, sleep_s=0.5)] * 3}, world, branches=())
    p = _run(repo, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _photos(tmp_path)[0]["suggested"] == row
    assert _prompt(_calls(tmp_path)[0]) == f"/sprint next --item {item} --row {row}"


def test_t322_sc8b_returning_task_goes_before_the_extend_barrier(tmp_path):
    tasks = [_task(A), _task(B), _task(C)]
    scenario = {A: _blocked(A) + [_ok("21", A, sleep_s=0.5)] * 3, B: _blocked(B), C: [_ok("22c", C)] * 3}
    world = {"facts": _facts([A, B], roadmap=tasks), "when": {"parked": [A, B]}, "stop_after": 6}
    repo, env = _world_rig(tmp_path, scenario, world)
    _move_branch(tmp_path, repo, env)
    p = _run(repo, env)
    log = _lanes_log(repo)
    assert p.returncode == 0, p.stdout + p.stderr
    photos = _photos(tmp_path)
    assert ["22c", [C]] in photos[_mark(photos)]["rows"]  # esa foto aún traía la 22c
    after = [_prompt(c) for c in _calls(tmp_path)][4:]
    assert after and f"--item {A} --row 21" in after[0], log
