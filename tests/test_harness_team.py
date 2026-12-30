"""Harness de equipo (docs/harness/METHODOLOGY.md): marcadores, gates de merge, tabla de decisión,
verificación de tareas, bloqueo y guard propuesto. Todo con hechos sintéticos: sin red ni gh."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/harness"))
sys.path.insert(0, str(ROOT / "scripts/harness/proposed"))

import doctor
import guard_bash as proposed_guard
import harnesslib as hl
import ship_pr
import snapshot
import sprint_lock
import verify_task

CFG = hl.load_config()
ME = "team-bot"
SHA = "a" * 40
OLD = "b" * 40
ROADMAP = """# Backlog

## Fase X

- [x] T-001 — Base (deps: —)
  hecho
- [ ] T-002 — Tracking (deps: T-001)
  criterio
- [ ] T-003 — Pelota (deps: T-002)
  criterio
- [ ] T-004 — Detector real (deps: T-001) #gpu
  criterio
"""


def comment(body, author=ME):
    return {"author": author, "body": body}


def good_pr(**over):
    pr = {
        "number": 7, "state": "OPEN", "baseRef": "main", "draft": False, "crossRepo": False,
        "mergeable": "MERGEABLE", "headRef": "task/T-002-tracking", "headSha": SHA,
        "files": ["src/padel/tracking/players.py", "tests/test_tracking_players.py", "docs/ROADMAP.md"],
        "filesComplete": True, "labels": ["pr-approved"],
        "comments": [comment(f"QA-PASS {SHA}"), comment(f"PR-REVIEW {SHA} APPROVED\nbien")],
        "checks": {"test (3.11)": "success", "test (3.13)": "success"},
        "roadmapAtHead": ROADMAP.replace("- [ ] T-002", "- [x] T-002"),
    }
    pr.update(over)
    return pr


GREEN_BASE = {"conclusion": "success", "headSha": OLD}


def failed_gates(pr, base=GREEN_BASE, cfg=CFG):
    return [g["gate"] for g in hl.evaluate_merge_gates(pr, base, ME, cfg) if not g["ok"]]


# ----------------------------------------------------------------------------- configuración


def test_project_config_is_valid_and_merge_is_gated():
    assert CFG["merge"]["auto"] is True
    assert CFG["ci"]["requiredChecks"]
    assert CFG["repo"]["baseBranch"] == "main"


@pytest.mark.parametrize("path,value", [
    (("merge", "auto"), "yes"), (("ci", "requiredChecks"), []), (("repo", "github"), "sin-barra"),
    (("sprint", "stepBudget"), True), (("commands", "unitTest"), []),
])
def test_config_fails_closed(path, value):
    cfg = copy.deepcopy(CFG)
    cfg[path[0]][path[1]] = value
    with pytest.raises(hl.Refusal):
        hl.validate_config(cfg)
    del cfg[path[0]][path[1]]
    with pytest.raises(hl.Refusal):
        hl.validate_config(cfg)


def test_globs():
    assert hl.path_matches("docs/research/x/y.md", ["docs/**"])
    assert hl.path_matches("README.md", ["*.md"])
    assert not hl.path_matches("docs/x.md", ["*.md"])
    assert not hl.path_matches("src/padel/court.py", CFG["repo"]["qaExemptPaths"])
    assert hl.path_matches("src/padel/tracking/ball.py", ["src/padel/tracking/**"])
    assert hl.all_exempt(["docs/a.md", "README.md"], CFG["repo"]["qaExemptPaths"])
    assert not hl.all_exempt([], CFG["repo"]["qaExemptPaths"])
    assert hl.matching_specialists(["pyproject.toml", "src/padel/court.py"], CFG) == [
        "license-auditor", "cv-engineer"]


# ----------------------------------------------------------------------------- marcadores


def test_markers_bind_to_sha_and_account():
    cs = [comment(f"QA-PASS {SHA}", author="otro"), comment(f"QA-PASS {OLD}")]
    assert not hl.qa_pass_at(cs, SHA, ME)
    assert hl.qa_pass_at(cs + [comment(f"QA-PASS {SHA}\ndetalle")], SHA, ME)
    assert hl.parse_marker(f"texto\nQA-PASS {SHA}") is None
    assert hl.parse_marker(f"QA-PASS {SHA[:39]}") is None


def test_latest_review_wins_whoever_wrote_it():
    cs = [comment(f"PR-REVIEW {SHA} APPROVED")]
    assert hl.review_verdict_at(cs, SHA, ME) == "APPROVED"
    later = cs + [comment(f"PR-REVIEW {SHA} CHANGES-REQUESTED", author="otro")]
    assert hl.review_verdict_at(later, SHA, ME) is None
    assert hl.review_verdict_at(cs, OLD, ME) is None


def test_rounds_and_failures_count_distinct_heads():
    cs = [comment(f"PR-REVIEW {OLD} CHANGES-REQUESTED"), comment(f"PR-REVIEW {OLD} CHANGES-REQUESTED"),
          comment(f"PR-REVIEW {SHA} CHANGES-REQUESTED"), comment(f"QA-FAIL {OLD}"), comment(f"QA-FAIL {SHA}")]
    assert hl.review_rounds(cs, ME) == 2
    assert hl.qa_failures(cs, ME) == 2


@pytest.mark.parametrize("role,body,code", [
    ("dev", f"QA-PASS {SHA}", "marker-role"),
    ("pr-review", f"QA-PASS {SHA}", "marker-role"),
    ("qa", f"PR-REVIEW {SHA} APPROVED", "marker-role"),
    ("qa", f"QA-PASS {OLD}", "marker-stale"),
    ("qa", f"QA-PASS {SHA} extra", "marker-malformed"),
    ("pr-review", f"PR-REVIEW {SHA} LGTM", "marker-malformed"),
    ("dev", f"Arreglado\nQA-PASS {SHA}", "marker-position"),
    ("hacker", "hola", "role"),
    ("qa", "   ", "empty"),
])
def test_comment_validation_refuses(role, body, code):
    with pytest.raises(hl.Refusal) as e:
        hl.validate_comment(role, body, SHA)
    assert e.value.code == code


def test_comment_validation_accepts():
    hl.validate_comment("qa", f"QA-PASS {SHA}\n\nAC1 PASS", SHA)
    hl.validate_comment("pr-review", f"PR-REVIEW {SHA} CHANGES-REQUESTED\n- HIGH x.py:3", SHA)
    hl.validate_comment("dev", "Ronda de revisión: arreglados 2 hallazgos", SHA)


# ----------------------------------------------------------------------------- gates de merge


def test_all_gates_pass_on_a_good_pr():
    assert failed_gates(good_pr()) == []


@pytest.mark.parametrize("over,gate", [
    ({"state": "MERGED"}, "state"),
    ({"baseRef": "develop"}, "base"),
    ({"draft": True}, "draft"),
    ({"draft": None}, "draft"),
    ({"crossRepo": True}, "same-repo"),
    ({"mergeable": "CONFLICTING"}, "mergeable"),
    ({"mergeable": "UNKNOWN"}, "mergeable"),
    ({"checks": {"test (3.11)": "success"}}, "verify"),
    ({"checks": {"test (3.11)": "success", "test (3.13)": "failure"}}, "verify"),
    ({"checks": {"test (3.11)": "success", "test (3.13)": "pending"}}, "verify"),
    ({"comments": [comment(f"QA-PASS {SHA}")]}, "pr-review"),
    ({"comments": [comment(f"QA-PASS {SHA}"), comment(f"PR-REVIEW {OLD} APPROVED")]}, "pr-review"),
    ({"comments": [comment(f"QA-PASS {SHA}"), comment(f"PR-REVIEW {SHA} APPROVED", author="otro")]}, "pr-review"),
    ({"comments": [comment(f"QA-PASS {OLD}"), comment(f"PR-REVIEW {SHA} APPROVED")]}, "qa"),
    ({"labels": ["pr-approved", "needs-human"]}, "labels"),
    ({"labels": ["qa-failed"]}, "labels"),
    ({"roadmapAtHead": ROADMAP}, "task"),
    ({"roadmapAtHead": None}, "task"),
])
def test_each_gate_fails_closed(over, gate):
    assert gate in failed_gates(good_pr(**over))


def test_head_sha_gate_and_base_health():
    assert "head-sha" in failed_gates(good_pr(headSha="xyz"))
    assert failed_gates(good_pr(), base={"conclusion": "failure"}) == ["main-healthy"]
    assert failed_gates(good_pr(), base={}) == ["main-healthy"]


def test_docs_pr_is_qa_exempt_only_with_complete_file_list():
    docs = good_pr(headRef="docs/sprint-1-20261129", files=["docs/harness/sprint.json", "docs/ROADMAP.md"],
                   comments=[comment(f"PR-REVIEW {SHA} APPROVED")], roadmapAtHead=ROADMAP)
    assert failed_gates(docs) == []
    assert "qa" in failed_gates({**docs, "filesComplete": False})
    assert "qa" in failed_gates({**docs, "files": ["docs/a.md", "src/padel/court.py"]})


def test_task_gate_accepts_blocked_and_fix_branches():
    blocked = ROADMAP.replace("- [ ] T-002", "- [~] T-002")
    assert failed_gates(good_pr(roadmapAtHead=blocked)) == []
    assert failed_gates(good_pr(headRef="fix/T-002-nan")) == []
    assert "task" in failed_gates(good_pr(headRef="task/sin-id"))


def test_check_runs_aggregate():
    assert hl.aggregate_check_states(["success", "success"]) == "success"
    assert hl.aggregate_check_states(["success", "pending"]) == "pending"
    assert hl.aggregate_check_states(["success", "failure"]) == "failure"
    assert hl.aggregate_check_states(["cancelled"]) == "failure"


# ----------------------------------------------------------------------------- tabla de decisión

SPRINT = {"id": 1, "goal": "tracking", "start": "2026-11-29", "end": "2026-12-06", "tasks": ["T-002", "T-003"]}


def facts(**over):
    f = {"today": "2026-11-30", "currentBranch": "task/T-002-tracking", "trackedChanges": False,
         "base": {"conclusion": "success", "inProgress": False}, "sprint": SPRINT,
         "roadmap": hl.backlog.parse(ROADMAP), "designs": {}, "prs": [], "allow": []}
    f.update(over)
    return f


def pr(**over):
    return hl.pr_facts(good_pr(**over), ME, CFG)


def first(f):
    return hl.suggested(hl.decide(f, CFG))


def test_no_sprint_means_po_plan():
    s = first(facts(sprint=None))
    assert (s["row"], s["action"]) == ("3", "po plan")


def test_undesigned_then_designed_task():
    s = first(facts())
    assert (s["action"], s["items"]) == ("tl design", ["T-002", "T-003"])
    s = first(facts(designs={"T-002": "listo", "T-003": "listo"}))
    assert (s["action"], s["items"]) == ("dev", ["T-002"])  # T-003 depende de T-002, aún no hecha


def test_blocked_design_goes_to_po_groom():
    s = first(facts(designs={"T-002": "bloqueado", "T-003": "listo"}))
    assert (s["action"], s["items"]) == ("po groom", ["T-002"])


def test_regroomed_design_goes_back_to_tl_not_po():
    """Un diseño bloqueado cuya tarea ya replanteó el PO se rediseña; no se vuelve a pedir groom."""
    acts = hl.decide(facts(designs={"T-002": "replanteado", "T-003": "listo"}), CFG)
    assert [a["row"] for a in acts if a["row"] == "5"] == []
    s = first(facts(designs={"T-002": "replanteado", "T-003": "listo"}))
    assert (s["action"], s["items"]) == ("tl design", ["T-002"])


def _commit_at(root, when, msg):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@x", "PATH": "/usr/bin:/bin",
           "GIT_AUTHOR_DATE": f"{when} +0000", "GIT_COMMITTER_DATE": f"{when} +0000"}
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)
    subprocess.run(["git", "commit", "-qm", msg], cwd=root, check=True, env=env)


def test_regroomed_compares_design_and_roadmap_commit_times(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    write(tmp_path, "docs/ROADMAP.md", ROADMAP)
    _commit_at(tmp_path, "2026-12-01T10:00:00", "base")
    git(tmp_path, "switch", "-qc", "task/T-002-tracking")
    write(tmp_path, "docs/designs/T-002.md", "# T-002\n\nEstado: bloqueado — falta decisión\n")
    _commit_at(tmp_path, "2026-12-01T11:00:00", "T-002: diseño")
    git(tmp_path, "switch", "-q", "main")
    run = hl.Runner(tmp_path)
    # Sin cambios del ROADMAP después del diseño: sigue bloqueado (va al PO).
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-002") is False
    # Un cambio posterior que no toca T-002 no cuenta.
    write(tmp_path, "docs/ROADMAP.md", ROADMAP + "\n- [ ] T-020 Otra cosa\n")
    _commit_at(tmp_path, "2026-12-01T12:00:00", "docs: otra tarea")
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-002") is False
    # El groom de T-002, posterior al diseño, sí.
    write(tmp_path, "docs/ROADMAP.md", (ROADMAP + "\n- [ ] T-020 Otra cosa\n").replace(
        "- [ ] T-002", "- [ ] T-002 (replanteada)", 1))
    _commit_at(tmp_path, "2026-12-01T13:00:00", "docs: groom de T-002")
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-002") is True
    # Una tarea sin diseño en esa rama no cuenta.
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-003") is False
    # Un rediseño posterior al groom vuelve a dejarlo como bloqueado normal.
    git(tmp_path, "switch", "-q", "task/T-002-tracking")
    write(tmp_path, "docs/designs/T-002.md", "# T-002\n\nEstado: bloqueado — sigue faltando\n")
    _commit_at(tmp_path, "2026-12-01T14:00:00", "T-002: diseño")
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-002") is False


def test_regroomed_uses_when_the_groom_reached_the_base(tmp_path):
    """Un groom escrito antes del diseño pero mergeado después cuenta: vale la hora del merge en la base."""
    git(tmp_path, "init", "-q", "-b", "main")
    write(tmp_path, "docs/ROADMAP.md", ROADMAP)
    _commit_at(tmp_path, "2026-12-01T10:00:00", "base")
    git(tmp_path, "switch", "-qc", "docs/groom")
    write(tmp_path, "docs/ROADMAP.md", ROADMAP.replace("- [ ] T-002", "- [ ] T-002 (replanteada)", 1))
    _commit_at(tmp_path, "2026-12-01T10:30:00", "docs: groom de T-002")
    git(tmp_path, "switch", "-q", "main")
    git(tmp_path, "switch", "-qc", "task/T-002-tracking")
    write(tmp_path, "docs/designs/T-002.md", "# T-002\n\nEstado: bloqueado — falta decisión\n")
    _commit_at(tmp_path, "2026-12-01T11:00:00", "T-002: diseño")
    git(tmp_path, "switch", "-q", "main")
    run = hl.Runner(tmp_path)
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-002") is False
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@x", "PATH": "/usr/bin:/bin",
           "GIT_AUTHOR_DATE": "2026-12-01T12:00:00 +0000", "GIT_COMMITTER_DATE": "2026-12-01T12:00:00 +0000"}
    subprocess.run(["git", "merge", "-q", "--no-ff", "-m", "Merge groom", "docs/groom"], cwd=tmp_path,
                   check=True, env=env)
    assert snapshot.regroomed(run, "main", "task/T-002-tracking", "T-002") is True


def test_blocking_tags_are_not_worked_unless_allowed():
    sp = {**SPRINT, "tasks": ["T-004"]}
    s = first(facts(sprint=sp))
    # T-260: con elegibles en el backlog (T-002) el PO amplía el sprint; sin ellas, groom como antes.
    assert (s["row"], s["action"], s["items"]) == ("22c", "po extend", ["T-002"])
    only_gpu = [t for t in hl.backlog.parse(ROADMAP) if t["id"] in ("T-001", "T-004")]
    s = first(facts(sprint=sp, roadmap=only_gpu))
    assert (s["row"], s["action"]) == ("22b", "po groom")
    s = first(facts(sprint=sp, allow=["gpu"]))
    assert (s["action"], s["items"]) == ("tl design", ["T-004"])


def test_pr_lifecycle_rows():
    draft = pr(draft=True, labels=["dev-done"], comments=[])
    assert first(facts(prs=[draft]))["action"] == "qa"
    passed = pr(labels=[], comments=[comment(f"QA-PASS {SHA}")])
    assert first(facts(prs=[passed]))["action"] == "pr-review"
    approved = pr()
    s = first(facts(prs=[approved]))
    assert (s["row"], s["action"], s["items"]) == ("15", "merge", [7])
    stale = pr(comments=[comment(f"QA-PASS {OLD}"), comment(f"PR-REVIEW {OLD} APPROVED")])
    assert first(facts(prs=[stale]))["action"] == "qa recheck"
    failed = pr(labels=["qa-failed"], comments=[comment(f"QA-FAIL {SHA}")])
    assert first(facts(prs=[failed]))["action"] == "dev qa-round"
    changes = pr(labels=["pr-changes"], comments=[comment(f"QA-PASS {SHA}"),
                                                   comment(f"PR-REVIEW {SHA} CHANGES-REQUESTED")])
    assert first(facts(prs=[changes]))["action"] == "dev review-round"


def test_pr_with_task_is_not_designed_again():
    s = first(facts(prs=[pr(draft=True, labels=["dev-done"], comments=[], checks={})]))
    assert s["action"] == "tl design" and s["items"] == ["T-003"]


def test_red_base_blocks_merges_and_needs_judgement():
    acts = hl.decide(facts(base={"conclusion": "failure"}, prs=[pr()]), CFG)
    assert hl.suggested(acts)["row"] == "2" and hl.suggested(acts)["needsJudgement"]
    assert not [a for a in acts if a["action"] == "merge"]


def test_red_base_with_fix_pr_in_flight_does_not_relaunch_row_2():
    """Con el arreglo de la base ya en un PR `fix/`, la fila 2 no se repite: el PR sigue su ciclo y se mergea."""
    red = {"conclusion": "failure", "inProgress": False}
    fix = pr(headRef="fix/T-002-lock")
    acts = hl.decide(facts(base=red, prs=[fix]), CFG)
    assert not [a for a in acts if a["row"] == "2"]
    assert hl.suggested(acts)["action"] == "merge" and hl.suggested(acts)["items"] == [fix["number"]]
    # Un PR de tarea normal sigue sin mergearse con la base en rojo.
    acts = hl.decide(facts(base=red, prs=[fix, pr(number=8)]), CFG)
    assert [a["items"] for a in acts if a["action"] == "merge"] == [[fix["number"]]]
    # Con el arreglo aún en borrador (sin QA), la fila 2 tampoco vuelve.
    draft = pr(headRef="fix/T-002-lock", draft=True, labels=["dev-done"], comments=[])
    acts = hl.decide(facts(base=red, prs=[draft]), CFG)
    assert not [a for a in acts if a["row"] == "2"]
    # Mientras la base está ejecutándose no se mergea ni el arreglo.
    acts = hl.decide(facts(base={"conclusion": "failure", "inProgress": True}, prs=[fix]), CFG)
    assert not [a for a in acts if a["action"] == "merge"]


def test_main_healthy_gate_lets_only_the_fix_branch_through_a_red_base():
    red = {"conclusion": "failure", "headSha": OLD}
    assert failed_gates(good_pr(headRef="fix/T-002-lock"), base=red) == []
    assert failed_gates(good_pr(headRef="fix/T-002-lock"), base={"conclusion": "timed_out"}) == []
    assert failed_gates(good_pr(), base=red) == ["main-healthy"]
    # Sin conclusión conocida falla cerrado también para un arreglo.
    assert failed_gates(good_pr(headRef="fix/T-002-lock"), base={}) == ["main-healthy"]


def test_escalation_falls_through_and_skips_the_pr():
    cs = [comment(f"QA-FAIL {c * 40}") for c in "cde"]
    acts = hl.decide(facts(prs=[pr(labels=["qa-failed"], comments=cs)]), CFG)
    assert acts[0]["action"] == "label-needs-human" and acts[0]["fallThrough"]
    assert not [a for a in acts if a["action"] == "dev qa-round"]


def test_conflict_and_red_checks():
    assert first(facts(prs=[pr(mergeable="CONFLICTING")]))["action"] == "dev merge"
    s = first(facts(prs=[pr(checks={"test (3.11)": "failure", "test (3.13)": "success"})]))
    assert s["row"] == "7/11" and s["needsJudgement"]


def test_docs_pr_flow_and_merge_auto_off():
    docs = pr(headRef="docs/sprint-2", draft=True, files=["docs/harness/sprint.json"], labels=[], comments=[])
    acts = hl.decide(facts(prs=[docs]), CFG)
    assert [a["action"] for a in acts][:2] == ["mark-ready", "pr-review"]
    off = copy.deepcopy(CFG)
    off["merge"]["auto"] = False
    acts = hl.decide(facts(prs=[pr()]), off)
    assert next(a for a in acts if a["action"] == "report-approved")["fallThrough"]


def test_sprint_review_when_done_or_late():
    done = ROADMAP.replace("- [ ] T-002", "- [x] T-002").replace("- [ ] T-003", "- [x] T-003")
    assert first(facts(roadmap=hl.backlog.parse(done)))["action"] == "po review"
    assert first(facts(today="2026-12-07"))["action"] == "po review"


def test_idle_and_leave_base():
    sp = {**SPRINT, "tasks": ["T-002"]}
    f = facts(sprint=sp, prs=[pr(checks={"test (3.11)": "pending", "test (3.13)": "success"})])
    assert first(f)["action"] == "wait-checks"
    acts = hl.decide(facts(currentBranch="main", trackedChanges=True), CFG)
    assert hl.suggested(acts)["action"] == "leave-base"


# ----------------------------------------------------------------------------- sprint y diseño


def test_sprint_validation():
    assert hl.load_sprint(None) is None
    assert hl.load_sprint(json.dumps(SPRINT))["id"] == 1
    for bad in ({**SPRINT, "end": "2026-11-01"}, {**SPRINT, "tasks": ["T-2"]},
                {**SPRINT, "tasks": ["T-002", "T-002"]}, {**SPRINT, "id": "1"}):
        with pytest.raises(hl.Refusal):
            hl.load_sprint(json.dumps(bad))
    with pytest.raises(hl.Refusal):
        hl.load_sprint("{no json")


def test_design_state():
    assert snapshot.design_state(None) is None
    assert snapshot.design_state("# T\n\nEstado: listo\n") == "listo"
    assert snapshot.design_state("Estado: bloqueado — falta GPU") == "bloqueado"
    assert snapshot.design_state("sin estado") == "incompleto"


def test_ship_branch_rules():
    ship_pr.check_branch("task/T-002-tracking", "T-002", CFG)
    ship_pr.check_branch("docs/sprint-1", None, CFG)
    for branch, task in [("main", "T-002"), (None, "T-002"), ("task/T-003-x", "T-002"),
                         ("feature/x", None), ("task/T-002-x", "T-2")]:
        with pytest.raises(hl.Refusal):
            ship_pr.check_branch(branch, task, CFG)


# ----------------------------------------------------------------------------- verify_task con git real


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@x", "PATH": "/usr/bin:/bin"})


def write(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    write(tmp_path, "docs/ROADMAP.md", ROADMAP)
    write(tmp_path, "docs/PROGRESS.md", "# Diario\n\n## 2026-11-28 — T-001 Base\n")
    write(tmp_path, "tests/test_a.py", "def test_a():\n    assert True\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "base")
    git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(tmp_path, "switch", "-qc", "task/T-002-tracking")
    write(tmp_path, "docs/designs/T-002.md", "# T-002\n\nEstado: listo\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "T-002: diseño")
    write(tmp_path, "docs/ROADMAP.md", ROADMAP.replace("- [ ] T-002", "- [x] T-002"))
    write(tmp_path, "docs/progress/T-002.md", "# T-002 — Tracking\n\n## 2026-11-30\nIDF1 0,93 medido.\n")
    write(tmp_path, "tests/test_b.py", "def test_b():\n    assert 1 + 1 == 2\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "T-002: tracking")
    return tmp_path


def dev_checks(root):
    info = verify_task.collect_dev(hl.Runner(root), CFG, "T-002")
    return {c["id"]: c["ok"] for c in verify_task.verify_dev(info, "T-002", CFG)}


def test_verify_dev_passes_on_a_clean_task_branch(repo):
    assert all(dev_checks(repo).values()), dev_checks(repo)


def test_verify_dev_catches_shortcuts(repo):
    git(repo, "rm", "-q", "tests/test_a.py")
    write(repo, "tests/test_b.py", "import pytest\n\n@pytest.mark.skip\ndef test_b():\n    assert 0\n")
    write(repo, "docs/PROGRESS.md", "# Diario reescrito\n\n## T-002\n")
    write(repo, ".claude/settings.json", "{}")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "atajos")
    write(repo, "src.py", "x = 1\n")
    git(repo, "add", "src.py")
    checks = dev_checks(repo)
    for cid in ("tests-kept", "no-new-skips", "legacy-progress-untouched", "guards-untouched", "commits",
                "clean-tree"):
        assert checks[cid] is False, cid


def test_verify_dev_requires_the_task_progress_file(repo):
    """Cada tarea escribe su diario en docs/progress/T-XXX.md: si no existe o no se toca, falla."""
    git(repo, "rm", "-q", "docs/progress/T-002.md")
    git(repo, "commit", "-qm", "T-002: sin diario")
    checks = dev_checks(repo)
    assert checks["progress"] is False
    assert checks["legacy-progress-untouched"] is True


def test_verify_dev_legacy_progress_append_is_refused(repo):
    """Añadir al histórico docs/PROGRESS.md vuelve a provocar el conflicto entre PR: se rechaza."""
    with open(repo / "docs/PROGRESS.md", "a") as fh:
        fh.write("\n## 2026-11-30 — T-002 otra entrada\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "T-002: entrada en el histórico")
    checks = dev_checks(repo)
    assert checks["legacy-progress-untouched"] is False
    assert checks["progress"] is True


def test_verify_pr_modes():
    p = {**good_pr(draft=False, labels=["pr-approved"])}
    ok = {c["id"]: c["ok"] for c in verify_task.verify_pr(p, "qa", ME, CFG, dirty=False)}
    assert all(ok.values())
    ok = {c["id"]: c["ok"] for c in verify_task.verify_pr(p, "review", ME, CFG, dirty=False)}
    assert all(ok.values())
    bad = {**p, "labels": ["pr-changes"], "draft": True}
    assert {c["id"] for c in verify_task.verify_pr(bad, "review", ME, CFG, False) if c["ok"] is False} == {
        "label-matches"}
    assert {c["id"] for c in verify_task.verify_pr(bad, "qa", ME, CFG, True) if c["ok"] is False} == {
        "pr-ready", "no-local-changes"}


# ----------------------------------------------------------------------------- bloqueo


def test_sprint_lock(tmp_path):
    lock = tmp_path / ".harness/sprint.lock"
    a = sprint_lock.acquire(lock, 90, now=1000.0)
    assert a["acquired"] and not a["tookOver"]
    assert not sprint_lock.acquire(lock, 90, now=1000.0 + 60)["acquired"]
    sprint_lock.heartbeat(lock, a["token"], now=1000.0 + 80 * 60)
    assert not sprint_lock.acquire(lock, 90, now=1000.0 + 160 * 60)["acquired"]
    b = sprint_lock.acquire(lock, 90, now=1000.0 + 171 * 60)
    assert b["acquired"] and b["tookOver"]
    with pytest.raises(hl.Refusal) as e:
        sprint_lock.heartbeat(lock, a["token"])
    assert e.value.code == "not-owner"
    sprint_lock.release(lock, b["token"])
    with pytest.raises(hl.Refusal):
        sprint_lock.release(lock, b["token"])
    lock.write_text("{roto")
    with pytest.raises(hl.Refusal):
        sprint_lock.acquire(lock, 90)


# ----------------------------------------------------------------------------- doctor


def test_doctor_on_this_repo_has_no_structural_fail():
    res = {r["id"]: r for r in doctor.run_checks(ROOT, offline=True)}
    for cid, r in res.items():
        if not cid.startswith("venv-"):  # el CI instala sin .venv
            assert r["status"] != "FAIL", r
    for name in doctor.AGENTS:
        assert res[f"agent-{name}"]["status"] == "PASS"


def _draft_status(root):
    res = [r for r in doctor.run_checks(root, offline=True) if r["id"] == "guard-draft-pending"]
    return res[0]["status"] if res else None


def test_doctor_warns_about_a_guard_draft_not_promoted(tmp_path):
    proposed = tmp_path / "scripts/harness/proposed"
    drafts = tmp_path / "scripts/harness/guard_drafts"
    proposed.mkdir(parents=True)
    drafts.mkdir(parents=True)
    (proposed / "guard_bash.py").write_text("# a\n")
    assert _draft_status(tmp_path) is None  # sin borrador
    (drafts / "guard_bash.py").write_text("# a\n")
    assert _draft_status(tmp_path) == "PASS"  # idéntico a proposed/: el chequeo sale y es PASS
    (drafts / "guard_bash.py").write_text("# b\n")
    assert _draft_status(tmp_path) == "WARN"
    detail = next(r["detail"] for r in doctor.run_checks(tmp_path, offline=True) if r["id"] == "guard-draft-pending")
    assert "borrador de guarda sin promover" in detail and "proposed/" in detail


def test_t257_doctor_fails_when_venv_lacks_xdist(tmp_path):
    """T-257: el gate corre con `-n auto`; un `.venv` sin xdist es FAIL con el remedio, y con xdist PASS."""
    py = tmp_path / ".venv/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/sh\ncase "$2" in *xdist*) exit 1;; esac\nexit 0\n')  # `import xdist` falla
    py.chmod(0o755)
    res = {r["id"]: r for r in doctor.run_checks(tmp_path, offline=True)}
    assert res["venv-xdist"]["status"] == "FAIL"
    assert 'pip install -e ".[dev]"' in res["venv-xdist"]["detail"]
    py.write_text("#!/bin/sh\nexit 0\n")
    res = {r["id"]: r for r in doctor.run_checks(tmp_path, offline=True)}
    assert res["venv-xdist"]["status"] == "PASS"


def test_t304_sc14_doctor_fails_when_venv_lacks_pytest_timeout(tmp_path):
    """SC14 (T-304): un `.venv` sin pytest-timeout es FAIL con el remedio, y con él PASS."""
    py = tmp_path / ".venv/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/sh\ncase "$2" in *pytest_timeout*) exit 1;; esac\nexit 0\n')
    py.chmod(0o755)
    res = {r["id"]: r for r in doctor.run_checks(tmp_path, offline=True)}
    assert res["venv-timeout"]["status"] == "FAIL"
    assert 'pip install -e ".[dev]"' in res["venv-timeout"]["detail"]
    assert res["venv-xdist"]["status"] == "PASS"
    py.write_text("#!/bin/sh\nexit 0\n")
    res = {r["id"]: r for r in doctor.run_checks(tmp_path, offline=True)}
    assert res["venv-timeout"]["status"] == "PASS"


def test_t304_sc15_run_gate_drops_padel_shard_and_keeps_the_rest(tmp_path, monkeypatch):
    """SC15 (T-304): con `PADEL_SHARD` heredado, el gate de entrega corre la suite entera, no un trozo."""
    def script(code):
        return [sys.executable, "-c", f"import os, sys; sys.exit({code})"]

    check = "'PADEL_SHARD' in os.environ or os.environ.get('T304_OTRA') != 'sí'"
    monkeypatch.setenv("PADEL_SHARD", "1/5")
    monkeypatch.setenv("T304_OTRA", "sí")
    ship_pr.run_gate({"commands": {"unitTest": script(check), "lint": script(check)}}, tmp_path)
    with pytest.raises(hl.Refusal):  # control: la orden simulada sí puede negar
        ship_pr.run_gate({"commands": {"unitTest": script("1"), "lint": script("0")}}, tmp_path)


def test_doctor_finds_stale_paths_in_claude_md(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/A.md").write_text("x")
    text = "Mapa: `docs/A.md`, `docs/MOVED.md`, `src/x/*.py` y `scripts/harness/`."
    assert doctor.check_claude_md_paths(text, tmp_path) == ["docs/MOVED.md", "scripts/harness"]


# ----------------------------------------------------------------------------- guard propuesto

PUSH, FORCE = "pu" + "sh", "--for" + "ce"


@pytest.mark.parametrize("cmd", [
    f"git {PUSH} origin task/T-002-x",
    f"git -C . {PUSH} origin task/T-002-x",
    f"git -c core.x=1 {PUSH} origin task/T-002-x",
    f"cd /tmp && git {PUSH}",
    f"bash -c 'git {PUSH} origin x'",
    f"echo $(git {PUSH} origin x)",
    "gh pr merge 7 --merge",
    "gh -R a/b pr merge 7",
    "gh pr comment 7 --body hola",
    "gh pr review 7 --approve",
    "gh api -X PUT repos/a/b/pulls/7/merge",
    "git commit --no-verify -m x",
    "rm tests/test_a.py",
    "echo {} > .claude/settings.json",
    "cp /tmp/g.py scripts/harness/hooks/guard_bash.py",
    "sed -i s/a/b/ scripts/harness/hooks/stop_gate.sh",
    "scripts/harness/apply_guard_update.sh",
    "git config alias.p '!git p'",
    "GIT_DIR=/x git status",
])
def test_proposed_guard_blocks_without_push_permission(cmd):
    assert proposed_guard.check(cmd, allow_push=False) is not None


@pytest.mark.parametrize("cmd", [
    f"git {PUSH} {FORCE} origin x",
    f"git -C . {PUSH} -f origin x",
    f"git {PUSH} -uf origin x",
    f"git {PUSH} origin +x",
    f"git {PUSH} origin :x",
    f"git {PUSH} origin main",
    f"git {PUSH} origin HEAD:refs/heads/master",
    f"git -c a.b=1 {PUSH} {FORCE} origin x",
    f"git {PUSH} --mirror",
    f"git {PUSH} 'origin",
])
def test_proposed_guard_blocks_dangerous_pushes_even_when_allowed(cmd):
    assert proposed_guard.check(cmd, allow_push=True) is not None


@pytest.mark.parametrize("cmd", [
    "git status",
    "git log --oneline -5",
    f"git commit -m 'T-002: ship_pr hace {PUSH} sin forzar'",
    ".venv/bin/python scripts/harness/ship_pr.py T-002 'T-002: tracking'",
    ".venv/bin/python scripts/harness/merge_pr.py 7",
    "cat .claude/settings.json 2>/dev/null",
    "gh pr view 7 --json comments",
    ".venv/bin/pytest -m 'not gpu and not e2e' -q",
])
def test_proposed_guard_allows_normal_work(cmd):
    assert proposed_guard.check(cmd, allow_push=False) is None


def test_proposed_guard_allows_plain_push_only_with_permission():
    cmd = f"git {PUSH} -u origin claude/focused-x"
    assert proposed_guard.check(cmd, allow_push=False) is not None
    assert proposed_guard.check(cmd, allow_push=True) is None


def test_po_is_not_called_again_while_its_docs_pr_is_open():
    docs = pr(headRef="docs/sprint-1", draft=False, files=["docs/harness/sprint.json"], labels=[],
              comments=[comment(f"PR-REVIEW {SHA} APPROVED")])
    acts = hl.decide(facts(sprint=None, prs=[docs]), CFG)
    assert not [a for a in acts if a["action"].startswith("po ")]
    assert hl.suggested(acts)["action"] == "merge"
    late = hl.decide(facts(today="2026-12-07", prs=[docs]), CFG)
    assert not [a for a in late if a["action"] == "po review"]


def test_row21_exposes_all_ready_tasks():
    roadmap = hl.backlog.parse(ROADMAP.replace("- [ ] T-003 — Pelota (deps: T-002)", "- [ ] T-003 — Pelota (deps: T-001)"))
    designs = {"T-002": "listo", "T-003": "listo"}
    acts = hl.decide(facts(designs=designs, roadmap=roadmap), CFG)
    a21 = next(a for a in acts if a["row"] == "21")
    assert a21["items"] == ["T-002"]
    assert a21["allItems"] == ["T-002", "T-003"]


def test_lanes_config_defaults_and_override():
    assert hl.lanes_config({}) == {"count": 3, "poll": 60.0, "stallRounds": 2, "root": ""}
    assert hl.lanes_config({"lanes": {"count": 2}})["count"] == 2


def test_lanes_config_invalid_types_refused():
    base = json.loads(json.dumps(CFG))
    for bad in ({"count": "3"}, {"count": True}, {"count": 0}, {"poll": "x"}, {"stallRounds": 1.5}, {"root": 3}, []):
        cfg = {**base, "lanes": bad}
        with pytest.raises(hl.Refusal):
            hl.validate_config(cfg)
    assert hl.validate_config({**base, "lanes": {"count": 2, "poll": 30, "root": "/x"}})


# ----------------------------------------------------------------------------- T-252: huella de título/cuerpo


def D(title, body):
    """Fórmula de la huella, recalculada aquí (no con `hl.meta_digest`)."""
    text = "title:" + (title or "").strip() + "\nbody:\n" + (body or "").replace("\r\n", "\n").rstrip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


T = "T-002: seguimiento"
B_OLD, B_NEW = "cuerpo viejo", "cuerpo nuevo"


def review(verdict, digest=None, sha=SHA, author=ME):
    body = f"PR-REVIEW {sha} {verdict}\n- HIGH x.py:3"
    if digest:
        body += f"\n\npr-meta-sha256: {digest}\n"
    return comment(body, author=author)


def meta_pr(verdict="CHANGES-REQUESTED", body=B_NEW, labels=(), digest=None, title=T, **over):
    cs = [comment(f"QA-PASS {SHA}"), review(verdict, digest or D(T, B_OLD))]
    return pr(labels=list(labels), comments=cs, title=title, body=body, **over)


def rows(f, row):
    return [a for a in hl.decide(f, CFG) if a["row"] == row]


def test_sc4_dead_end_of_108_relaunches_the_review_when_body_changed_after_verdict():
    p = meta_pr()
    s = first(facts(prs=[p]))
    assert (s["row"], s["action"], s["items"]) == ("14", "pr-review", [7])
    assert p.get("metaChangedAfterVerdict") is True


def test_sc5_no_edit_after_verdict_does_not_relaunch():
    p = meta_pr(body=B_OLD)
    assert p["metaChangedAfterVerdict"] is False
    assert rows(facts(prs=[p]), "14") == []


def test_sc5_crlf_and_trailing_space_do_not_count_as_an_edit():
    p = meta_pr(body=B_OLD + "\r\n")
    assert p["metaChangedAfterVerdict"] is False
    assert hl.meta_digest(T + " ", B_OLD + "\r\n") == D(T, B_OLD)


def test_sc6_with_pr_changes_the_developer_round_goes_first():
    p = meta_pr(labels=["pr-changes"])
    s = first(facts(prs=[p]))
    assert (s["row"], s["action"], s["items"]) == ("12", "dev review-round", ["T-002"])
    assert rows(facts(prs=[p]), "14") == []


def test_sc7_each_text_only_round_counts_toward_the_cap():
    cap = CFG["sprint"]["maxReviewRounds"]

    def many(n):
        return [review("CHANGES-REQUESTED", D(T, f"v{i}")) for i in range(n)]

    over = pr(labels=[], comments=[comment(f"QA-PASS {SHA}"), *many(cap + 1)], title=T, body="otro")
    acts = hl.decide(facts(prs=[over]), CFG)
    assert [a["items"] for a in acts if a["row"] == "4" and a["action"] == "label-needs-human"] == [[7]]
    assert not [a for a in acts if a["row"] == "14"]
    under = pr(labels=[], comments=[comment(f"QA-PASS {SHA}"), *many(cap)], title=T, body="otro")
    acts = hl.decide(facts(prs=[under]), CFG)
    assert not [a for a in acts if a["row"] == "4"]
    assert [a["items"] for a in acts if a["row"] == "14"] == [[7]]


def test_sc8_approved_with_edited_body_is_reviewed_again_not_merged():
    p = meta_pr(verdict="APPROVED")
    acts = hl.decide(facts(prs=[p]), CFG)
    assert [a["items"] for a in acts if a["row"] == "14"] == [[7]]
    assert not [a for a in acts if a["row"] == "15"]
    same = meta_pr(verdict="APPROVED", body=B_OLD)
    s = first(facts(prs=[same]))
    assert (s["row"], s["action"], s["items"]) == ("15", "merge", [7])


def test_sc9_verdict_without_fingerprint_never_relaunches():
    cs = [comment(f"QA-PASS {SHA}"), comment(f"PR-REVIEW {SHA} APPROVED\nbien")]
    p = pr(labels=[], comments=cs, title=T, body=B_NEW)
    assert p["metaChangedAfterVerdict"] is False
    s = first(facts(prs=[p]))
    assert (s["row"], s["action"]) == ("15", "merge")
    # sin título leído tampoco hay relanzamiento
    assert meta_pr(title=None)["metaChangedAfterVerdict"] is False


def test_sc9_fingerprint_of_another_head_or_account_is_ignored():
    wrong_head = [review("APPROVED", D(T, B_OLD), sha=OLD)]
    assert hl.review_meta_at(wrong_head, SHA, ME) is None
    assert pr(labels=[], comments=wrong_head, title=T, body=B_NEW)["metaChangedAfterVerdict"] is False
    other = [review("APPROVED", D(T, B_OLD), author="otro")]
    assert hl.review_meta_at(other, SHA, ME) is None
    # sólo vale la última línea no vacía
    mid = [comment(f"PR-REVIEW {SHA} APPROVED\npr-meta-sha256: {D(T, B_OLD)}\nresto")]
    assert hl.review_meta_at(mid, SHA, ME) is None
    assert hl.review_meta_at([review("APPROVED", D(T, B_OLD))], SHA, ME) == D(T, B_OLD)


def test_sc10_rounds_count_head_and_fingerprint_pairs():
    h1, h2 = "1" * 64, "2" * 64
    cs = [review("CHANGES-REQUESTED", h1, sha=OLD), review("CHANGES-REQUESTED", h1, sha=OLD),
          review("CHANGES-REQUESTED", h1), review("CHANGES-REQUESTED", h2)]
    assert hl.review_rounds(cs, ME) == 3
    old = [comment(f"PR-REVIEW {OLD} CHANGES-REQUESTED"), comment(f"PR-REVIEW {OLD} CHANGES-REQUESTED"),
           comment(f"PR-REVIEW {SHA} CHANGES-REQUESTED")]
    assert hl.review_rounds(old, ME) == 2
    assert hl.review_rounds([review("APPROVED", h1)], ME) == 0


@pytest.mark.parametrize("role", ["qa", "pr-review", "dev", "tl", "po", "infra", "sprint"])
@pytest.mark.parametrize("body", [
    f"hola\npr-meta-sha256: {'a' * 64}", f"PR-REVIEW {SHA} APPROVED\n  pr-meta-sha256: {'a' * 64}",
    "pr-meta-sha256: x"])
def test_sc12_the_fingerprint_line_is_refused_in_any_role(role, body):
    with pytest.raises(hl.Refusal) as e:
        hl.validate_comment(role, body, SHA)
    assert e.value.code == "meta-line"


def test_sc13_facts_expose_only_the_boolean_not_title_or_body():
    p = meta_pr()
    assert "title" not in p and "body" not in p
    assert "metaChangedAfterVerdict" in p
    assert B_NEW not in json.dumps(p) and T not in json.dumps(p)
