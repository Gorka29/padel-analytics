"""El plan de sincronización con Jira es determinista y no debe retroceder ni duplicar trabajo."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jira_sync", ROOT / "scripts/harness/jira_sync.py")
js = importlib.util.module_from_spec(spec)
spec.loader.exec_module(js)


def task(tid, status=" ", deps=(), tags=(), phase="Fase 0"):
    return {
        "id": tid,
        "status": status,
        "title": f"título {tid}",
        "deps": list(deps),
        "tags": set(tags),
        "phase": phase,
        "body": [f"- [{status}] {tid}", "  criterio"],
    }


JMAP = {"epics": {"Fase 0": "SCRUM-5"}, "tasks": {"T-001": "SCRUM-42", "T-002": "SCRUM-26"}}


def ops(p, op):
    return [a for a in p["actions"] if a["op"] == op]


def test_in_sync_produces_no_actions():
    tasks = [task("T-001", "x"), task("T-002", deps=["T-001"])]
    state = {
        "SCRUM-42": {"status": "Finalizado", "labels": []},
        "SCRUM-26": {"status": "Por hacer", "labels": []},
    }
    assert js.plan(tasks, JMAP, state, set())["actions"] == []


def test_done_and_in_progress_transitions():
    tasks = [task("T-001", "x"), task("T-002")]
    state = {"SCRUM-42": {"status": "Por hacer"}, "SCRUM-26": {"status": "Por hacer"}}
    p = js.plan(tasks, JMAP, state, {"T-002"})
    assert {(a["key"], a["to"]) for a in ops(p, "transition")} == {
        ("SCRUM-42", "Finalizado"),
        ("SCRUM-26", "En curso"),
    }


def test_does_not_regress_active_work():
    state = {"SCRUM-42": {"status": "Finalizado"}, "SCRUM-26": {"status": "En revisión"}}
    p = js.plan([task("T-001", "x"), task("T-002")], JMAP, state, set())
    assert ops(p, "transition") == []


def test_new_task_creates_issue_and_links_and_new_phase_epic():
    tasks = [
        task("T-001", "x"),
        task("T-002"),
        task("T-200", deps=["T-002"], tags=["gpu"], phase="Fase 1"),
    ]
    state = {"SCRUM-42": {"status": "Finalizado"}, "SCRUM-26": {"status": "Por hacer"}}
    p = js.plan(tasks, JMAP, state, set())
    assert ops(p, "create_epic") == [{"op": "create_epic", "summary": "Fase 1"}]
    (c,) = ops(p, "create_task")
    assert c["task"] == "T-200" and c["labels"] == ["padel-gpu"]
    assert ops(p, "link_blocks") == [
        {"op": "link_blocks", "inward": "SCRUM-26", "outward": "<T-200>"}
    ]


def test_blocked_label_and_foreign_labels_preserved():
    tasks = [task("T-001", "x"), task("T-002", "~", tags=["human"])]
    state = {
        "SCRUM-42": {"status": "Finalizado"},
        "SCRUM-26": {"status": "Por hacer", "labels": ["mia", "padel-gpu"]},
    }
    (s,) = ops(js.plan(tasks, JMAP, state, set()), "set_labels")
    assert s["labels"] == ["mia", "padel-blocked", "padel-human"]


def test_orphans_are_reported_never_deleted():
    p = js.plan([task("T-001", "x")], JMAP, {"SCRUM-42": {"status": "Finalizado"}}, set())
    assert [a["task"] for a in ops(p, "orphan")] == ["T-002"]
    assert not any(a["op"].startswith("delete") for a in p["actions"])


def test_real_map_matches_roadmap():
    import json

    jmap = json.loads((ROOT / "docs/harness/jira_map.json").read_text())
    p = js.plan(js.backlog.parse(), jmap, None, set())
    assert ops(p, "create_task") == [] and ops(p, "create_epic") == [] and ops(p, "orphan") == []
