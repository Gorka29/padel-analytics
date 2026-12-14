"""Unitarios de `scripts/harness/lanes_core.py`: expandir, clasificar y asignar acciones a carriles."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/harness"))
import lanes_core as lc
from lanes_core import Candidate, DispatchState


def _act(row, action, items=(), **extra):
    return {"row": row, "action": action, "items": list(items), "why": "", "fallThrough": False,
            "needsJudgement": False, **extra}


def _pr(number, task=None, kind="task"):
    return {"number": number, "task": task, "kind": kind}


def _c(row, action, item, *keys):
    return Candidate(row, action, item, frozenset(keys))


def _state(**kw):
    kw.setdefault("running", {})
    kw.setdefault("parked", {})
    return DispatchState(**kw)


def _run(actions, prs=(), st=None, lanes=(1, 2, 3), fps=None, now=100.0):
    cands = lc.expand(actions, {"prs": list(prs)})
    return lc.assign(cands, st or _state(), list(lanes), fps or {}, now)


def test_row_kind_table():
    kinds = {}
    for row, kind in lc.ROW_KIND.items():
        kinds.setdefault(kind, set()).add(row)
    assert kinds == {
        "barrier": {"3", "5", "22", "22b", "22c"},
        "global": {"2", "15", "20"},
        "item": {"7/11", "9", "12", "12b", "13", "14", "19", "21"},
        "inline": {"1", "4", "13b"},
        "none": {"23", "24"},
    }


def test_expand_shapes_and_order():
    prs = [_pr(7, "T-1"), _pr(9, None, "docs")]
    actions = [
        _act("1", "leave-base"),
        _act("4", "label-needs-human", [8]),
        _act("3", "po plan"),
        _act("14", "pr-review", [7, 9]),
        _act("20", "tl design", ["T-3", "T-4"]),
        _act("21", "dev", ["T-5"], allItems=["T-5", "T-6"]),
        _act("13b", "mark-ready", [7]),
        _act("23", "wait-checks", [7]),
        _act("24", "idle"),
    ]
    assert lc.expand(actions, {"prs": prs}) == [
        _c("3", "po plan", ""),
        _c("14", "pr-review", "7", "T-1"),
        _c("14", "pr-review", "9", "PR-9"),
        _c("20", "tl design", "T-3,T-4", "T-3", "T-4"),
        _c("21", "dev", "T-5", "T-5"),
        _c("21", "dev", "T-6", "T-6"),
    ]


def test_two_ready_tasks_go_to_two_lanes():
    got = _run([_act("21", "dev", ["T-1"], allItems=["T-1", "T-2"])], lanes=[1, 2])
    assert got == [(1, _c("21", "dev", "T-1", "T-1")), (2, _c("21", "dev", "T-2", "T-2"))]


def test_same_task_never_twice():
    got = _run([_act("14", "pr-review", [7]), _act("19", "qa", ["T-1"])], prs=[_pr(7, "T-1")])
    assert got == [(1, _c("14", "pr-review", "7", "T-1"))]


def test_busy_task_skipped():
    st = _state(running={1: _c("21", "dev", "T-1", "T-1")})
    got = _run([_act("21", "dev", ["T-1"], allItems=["T-1", "T-2"])], st=st, lanes=[2, 3])
    assert got == [(2, _c("21", "dev", "T-2", "T-2"))]


def test_barrier_waits_for_empty_lanes():
    st = _state(running={1: _c("21", "dev", "T-1", "T-1")})
    got = _run([_act("22", "po review"), _act("21", "dev", ["T-2"], allItems=["T-2"])], st=st, lanes=[2, 3])
    assert got == []


def test_barrier_after_assigned_item_stops_the_walk():
    got = _run([_act("19", "qa", ["T-1"]), _act("22", "po review"),
                _act("21", "dev", ["T-2"], allItems=["T-2"])])
    assert got == [(1, _c("19", "qa", "T-1", "T-1"))]


def test_barrier_alone_when_empty():
    got = _run([_act("22", "po review"), _act("21", "dev", ["T-2"], allItems=["T-2"])])
    assert got == [(1, _c("22", "po review", ""))]


def test_running_barrier_blocks_everything():
    st = _state(running={1: _c("3", "po plan", "")})
    got = _run([_act("21", "dev", ["T-2"], allItems=["T-2"])], st=st, lanes=[2, 3])
    assert got == []


def test_one_global_at_a_time():
    actions = [_act("15", "merge", [56]), _act("20", "tl design", ["T-3"])]
    prs = [_pr(56, "T-9")]
    assert _run(actions, prs=prs) == [(1, _c("15", "merge", "56", "T-9"))]
    st = _state(running={1: _c("15", "merge", "56", "T-9")})
    assert _run([_act("20", "tl design", ["T-3"])], st=st, lanes=[2, 3]) == []


def test_tl_occupies_all_its_tasks():
    st = _state(running={1: _c("20", "tl design", "T-3,T-4", "T-3", "T-4")})
    got = _run([_act("21", "dev", ["T-4"], allItems=["T-4", "T-5"])], st=st, lanes=[2, 3])
    assert got == [(2, _c("21", "dev", "T-5", "T-5"))]


def test_hold_blocks_new_launches():
    got = _run([_act("21", "dev", ["T-1"], allItems=["T-1"])], st=_state(hold=True))
    assert got == []


def test_pause_until_blocks_new_launches():
    actions = [_act("21", "dev", ["T-1"], allItems=["T-1"])]
    assert _run(actions, st=_state(paused_until=200.0), now=100.0) == []
    assert _run(actions, st=_state(paused_until=50.0), now=100.0) == [(1, _c("21", "dev", "T-1", "T-1"))]


def test_parked_item_skipped_until_fp_changes():
    actions = [_act("21", "dev", ["T-1"], allItems=["T-1"])]
    st = _state(parked={"T-1": "a"})
    assert _run(actions, st=st, fps={"T-1": "a"}) == []
    assert _run(actions, st=st, fps={}) == []
    assert _run(actions, st=st, fps={"T-1": "b"}) == [(1, _c("21", "dev", "T-1", "T-1"))]


def test_free_lanes_limit():
    got = _run([_act("21", "dev", ["T-1"], allItems=["T-1", "T-2", "T-3"])], lanes=[2])
    assert got == [(2, _c("21", "dev", "T-1", "T-1"))]


def test_task_key_maps_pr_and_docs():
    prs = [_pr(7, "T-1"), _pr(9, None, "docs")]
    assert lc.task_key(7, prs) == "T-1"
    assert lc.task_key("7", prs) == "T-1"
    assert lc.task_key(9, prs) == "PR-9"
    assert lc.task_key("T-5", prs) == "T-5"


def test_barrier_with_items_is_single_candidate():
    actions = [_act("5", "po groom", ["T-1", "T-2"]), _act("22b", "po groom", ["T-3", "T-4"])]
    assert lc.expand(actions, {"prs": []}) == [
        _c("5", "po groom", "T-1,T-2", "T-1", "T-2"),
        _c("22b", "po groom", "T-3,T-4", "T-3", "T-4"),
    ]
    got = _run([_act("22b", "po groom", ["T-3", "T-4"])])
    assert got == [(1, _c("22b", "po groom", "T-3,T-4", "T-3", "T-4"))]


def test_parked_barrier_with_items_is_skipped_without_cutting_the_walk():
    """Una barrera con elementos apartados (misma huella) no se lanza y no frena lo que viene detrás."""
    actions = [_act("22b", "po groom", ["T-3", "T-4"]), _act("21", "dev", ["T-1"], allItems=["T-1"])]
    st = _state(parked={"T-3": "a"})
    assert _run(actions, st=st, fps={"T-3": "a"}) == [(1, _c("21", "dev", "T-1", "T-1"))]
    # con la huella cambiada vuelve a ser lanzable y, como barrera, sale sola
    assert _run(actions, st=st, fps={"T-3": "b"}) == [(1, _c("22b", "po groom", "T-3,T-4", "T-3", "T-4"))]


def test_validate_snapshot_rejects_garbage():
    import pytest

    good = {"actions": [_act("21", "dev", ["T-1"], allItems=["T-1"])],
            "facts": {"prs": [_pr(7, "T-1")], "roadmap": [{"id": "T-1"}], "sprint": {"tasks": ["T-1"]}}}
    lc.validate_snapshot(good)
    bad = [
        [],
        {"actions": [{"row": "21", "action": "dev"}]},           # sin items
        {"actions": [{"items": [], "action": "dev"}]},           # sin row
        {"actions": ["21"]},
        {"actions": [], "facts": {"prs": [{"task": "T-1"}]}},    # PR sin number
        {"actions": [], "facts": {"roadmap": ["T-1"]}},
        {"actions": [], "facts": {"sprint": {"tasks": "T-1"}}},
        {"actions": [], "facts": []},
    ]
    for snap in bad:
        with pytest.raises(TypeError):
            lc.validate_snapshot(snap)


def test_free_lanes_filtered_against_running():
    st = _state(running={1: _c("19", "qa", "T-9", "T-9")})
    got = _run([_act("21", "dev", ["T-1"], allItems=["T-1", "T-2", "T-3"])], st=st, lanes=[1, 2, 2, 3, 1])
    assert got == [(2, _c("21", "dev", "T-1", "T-1")), (3, _c("21", "dev", "T-2", "T-2"))]


# ---------------------------------------------------------------- huellas y clasificación de sesiones



def _facts(head="a1", today="2026-12-06", branch="main"):
    return {
        "today": today, "currentBranch": branch, "trackedChanges": False,
        "sprint": {"id": 1, "tasks": ["T-1", "T-2"]},
        "roadmap": [{"id": "T-1", "status": " "}, {"id": "T-2", "status": "x"}],
        "designs": {"T-1": "listo"},
        "prs": [
            {"number": 10, "task": "T-1", "headSha": "h1", "labels": [], "checks": "green"},
            {"number": 11, "task": "T-2", "headSha": head, "labels": [], "checks": "green"},
            {"number": 12, "task": None, "headSha": "h3", "labels": [], "checks": "green"},
        ],
        "base": "green",
    }


def test_item_fp_changes_only_with_its_pr():
    a = lc.item_fingerprints(_facts(head="a1"), {})
    b = lc.item_fingerprints(_facts(head="a2"), {})
    assert a["T-1"] == b["T-1"]
    assert a["T-2"] != b["T-2"]
    assert "PR-12" in a


def test_t260_sc8_extendable_tasks_and_human_decision_enter_the_fingerprints():
    f = _facts()
    assert lc.ROW_KIND["22c"] == "barrier"
    f["extendable"] = ["T-8", "T-9"]
    a = lc.item_fingerprints(f, {})
    assert {"T-8", "T-9"} <= set(a)
    f["prs"][0]["humanDecision"] = "c" * 40
    b = lc.item_fingerprints(f, {})
    assert a["T-1"] != b["T-1"] and a["T-2"] == b["T-2"]


def test_t260_parked_tasks_and_blocked_report():
    st = DispatchState(running={}, parked={"T-3": "x", "fila-22": "y", "PR-4": "z", "T-1": "w"})
    assert lc.parked_tasks(st) == ["T-1", "T-3"]
    f = {"sprint": {"tasks": ["T-1", "T-2"]}, "roadmap": [{"id": "T-1", "status": " ", "title": "Uno"},
                                                           {"id": "T-2", "status": "x", "title": "Dos"}],
         "prs": [{"number": 5, "headSha": "h", "labels": ["needs-human"], "url": "https://x/pull/5"}]}
    text = "\n".join(lc.blocked_report(f, ["T-1", "T-3"]))
    assert "https://x/pull/5" in text and "T-1: Uno" in text and "T-2" not in text and "T-3" not in text
    assert lc.blocked_report({}, []) == []


def test_item_fp_changes_with_branch_sha():
    a = lc.item_fingerprints(_facts(), {"T-1": "s1"})
    b = lc.item_fingerprints(_facts(), {"T-1": "s2"})
    assert a["T-1"] != b["T-1"] and a["T-2"] == b["T-2"]


def test_item_fp_changes_when_a_dependency_changes_status():
    """Una tarea apartada por esperar a su dependencia vuelve al reparto cuando la dependencia cambia."""
    f = _facts()
    f["roadmap"] = [{"id": "T-1", "status": " ", "deps": ["T-3"]}, {"id": "T-2", "status": "x", "deps": []},
                    {"id": "T-3", "status": "~", "deps": []}]
    a = lc.item_fingerprints(f, {})
    f["roadmap"][2]["status"] = "x"
    b = lc.item_fingerprints(f, {})
    assert a["T-1"] != b["T-1"] and a["T-2"] == b["T-2"]


def test_item_fp_changes_when_its_roadmap_entry_is_rewritten():
    """Un groom que cambia título, dependencias o etiquetas de la tarea cambia su huella."""
    f = _facts()
    f["roadmap"][0].update({"title": "Antes", "deps": ["T-2"], "tags": []})
    a = lc.item_fingerprints(f, {})
    for change in ({"title": "Después"}, {"deps": []}, {"tags": ["gpu"]}):
        g = copy.deepcopy(f)
        g["roadmap"][0].update(change)
        assert lc.item_fingerprints(g, {})["T-1"] != a["T-1"], change


def test_global_fp_ignores_today_and_branch():
    snap1 = {"facts": _facts(), "suggested": {"row": "19"}}
    snap2 = {"facts": _facts(today="2026-12-07", branch="otra"), "suggested": {"row": "19"}}
    assert lc.global_fingerprint(snap1, "refs") == lc.global_fingerprint(snap2, "refs")
    assert lc.global_fingerprint(snap1, "refs") != lc.global_fingerprint(snap1, "refs2")
    assert lc.global_fingerprint(snap1, "refs") != lc.global_fingerprint(
        {"facts": _facts(head="zz"), "suggested": {"row": "19"}}, "refs")


def _log(tmp_path, *lines):
    p = tmp_path / "s.log"
    p.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + "\n")
    return p


def _res(text, **kw):
    return {"type": "result", "result": text, "num_turns": 1, "duration_ms": 0, **kw}


def test_classify_ok_waiting_blocked_idle_locked_stale(tmp_path):
    for word in ("ok", "waiting", "blocked", "idle", "locked", "stale"):
        o = lc.classify_log(_log(tmp_path, _res(f"hecho\nRESULT: qa T-1 — {word}")))
        assert o.verdict == word, word
        assert o.line == f"RESULT: qa T-1 — {word}"
    assert lc.classify_log(_log(tmp_path, _res("RESULT: qa T-1 — raro"))).verdict == "failed"
    assert lc.classify_log(_log(tmp_path, _res("sin veredicto"))).verdict == "failed"


def test_classify_last_result_among_several_events(tmp_path):
    p = _log(tmp_path, _res("a", num_turns=17, duration_ms=312000),
             _res("x\nRESULT: tl T-001 — ok", num_turns=3, duration_ms=66000),
             _res("", num_turns=0))
    o = lc.classify_log(p)
    assert o.verdict == "ok" and o.line == "RESULT: tl T-001 — ok"
    assert o.turns == 20 and o.minutes == 6.3


def test_classify_limit_with_reset(tmp_path):
    o = lc.classify_log(_log(tmp_path, _res("Claude AI usage limit reached|1765000000", is_error=True)))
    assert o.verdict == "limit" and o.reset == 1765000000
    o = lc.classify_log(_log(tmp_path, _res("You are out of extra usage", is_error=True)))
    assert o.verdict == "limit" and o.reset is None


def test_classify_auth_expired(tmp_path):
    msg = "Failed to authenticate: this login reached its time limit"
    assert lc.classify_log(_log(tmp_path, _res(msg, is_error=True))).verdict == "auth"
    assert lc.classify_log(_log(tmp_path, "Please run claude auth login")).verdict == "auth"


def test_classify_no_result_is_failed(tmp_path):
    o = lc.classify_log(_log(tmp_path, "texto suelto", {"type": "assistant"}))
    assert o.verdict == "failed" and o.turns == 0
    assert lc.classify_log(tmp_path / "no-existe.log").verdict == "failed"


def test_classify_is_error_without_result_line_is_failed(tmp_path):
    o = lc.classify_log(_log(tmp_path, _res("algo falló", is_error=True)))
    assert o.verdict == "failed" and o.line == "algo falló"


def test_ok_result_mentioning_setup_token_is_ok(tmp_path):
    o = lc.classify_log(_log(tmp_path, _res("infra: aconseja claude setup-token\nRESULT: infra T-1 — ok")))
    assert o.verdict == "ok"


def test_auth_error_then_recovered_ok_is_ok(tmp_path):
    p = _log(tmp_path, _res("Failed to authenticate", is_error=True), _res("RESULT: dev T-1 — ok"))
    assert lc.classify_log(p).verdict == "ok"


def test_stray_auth_without_result_is_auth(tmp_path):
    assert lc.classify_log(_log(tmp_path, "Error: Failed to authenticate")).verdict == "auth"


def test_ok_result_mentioning_rate_limit_is_ok(tmp_path):
    o = lc.classify_log(_log(tmp_path, _res("arreglado rate limit handling\nRESULT: dev T-1 — ok")))
    assert o.verdict == "ok"


# ---------------------------------------------------------------- step_cut (T-246, SC8)


def test_step_cut_idle_max_and_renewal():
    W, M = 10.0, 40.0
    assert lc.step_cut(9.99, 0.0, 0.0, W, M) is None  # justo antes de W sin progreso
    assert lc.step_cut(10.0, 0.0, 0.0, W, M) == "idle"  # en W
    # progreso a t=W-eps: el plazo se renueva y a 2W-2eps aún no vence
    eps = 1.0  # exacto en coma flotante
    assert lc.step_cut(2 * W - 2 * eps, 0.0, W - eps, W, M) is None
    assert lc.step_cut(2 * W - eps, 0.0, W - eps, W, M) == "idle"
    # tope absoluto aunque el progreso sea reciente
    assert lc.step_cut(M, 0.0, M - 0.1, W, M) == "max"
    # si coinciden, gana "max"
    assert lc.step_cut(M, 0.0, 0.0, W, M) == "max"
