"""T-260: el repartidor no se aparca con el sprint bloqueado por personas (SC1-SC7).

Hechos sintéticos (`facts` como los de `snapshot.py`), sin red.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "harness"))

import harnesslib as hl

CFG = hl.load_config()
ME = "team-bot"
OWNER = "owner-person"
SHA = "a" * 40


def sha(n: int) -> str:
    return f"{n:040x}"


def cfg_with(accounts=(OWNER,)):
    cfg = copy.deepcopy(CFG)
    if accounts is None:
        cfg["repo"].pop("humanAccounts", None)
    else:
        cfg["repo"]["humanAccounts"] = list(accounts)
    return cfg


def c(body, author=ME):
    return {"author": author, "body": body}


# ----------------------------------------------------------------------------- SC5 / SC6: decisión humana


def history(decision_author=OWNER, decision_body=None, after=True):
    out = [c(f"QA-FAIL {sha(i)}\nmal") for i in (1, 2, 3)]
    out += [c(f"PR-REVIEW {sha(10 + i)} CHANGES-REQUESTED\ncambios\n\nharness-role: pr-review\n\n"
              f"pr-meta-sha256: {i:064x}") for i in (1, 2, 3, 4)]
    out.append(c(decision_body if decision_body is not None else f"HUMAN-DECISION {sha(99)}\nlo he visto",
                 decision_author))
    if after:
        out.append(c(f"QA-FAIL {sha(50)}\nnuevo"))
    return out


def pr_with(comments, cfg):
    pr = {"number": 7, "headRef": "task/T-002-x", "headSha": sha(99), "labels": [], "mergeable": "MERGEABLE",
          "checks": {"test (3.11)": "success", "test (3.13)": "success"}, "draft": False,
          "comments": comments, "files": []}
    return hl.pr_facts(pr, ME, cfg)


def row4(pf, cfg):
    f = {"today": "2026-12-01", "currentBranch": "x", "trackedChanges": False, "base": {}, "sprint": None,
         "roadmap": [], "designs": {}, "prs": [pf], "allow": []}
    return [a for a in hl.decide(f, cfg) if a["row"] == "4"]


def test_sc5_human_decision_resets_counts():
    cfg = cfg_with()
    before = pr_with(history()[:7], cfg)
    assert (before["qaFailures"], before["reviewRounds"]) == (3, 4)
    assert before["humanDecision"] is None
    assert row4(before, cfg)
    decided = pr_with(history(after=False), cfg)
    assert (decided["qaFailures"], decided["reviewRounds"]) == (0, 0)
    assert decided["humanDecision"] == sha(99)
    assert not row4(decided, cfg)
    again = pr_with(history(), cfg)
    assert again["qaFailures"] == 1
    assert not row4(again, cfg)


@pytest.mark.parametrize("kw,accounts", [
    ({"decision_author": "intruso"}, (OWNER,)),
    ({"decision_body": f"HUMAN-DECISION {sha(99)}\nmotivo\n\nharness-role: sprint"}, (OWNER,)),
    ({}, None),
    ({}, ()),
    ({"decision_body": f"HUMAN-DECISION {'9' * 39}\nmotivo"}, (OWNER,)),
    ({"decision_body": f"hola\nHUMAN-DECISION {sha(99)}"}, (OWNER,)),
])
def test_sc6_invalid_decision_resets_nothing(kw, accounts):
    cfg = cfg_with(accounts)
    pf = pr_with(history(after=False, **kw), cfg)
    assert (pf["qaFailures"], pf["reviewRounds"]) == (3, 4)
    assert pf["humanDecision"] is None
    assert row4(pf, cfg)


def test_last_valid_decision_wins_and_invalid_later_one_does_not_cancel():
    cfg = cfg_with()
    comments = history(after=False) + [c(f"HUMAN-DECISION {sha(98)}", "intruso")]
    assert hl.human_decision_index(comments, cfg) == 7
    assert hl.human_decision_index([c("hola")], cfg) is None


def test_decision_does_not_touch_verdicts_at_head():
    cfg = cfg_with()
    comments = [c(f"QA-FAIL {sha(99)}\nmal"), c(f"HUMAN-DECISION {sha(99)}", OWNER)]
    pf = pr_with(comments, cfg)
    assert pf["qaFailAtHead"] is True and pf["qaFailures"] == 0


def test_config_accepts_and_validates_human_accounts():
    hl.validate_config(cfg_with(("a-b",)))
    for bad in (["no valido!"], "owner", [1]):
        cfg = copy.deepcopy(CFG)
        cfg["repo"]["humanAccounts"] = bad
        with pytest.raises(hl.Refusal):
            hl.validate_config(cfg)


# ----------------------------------------------------------------------------- SC7: validate_comment / compose


@pytest.mark.parametrize("role", sorted(hl.COMMENT_ROLES))
@pytest.mark.parametrize("body", [f"HUMAN-DECISION {SHA}\nmotivo", f"hola\n\nHUMAN-DECISION {SHA}\nmotivo"])
def test_sc7_no_role_can_publish_a_human_decision(role, body):
    with pytest.raises(hl.Refusal) as e:
        hl.validate_comment(role, body, SHA)
    assert e.value.code == "marker-human"


def test_sc7_role_line_by_hand_is_refused():
    with pytest.raises(hl.Refusal) as e:
        hl.validate_comment("qa", f"QA-PASS {SHA}\nok\nharness-role: qa", SHA)
    assert e.value.code == "role-line"


def test_sc7_backticked_marker_mid_line_is_allowed():
    hl.validate_comment("sprint", f"Motivo.\n\nPublica `HUMAN-DECISION {SHA}` y quita needs-human.", SHA)


def test_sc7_compose_comment_shapes():
    qa = hl.compose_comment("qa", f"QA-PASS {SHA}\nok", None)
    assert qa.rstrip().splitlines()[-1] == "harness-role: qa"
    rev = hl.compose_comment("pr-review", f"PR-REVIEW {SHA} APPROVED\nbien", "f" * 64)
    lines = [ln for ln in rev.splitlines() if ln.strip()]
    assert lines[-1] == "pr-meta-sha256: " + "f" * 64
    assert lines[-2] == "harness-role: pr-review"
    comments = [c(rev)]
    assert hl.review_meta_at(comments, SHA, ME) == "f" * 64
    assert hl.review_verdict_at(comments, SHA, ME) == "APPROVED"
    assert not hl.human_decision_index([c(rev, OWNER)], cfg_with())


# ----------------------------------------------------------------------------- SC1-SC4: fila 22c


def task(tid, status=" ", deps=(), tags=()):
    return {"id": tid, "status": status, "title": tid, "deps": list(deps), "tags": set(tags), "phase": "X",
            "body": None}


def stuck_facts(**over):
    """Foto del parón: todo lo abierto del sprint espera a una persona y hay backlog elegible."""
    roadmap = [
        task("T-100", "x"),
        task("T-101"),                                 # T-A: PR needs-human
        task("T-102", tags=["human"]),                 # T-B
        task("T-103", deps=["T-100"]),                 # T-C: listo, apartada
        task("T-104", "~"),                            # T-D
        task("T-105", deps=["T-102"]),                 # T-E: listo, espera a T-B
        task("T-106", deps=["T-100"]),                 # T-F: elegible
        task("T-107", tags=["hold"]),                  # T-G
        task("T-108", tags=["human"]),                 # T-H
        task("T-109", deps=["T-102"]),                 # T-I: deps sin hacer
        task("T-110", tags=["gpu"]),                   # T-J
        task("T-111"), task("T-112"), task("T-113"),   # T-K, T-L, T-M
    ]
    sprint = {"id": 1, "goal": "g", "start": "2026-12-01", "end": "2026-12-30",
              "tasks": ["T-101", "T-102", "T-103", "T-104", "T-105"]}
    pr = {"number": 7, "kind": "task", "task": "T-101", "draft": False, "mergeable": "MERGEABLE",
          "labels": ["needs-human"], "checks": "green", "qaFailures": 0, "reviewRounds": 0,
          "qaFailAtHead": False, "qaPassAtHead": False, "verdictAtHead": None, "qaRequired": True,
          "metaChangedAfterVerdict": False, "headSha": SHA, "humanDecision": None}
    f = {"today": "2026-12-14", "currentBranch": "task/T-260-x", "trackedChanges": False,
         "base": {"conclusion": "success", "inProgress": False}, "sprint": sprint, "roadmap": roadmap,
         "designs": {"T-101": "listo", "T-103": "listo", "T-105": "listo"}, "prs": [pr], "allow": [],
         "parked": ["T-103"]}
    f.update(over)
    return f


def rows(f):
    return [a["row"] for a in hl.decide(f, CFG)]


def sug(f):
    return hl.suggested(hl.decide(f, CFG))


def test_sc1_blocked_sprint_extends_instead_of_parking():
    f = stuck_facts()
    s = sug(f)
    assert (s["row"], s["action"], s["items"]) == ("22c", "po extend", ["T-106", "T-111", "T-112"])
    assert "21" not in rows(f)
    assert hl.blocked_by_people(f, CFG) == {"T-101", "T-102", "T-103", "T-105"}


def test_sc1_dispatcher_assigns_the_extension_to_a_lane():
    import lanes_core as core
    f = stuck_facts()
    cands = core.expand(hl.decide(f, CFG), f)
    st = core.DispatchState(running={}, parked={"T-101": "x", "T-102": "x", "T-103": "x"})
    fps = {k: "x" for k in ("T-101", "T-102", "T-103")}
    plan = core.assign(cands, st, [1, 2, 3], fps, 0.0)
    assert [(k, c.row, c.item) for k, c in plan] == [(1, "22c", "T-106,T-111,T-112")]


def _variant(name):
    base = stuck_facts()
    if name == "sin --parked":
        return stuck_facts(parked=[])
    if name == "PR sin needs-human":
        return stuck_facts(prs=[{**base["prs"][0], "labels": []}])
    if name == "T-B sin etiqueta":
        roadmap = [{**t, "tags": set()} if t["id"] == "T-102" else t for t in base["roadmap"]]
        return stuck_facts(roadmap=roadmap, designs={**base["designs"], "T-102": "listo"})
    if name == "PR de docs":
        return stuck_facts(prs=base["prs"] + [{**base["prs"][0], "number": 8, "kind": "docs", "task": None}])
    roadmap = [{**t, "deps": ["T-103"]} if t["id"] == "T-105" else t for t in base["roadmap"]]
    return stuck_facts(parked=[], roadmap=roadmap)


@pytest.mark.parametrize("name", ["sin --parked", "PR sin needs-human", "T-B sin etiqueta", "PR de docs",
                                  "T-E depende de T-C"])
def test_sc2_no_extension_when_launchable_work_remains(name):
    f = _variant(name)
    assert "22c" not in rows(f)
    if name in ("sin --parked", "T-E depende de T-C"):
        assert sug(f)["row"] == "21"


def test_sc3_without_candidates_the_old_groom_row_remains():
    f = stuck_facts()
    f["roadmap"] = [t for t in f["roadmap"] if t["id"] not in ("T-106", "T-111", "T-112", "T-113")]
    r = rows(f)
    assert "22c" not in r and "22b" in r
    assert next(a for a in hl.decide(f, CFG) if a["row"] == "22b")["items"] == [
        "T-101", "T-102", "T-103", "T-105"]


def test_sc4_extend_candidates_filters():
    f = stuck_facts(allow=["human", "hold", "gpu"])
    f["roadmap"].append(task("T-114", deps=["T-100"], tags=["data"]))
    f["designs"] = {**f["designs"], "T-111": "bloqueado"}
    f["parked"] = ["T-103", "T-106"]
    f["prs"] = f["prs"] + [{**f["prs"][0], "number": 9, "task": "T-110"}]
    # #hold/#human nunca (aunque vengan en --allow); T-110 tiene PR, T-111 diseño bloqueado, T-106 apartada,
    # T-109 deps sin hacer y T-114 es #data sin permiso.
    assert hl.extend_candidates(f) == ["T-112", "T-113"]
    g = stuck_facts(allow=["gpu"])
    g["roadmap"] = [t for t in g["roadmap"] if t["id"] not in ("T-106", "T-111", "T-112", "T-113")]
    assert hl.extend_candidates(g) == ["T-110"]


def test_blocked_chain_is_blocked_to_the_end():
    f = stuck_facts(parked=[])
    f["roadmap"] = [{**t, "deps": ["T-105"]} if t["id"] == "T-103" else t for t in f["roadmap"]]
    assert hl.blocked_by_people(f, CFG) == {"T-101", "T-102", "T-103", "T-105"}
    assert sug(f)["row"] == "22c"
