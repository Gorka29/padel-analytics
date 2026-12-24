"""T-289, segunda semilla: sufijo `-s1` en el nombre (SC-J1) y planes `fm-seed1-*.json` (SC-J2)."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import pytest
from test_b03_cli import _argv, score_env  # noqa: F401  (fixture)
from test_b03_predict_resume import two_scores

from padel import cli
from padel.bench import b03_batch, b03_cli

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "benchmarks/b03/plans"
SEED1 = {"fm-seed1-tnbg": ("tracknetv2bg@288x512", "8"), "fm-seed1-wasb": ("wasb@288x512", "16")}


def test_sc_j1_la_semilla_1_no_pisa_los_ficheros_de_la_semilla_0(score_env, tmp_path):  # noqa: F811
    two_scores(score_env.run / "candidates_val.jsonl.gz")
    out = tmp_path / "res"
    for seed in (0, 1):
        (score_env.run / "train_status.json").write_text(json.dumps({**score_env.status, "seed": seed}))
        assert cli.main(_argv(score_env, out)) == 0
    docs = {f.name: json.loads(f.read_text())["model"]["name"] for f in out.glob("*.json")}
    argv = _argv(score_env, out)
    model = argv[argv.index("--model") + 1]
    assert sorted(docs.values()) == sorted(f"{model}{s}-{sel}" for s in ("", "-s1") for sel in ("raw", "tracker"))
    assert len(docs) == 4 and all(name.replace("@", "-") in f or name in f for f, name in docs.items())


def _make_plans():
    spec = importlib.util.spec_from_file_location("make_plans_t289", ROOT / "benchmarks/b03/make_plans.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sc_j2_los_planes_de_semilla_1():
    mod = _make_plans()
    plans = mod.seed1_plans()
    assert set(plans) == set(SEED1)
    ref = json.loads((PLANS / "fm.json").read_text(encoding="utf-8"))
    for name, (model, expect) in SEED1.items():
        doc = plans[name]
        assert json.loads((PLANS / f"{name}.json").read_text(encoding="utf-8")) == doc, name
        assert doc["shared"] == ref["shared"]
        [job] = doc["jobs"]
        steps = job["steps"]
        assert [s[0] for s in steps] == ["probe", "train", "predict", "predict", "score"]
        probe, train, val, test, score = steps
        assert probe[probe.index("--rule") + 1] == "v2" and probe[probe.index("--expect") + 1] == expect
        train0 = next(s for j in ref["jobs"] for s in j["steps"] if s[0] == "train" and model in s)
        assert [i for i, (a, b) in enumerate(zip(train, train0, strict=True)) if a != b] == [train.index("--seed") + 1]
        assert train[train.index("--seed") + 1] == "1" and "benchmarks/manifests/PT100-z17020011-FM@v1.json" in train
        for step in (val, test):
            assert step[step.index("--seed") + 1] == "1" and step[step.index("--gt-check") + 1].endswith("_v2.json")
        for flag in ("--manifest", "--spec"):
            assert score[score.index(flag) + 1].endswith("FM@v2.json")
        assert score[score.index("--weights") + 1].endswith(f"{model.replace('@', '-')}/s1/weights.safetensors")


@pytest.mark.parametrize("name", list(SEED1))
def test_sc_j2_cada_paso_se_parsea_con_la_orden_real(name, monkeypatch, tmp_path):
    assert _parse_plan(name, monkeypatch, tmp_path) == [
        "cmd_cache", "cmd_cache", "cmd_probe", "cmd_train", "cmd_predict", "cmd_predict", "score"]


def _parse_plan(name: str, monkeypatch, tmp_path) -> list[str]:
    """Cada paso del plan versionado, con la CLI real (sin ejecutar nada de GPU): las órdenes a las que llega."""
    seen = []
    fake = type("M", (), {n: staticmethod(lambda a, n=n: seen.append(n) or 0)
                          for n in ("cmd_cache", "cmd_probe", "cmd_train", "cmd_predict")})
    monkeypatch.setattr(importlib, "import_module", lambda *_a, **_k: fake)
    monkeypatch.setattr(b03_cli, "score", lambda a: seen.append("score") or 0)
    monkeypatch.chdir(ROOT)
    plan = b03_batch.load_plan(f"benchmarks/b03/plans/{name}.json")
    for job in [{"steps": plan["shared"]}, *plan["jobs"]]:
        for step in job["steps"]:
            argv = [t.replace("{data}", str(tmp_path / "d")).replace("{out}", str(tmp_path / "o")) for t in step]
            argv += ["--max-minutes", "5"] + (["--resume"] if step[0] in b03_batch.RESUMABLE else [])
            assert cli.main(["bench", "b03", *argv]) == 0, step
    return seen


def test_sc_j2_ningun_plan_anterior_cambia():
    mod = _make_plans()
    for name, doc in {**mod.all_plans(), **mod.v2_plans(), **mod.seed1_plans(), **mod.seed1_w576_plans()}.items():
        assert (PLANS / f"{name}.json").read_text(encoding="utf-8") == json.dumps(doc, indent=1) + "\n", name


# --- T-292 · SC-V11: semilla 1 de wasb@576x1024 ---------------------------------------------------------------------
def test_sc_v11_planes_de_semilla_1_de_wasb_576(monkeypatch, tmp_path):
    plans = _make_plans().seed1_w576_plans()
    assert set(plans) == {"fm-seed1-w576", "fm-seed1-w576-eval"}
    ref = json.loads((PLANS / "fm-runpod.json").read_text(encoding="utf-8"))
    train_doc, eval_doc = (json.loads((PLANS / f"{n}.json").read_text(encoding="utf-8")) for n in plans)
    assert [train_doc, eval_doc] == list(plans.values())
    assert train_doc["shared"] == ref["shared"] and "shared" not in eval_doc
    [job], [job0] = train_doc["jobs"], ref["jobs"]
    probe, train = job["steps"]
    train0 = job0["steps"][1]
    assert [probe[0], train[0]] == ["probe", "train"]
    for flag, value in (("--host", "runpod"), ("--expect", "8"), ("--seed", "1"), ("--rule", "v2")):
        assert probe[probe.index(flag) + 1] == value, flag
    assert [i for i, (a, b) in enumerate(zip(train, train0, strict=True)) if a != b] == [train.index("--seed") + 1]
    [job] = eval_doc["jobs"]
    val, test, score = job["steps"]
    assert [val[0], test[0], score[0]] == ["predict", "predict", "score"]
    for step in (val, test):
        assert step[step.index("--seed") + 1] == "1" and step[step.index("--gt-check") + 1].endswith("_v2.json")
        assert "--host" not in step
    for flag in ("--manifest", "--spec"):
        assert score[score.index(flag) + 1].endswith("FM@v2.json")
    assert score[score.index("--host") + 1] == "pc3080"
    assert score[score.index("--weights") + 1].endswith("wasb-576x1024/s1/weights.safetensors")
    with monkeypatch.context() as m:
        assert _parse_plan("fm-seed1-w576", m, tmp_path) == ["cmd_cache", "cmd_probe", "cmd_train"]
    assert _parse_plan("fm-seed1-w576-eval", monkeypatch, tmp_path) == ["cmd_predict", "cmd_predict", "score"]
