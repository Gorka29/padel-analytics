"""T-140 · RP1–RP4 · SC-RP1…SC-RP4: `wasb@576x1024` de FM se entrena en RunPod (sólo CPU, sin red).

SC-RP1 y SC-RP2 (RP1): planes, `TRAIN_HOST`, `--host` y GPU de la sonda. SC-RP3 y SC-RP4 (RP2): salida desde
`GPUQ_OUTPUT_DIR` y `job.json`. SC-RP5 (RP3): `pod-setup`. SC-RP6 (RP4): `forecast`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from padel import cli
from padel.bench import b03, b03_batch
from padel.detection import ball_train as bt
from padel.detection import st_io
from padel.detection.ball_models import get_spec

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "benchmarks" / "b03" / "plans"
W576 = "wasb@576x1024"


def _load_plan(name: str) -> dict:
    return json.loads((PLANS / f"{name}.json").read_text(encoding="utf-8"))


def _arg(step: list[str], flag: str) -> str | None:
    return step[step.index(flag) + 1] if flag in step else None


def _marker(data: Path, plan: str, jid: str, k: int, step: str, argv: list[str]) -> None:
    p = data / "b03" / "batch_state" / plan / jid / f"{k}-{step}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"argv": argv, "code": 0, "status": "done", "commit": "old", "minutes": 1.0, "files": {}}))


class Fake:
    def __init__(self, rc=None):
        self.calls, self.t, self.rc = [], 0.0, rc or {}

    def clock(self):
        return self.t

    def __call__(self, args, log, timeout_s):
        self.t += 60.0
        self.calls.append(args)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("x\n")
        return self.rc.get(len(self.calls) - 1, 0), False


# --- SC-RP1 --------------------------------------------------------------------------------------------------------
def test_sc_rp1_train_host_solo_manda_a_runpod_wasb_576_de_fm():
    assert b03.train_host("FM", W576) == "runpod"
    assert b03.train_host("MF", W576) == "pc3080"
    for m in ("wasb@288x512", "tracknetv2@288x512", "yolo11s@1280", "tracknetv2bg@288x512"):
        assert b03.train_host("FM", m) == "pc3080" and b03.train_host("MF", m) == "pc3080"
    assert sorted(b03.TRAIN_HOST) == [("FM", W576)]


def test_sc_rp1_fm_json_pierde_wasb_576_y_sus_marcadores_siguen_valiendo(tmp_path, monkeypatch):
    plan = _load_plan("fm")
    assert plan["plan"] == "fm-r2"
    assert [j["id"] for j in plan["jobs"]] == ["fm-wasb288x512-s0", "fm-tn288x512-s0", "fm-yolo11s1280-s0",
                                               "fm-tnbg288x512-s0"]
    assert W576 not in json.dumps(plan)
    summary = json.loads((ROOT / "benchmarks/b03/batch_summary_fm-r2_t4.json").read_text())
    done = [s for s in summary["steps"] if s["id"] in ("shared", "fm-wasb288x512-s0")]
    assert len(done) == 7
    for s in done:
        _marker(tmp_path / "data", "fm-r2", s["id"], s["k"], s["step"], s["argv"])
    tn_probe = next(s for s in summary["steps"] if s["id"] == "fm-tn288x512-s0" and s["step"] == "probe")
    _marker(tmp_path / "data", "fm-r2", "fm-tn288x512-s0", 0, "probe", tn_probe["argv"] + ["--rule", "v2", "--expect", "8"])
    fake = Fake()
    monkeypatch.chdir(ROOT)
    b03_batch.run_batch("benchmarks/b03/plans/fm.json", tmp_path / "data", tmp_path / "out", 100.0, run_step=fake,
                        clock=fake.clock, now=lambda: datetime(2026, 12, 21, 9, 0, 0), home=tmp_path / "home",
                        commit="c0ffee", echo=lambda _s: None)
    out = json.loads((tmp_path / "out" / "batch_summary.json").read_text())
    by = {(s["id"], s["k"]): s for s in out["steps"]}
    for s in done:  # 2 `cache` y 5 de WASB 288×512
        assert by[(s["id"], s["k"])]["status"] == "already_done"
        assert by[(s["id"], s["k"])]["argv"] == s["argv"]
    assert by[("fm-tn288x512-s0", 0)]["status"] == "already_done"  # la sonda de TrackNetV2 de 12h
    assert fake.calls[0][0] == "train" and fake.calls[0][fake.calls[0].index("--model") + 1] == "tracknetv2@288x512"
    assert all("wasb@288x512" not in c for c in fake.calls)


def _train_steps():
    out = {}
    for name in ("fm", "fm-runpod", "mf"):
        plan = _load_plan(name)
        for j in plan["jobs"]:
            for s in j["steps"]:
                if s[0] == "train":
                    out.setdefault((_arg(s, "--fold"), _arg(s, "--model")), []).append((name, _arg(s, "--host") or "pc3080"))
    return out


def test_sc_rp1_cada_modelo_se_entrena_en_un_solo_plan_y_en_su_host():
    trained = _train_steps()
    assert len(trained) == 10  # 5 modelos × 2 pliegues
    for (fold, model), where in trained.items():
        assert len(where) == 1, (fold, model, where)
        assert where[0][1] == b03.train_host(fold, model), (fold, model)
    assert trained[("FM", W576)] == [("fm-runpod", "runpod")]


def test_sc_rp1_fm_runpod_es_la_cache_de_f_y_un_trabajo_probe_train(monkeypatch):
    plan = _load_plan("fm-runpod")
    assert plan["plan"] == "fm-rp1"
    assert len(plan["shared"]) == 1 and plan["shared"][0][0] == "cache" and _arg(plan["shared"][0], "--clip") == "FinalF_1"
    assert [j["id"] for j in plan["jobs"]] == ["fm-wasb576x1024-s0"]
    steps = plan["jobs"][0]["steps"]
    assert [s[0] for s in steps] == ["probe", "train"]
    assert all(_arg(s, "--host") == "runpod" and _arg(s, "--model") == W576 for s in steps)
    assert _arg(steps[0], "--rule") == "v2" and "--expect" not in steps[0]
    assert "FinalM_1" not in json.dumps(plan)
    # la caché de F es la misma orden que la de fm.json: su marcador y su resultado valen
    assert plan["shared"][0] == _load_plan("fm")["shared"][0]
    monkeypatch.chdir(ROOT)
    b03_batch.load_plan("benchmarks/b03/plans/fm-runpod.json")  # válido para la tanda


def test_sc_rp1_fm_w576_eval_predice_en_el_pc_y_puntua(monkeypatch):
    plan = _load_plan("fm-w576-eval")
    assert plan["plan"] == "fm-w576-r1"
    assert plan.get("shared", []) == []
    (job,) = plan["jobs"]
    assert job["id"] == "fm-wasb576x1024-s0"
    assert [s[0] for s in job["steps"]] == ["predict", "predict", "score"]
    assert [_arg(s, "--split") for s in job["steps"][:2]] == ["val", "test"]
    assert all("--host" not in s or _arg(s, "--host") == "pc3080" for s in job["steps"])
    assert "train" not in json.dumps(plan) and "probe" not in json.dumps(plan)
    # los pasos son los mismos que los de `fm.json` para los demás modelos (mismo molde)
    ref = _load_plan("fm")["jobs"][0]["steps"][2:]
    swap = json.dumps(ref).replace("wasb@288x512", W576).replace("wasb-288x512", "wasb-576x1024")
    assert job["steps"] == json.loads(swap)
    monkeypatch.chdir(ROOT)
    b03_batch.load_plan("benchmarks/b03/plans/fm-w576-eval.json")


@pytest.mark.parametrize("name", ["fm-runpod", "fm-w576-eval"])
def test_sc_rp1_cada_paso_de_los_planes_nuevos_se_parsea_con_la_orden_real(name, monkeypatch, tmp_path):
    import importlib

    from padel.bench import b03_cli

    seen = []
    fake = type("M", (), {n: staticmethod(lambda a, n=n: seen.append((n, a)) or 0)
                          for n in ("cmd_cache", "cmd_probe", "cmd_train", "cmd_predict")})
    monkeypatch.setattr(importlib, "import_module", lambda *_a, **_k: fake)
    monkeypatch.setattr(b03_cli, "score", lambda a: seen.append(("score", a)) or 0)
    monkeypatch.chdir(ROOT)
    plan = b03_batch.load_plan(f"benchmarks/b03/plans/{name}.json")
    for job in [{"steps": plan["shared"]}, *plan["jobs"]]:
        for step in job["steps"]:
            argv = [t.replace("{data}", str(tmp_path / "d")).replace("{out}", str(tmp_path / "o")) for t in step]
            argv += ["--max-minutes", "5"] + (["--resume"] if step[0] in b03_batch.RESUMABLE else [])
            assert cli.main(["bench", "b03", *argv]) == 0, step
    names = [n for n, _ in seen]
    if name == "fm-runpod":
        assert names == ["cmd_cache", "cmd_probe", "cmd_train"]
        assert {a.host for n, a in seen if n != "cmd_cache"} == {"runpod"}
    else:
        assert names == ["cmd_predict", "cmd_predict", "score"]


def test_los_planes_coinciden_con_make_plans():
    spec = importlib.util.spec_from_file_location("make_plans", ROOT / "benchmarks/b03/make_plans.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, doc in mod.all_plans().items():
        assert json.loads((PLANS / f"{name}.json").read_text(encoding="utf-8")) == doc, name
    assert set(mod.all_plans()) == {"fm", "mf", "fm-runpod", "fm-w576-eval"}


# --- SC-RP2 --------------------------------------------------------------------------------------------------------
LINUX = "linux"
POD = {"RUNPOD_POD_ID": "abc123"}


def test_sc_rp2_check_train_host_tabla_de_casos():
    ok = b03.check_train_host
    ok("FM", W576, "runpod", platform=LINUX, environ=POD)
    ok("FM", "wasb@288x512", None, platform="win32", environ={})  # sin `--host`: pc3080
    ok("FM", "wasb@288x512", "pc3080", platform="win32", environ={})
    ok("MF", W576, "pc3080", platform="win32", environ={})
    for host in (None, "pc3080"):  # el modelo de RunPod no se entrena en la 3080
        with pytest.raises(ValueError, match="runpod"):
            ok("FM", W576, host, platform="win32", environ={})
    with pytest.raises(ValueError, match="pc3080"):  # y los demás no en el pod
        ok("FM", "wasb@288x512", "runpod", platform=LINUX, environ=POD)
    with pytest.raises(ValueError, match="pc3080"):
        ok("MF", W576, "runpod", platform=LINUX, environ=POD)
    with pytest.raises(ValueError, match="RUNPOD_POD_ID"):  # runpod sin la variable del pod
        ok("FM", W576, "runpod", platform=LINUX, environ={})
    with pytest.raises(ValueError, match="Linux"):  # runpod fuera de Linux
        ok("FM", W576, "runpod", platform="win32", environ=POD)
    with pytest.raises(ValueError, match="RUNPOD_POD_ID"):  # pc3080 con la variable del pod
        ok("FM", "wasb@288x512", "pc3080", platform="win32", environ=POD)
    with pytest.raises(ValueError, match="host"):
        ok("FM", W576, "otro", platform=LINUX, environ=POD)


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _train_args(tmp_path, model, host, fold="FM"):
    return argparse.Namespace(
        model=model, fold=fold, clip="FinalF_1", gt=str(tmp_path / "no-existe.json"),
        gt_check=str(tmp_path / "no-existe-gc.json"), manifest="m.json", data=str(tmp_path / "data"),
        out=str(tmp_path / "out"), seed=0, max_epochs=30, patience=5, workers=0, resume=False, max_minutes=None, host=host)


@pytest.mark.parametrize(("model", "host"), [(W576, None), (W576, "pc3080"), ("wasb@288x512", "runpod")])
def test_sc_rp2_train_con_host_incorrecto_falla_antes_de_leer_nada(tmp_path, monkeypatch, model, host):
    if host == "runpod":
        monkeypatch.setenv("RUNPOD_POD_ID", "abc123")
    else:
        monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setattr("sys.platform", "linux")
    (tmp_path / "data").mkdir()
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="host|runpod|pc3080") as e:
        bt.cmd_train(_train_args(tmp_path, model, host))
    assert "no-existe" not in str(e.value)  # no llegó a abrir la GT
    assert _snapshot(tmp_path) == before and not (tmp_path / "out").exists()


def test_sc_rp2_probe_con_host_incorrecto_falla_antes_de_torch(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    a = argparse.Namespace(model=W576, fold="FM", data=str(tmp_path), out=str(tmp_path / "o"), seed=0, rule="v2",
                           expect=None, host=None)
    with pytest.raises(ValueError, match="runpod"):
        bt.cmd_probe(a)
    assert not (tmp_path / "o").exists()


def test_sc_rp2_las_ordenes_aceptan_host_en_la_linea_de_ordenes(monkeypatch, tmp_path):
    import importlib

    seen = []
    fake = type("M", (), {"cmd_probe": staticmethod(lambda a: seen.append(a) or 0),
                          "cmd_train": staticmethod(lambda a: seen.append(a) or 0)})
    monkeypatch.setattr(importlib, "import_module", lambda *_a, **_k: fake)
    base = ["--model", "m", "--fold", "FM", "--data", str(tmp_path), "--out", str(tmp_path)]
    assert cli.main(["bench", "b03", "probe", *base, "--rule", "v2", "--host", "runpod"]) == 0
    assert cli.main(["bench", "b03", "probe", *base, "--rule", "v2"]) == 0
    tr = [*base, "--clip", "c", "--gt", "g", "--gt-check", "gc", "--manifest", "m"]
    assert cli.main(["bench", "b03", "train", *tr, "--host", "runpod"]) == 0
    assert cli.main(["bench", "b03", "train", *tr]) == 0
    assert [a.host for a in seen] == ["runpod", None, "runpod", None]


def _write_probe_ckpt(mdir: Path, device: str) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "probe.json").write_text(json.dumps({"rule": "probe/v2", "batch": 8, "device": device}))
    state = {"epoch": 2, "step": 99, "done": False, "batch": 8, "effective_batch": 16, "probe_rule": "probe/v2"}
    (mdir / bt.CKPT).write_bytes(st_io.dump({"m.w": np.arange(3, dtype=np.float32)}, {"state": json.dumps(state)}))
    (mdir / "mid.safetensors").write_bytes(st_io.dump({"w": np.zeros(2, np.float32)}, {"epoch": "2"}))


def test_sc_rp2_reanudar_con_otra_gpu_falla_sin_cambiar_ningun_fichero(tmp_path):
    mdir = bt.model_dir(tmp_path, "FM", get_spec(W576), 0)
    _write_probe_ckpt(mdir, "NVIDIA GeForce RTX 4090")
    before = _snapshot(tmp_path)
    for resume in (True, False):
        with pytest.raises(ValueError, match="GPU"):
            bt.prepare_start(mdir, batch=None, resume=resume, gpu="NVIDIA RTX A5000")
        assert _snapshot(tmp_path) == before
    plan = bt.prepare_start(mdir, batch=None, resume=True, gpu="NVIDIA GeForce RTX 4090")
    assert plan["action"] == "resume" and plan["batch"] == 8
    assert _snapshot(tmp_path) == before
    assert bt.prepare_start(mdir, batch=None, resume=True)["action"] == "resume"  # sin GPU conocida: no se compara
