"""T-286 · SC-R1…SC-R3 (marcas `saltado` y `reset-job`), SC-P1 y SC-P2 (pasada de test que no cabe) y el plan `t286-diag`.

Todo en CPU con el plan real `benchmarks/b03/plans/fm.json` y un `run_step` falso."""

from __future__ import annotations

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
JID = "fm-yolo11s1280-s0"
PLAN = "fm-r2"


class Fake:
    def __init__(self, rc=None):
        self.calls, self.t, self.rc = [], 0.0, rc or (lambda args: 0)

    def clock(self):
        return self.t

    def __call__(self, args, log, timeout_s):
        self.t += 60.0
        self.calls.append(args)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("x\n")
        return self.rc(args), False


def _run(tmp_path, monkeypatch, fake, max_minutes=100000.0):
    monkeypatch.chdir(ROOT)
    code = b03_batch.run_batch("benchmarks/b03/plans/fm.json", tmp_path / "data", tmp_path / "out", max_minutes,
                               run_step=fake, clock=fake.clock, now=lambda: datetime(2026, 12, 22, 9, 0, 0),
                               home=tmp_path / "home", commit="c0ffee", echo=lambda _s: None)
    rows = json.loads((tmp_path / "out" / "batch_summary.json").read_text())["steps"]
    return code, {(r["id"], r["step"], r["k"]): r for r in rows}


@pytest.fixture(autouse=True)
def _en_la_raiz(monkeypatch):
    monkeypatch.chdir(ROOT)  # `load_plan` sólo admite rutas relativas


def _plan():
    return b03_batch.load_plan("benchmarks/b03/plans/fm.json")


def _steps(jid=JID):
    return next(j for j in _plan()["jobs"] if j["id"] == jid)["steps"]


def _marker(data: Path, jid: str, k: int, step: str, doc: dict) -> Path:
    p = data / "b03" / "batch_state" / PLAN / jid / f"{k}-{step}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))
    return p


def _done(data: Path, k: int, argv: list[str], jid=JID) -> Path:
    return _marker(data, jid, k, argv[0], {"argv": argv, "code": 0, "status": "done", "commit": "old", "minutes": 1.0,
                                           "files": {}})


def _salt(data: Path, k: int, argv: list[str], jid=JID) -> Path:
    return _marker(data, jid, k, argv[0], {"argv": argv, "status": "done", "saltado": "marcado a mano"})


def _is_yolo(args, step=None):
    return "--model" in args and args[args.index("--model") + 1] == "yolo11s@1280" and (step is None or args[0] == step)


# --- SC-R1 ---------------------------------------------------------------------------------------------------------
def test_sc_r1_un_marcador_saltado_nunca_es_already_done_ni_se_ejecuta(tmp_path, monkeypatch):
    steps = _steps()
    data = tmp_path / "data"
    for k in range(1, 5):
        _salt(data, k, steps[k])
    _done(data, 0, steps[0])  # la sonda sí está hecha
    states = {s["k"]: s["status"] for s in b03_batch.step_states(_plan(), data) if s["id"] == JID}
    assert states == {0: "already_done", 1: "saltado", 2: "saltado", 3: "saltado", 4: "saltado"}
    fake = Fake()
    code, by = _run(tmp_path, monkeypatch, fake)
    assert [by[(JID, s, k)]["status"] for k, s in enumerate(("probe", "train", "predict", "predict", "score"))] == [
        "already_done", "saltado", "saltado", "saltado", "saltado"]
    assert not any(_is_yolo(c) for c in fake.calls)
    assert code == 0  # lo saltado no cambia el código de la tanda


# --- SC-R2 / SC-R3 --------------------------------------------------------------------------------------------------
def _model_dir(data: Path) -> Path:
    mdir = bt.model_dir(data, "FM", get_spec("yolo11s@1280"), 0)
    mdir.mkdir(parents=True)
    state = {"epoch": 11, "mlflow_run_id": "abc123"}
    (mdir / bt.CKPT).write_bytes(st_io.dump({"x": np.zeros(2, np.float32)}, {"state": json.dumps(state)}))
    for name in (bt.BEST, bt.MID, bt.WEIGHTS, bt.WEIGHTS + ".card.json", "probe.json"):
        (mdir / name).write_bytes(b"x")
    return mdir


def test_sc_r2_reset_job_aparta_lo_entrenado_y_borra_solo_las_marcas_saltado(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    data, out = tmp_path / "data", tmp_path / "out"
    mdir = _model_dir(data)
    steps = _steps()
    _done(data, 0, steps[0])  # `0-probe` sin `saltado`
    salted = [_salt(data, k, steps[k]) for k in range(1, 5)]
    other_steps = _steps("fm-wasb288x512-s0")
    other = _done(data, 0, other_steps[0], jid="fm-wasb288x512-s0")
    code = b03_batch.reset_job("benchmarks/b03/plans/fm.json", JID, data, out, "colapso de prueba", echo=lambda s: None)
    assert code == 0
    moved = sorted(p.name for p in (mdir / "descartado-1").iterdir())
    assert moved == sorted([bt.CKPT, bt.BEST, bt.MID, bt.WEIGHTS, bt.WEIGHTS + ".card.json", "descartado.json"])
    info = json.loads((mdir / "descartado-1" / "descartado.json").read_text())
    assert info["reason"] == "colapso de prueba" and info["mlflow_run_id"] == "abc123" and info["epoch"] == 11
    assert (mdir / "probe.json").is_file()
    assert not any(p.exists() for p in salted) and other.exists()
    assert (data / "b03/batch_state" / PLAN / JID / "0-probe.json").exists()
    doc = json.loads((out / f"reset_{JID}.json").read_text())
    assert doc["removed_markers"] == ["1-train.json", "2-predict.json", "3-predict.json", "4-score.json"]
    states = {s["k"]: s["status"] for s in doc["step_states"]}
    assert states == {0: "already_done", 1: "pending", 2: "pending", 3: "pending", 4: "pending"}
    assert not (mdir / bt.CKPT).exists()  # nada se borra: se aparta


def test_sc_r3_trabajo_sin_train_o_plan_invalido_sale_2_sin_tocar_nada(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    data = tmp_path / "data"
    mdir = _model_dir(data)
    salted = _salt(data, 1, _steps()[1])
    msgs: list[str] = []
    # `shared` no es un trabajo del plan; un id inexistente tampoco tiene `train`
    assert b03_batch.reset_job("benchmarks/b03/plans/fm.json", "no-existe", data, tmp_path / "o", "x", echo=msgs.append) == 2
    assert b03_batch.reset_job("benchmarks/b03/plans/p0-checks.json", "p0", data, tmp_path / "o", "x", echo=msgs.append) == 2
    assert b03_batch.reset_job("../fm.json", JID, data, tmp_path / "o", "x", echo=msgs.append) == 2
    assert (mdir / bt.CKPT).exists() and salted.exists() and not (mdir / "descartado-1").exists()
    assert not (tmp_path / "o").exists()


def test_reset_job_esta_registrado_y_pide_motivo(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["bench", "b03", "reset-job", "--help"])
    assert e.value.code == 0 and "--reason" in capsys.readouterr().out


# --- SC-P1 ---------------------------------------------------------------------------------------------------------
def test_sc_p1_pass_fits_con_cifras_a_mano():
    fits, est = b03.pass_fits(60.0, 300, 53000, 11700.0)
    assert est == pytest.approx(60 / 300 * 53000 * 1.10) == pytest.approx(11660.0)
    assert fits is True
    assert b03.pass_fits(60.0, 300, 53000, 11000.0)[0] is False
    with pytest.raises(ValueError):
        b03.pass_fits(60.0, 0, 53000, 11700.0)


# --- SC-P2 ---------------------------------------------------------------------------------------------------------
def test_sc_p2_predict_con_codigo_10_es_partial_y_la_tanda_siguiente_lo_termina(tmp_path, monkeypatch):
    steps = _steps()
    data = tmp_path / "data"
    _done(data, 1, steps[1])
    _done(data, 2, steps[2])
    fake = Fake(rc=lambda a: 10 if _is_yolo(a, "predict") and "test" in a else 0)
    code, by = _run(tmp_path, monkeypatch, fake)
    row = by[(JID, "predict", 3)]
    assert row["status"] == "partial" and "tail" not in row and code == 10
    assert not (data / "b03/batch_state" / PLAN / JID / "3-predict.json").exists()
    assert by[(JID, "score", 4)]["status"] == "pending"
    assert "--resume" not in row["argv"] and "--resume" not in next(c for c in fake.calls if _is_yolo(c, "predict"))
    fake2 = Fake()
    code2, by2 = _run(tmp_path, monkeypatch, fake2)
    assert by2[(JID, "predict", 3)]["status"] == "done" and by2[(JID, "score", 4)]["status"] == "done"
    assert (data / "b03/batch_state" / PLAN / JID / "3-predict.json").exists() and code2 == 0


@pytest.mark.parametrize("step", ["probe", "score"])
def test_sc_p2_un_codigo_10_de_probe_o_score_sigue_siendo_failed(tmp_path, monkeypatch, step):
    fake = Fake(rc=lambda a: 10 if a[0] == step else 0)
    code, by = _run(tmp_path, monkeypatch, fake)
    failed = [r for r in by.values() if r["step"] == step and r["status"] == "failed"]
    assert failed and code == 1


# --- plan t286-diag y orden diagnose --------------------------------------------------------------------------------
def test_el_plan_t286_diag_es_valido_y_su_argv_casa_con_la_orden_real(monkeypatch, tmp_path):
    import importlib

    seen = []
    fake = type("M", (), {"cmd_diagnose": staticmethod(lambda a: seen.append(a) or 0)})
    monkeypatch.setattr(importlib, "import_module", lambda *_a, **_k: fake)
    monkeypatch.chdir(ROOT)
    plan = b03_batch.load_plan("benchmarks/b03/plans/t286-diag.json")
    assert plan["plan"] == "t286-diag" and [j["id"] for j in plan["jobs"]] == [JID]
    (step,) = plan["jobs"][0]["steps"]
    assert step[0] == "diagnose" and "diagnose" in b03_batch.ALLOWED_STEPS and b03_batch.MIN_MINUTES["diagnose"] == 45
    argv = [t.replace("{data}", str(tmp_path / "d")).replace("{out}", str(tmp_path / "o")) for t in step]
    assert cli.main(["bench", "b03", *argv, "--max-minutes", "100"]) == 0
    a = seen[0]
    assert (a.model, a.fold, a.clip, a.test_clip, a.job, a.seed, a.max_minutes) == (
        "yolo11s@1280", "FM", "FinalF_1", "FinalM_1", JID, 0, 100.0)
    assert "--resume" not in step  # no es reanudable: la tanda no se la pone
    assert "diagnose" not in b03_batch.RESUMABLE


def test_la_tanda_ejecuta_diagnose_con_su_presupuesto(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    fake = Fake()
    code = b03_batch.run_batch("benchmarks/b03/plans/t286-diag.json", tmp_path / "data", tmp_path / "out", 100.0,
                               run_step=fake, clock=fake.clock, now=lambda: datetime(2026, 12, 22, 22, 0, 0),
                               home=tmp_path / "home", commit="c0ffee", echo=lambda _s: None)
    assert code == 0 and len(fake.calls) == 1
    args = fake.calls[0]
    assert args[0] == "diagnose" and args[args.index("--max-minutes") + 1] == "98" and "--resume" not in args
