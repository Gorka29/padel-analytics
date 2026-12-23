"""T-286 · SC-C1…SC-C4, SC-H1 y SC-A2: el colapso de validación se señala y para el entrenamiento, la salud de la cabeza
y la regla de la causa. Todo en CPU: el bucle, el cierre de época y las funciones puras no importan torch."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, scaled_camera

from padel.bench import b03, b03_batch, b03_result
from padel.detection import ball_loop as bl
from padel.detection.ball_predict import best_f1
from padel.sim import simulate_rally

ROOT = Path(__file__).resolve().parents[1]
CAM = scaled_camera(1920, 1080)


def _truth():
    return ball_uv_series(CAM, simulate_rally(0, fps=60.0, cam=CAM, detections=False).ball_xyz)


def _split(frac: float):
    """Rally de `padel.sim`: candidato = GT en `frac` de los fotogramas con pelota; `frac = 0` → sin candidatos."""
    truth = _truth()
    n = len(truth)
    gt = [None if p is None else (float(p[0]), float(p[1])) for p in truth]
    cands = {}
    for f, p in enumerate(gt):
        keep = p is not None and frac > 0 and (f % 100) < frac * 100
        cands[f] = [(p[0], p[1], 0.9)] if keep else []
    return b03_result.Split(gt=gt, usable=np.ones(n, bool), cands=cands, segments=[(0, n)], height=1080)


def _row(state, val):
    return {"epoch": state["epoch"] + 1, "val_f1_8px": val["f1"], "val_precision": val["precision"],
            "val_recall": val["recall"], "val_threshold": val["threshold"], "val_nonfinite_values": 0}


def _fresh():
    return {"epoch": 0, "best_f1": -1.0, "best_epoch": 0, "bad": 0, "curves": [], "val_collapse": None}


# --- SC-C1 ---------------------------------------------------------------------------------------------------------
def test_sc_c1_el_bucle_para_en_la_epoca_del_colapso_con_motivo_y_umbral_null():
    fracs = {0: 0.8, 1: 0.9, 2: 0.0, 3: 0.0}
    calls = []
    state = _fresh()

    def validate(e):
        calls.append(e)
        return best_f1(_split(fracs[e]))

    def end_epoch(st, pg, val, val_s):
        return bl.close_epoch(st, _row(st, val), patience=5).stop_reason

    res = bl.run_loop(
        state, None, max_epochs=4, n_batches=1, n_val_batches=1, batches=lambda e, skip: iter(range(skip, 1)),
        step=lambda e, i, item: 1.0, validate=validate, save_mid=lambda s, p: None, end_epoch=end_epoch,
        clock=lambda: 0.0, log=lambda m: None)
    assert calls == [0, 1, 2]  # para en la 3
    ok = best_f1(_split(0.9))["f1"]
    assert 0.0 < best_f1(_split(0.8))["f1"] < ok
    col = state["val_collapse"]
    assert (col["epoch"], col["last_ok_epoch"], col["kind"]) == (3, 2, "sin_predicciones")
    assert col["last_ok_f1"] == pytest.approx(ok)
    assert res.status == "complete" and res.reason.startswith("colapso de validación en la época 3")
    assert "parada temprana" not in res.reason
    assert state["curves"][2]["val_threshold"] is None and state["curves"][2]["val_f1_8px"] == 0.0
    assert state["bad"] == 0 and state["best_epoch"] == 2


def test_sc_c1b_reanudar_tras_un_colapso_no_pide_lotes_ni_valida():
    state = _fresh()
    state.update(epoch=3, val_collapse={"epoch": 3, "last_ok_epoch": 2, "kind": "sin_predicciones",
                                        "reason": "colapso de validación en la época 3"})
    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise AssertionError("no debe entrenar ni validar")

    res = bl.run_loop(
        state, None, max_epochs=10, n_batches=1, n_val_batches=1, batches=boom, step=boom, validate=boom,
        save_mid=boom, end_epoch=boom, clock=lambda: 0.0, log=lambda m: None)
    assert res.status == "complete" and res.reason.startswith("colapso de validación") and calls == []
    assert res.batches_done == 0 and state["epoch"] == 3


# --- SC-C2 ---------------------------------------------------------------------------------------------------------
def _seq(f1s, patience=5):
    st = _fresh()
    last = None
    for f1 in f1s:
        thr = None if f1 is None else 0.5
        last = bl.close_epoch(st, {"epoch": st["epoch"] + 1, "val_f1_8px": f1, "val_threshold": thr}, patience=patience)
        if last.stop_reason:
            break
    return st, last


def test_sc_c2_f1_cero_antes_de_aprender_no_se_senala():
    st, last = _seq([0.0, 0.0, 0.5])
    assert st["val_collapse"] is None and last.stop_reason is None and last.improved and st["best_epoch"] == 3


def test_sc_c2_parada_temprana_normal_no_es_colapso():
    st, last = _seq([0.5] + [0.4] * 5)
    assert st["val_collapse"] is None and last.stop_reason.startswith("parada temprana")


def test_sc_c2_f1_cero_con_predicciones_es_f1_cero():
    st = _fresh()
    bl.close_epoch(st, {"epoch": 1, "val_f1_8px": 0.5, "val_threshold": 0.5}, patience=5)
    c = bl.close_epoch(st, {"epoch": 2, "val_f1_8px": 0.0, "val_threshold": 0.95}, patience=5)
    assert st["val_collapse"]["kind"] == "f1_cero" and "F1@8 0 con predicciones" in c.stop_reason
    assert not c.improved and st["bad"] == 0


# --- SC-C3 ---------------------------------------------------------------------------------------------------------
def test_sc_c3_carga_de_mlflow_y_codigo_de_salida():
    st = _fresh()
    bl.close_epoch(st, {"epoch": 1, "val_f1_8px": 0.5, "val_threshold": 0.5}, patience=5)
    row_ok = st["curves"][0]
    m, t = bl.epoch_log_payload(row_ok, st)
    assert "val_collapse" not in m and t == {}
    c = bl.close_epoch(st, {"epoch": 2, "val_f1_8px": 0.0, "val_threshold": None}, patience=5)
    m, t = bl.epoch_log_payload(st["curves"][1], st)
    assert m["val_collapse"] == 1 and t == {"val_collapse_epoch": "2", "stop_reason": c.stop_reason}
    assert bl.train_exit_code({"status": "partial"}) == 10
    assert bl.train_exit_code({"status": "complete", "val_collapse": None}) == 0
    assert bl.train_exit_code({"status": "complete", "val_collapse": st["val_collapse"]}) == 3
    assert bl.train_exit_code({"status": "complete"}) == 0  # un ckpt viejo sin la clave


# --- SC-C4 ---------------------------------------------------------------------------------------------------------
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


def _run_fm(tmp_path, monkeypatch, fake):
    monkeypatch.chdir(ROOT)
    code = b03_batch.run_batch("benchmarks/b03/plans/fm.json", tmp_path / "data", tmp_path / "out", 100000.0,
                               run_step=fake, clock=fake.clock, now=lambda: datetime(2026, 12, 22, 9, 0, 0),
                               home=tmp_path / "home", commit="c0ffee", echo=lambda _s: None)
    rows = json.loads((tmp_path / "out" / "batch_summary.json").read_text())["steps"]
    return code, {(r["id"], r["step"], r["k"]): r for r in rows}


def _is(args, step, model):
    return args[0] == step and args[args.index("--model") + 1] == model if "--model" in args else False


def test_sc_c4_train_con_codigo_3_es_failed_y_no_ejecuta_predict_ni_score(tmp_path, monkeypatch):
    fake = Fake(rc=lambda a: 3 if _is(a, "train", "yolo11s@1280") else 0)
    code, by = _run_fm(tmp_path, monkeypatch, fake)
    jid = "fm-yolo11s1280-s0"
    assert by[(jid, "train", 1)]["status"] == "failed" and by[(jid, "train", 1)]["tail"]
    assert [by[(jid, s, k)]["status"] for s, k in (("predict", 2), ("predict", 3), ("score", 4))] == ["skipped_dep"] * 3
    assert not (tmp_path / "data/b03/batch_state/fm-r2" / jid / "1-train.json").exists()
    assert not any(_is(c, s, "yolo11s@1280") for c in fake.calls for s in ("predict", "score"))
    assert code == 1


# --- SC-H1 ---------------------------------------------------------------------------------------------------------
def test_sc_h1_salud_de_la_cabeza_con_recuentos_exactos():
    h: dict = {}
    b03.health_add(h, 0, 0.30)
    b03.health_add(h, 0, 0.10)  # borde: cuenta
    b03.health_add(h, 0, 0.0999)
    b03.health_add(h, 2, 0.5)
    b03.health_add(h, 7, float("nan"))  # ventana entera no finita: cuenta no finitos, no es máximo
    b03.health_add(h, 1, float("inf"))
    assert b03.health_summary(h) == {"frames": 6, "frames_ge_0_1": 3, "max_score": 0.5, "nonfinite_values": 10,
                                     "nonfinite_frames": 3}


def test_sc_h1_todo_no_finito_deja_max_score_en_none():
    h: dict = {}
    b03.health_add(h, 4, float("nan"))
    s = b03.health_summary(h)
    assert s["max_score"] is None and s["nonfinite_values"] == 4 and s["frames_ge_0_1"] == 0
    assert b03.health_summary({})["max_score"] is None


# --- SC-A2 ---------------------------------------------------------------------------------------------------------
def _r(source, weights, precision, f1, *, nonfinite=0, ge=0, cand=0):
    return {"source": source, "weights": weights, "precision": precision, "val_f1_8px": f1,
            "nonfinite_values": nonfinite, "frames_ge_0_1": ge, "frames_with_cand_ge_0_1": cand}


def _rows(e16, e32, m32=None, m16=None, b16=None):
    return [_r("best", "ema", "fp16", 0.875), _r("best", "ema", "fp32", 0.875),
            _r("ckpt", "model", "fp16", m16), _r("ckpt", "model", "fp32", m32), e16, e32]


@pytest.mark.parametrize(("rows", "case"), [
    (_rows(_r("ckpt", "ema", "fp16", 0.8), _r("ckpt", "ema", "fp32", 0.8)), "D"),
    (_rows(_r("ckpt", "ema", "fp16", 0.0, nonfinite=12), _r("ckpt", "ema", "fp32", 0.8)), "A-desbordamiento"),
    (_rows(_r("ckpt", "ema", "fp16", None), _r("ckpt", "ema", "fp32", 0.7)), "A-precision"),
    (_rows(_r("ckpt", "ema", "fp16", 0.0), _r("ckpt", "ema", "fp32", 0.0, ge=40, cand=0)), "B"),
    (_rows(_r("ckpt", "ema", "fp16", 0.0), _r("ckpt", "ema", "fp32", 0.0, ge=40, cand=5), m32=0.6), "C-ema"),
    (_rows(_r("ckpt", "ema", "fp16", 0.0), _r("ckpt", "ema", "fp32", 0.0), m32=0.0), "C-modelo"),
    (_rows(_r("ckpt", "ema", "fp16", 0.0), _r("ckpt", "ema", "fp32", 0.0), m32=None), "C-modelo"),
])
def test_sc_a2_diagnose_verdict_da_el_caso_de_la_tabla(rows, case):
    assert b03.diagnose_verdict(rows)["case"] == case


# --- SC-A4: las seis filas reales de G1 (run 20261222T231259-a3f37a70) -----------------------------------------------
G1_ROWS = [
    _r("best", "ema", "fp16", 0.8752579253423373, ge=5391, cand=5391),
    _r("best", "ema", "fp32", 0.8746951791408741, ge=5391, cand=5391),
    _r("ckpt", "model", "fp16", 0.8753175872776889, ge=5356, cand=5356),
    _r("ckpt", "model", "fp32", 0.8751058823529412, ge=5354, cand=5354),
    _r("ckpt", "ema", "fp16", 0.01281091423342484, ge=6750, cand=6750),
    _r("ckpt", "ema", "fp32", 0.011812661176274853, ge=6750, cand=6750),
]


def test_sc_a4_filas_reales_de_g1_dan_c_ema():
    assert b03.diagnose_verdict(G1_ROWS)["case"] == "C-ema"


def test_sc_a4_vacia_es_menos_de_la_mitad_del_control():
    # justo en la mitad del control (0,4375) ya no es vacía; por debajo sí
    sane = _rows(_r("ckpt", "ema", "fp16", 0.4375), _r("ckpt", "ema", "fp32", 0.4375))
    assert b03.diagnose_verdict(sane)["case"] == "D"
    low = _rows(_r("ckpt", "ema", "fp16", 0.4374), _r("ckpt", "ema", "fp32", 0.4374), m32=0.8)
    assert b03.diagnose_verdict(low)["case"] == "C-ema"


def test_sc_a2_sin_prueba_de_candidatos_no_hay_b_ni_c_modelo_sin_fila():
    e16 = _r("ckpt", "ema", "fp16", 0.0)
    ausente = _r("ckpt", "ema", "fp32", 0.0, ge=40)
    del ausente["frames_with_cand_ge_0_1"]
    for e32 in (ausente, _r("ckpt", "ema", "fp32", 0.0, ge=40, cand=None)):
        assert b03.diagnose_verdict(_rows(e16, e32, m32=0.6))["case"] == "C-ema"
    v = b03.diagnose_verdict(_rows(e16, _r("ckpt", "ema", "fp32", 0.0, ge=40, cand=5), m32=0.6))
    assert v["case"] == "C-ema" and "EMA" in v["cause"] and "sano" in v["cause"]
    # fila ckpt/modelo FP32 ausente: ni C-ema ni C-modelo
    sin_m32 = [r for r in _rows(e16, _r("ckpt", "ema", "fp32", 0.0, cand=5)) if (r["weights"], r["precision"]) != ("model", "fp32")]
    assert b03.diagnose_verdict(sin_m32)["case"] == "C"


def test_sc_a2_el_orden_de_la_regla_se_respeta():
    # cumple D y A (E16 no vacía): gana D aunque haya no finitos
    rows = _rows(_r("ckpt", "ema", "fp16", 0.5, nonfinite=3), _r("ckpt", "ema", "fp32", 0.8))
    assert b03.diagnose_verdict(rows)["case"] == "D"
    # cumple A y B (E32 no vacía con candidatos 0): gana A
    rows = _rows(_r("ckpt", "ema", "fp16", 0.0), _r("ckpt", "ema", "fp32", 0.8, ge=9, cand=0))
    assert b03.diagnose_verdict(rows)["case"].startswith("A")
    with pytest.raises(ValueError):
        b03.diagnose_verdict([])


# --- piezas puras de diagnose ----------------------------------------------------------------------------------------
def test_epochs_in_cap_y_minutos_de_la_pasada_con_cifras_a_mano():
    assert b03.epochs_in_cap(3000.0, "FM", "yolo11s@1280") == 14  # 12 h = 43 200 s → 14,4
    assert b03.epochs_in_cap(3000.0, "FM", "wasb@576x1024") == 31  # 26 h
    assert b03.test_pass_minutes(50.0, 54000) == pytest.approx(45.0)
    with pytest.raises(ValueError):
        b03.epochs_in_cap(0.0, "FM", "yolo11s@1280")


def test_diagnose_el_job_por_defecto_es_el_de_make_plans_y_las_utilidades_son_puras():
    from padel.detection import ball_diagnose as dg

    assert dg.default_job("FM", "yolo11s@1280", 0) == "fm-yolo11s1280-s0"
    assert dg.median_epoch_s([{"seconds": 10.0}, {"seconds": 30.0}, {"seconds": 20.0}, {"seconds": None}]) == 20.0
    assert dg.median_epoch_s([]) is None
    t = {"m.a.bn.running_var": np.array([1.0, 26372.0]), "m.b.running_var": np.array([5.0]),
         "ema.a.bn.running_var": np.array([9.0e9]), "m.c.weight": np.array([1e9])}
    top = dg.top_running_var(t, "m.", k=3)
    assert [d["name"] for d in top] == ["a.bn.running_var", "b.running_var"] and top[0]["max"] == 26372.0


# --- SC-M1 ---------------------------------------------------------------------------------------------------------
def test_sc_m1_ningun_tipo_de_modelo_usa_ema_y_el_codigo_de_entrenamiento_la_consulta():
    import inspect

    from padel.detection import ball_loop, ball_selftest, ball_train
    from padel.detection.ball_models import SPECS

    assert len(SPECS) == 5
    assert {s.kind for s in SPECS.values()} >= {"yolo", "wasb", "tracknetv2"}
    assert [ball_loop.uses_ema(s.kind) for s in SPECS.values()] == [False] * 5
    # ni `run_train` ni el autotest crean la EMA sin preguntar a `uses_ema` (antes lo hacían por `kind == "yolo"`)
    for fn in (ball_train.run_train, ball_selftest.sc_gpu2):
        src = inspect.getsource(fn)
        assert "ModelEMA" in src and "uses_ema" in src
        assert 'kind == "yolo":\n        from ultralytics.utils.torch_utils import ModelEMA' not in src
