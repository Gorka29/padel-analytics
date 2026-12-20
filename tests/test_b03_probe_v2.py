"""T-140 · 12h · SC-Y1…SC-Y4: sonda `probe/v2`, lote efectivo 16 con acumulación y arranque sin mezclar lotes.

Todo en CPU y con oráculo exacto: `choose_batch` es una función pura, la acumulación se prueba con un modelo de juguete en
numpy sin BatchNorm, los checkpoints son reales (`st_io`) y la tanda usa `run_step` falso.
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


# --- SC-Y1 ---------------------------------------------------------------------------------------------------------
def _tried(times, *, oom=(), reserved=None, ):
    reserved = reserved or {}
    out = []
    for b, t in zip((16, 8, 4, 2), times, strict=True):
        out.append({"batch": b, "oom": b in oom, "reserved_mb": reserved.get(b, 1000.0),
                    "sec_per_example": None if b in oom else t})
    return out


@pytest.mark.parametrize(
    ("times", "kw", "free", "expected"),
    [
        ((0.103, 0.045, 0.050, 0.070), {}, 10000.0, 8),  # (i) el 8 gana por tiempo aunque quepan todos
        ((0.046, 0.045, 0.050, 0.070), {}, 10000.0, 16),  # (ii) 16 a 1,022 × el mejor
        ((0.103, 0.045, 0.090, 0.120), {"oom": (16,), "reserved": {8: 9800.0}}, 10000.0, 4),  # (iii)
        ((0.1, 0.1, 0.1, 0.1), {"oom": (16, 8, 4, 2)}, 10000.0, None),  # (iv) ninguno
        ((0.103, 0.045, 0.050, 0.070), {}, None, 8),  # (v) sin VRAM libre decide el tiempo
        ((0.0545, 0.05, 0.2, 0.2), {}, 10000.0, 16),  # (vi) 1,09 × el mejor
        ((0.0555, 0.05, 0.2, 0.2), {}, 10000.0, 8),  # (vi) 1,11 × el mejor
    ],
)
def test_sc_y1_eleccion_del_lote(times, kw, free, expected):
    chosen, reason = b03.choose_batch(_tried(times, **kw), free)
    assert chosen == expected
    assert isinstance(reason, str) and reason


def test_sc_y1_el_reservado_mas_512_es_el_borde_de_lo_que_cabe():
    base = (0.05, 0.06, 0.07, 0.08)
    ok, _ = b03.choose_batch(_tried(base, reserved={16: 9488.0}), 10000.0)  # 9488 + 512 == 10000
    assert ok == 16
    over, _ = b03.choose_batch(_tried(base, reserved={16: 9489.0}), 10000.0)  # 1 MB más
    assert over == 8


def test_sc_y1_no_cabe_por_vram_aunque_sea_el_mas_rapido():
    chosen, _ = b03.choose_batch(_tried((0.01, 0.05, 0.06, 0.07), reserved={16: 9900.0}), 10000.0)
    assert chosen == 8


def test_sc_y1_el_mas_rapido_que_no_cabe_no_fija_el_mejor():
    # el 16 (0,01) no cabe: el mejor es el 4 (0,05) y el límite 0,055 deja fuera al 8 (0,06)
    chosen, _ = b03.choose_batch(_tried((0.01, 0.06, 0.05, 0.07), reserved={16: 9900.0}), 10000.0)
    assert chosen == 4


# --- SC-Y2 ---------------------------------------------------------------------------------------------------------
def _toy_run(micro, kind="wasb"):
    spec = get_spec("wasb@288x512")
    rng = np.random.default_rng(3)
    d = 6
    w = rng.normal(size=d)
    batches = []
    for t in range(5):
        x = rng.normal(size=(16, d))
        x[:, 0] = np.arange(16) + 100 * t  # la primera columna identifica la muestra
        batches.append((x, rng.normal(size=16)))
    lrs, order, scales, backwards, applies = [], [], [], [0], [0]
    state = {"w": w.copy(), "g": np.zeros(d)}

    for t, (x, y) in enumerate(batches):
        state["g"] = np.zeros(d)

        def backward(xm, ym, scale):
            xw = xm.copy()
            xw[:, 0] = 1.0
            r = xw @ state["w"] - ym
            state["g"] += scale * (xw.T @ r) / len(xm)
            order.extend(xm[:, 0].tolist())
            scales.append(scale)
            backwards[0] += 1
            return float(scale * 0.5 * np.mean(r**2))

        def apply(t=t):
            lr = bt._lr_at(spec, 0, t, 30)
            state["w"] = state["w"] - lr * state["g"]
            lrs.append(lr)
            applies[0] += 1

        bt.accumulated_step(kind, x, y, micro, backward, apply)
    return state["w"], lrs, order, scales, backwards[0], applies[0]


def test_sc_y2_acumular_da_los_mismos_pesos_pasos_lr_y_orden():
    ref = _toy_run(16)
    for micro in (8, 4, 2):
        w, lrs, order, scales, backwards, applies = _toy_run(micro)
        assert np.abs(w - ref[0]).max() <= 1e-12
        assert applies == 5 and lrs == ref[1]
        assert order == ref[2]
        assert backwards == 5 * (16 // micro)
        assert scales == [micro / 16] * backwards
    w, lrs, order, scales, backwards, applies = ref
    assert applies == 5 and backwards == 5  # con 16: una sola pasada hacia atrás por paso
    assert scales == [1.0] * 5  # y sin dividir
    assert lrs[0] < lrs[-1]  # el calentamiento avanza por paso del optimizador, no por micro-lote


def test_sc_y2_yolo_suma_sin_dividir_y_reparte_las_cajas_por_micro_lote():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 3, 4, 4))
    present = [0, 1, 5, 6, 7, 12, 15]
    y = {"img": x, "batch_idx": np.array(present, dtype=np.float32), "cls": np.zeros((len(present), 1)),
         "bboxes": np.array([[0.1 * (i + 1), 0.5, 0.01, 0.01] for i in range(len(present))], np.float32)}
    seen_boxes, scales, imgs = [], [], []

    def backward(xm, ym, scale):
        scales.append(scale)
        imgs.append(xm.shape[0])
        assert ym["img"].shape[0] == xm.shape[0]
        assert ym["batch_idx"].size == 0 or ym["batch_idx"].max() < xm.shape[0]
        seen_boxes.extend(ym["bboxes"][:, 0].tolist())
        return 1.0

    n = [0]
    bt.accumulated_step("yolo", x, y, 4, backward, lambda: n.__setitem__(0, n[0] + 1))
    assert n[0] == 1 and scales == [1.0] * 4 and imgs == [4] * 4
    assert seen_boxes == pytest.approx(y["bboxes"][:, 0].tolist())  # ninguna caja perdida ni repetida, mismo orden


# --- SC-Y3 ---------------------------------------------------------------------------------------------------------
def _write_ckpt(mdir: Path, **state) -> dict[str, bytes]:
    mdir.mkdir(parents=True, exist_ok=True)
    base = {"epoch": 3, "step": 99, "done": False, "mlflow_run_id": "run-abc"}
    base.update(state)
    files = {
        bt.CKPT: st_io.dump({"m.w": np.arange(4, dtype=np.float32)}, {"state": json.dumps(base)}),
        bt.BEST: st_io.dump({"w": np.ones(2, np.float32)}, {"epoch": "2"}),
        "mid.safetensors": st_io.dump({"w": np.zeros(2, np.float32)}, {"epoch": "3"}),
        bt.WEIGHTS: st_io.dump({"w": np.full(2, 7, np.float32)}, {"epoch": "2"}),
    }
    for name, raw in files.items():
        (mdir / name).write_bytes(raw)
    return files


def _write_probe(mdir: Path, batch=8, **extra) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    doc = {"rule": "probe/v2", "batch": batch, "effective_batch": 16}
    doc.update(extra)
    (mdir / "probe.json").write_text(json.dumps(doc), encoding="utf-8")


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture()
def dirs(tmp_path):
    a = bt.model_dir(tmp_path, "FM", get_spec("tracknetv2@288x512"), 0)
    other = bt.model_dir(tmp_path, "FM", get_spec("wasb@288x512"), 0)
    other_files = _write_ckpt(other, batch=16, effective_batch=16, probe_rule="probe/v2")
    _write_probe(other, batch=16)
    return a, other, other_files


def test_sc_y3_checkpoint_sin_batch_se_aparta_sin_borrar_nada(dirs):
    a, other, _ = dirs
    files = _write_ckpt(a)  # sin `batch`: anterior a esta enmienda
    _write_probe(a, batch=8)
    before_other = _snapshot(other)
    plan = bt.prepare_start(a, batch=None, resume=True)
    assert plan["action"] == "discarded" and plan["batch"] == 8
    moved = a / "descartado-1"
    for name, raw in files.items():
        assert (moved / name).read_bytes() == raw and not (a / name).exists()
    assert json.loads((moved / "descartado.json").read_text())["mlflow_run_id"] == "run-abc"
    assert _snapshot(other) == before_other
    # un segundo descarte no pisa el primero
    _write_ckpt(a)
    assert bt.prepare_start(a, batch=None, resume=True)["action"] == "discarded"
    assert (a / "descartado-2" / bt.CKPT).is_file() and (moved / bt.CKPT).read_bytes() == files[bt.CKPT]


def test_sc_y3_mismo_batch_reanuda(dirs):
    a, other, _ = dirs
    files = _write_ckpt(a, batch=8, effective_batch=16, probe_rule="probe/v2")
    _write_probe(a, batch=8)
    before_other = _snapshot(other)
    plan = bt.prepare_start(a, batch=None, resume=True)
    assert plan["action"] == "resume" and plan["batch"] == 8
    assert (a / bt.CKPT).read_bytes() == files[bt.CKPT] and not (a / "descartado-1").exists()
    assert _snapshot(other) == before_other


def test_sc_y3_otro_batch_es_un_error_y_no_toca_nada(dirs):
    a, other, _ = dirs
    _write_ckpt(a, batch=16, effective_batch=16, probe_rule="probe/v2")
    _write_probe(a, batch=8)
    before, before_other = _snapshot(a), _snapshot(other)
    with pytest.raises(ValueError, match="lote"):
        bt.prepare_start(a, batch=None, resume=True)
    assert _snapshot(a) == before and _snapshot(other) == before_other


def test_sc_y3_terminado_sin_batch_se_respeta(dirs):
    a, other, _ = dirs
    files = _write_ckpt(a, done=True)
    _write_probe(a, batch=8)
    before_other = _snapshot(other)
    plan = bt.prepare_start(a, batch=None, resume=True)
    assert plan["action"] == "done"
    assert (a / bt.CKPT).read_bytes() == files[bt.CKPT] and not (a / "descartado-1").exists()
    assert _snapshot(other) == before_other


@pytest.mark.parametrize("probe", [{"rule": None}, {"rule": "probe/v1"}])
def test_sc_y3_sonda_sin_regla_v2_es_un_error(dirs, probe):
    a, other, _ = dirs
    _write_ckpt(a, batch=8)
    _write_probe(a, batch=8)
    doc = json.loads((a / "probe.json").read_text())
    doc.pop("rule")
    doc.update({k: v for k, v in probe.items() if v})
    (a / "probe.json").write_text(json.dumps(doc), encoding="utf-8")
    before, before_other = _snapshot(a), _snapshot(other)
    with pytest.raises(ValueError, match="probe/v2"):
        bt.prepare_start(a, batch=None, resume=True)
    assert _snapshot(a) == before and _snapshot(other) == before_other


def test_sc_y3_sin_sonda_o_sin_lote_es_un_error(tmp_path):
    a = bt.model_dir(tmp_path, "FM", get_spec("tracknetv2@288x512"), 0)
    a.mkdir(parents=True)
    with pytest.raises(ValueError, match="sonda"):
        bt.prepare_start(a, batch=None, resume=True)
    _write_probe(a, batch=None)
    with pytest.raises(ValueError, match="ningún lote"):
        bt.prepare_start(a, batch=None, resume=True)


def test_sc_y3_sin_checkpoint_empieza_de_cero(tmp_path):
    a = bt.model_dir(tmp_path, "FM", get_spec("tracknetv2@288x512"), 0)
    _write_probe(a, batch=4)
    plan = bt.prepare_start(a, batch=None, resume=True)
    assert plan["action"] == "fresh" and plan["batch"] == 4


# --- SC-Y4 ---------------------------------------------------------------------------------------------------------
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


def _run_fm(tmp_path, monkeypatch, fake, max_minutes=100.0):
    monkeypatch.chdir(ROOT)
    return b03_batch.run_batch("benchmarks/b03/plans/fm.json", tmp_path / "data", tmp_path / "out", max_minutes,
                               run_step=fake, clock=fake.clock, now=lambda: datetime(2026, 12, 21, 9, 0, 0),
                               home=tmp_path / "home", commit="c0ffee", echo=lambda _s: None)


def _fm_markers(tmp_path):
    summary = json.loads((ROOT / "benchmarks/b03/batch_summary_fm-r2_t4.json").read_text())
    done = [s for s in summary["steps"] if s["id"] in ("shared", "fm-wasb288x512-s0")]
    assert len(done) == 7
    for s in done:
        _marker(tmp_path / "data", "fm-r2", s["id"], s["k"], s["step"], s["argv"])
    tn_probe = next(s for s in summary["steps"] if s["id"] == "fm-tn288x512-s0" and s["step"] == "probe")
    _marker(tmp_path / "data", "fm-r2", tn_probe["id"], 0, "probe", tn_probe["argv"])  # la vieja, sin --rule
    return summary, done, tn_probe


def test_sc_y4_fm_r2_sigue_valiendo_para_wasb_y_repite_la_sonda_de_tracknetv2(tmp_path, monkeypatch):
    summary, done, tn_probe = _fm_markers(tmp_path)
    fake = Fake()
    code = _run_fm(tmp_path, monkeypatch, fake)
    out = json.loads((tmp_path / "out" / "batch_summary.json").read_text())
    assert out["plan"] == "fm-r2" == summary["plan"]
    by = {(s["id"], s["k"]): s for s in out["steps"]}
    assert [by[(s["id"], s["k"])]["status"] for s in done] == ["already_done"] * 7
    for s in done:  # los argv de WASB 288×512 y de `cache`, idénticos a los del resumen
        assert by[(s["id"], s["k"])]["argv"] == s["argv"]
    first, second = fake.calls[0], fake.calls[1]
    assert first[0] == "probe" and first[first.index("--model") + 1] == "tracknetv2@288x512"
    assert first[first.index("--rule") + 1] == "v2" and first[first.index("--expect") + 1] == "8"
    assert "--rule" not in tn_probe["argv"]  # el marcador viejo tiene otro argv: por eso se repite
    assert second[0] == "train" and second[second.index("--model") + 1] == "tracknetv2@288x512"
    assert all("wasb@288x512" not in c for c in fake.calls)
    assert code == 0


def test_sc_y4_si_la_sonda_no_da_8_el_train_se_salta_y_sigue_yolo(tmp_path, monkeypatch):
    _fm_markers(tmp_path)
    fake = Fake(rc={0: 1})  # la sonda de TrackNetV2 termina con 1 (`--expect 8` no se cumple)
    code = _run_fm(tmp_path, monkeypatch, fake)
    out = json.loads((tmp_path / "out" / "batch_summary.json").read_text())
    by = {(s["id"], s["k"]): s for s in out["steps"]}
    assert by[("fm-tn288x512-s0", 0)]["status"] == "failed"
    assert [by[("fm-tn288x512-s0", k)]["status"] for k in (1, 2, 3, 4)] == ["skipped_dep"] * 4
    nxt = fake.calls[1]
    assert nxt[0] == "probe" and nxt[nxt.index("--model") + 1] == "yolo11s@1280"
    assert code == 1


def _plan_probes(name):
    plan = json.loads((ROOT / f"benchmarks/b03/plans/{name}.json").read_text())
    return {j["id"]: j["steps"][0] for j in plan["jobs"]}


def test_los_planes_regenerados_piden_probe_v2_salvo_wasb_288_de_fm():
    fm, mf = _plan_probes("fm"), _plan_probes("mf")
    assert "--rule" not in fm["fm-wasb288x512-s0"]
    for jid, step in fm.items():
        if jid != "fm-wasb288x512-s0":
            assert step[step.index("--rule") + 1] == "v2", jid
    assert fm["fm-tn288x512-s0"][-2:] == ["--expect", "8"]
    assert sum("--expect" in s for s in fm.values()) + sum("--expect" in s for s in mf.values()) == 1
    assert len(mf) == 5 and all(s[s.index("--rule") + 1] == "v2" for s in mf.values())
    # los demás pasos no cambian: ni `--rule` ni `--expect` fuera de las sondas
    for name in ("fm", "mf"):
        plan = json.loads((ROOT / f"benchmarks/b03/plans/{name}.json").read_text())
        for j in plan["jobs"]:
            assert all("--rule" not in s and "--expect" not in s for s in j["steps"][1:])


def test_los_planes_coinciden_con_make_plans():
    spec = importlib.util.spec_from_file_location("make_plans", ROOT / "benchmarks/b03/make_plans.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.REV == "r2"
    for name, fold in (("fm", "FM"), ("mf", "MF")):
        want = mod.plan(f"{name}-r2", fold, mod.MODELS, 0)
        assert json.loads((ROOT / f"benchmarks/b03/plans/{name}.json").read_text()) == want


def test_la_sonda_necesita_ocho_minutos():
    assert b03_batch.MIN_MINUTES["probe"] == 8


# --- orden `probe` -------------------------------------------------------------------------------------------------
def test_probe_sin_rule_v2_es_un_error_antes_de_importar_torch():
    a = argparse.Namespace(model="wasb@288x512", fold="FM", data="d", out="o", seed=0, rule=None, expect=None)
    with pytest.raises(ValueError, match="--rule v2"):
        bt.cmd_probe(a)


def test_probe_acepta_rule_y_expect_en_la_linea_de_ordenes(monkeypatch, tmp_path):
    import importlib

    seen = []
    fake = type("M", (), {"cmd_probe": staticmethod(lambda a: seen.append(a) or 0)})
    monkeypatch.setattr(importlib, "import_module", lambda *_a, **_k: fake)
    base = ["bench", "b03", "probe", "--model", "m", "--fold", "FM", "--data", str(tmp_path), "--out", str(tmp_path)]
    assert cli.main([*base, "--rule", "v2", "--expect", "8"]) == 0
    assert seen[0].rule == "v2" and seen[0].expect == 8
    assert cli.main(base) == 0 and seen[1].rule is None and seen[1].expect is None
