"""T-140 · 12f · SC-X1…SC-X6: cortes a mitad de época con reanudación exacta (CPU, sin torch).

El bucle (`padel.detection.ball_loop`) recibe el reloj, `step`, `validate` y los guardados inyectados: las pruebas usan un
reloj falso y un modelo de juguete en numpy con checkpoints reales de `st_io`.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from padel.bench import b03_batch
from padel.detection import ball_loop as bl
from padel.detection import ball_train as bt
from padel.detection import st_io
from padel.detection.ball_models import get_spec


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class Harness:
    """Época de `n_batches` lotes de `step_s` segundos y validación de `val_s` s; el estado persiste entre procesos."""

    def __init__(self, n_batches, n_val, step_s=60.0, val_s=0.0, max_epochs=10):
        self.n_batches, self.n_val, self.step_s, self.val_s, self.max_epochs = n_batches, n_val, step_s, val_s, max_epochs
        self.clock = Clock()
        self.state = {"epoch": 0, "curves": []}
        self.prog, self.prog_epoch = None, None
        self.calls: list[tuple] = []
        self.saves: list[tuple[float, int, int]] = []  # (minuto, época, lote)
        self.logs: list[str] = []

    def run(self, deadline_min=None, **kw) -> bl.LoopResult:
        deadline = None if deadline_min is None else self.clock.t + deadline_min * 60.0

        def batches(e, skip):
            self.calls.append(("batches", e, skip))
            return iter(range(skip, self.n_batches))

        def step(e, i, _item):
            self.calls.append(("step", e, i))
            self.clock.t += self.step_s
            return 1.0

        def validate(e):
            self.calls.append(("val", e))
            self.clock.t += self.val_s
            return {}

        def save_mid(state, prog):
            self.prog, self.prog_epoch = copy.deepcopy(prog), state["epoch"]
            self.saves.append((round(self.clock.t / 60.0, 6), state["epoch"], prog["batch_in_epoch"]))

        def end_epoch(state, prog, _val, val_s):
            state["curves"].append({"epoch": state["epoch"] + 1, "val_seconds": val_s})
            state["epoch"] += 1
            self.prog = None

        prog = self.prog if self.prog is not None and self.prog_epoch == self.state["epoch"] else None
        return bl.run_loop(self.state, prog, max_epochs=self.max_epochs, n_batches=self.n_batches,
                           n_val_batches=self.n_val, batches=batches, step=step, validate=validate,
                           save_mid=save_mid, end_epoch=end_epoch, clock=self.clock, deadline=deadline,
                           log=self.logs.append, **kw)

    def steps(self) -> int:
        return sum(1 for c in self.calls if c[0] == "step")


# --- SC-X1 ---------------------------------------------------------------------------------------------------------
def test_sc_x1_la_epoca_que_no_cabe_guarda_y_sale_partial_con_los_lotes_hechos():
    h = Harness(40, 4)
    res = h.run(deadline_min=16)
    assert res.status == "partial" and h.steps() == 15  # se corta antes del lote 15: ahora ≥ plazo − 60 s
    assert [(m, b) for m, _, b in h.saves] == [(10.0, 10), (15.0, 15)]
    assert h.prog["batch_in_epoch"] == 15 and len(h.prog["losses"]) == 15
    assert h.state["epoch"] == 0 and h.state["curves"] == []  # ningún `ckpt`: no hay fin de época
    assert not any(c[0] == "val" for c in h.calls)
    assert len(h.logs) == 2 and "lote 10/40" in h.logs[0] and "lote 15/40" in h.logs[1]  # una línea por guardado


def test_sc_x1_sin_progreso_no_guarda_otra_vez():
    h = Harness(40, 4)
    h.run(deadline_min=16)
    n = len(h.saves)
    res = h.run(deadline_min=1)  # ya pasó plazo − 60 s antes del primer lote
    assert res.status == "partial" and len(h.saves) == n and h.steps() == 15


# --- SC-X2 ---------------------------------------------------------------------------------------------------------
def test_sc_x2_epoca_mayor_que_la_tanda_avanza_en_tres_tandas():
    h = Harness(250, 4, val_s=240.0)
    got = []
    for _ in range(3):
        before_steps, before_epoch = h.steps(), h.state["epoch"]
        res = h.run(deadline_min=98)
        assert res.status == "partial"
        got.append((h.steps() - before_steps, h.state["epoch"] - before_epoch))
    assert got == [(97, 0), (97, 0), (93, 1)]  # 56 de la época 1, validación y 37 de la época 2
    steps_e1 = [c for c in h.calls if c[0] == "step" and c[1] == 0]
    assert [c[2] for c in steps_e1] == list(range(250))  # cada lote exactamente una vez, en orden
    assert [c[2] for c in h.calls if c[0] == "step" and c[1] == 1] == list(range(37))
    assert h.prog["batch_in_epoch"] == 37 and h.state["curves"][0]["val_seconds"] == 240.0


# --- SC-X3 ---------------------------------------------------------------------------------------------------------
def test_sc_x3_la_validacion_que_no_cabe_se_deja_para_la_tanda_siguiente():
    h = Harness(40, 4, val_s=240.0)
    res = h.run(deadline_min=44)
    assert res.status == "partial" and h.steps() == 40
    assert not any(c[0] == "val" for c in h.calls)  # 1,25 × 4 min + reserva no caben: no se empieza
    assert h.state["epoch"] == 0 and h.prog["batch_in_epoch"] == 40
    h.calls.clear()
    res = h.run(deadline_min=44)
    assert next(c for c in h.calls if c[0] != "batches") == ("val", 0)  # valida antes de ningún lote
    assert h.calls[0] == ("batches", 0, 40)
    assert h.state["epoch"] == 1
    assert any(c == ("step", 1, 0) for c in h.calls) and res.status == "partial"  # y sigue con la época siguiente


def test_sc_x3_el_borde_de_la_validacion_es_exacto():
    # 40 lotes de 60 s = 40 min; validación de 4 min: cabe si 40 + 5 + 1 ≤ plazo (46 min), no con 45
    for deadline, ok in ((46, True), (45, False)):
        h = Harness(40, 4, val_s=240.0)
        h.run(deadline_min=deadline)
        assert any(c[0] == "val" for c in h.calls) is ok, deadline


def test_sc_x3_la_estimacion_sin_medida_usa_los_lotes_de_validacion():
    assert bl.estimate_val_s(None, 2400.0, 40, 4) == 240.0
    assert bl.estimate_val_s(100.0, 2400.0, 40, 4) == 100.0
    assert bl.estimate_val_s(None, 0.0, 0, 4) == 0.0


def test_skip_first_salta_los_primeros_lotes_sin_tocar_el_resto():
    chunks = [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert list(bl.SkipFirst(chunks, 0)) == chunks
    assert list(bl.SkipFirst(chunks, 3)) == [[6, 7]] and len(bl.SkipFirst(chunks, 3)) == 1
    assert list(bl.SkipFirst(chunks, 9)) == [] and len(bl.SkipFirst(chunks, 9)) == 0


# --- SC-X4 ---------------------------------------------------------------------------------------------------------
N, B, NB, EPOCHS = 28, 4, 7, 3


class Crash(Exception):
    pass


def _toy_init():
    w = np.linspace(-1.0, 1.0, 4, dtype=np.float32)
    return {"w": w, "m": np.zeros(4, np.float32), "ema": w.copy(), "scale": np.array([1024.0], np.float32),
            "applied": np.zeros(0, np.int64)}


def toy_process(d: Path, clock: Clock, *, deadline=None, save_every_s=1e9, fail_at=None) -> bl.LoopResult:
    """Un proceso del entrenamiento de juguete: momento, EMA, escala de pérdida y LR por paso, con checkpoints `st_io`."""
    ck, md, best = d / "ckpt.safetensors", d / "mid.safetensors", d / "best.safetensors"
    t, state, ck_epoch = _toy_init(), {"epoch": 0, "step": 0, "curves": [], "best_f1": -1e9, "best_epoch": 0}, None
    if ck.is_file():
        tens, meta = st_io.parse(ck.read_bytes())
        t, state = {k: np.array(v) for k, v in tens.items()}, json.loads(meta["state"])
        ck_epoch = state["epoch"]
    mid_state = None
    if md.is_file():
        tens_m, meta_m = st_io.parse(md.read_bytes())
        mid_state = json.loads(meta_m["state"])
    picked = bl.pick_mid(ck_epoch, mid_state, batch=B, train_fp="fp", n_batches=NB)
    prog = None
    if picked:
        t = {k: np.array(v) for k, v in tens_m.items()}
        prog = dict(picked["mid"])
        state = {k: v for k, v in picked.items() if k != "mid"}

    def batches(e, skip):
        perm = np.random.default_rng([0, e]).permutation(N)
        return iter(bl.SkipFirst([perm[k * B:(k + 1) * B].tolist() for k in range(NB)], skip))

    def step(_e, _i, item):
        if fail_at == state["step"]:
            raise Crash
        g = (np.asarray(item, np.float32)[:, None] * np.arange(1, 5, dtype=np.float32)).mean(0) * np.float32(0.01)
        g = g + t["w"] * np.float32(0.1)
        t["scale"] = t["scale"] * np.float32(1.01)
        lr = np.float32(0.05 * min(1.0, (state["step"] + 1) / 3))
        t["m"] = np.float32(0.9) * t["m"] + g
        t["w"] = t["w"] - lr * t["m"]
        t["ema"] = np.float32(0.9) * t["ema"] + np.float32(0.1) * t["w"]
        t["applied"] = np.concatenate([t["applied"], np.asarray(item, np.int64)])
        state["step"] += 1
        clock.t += 1.0
        return float((t["w"] ** 2).sum())

    def validate(e):
        return float(np.cos(t["w"]).sum() + 0.1 * e)

    def save_mid(st, pg):
        meta = {**st, "mid": {"batch": B, "train_fp": "fp", "batch_in_epoch": pg["batch_in_epoch"],
                               "losses": pg["losses"], "epoch_s": pg["epoch_s"]}}
        st_io.write_atomic(md, st_io.dump(t, {"state": json.dumps(meta, sort_keys=True)}))

    def end_epoch(st, pg, val, val_s):
        st["curves"].append({"epoch": st["epoch"] + 1, "train_loss": float(np.mean(pg["losses"])), "val_f1": val,
                             "seconds": 1.0, "val_seconds": val_s})
        if val > st["best_f1"]:
            st.update(best_f1=val, best_epoch=st["epoch"] + 1)
            st_io.write_atomic(best, st_io.dump({"ema": t["ema"]}, {"epoch": str(st["epoch"] + 1)}))
        st["epoch"] += 1
        st_io.write_atomic(ck, st_io.dump(t, {"state": json.dumps(st, sort_keys=True)}))

    return bl.run_loop(state, prog, max_epochs=EPOCHS, n_batches=NB, n_val_batches=2, batches=batches, step=step,
                       validate=validate, save_mid=save_mid, end_epoch=end_epoch, clock=clock, deadline=deadline,
                       save_every_s=save_every_s, log=lambda _m: None)


def _final(d: Path):
    tens, meta = st_io.parse((d / "ckpt.safetensors").read_bytes())
    state = json.loads(meta["state"])
    for row in state["curves"]:
        row.pop("seconds"), row.pop("val_seconds")
    best = (d / "best.safetensors").read_bytes()
    return {k: v.tobytes() for k, v in tens.items()}, state, best


@pytest.fixture(scope="module")
def seguido(tmp_path_factory):
    d = tmp_path_factory.mktemp("seguido")
    assert toy_process(d, Clock()).status == "complete"
    out = _final(d)
    assert out[1]["epoch"] == EPOCHS and out[1]["step"] == EPOCHS * NB
    assert len(out[0]["applied"]) // 8 == EPOCHS * N  # 3 épocas × 28 muestras (int64 = 8 bytes)
    return out


@pytest.mark.parametrize("k", range(1, 22))
def test_sc_x4_corte_por_plazo_en_cada_lote_es_identico_al_seguido(tmp_path, seguido, k):
    clock = Clock()
    first = toy_process(tmp_path, clock, deadline=clock.t + k + bl.RESERVE_S)
    # corta tras k lotes; si el corte cae justo tras acabar una época, la validación puede no caber y corta antes (7)
    assert first.batches_done == k or (first.batches_done == NB and k > NB and first.status == "partial")
    assert first.status == "complete" if k == NB * EPOCHS else first.status == "partial"
    second = toy_process(tmp_path, clock)
    assert second.status == "complete"
    assert _final(tmp_path) == seguido


@pytest.mark.parametrize("k", range(21))
def test_sc_x4_corte_por_excepcion_tras_un_guardado_es_identico_al_seguido(tmp_path, seguido, k):
    clock = Clock()
    with pytest.raises(Crash):
        toy_process(tmp_path, clock, save_every_s=2.5, fail_at=k)  # guarda cada 3 lotes y cae en el lote k
    second = toy_process(tmp_path, clock, save_every_s=2.5)
    assert second.status == "complete"
    assert _final(tmp_path) == seguido


# --- SC-X5 ---------------------------------------------------------------------------------------------------------
def _mid_state(epoch=0, batch=8, fp="fp", b=3, n=10):
    return {"epoch": epoch, "step": 5, "mid": {"batch": batch, "train_fp": fp, "batch_in_epoch": b, "losses": [1.0] * b,
                                               "epoch_s": 9.0}}


def test_sc_x5_pick_mid_misma_epoca_se_usa_anterior_se_ignora():
    assert bl.pick_mid(None, _mid_state(0), batch=8, train_fp="fp", n_batches=10) is not None  # sin ckpt, época 0
    assert bl.pick_mid(None, _mid_state(1), batch=8, train_fp="fp") is None  # sin ckpt y de otra época
    assert bl.pick_mid(2, _mid_state(2), batch=8, train_fp="fp") is not None  # misma época que el ckpt
    assert bl.pick_mid(3, _mid_state(2), batch=8, train_fp="fp") is None  # época anterior al ckpt
    assert bl.pick_mid(2, None, batch=8, train_fp="fp") is None


def test_sc_x5_pick_mid_otro_lote_u_otra_huella_o_fuera_de_rango_es_un_error():
    with pytest.raises(ValueError, match="lote"):
        bl.pick_mid(None, _mid_state(0, batch=16), batch=8, train_fp="fp")
    with pytest.raises(ValueError, match="huella"):
        bl.pick_mid(None, _mid_state(0, fp="otra"), batch=8, train_fp="fp")
    with pytest.raises(ValueError, match="fuera de rango"):
        bl.pick_mid(None, _mid_state(0, b=11), batch=8, train_fp="fp", n_batches=10)
    # una `mid` de una época anterior no se compara con nada: se ignora aunque tenga otro lote
    assert bl.pick_mid(2, _mid_state(1, batch=16), batch=8, train_fp="otra") is None


def _write_ckpt(mdir: Path, state: dict) -> bytes:
    mdir.mkdir(parents=True, exist_ok=True)
    raw = st_io.dump({"m.w": np.arange(3, dtype=np.float32)}, {"state": json.dumps(state)})
    (mdir / bt.CKPT).write_bytes(raw)
    return raw


def _write_mid(mdir: Path, state: dict) -> bytes:
    raw = st_io.dump({"m.w": np.zeros(3, np.float32)}, {"state": json.dumps(state)})
    (mdir / bt.MID).write_bytes(raw)
    return raw


def _mdir(tmp_path) -> Path:
    return bt.model_dir(tmp_path, "FM", get_spec("tracknetv2@288x512"), 0)


# lo que escribe `save_checkpoint` de 0bd611c (12h) al acabar una época, con lote 8 y sin ninguna clave de 12f
OLD_STATE = {"epoch": 3, "best_f1": 0.5, "best_epoch": 2, "bad": 1, "curves": [{"epoch": 1}, {"epoch": 2}, {"epoch": 3}],
             "mlflow_run_id": "run-1", "wall_s": 100.0, "step": 3000, "vram_peak_mb": 1.0, "done": False, "batch": 8,
             "effective_batch": 16, "probe_rule": "probe/v2", "param_groups": [], "scaler": None, "ema_updates": None}


def test_sc_x5_resume_source_arranque_en_cada_caso(tmp_path):
    md = _mdir(tmp_path)
    fp = {"batch": 8, "train_fp": "fp", "n_batches": 10}
    raw = _write_ckpt(md, OLD_STATE)
    assert bt.resume_source(md, resume=True, **fp) == ("ckpt", md / bt.CKPT)  # ckpt viejo, sin mid: desde el fin de época
    _write_mid(md, _mid_state(epoch=2))  # mid de una época anterior a la del ckpt (3): se ignora
    assert bt.resume_source(md, resume=True, **fp) == ("ckpt", md / bt.CKPT)
    _write_mid(md, _mid_state(epoch=3, batch=16))  # otro lote → error
    with pytest.raises(ValueError, match="lote"):
        bt.resume_source(md, resume=True, **fp)
    _write_mid(md, _mid_state(epoch=3, fp="otra"))  # otra huella → error
    with pytest.raises(ValueError, match="huella"):
        bt.resume_source(md, resume=True, **fp)
    assert (md / bt.CKPT).read_bytes() == raw  # los errores no tocan nada
    _write_mid(md, _mid_state(epoch=3))
    assert bt.resume_source(md, resume=True, **fp) == ("mid", md / bt.MID)
    with pytest.raises(ValueError, match="--resume"):  # L3: con `ckpt` y sin --resume no se borran épocas pagadas
        bt.resume_source(md, resume=False, **fp)
    assert (md / bt.CKPT).read_bytes() == raw and (md / bt.MID).is_file()
    (md / bt.CKPT).unlink()  # sin `ckpt` quedan sólo restos sueltos: sí se limpian
    assert bt.resume_source(md, resume=False, **fp) == ("fresh", None)
    assert not any((md / n).exists() for n in (bt.CKPT, bt.MID, bt.BEST, bt.WEIGHTS))


def test_medium2_la_validacion_fija_de_fm_con_45934_fotogramas_tiene_la_huella_de_fm():
    from padel.bench import b03

    _, val = b03.split_indices(45934)
    assert bt._sha_idx(val) == bt.FM_VAL_INDICES_SHA256  # la huella constante es la de la validación real de FM
    bt.check_frame_counts(45934, {"n_frames_gt": 45934}, val, fold="FM", default_val=True)


def test_medium2_otro_recuento_de_fotogramas_se_rechaza_antes_de_entrenar():
    from padel.bench import b03

    n = 45933  # un decodificado que pierde un fotograma
    _, val = b03.split_indices(n)
    with pytest.raises(ValueError, match="45933 fotogramas.*45934"):
        bt.check_frame_counts(n, {"n_frames_gt": 45934}, val, fold="FM", default_val=True)
    with pytest.raises(ValueError, match="n_frames_gt"):
        bt.check_frame_counts(45934, {}, val, fold="FM", default_val=True)


def test_medium2_indices_de_validacion_distintos_de_los_de_fm_se_rechazan_solo_en_fm_por_defecto():
    from padel.bench import b03

    _, val = b03.split_indices(45934, block=1000)  # mismo recuento pero otra validación
    with pytest.raises(ValueError, match="fijos de FM"):
        bt.check_frame_counts(45934, {"n_frames_gt": 45934}, val, fold="FM", default_val=True)
    bt.check_frame_counts(45934, {"n_frames_gt": 45934}, val, fold="FM", default_val=False)  # val_kw explícito (pruebas)
    bt.check_frame_counts(45934, {"n_frames_gt": 45934}, val, fold="MF", default_val=True)  # otro pliegue: sólo el recuento


def test_sc_x5_sin_ckpt_la_mid_de_la_epoca_cero_se_usa_y_la_de_otra_no(tmp_path):
    md = _mdir(tmp_path)
    md.mkdir(parents=True)
    fp = {"batch": 8, "train_fp": "fp", "n_batches": 10}
    (md / bt.BEST).write_bytes(b"viejo")
    _write_mid(md, _mid_state(epoch=0))
    assert bt.resume_source(md, resume=True, **fp) == ("mid", md / bt.MID)
    assert not (md / bt.BEST).exists()  # sin ckpt, un `best` suelto es de otro entrenamiento
    _write_mid(md, _mid_state(epoch=2))
    assert bt.resume_source(md, resume=True, **fp) == ("fresh", None)


def test_sc_x5_ckpt_terminado_ignora_mid(tmp_path):
    md = _mdir(tmp_path)
    _write_ckpt(md, {**OLD_STATE, "done": True})
    _write_mid(md, _mid_state(epoch=3, batch=16))  # aunque tenga otro lote: el entrenamiento ya acabó
    assert bt.resume_source(md, resume=True, batch=8, train_fp="fp", n_batches=10) == ("ckpt", md / bt.CKPT)


def test_sc_x5_el_ckpt_viejo_de_12h_con_lote_8_se_reanuda_sin_perder_epocas(tmp_path):
    """`ckpt` escrito por 0bd611c (lote 8, sin claves de 12f): `prepare_start` lo reanuda y el bucle sigue en la época 4."""
    md = _mdir(tmp_path)
    _write_ckpt(md, OLD_STATE)
    (md / "probe.json").write_text(json.dumps({"rule": "probe/v2", "batch": 8, "device": "cpu"}))
    start = bt.prepare_start(md, batch=None, resume=True, gpu="cpu")
    assert start["action"] == "resume" and start["batch"] == 8 and not (md / "descartado-1").exists()
    kind, path = bt.resume_source(md, resume=True, batch=start["batch"], train_fp="fp", n_batches=5)
    assert kind == "ckpt"
    _, meta = st_io.parse(path.read_bytes())
    state = json.loads(meta["state"])
    h = Harness(5, 2, step_s=1.0, max_epochs=4)
    h.state = {"epoch": state["epoch"], "curves": list(state["curves"])}
    res = h.run()
    assert res.status == "complete" and h.state["epoch"] == 4  # sólo la época 4: no se repite ninguna de las 3 hechas
    assert {c[1] for c in h.calls if c[0] == "step"} == {3}
    assert [r["epoch"] for r in h.state["curves"][:3]] == [1, 2, 3]


def test_sc_x5_el_estado_del_ckpt_no_lleva_claves_de_mid():
    state = {**OLD_STATE, "mid": {"batch_in_epoch": 3}}
    out = bt.epoch_state(state)
    assert "mid" not in out and out == OLD_STATE and "mid" in state  # no muta lo recibido


# --- SC-X6 ---------------------------------------------------------------------------------------------------------
class FakeStep:
    def __init__(self, rc):
        self.rc, self.calls, self.t = rc, [], 0.0

    def clock(self):
        return self.t

    def __call__(self, args, log, timeout_s):
        self.t += 60.0
        self.calls.append(args)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("x\n")
        return self.rc.get((len(self.calls) - 1, args[0], self.round), 0), False

    round = 0


def _run(tmp_path, fake, plan):
    return b03_batch.run_batch(plan, tmp_path / "data", tmp_path / "out", 100.0, run_step=fake, clock=fake.clock,
                               now=lambda: datetime(2026, 12, 21, 9, 0, 0), home=tmp_path / "home", commit="c0ffee",
                               echo=lambda _s: None)


def test_sc_x6_un_train_que_sale_con_10_deja_el_paso_partial_y_el_plan_sale_con_10(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    steps = [["probe", "--x", "1"], ["train", "--data", "{data}", "--out", "{out}"],
             ["predict", "--split", "val", "--out", "{out}"], ["score", "--out", "{out}"]]
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans" / "p.json").write_text(json.dumps({"plan": "p", "jobs": [{"id": "j1", "steps": steps},
                                                                                 {"id": "j2", "steps": steps}]}))
    fake = FakeStep({(5, "train", 0): 10})  # el `train` del trabajo 2 (llamada 5) sale con 10
    code = _run(tmp_path, fake, "plans/p.json")
    out = json.loads((tmp_path / "out" / "batch_summary.json").read_text())
    by = {(s["id"], s["step"]): s["status"] for s in out["steps"]}
    assert code == 10 and by[("j2", "train")] == "partial"
    assert by[("j2", "predict")] == by[("j2", "score")] == "pending" and by[("j1", "score")] == "done"
    assert not {"failed", "timeout"} & set(by.values())
    marker = tmp_path / "data" / "b03" / "batch_state" / "p" / "j2" / "1-train.json"
    assert not marker.exists() and (marker.parent / "0-probe.json").exists()  # sin marcador `done` del paso cortado
    fake2 = FakeStep({})
    fake2.round = 1
    code2 = _run(tmp_path, fake2, "plans/p.json")
    out2 = json.loads((tmp_path / "out" / "batch_summary.json").read_text())
    by2 = {(s["id"], s["step"]): s["status"] for s in out2["steps"]}
    assert code2 == 0 and by2[("j1", "score")] == "already_done" and by2[("j2", "probe")] == "already_done"
    assert by2[("j2", "train")] == "done"
    train = next(c for c in fake2.calls if c[0] == "train")
    assert "--resume" in train and [c[0] for c in fake2.calls] == ["train", "predict", "score"]
