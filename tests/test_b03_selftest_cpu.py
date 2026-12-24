"""T-289, autopruebas en CPU: SC-J3 (fila a fila), SC-J4 (mapa ideal) y SC-J5 (causa de un suspenso)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from padel import cli
from padel.bench import b03
from padel.detection import ball_predict as bp
from padel.detection import ball_selftest as st
from padel.detection import ball_train as bt
from padel.detection.ball_models import SPECS


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(bp, "pick_device", lambda want=None: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(bt, "git_commit", lambda: "c0ffee")


def _read(out):
    return json.loads((out / "selftest.json").read_text(encoding="utf-8"))


def test_sc_j3_cinco_modelos_escritos_fila_a_fila(monkeypatch, tmp_path, no_gpu):
    out = tmp_path / "out"
    seen: list[tuple[str, list[str]]] = []

    def fake_row(device, tmp, name, steps, diagnose, real, make_ema):
        done = [r["model"] for r in _read(out)["SC-GPU2"]["rows"]] if seen else []
        seen.append((name, done))
        if len(seen) == 3:
            raise RuntimeError("sin memoria")
        return {"model": name, "f1_4px": 1.0, "steps": 50, "ok": True}

    monkeypatch.setattr(st, "_overfit_row", fake_row)
    code = st.run(out, data=tmp_path, only=["SC-GPU2"])

    names = list(SPECS)
    assert [n for n, _ in seen] == names
    assert [done for _, done in seen] == [names[:i] for i in range(5)]  # cada fila escrita antes de la siguiente
    res = _read(out)
    assert code == 1
    assert res["commit"] == "c0ffee" and "gpu" in res and "torch" in res
    rows = res["SC-GPU2"]["rows"]
    assert rows[2] == {"model": names[2], "ok": False, "error": "RuntimeError: sin memoria"}
    assert res["SC-GPU2"]["ok"] is False and res["SC-GPU2"]["complete"] is True
    assert [r["ok"] for r in rows] == [True, True, False, True, True]


def test_sc_j3_un_corte_solo_pierde_la_fila_en_curso(monkeypatch, tmp_path, no_gpu):
    out = tmp_path / "out"

    def fake_row(device, tmp, name, *a):
        if name == list(SPECS)[1]:
            raise KeyboardInterrupt
        return {"model": name, "ok": True}

    monkeypatch.setattr(st, "_overfit_row", fake_row)
    with pytest.raises(KeyboardInterrupt):
        st.run(out, data=tmp_path, only=["SC-GPU2"])
    res = _read(out)["SC-GPU2"]
    assert [r["model"] for r in res["rows"]] == [next(iter(SPECS))]
    assert res["ok"] is False and res["complete"] is False


def test_sc_j3_una_fila_por_debajo_da_codigo_1_y_todas_bien_0(monkeypatch, tmp_path, no_gpu):
    good = {"wasb@288x512": False}
    monkeypatch.setattr(st, "_overfit_row", lambda device, tmp, name, *a: {"model": name, "ok": good.get(name, True)})
    two = ["wasb@288x512", "tracknetv2bg@288x512"]
    assert st.run(tmp_path / "a", data=tmp_path, only=["SC-GPU2"], models=two) == 1
    good.clear()
    assert st.run(tmp_path / "b", data=tmp_path, only=["SC-GPU2"], models=two) == 0
    assert [r["model"] for r in _read(tmp_path / "b")["SC-GPU2"]["rows"]] == two


def test_sc_gpu4_cuatro_filas_con_el_modelo_con_fondo(monkeypatch, tmp_path, no_gpu):
    def fake_one(device, tmp, kind):
        return {"ok": True, "max_abs_diff": 0.0, "pt_files": [], "model": st.SMALL[kind].name}

    monkeypatch.setattr(st, "_sc_gpu4_one", fake_one)
    assert st.run(tmp_path / "o", data=tmp_path, only=["SC-GPU4"]) == 0
    res = _read(tmp_path / "o")["SC-GPU4"]
    assert res["model"] == [st.SMALL[k].name for k in ("wasb", "tracknetv2", "yolo", "tracknetv2bg")]
    assert st.SMALL["tracknetv2bg"].bg and st.SMALL["tracknetv2bg"].in_channels == 12
    assert res["max_abs_diff"] == 0.0 and res["pt_files"] == [] and res["complete"] is True


def test_selftest_cli_model_repetible_y_diagnose(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(st, "run", lambda out, *a, **k: calls.append(k) or 0)
    argv = ["bench", "b03", "selftest", "--only", "SC-GPU2", "--out", str(tmp_path), "--diagnose",
            "--model", "wasb@288x512", "--model", "wasb@576x1024"]
    assert cli.main(argv) == 0
    assert calls == [{"models": ["wasb@288x512", "wasb@576x1024"], "diagnose": True}]


@pytest.mark.parametrize("name", ["wasb@288x512", "wasb@576x1024"])
def test_sc_j4_el_mapa_ideal_llega_a_1(name):
    points = st.clip_points(96, seed=3)
    idx = np.arange(1, 65)
    assert all(int(t) in points for t in idx)
    assert st.ideal_f1(SPECS[name], points, idx) == 1.0


def test_error_frente_a_los_vecinos_delata_un_desfase():
    points = st.clip_points(96, seed=3)
    idx = np.arange(1, 65)
    late = st.offset_errors([points[int(t) - 1] for t in idx], points, idx)
    assert late["err_prev_px"] == 0.0 < late["err_t_px"]
    assert b03.overfit_verdict({"f1_4px_ideal": 1.0, **late}) == "desfase"


# R-a: `desfase` pide, con ≥ 8 ventanas y el mismo vecino, error ≤ 8 px, ≤ 0,5 × el de `t` y ≥ 80 % más cerca.
_BASE = {"f1_4px_ideal": 1.0, "err_t_px": 20.0, "err_prev_px": 30.0, "err_next_px": 30.0, "offset_windows": 64,
         "closer_prev": 0.1, "closer_next": 0.1, "f1_4px_bn_train": 0.5, "n_pred": 60, "n_windows": 64, "f1_8px": 0.9,
         "ok": False}
_NEXT = {"err_next_px": 1.0, "closer_next": 0.9}
_PREV = {"err_prev_px": 1.0, "closer_prev": 0.9}


@pytest.mark.parametrize(("change", "cause"), [
    ({"f1_4px_ideal": 0.9}, "referencia"),
    (_NEXT, "desfase"),
    (_PREV, "desfase"),
    ({"f1_4px_bn_train": 0.95}, "batchnorm"),
    ({"diagnose": {"f1_4px": 0.97}}, "convergencia"),
    ({"n_pred": 64, "f1_8px": 0.96}, "localización"),
    ({}, "sin explicar"),
    ({"n_pred": 63, "f1_8px": 0.99}, "sin explicar"),
    ({**_PREV, "f1_4px_bn_train": 1.0, "diagnose": {"f1_4px": 1.0}}, "desfase"),
    ({"f1_4px_ideal": 0.5, **_PREV, "n_pred": 64, "f1_8px": 1.0}, "referencia"),
    ({"f1_4px_bn_train": 1.0, "diagnose": {"f1_4px": 1.0}, "n_pred": 64, "f1_8px": 1.0}, "batchnorm"),
    ({"f1_4px_ideal": None, "diagnose": {"error": "RuntimeError"}}, "no medida"),
])
def test_sc_j5_primera_causa_en_orden(change, cause):
    row = {**_BASE, **change}
    before = json.dumps(row, sort_keys=True)
    assert b03.overfit_verdict(row) == cause
    assert json.dumps(row, sort_keys=True) == before and row["ok"] is False  # la causa nunca aprueba


# --- SC-J5b: con el clip de SC-GPU2, predicciones al azar no son `desfase` y las desfasadas sí ----------------------
@pytest.mark.parametrize(("offset", "sigma", "share"), [
    (None, None, 0.0), (0, 3, 0.0), (0, 10, 0.0), (0, 20, 0.0), (0, 40, 0.0),
    (-1, 0, 1.0), (-1, 1, 1.0), (-1, 3, 1.0), (1, 0, 1.0), (1, 1, 1.0), (1, 3, 1.0),
])
def test_sc_j5b_desfase_solo_con_desfase(offset, sigma, share):
    points = st.clip_points(96, seed=3)
    idx = np.arange(1, 65)
    rng = np.random.default_rng([2026, 0 if offset is None else offset + 2, sigma or 0])
    hits = 0
    for _ in range(200):
        if offset is None:
            pred = list(rng.uniform((0.0, 0.0), (1920.0, 1080.0), (len(idx), 2)))
        else:
            pred = list(np.array([points[int(t) + offset] for t in idx]) + rng.normal(0.0, sigma, (len(idx), 2)))
        hits += b03.overfit_verdict(st.offset_errors(pred, points, idx)) == "desfase"
    assert hits / 200 == share


# --- SC-J5c: bordes ------------------------------------------------------------------------------------------------
def _off(now, side="next", err=1.0, closer=1.0, n=64):
    other = {"next": "prev", "prev": "next"}[side]
    return {"err_t_px": now, f"err_{side}_px": err, f"closer_{side}": closer, f"err_{other}_px": 500.0,
            f"closer_{other}": 0.0, "offset_windows": n}


@pytest.mark.parametrize(("row", "cause"), [
    ({"err_prev_px": 435.8189, "err_t_px": 435.8188, "err_next_px": 435.8187, "closer_prev": 0.5,
      "closer_next": 0.5, "offset_windows": 64}, "sin explicar"),
    (_off(100.0, err=8.0), "desfase"), (_off(100.0, err=8.01), "sin explicar"),
    (_off(8.0, err=4.0), "desfase"), (_off(8.0, "prev", err=4.08), "sin explicar"),
    (_off(20.0, closer=0.8), "desfase"), (_off(20.0, closer=0.79), "sin explicar"),
    # cada condición en un vecino distinto: ninguno cumple las tres
    ({"err_t_px": 20.0, "err_prev_px": 1.0, "closer_prev": 0.5, "err_next_px": 15.0, "closer_next": 1.0,
      "offset_windows": 64}, "sin explicar"),
    (_off(20.0, n=7), "sin explicar"), (_off(20.0, n=8), "desfase"),
    ({"measures_error": "RuntimeError: x"}, "no medida"),
    ({"measures_error": "RuntimeError: x", **_off(20.0)}, "desfase"),
    ({"diagnose": {"error": "RuntimeError: x"}}, "no medida"),
])
def test_sc_j5c_bordes(row, cause):
    assert b03.overfit_verdict(row) == cause


def test_offset_errors_guarda_las_ventanas_y_la_fraccion_mas_cercana():
    points = {t: (10.0 * t, 0.0) for t in range(5)}
    del points[3]
    res = st.offset_errors([(10.0, 0.0), None, (30.0, 0.0), (40.0, 0.0)], points, [1, 2, 3, 4])
    assert res["windows"] == [[1, 10.0, 0.0, 10.0, 0.0, 10.0], [2, None, None, None, None, None],
                              [3, 30.0, 0.0, 10.0, None, 10.0], [4, 40.0, 0.0, None, 0.0, None]]
    assert res["offset_windows"] == 1 and res["closer_prev"] == 0.0 and res["closer_next"] == 0.0
    assert st.error_summary(res["windows"]) == {"n_pred": 3, "median_px": 0.0, "p90_px": 0.0}
    assert st.error_summary(st.offset_errors([None], points, [1])["windows"]) == {
        "n_pred": 0, "median_px": None, "p90_px": None}


# --- T-292 · SC-GPU4 v2: el estado final (SC-V6 y SC-V7, sin torch) --------------------------------------------------
_SCALER = {"scale": 1024.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000, "_growth_tracker": 7}
_GROUPS = [{"lr": 1e-3, "betas": [0.9, 0.999], "params": [0, 1]}]


def _tensors():
    return {"m.conv.weight": np.full((2, 3), 0.5, np.float32), "m.bn.num_batches_tracked": np.array([40], np.int64),
            "m.bn.running_var": np.full(3, 0.25, np.float32), "opt.0.exp_avg": np.full((2, 3), 0.125, np.float32),
            "opt.0.step": np.array([40.0], np.float32), "rng.torch": np.arange(8, dtype=np.uint8)}


def _ckpt(tensors=None, **state) -> bytes:
    meta = {"epoch": 4, "step": 40, "param_groups": _GROUPS, "scaler": dict(_SCALER), **state}
    return st.st_io.dump(_tensors() if tensors is None else tensors, {"state": json.dumps(meta)})


def _bump(key, delta):
    t = _tensors()
    t[key] = t[key] + np.asarray(delta, t[key].dtype)
    return t


def _without(key):
    return {k: v for k, v in _tensors().items() if k != key}


def _scaler(**kw):
    return {"scaler": {**_SCALER, **kw}}


@pytest.mark.parametrize(("other", "ok"), [
    ({}, True),
    ({"tensors": _bump("m.conv.weight", 1e-7)}, True),
    ({"tensors": _bump("m.conv.weight", 1e-5)}, False),
    ({"tensors": _bump("m.conv.weight", 0.5)}, False),
    ({"tensors": _bump("m.bn.num_batches_tracked", 1)}, False),
    ({"tensors": _bump("m.bn.running_var", np.nan)}, False),
    ({"tensors": _bump("opt.0.exp_avg", 0.5)}, False),
    ({"tensors": _bump("opt.0.exp_avg", np.inf)}, False),
    ({"param_groups": [{**_GROUPS[0], "lr": 2e-3}]}, False),
    (_scaler(scale=512.0), False),
    (_scaler(_growth_tracker=0), False),
    ({"scaler": None}, False),
    ({"tensors": _without("m.bn.running_var")}, False),
    ({"tensors": _without("opt.0.step")}, False),
    ({"tensors": {**_tensors(), "ema.conv.weight": np.zeros(1, np.float32)}}, False),
    ({"tensors": {**_tensors(), "m.conv.weight": np.full((3, 2), 0.5, np.float32)}}, False),
    ({"tensors": {**_tensors(), "m.conv.weight": np.full((2, 3), 0.5, np.float16)}}, False),
    ({"epoch": 3}, False),
    ({"step": 39}, False),
    ({"tensors": _bump("rng.torch", 1)}, True),  # se apunta y no decide
], ids=["intacto", "1e-7", "1e-5", "parametro", "bn_entero", "bn_nan", "optimizador", "opt_inf", "tasa", "escala",
        "contador", "escalador_nulo", "clave_modelo", "clave_opt", "ema_suelta", "forma", "tipo", "epoca", "paso", "rng"])
def test_sc_v6_compare_checkpoints(other, ok):
    res = st.compare_checkpoints(_ckpt(), _ckpt(**other), need_scaler=True)
    assert res["ok"] is ok, res
    json.dumps(res, allow_nan=False)


def test_sc_v6_medidas_por_componente_y_escalador_nulo():
    res = st.compare_checkpoints(_ckpt(), _ckpt(tensors=_bump("opt.0.exp_avg", 0.5)), need_scaler=True)
    assert res["model"] == {"ok": True, "max_abs_diff": 0.0, "mismatch": [], "n_tensors": 3}
    assert res["optimizer"]["max_abs_diff"] == 0.5 and res["optimizer"]["ok"] is False
    assert res["rng_equal"] is True and res["finite"] is True
    nan = st.compare_checkpoints(_ckpt(), _ckpt(tensors=_bump("m.conv.weight", np.nan)), need_scaler=True)
    assert nan["model"]["max_abs_diff"] is None and nan["finite"] is False
    # NaN en los dos a la vez tampoco pasa
    both = _ckpt(tensors=_bump("m.conv.weight", np.nan))
    assert st.compare_checkpoints(both, both, need_scaler=False)["ok"] is False
    null = _ckpt(scaler=None)  # en CPU no hay escalador; con CUDA, que falte en las dos es fallo
    assert st.compare_checkpoints(null, null, need_scaler=False)["ok"] is True
    assert st.compare_checkpoints(null, null, need_scaler=True)["ok"] is False


def _only(*prefixes):
    return {k: v for k, v in _tensors().items() if k.startswith(prefixes)}


@pytest.mark.parametrize("tensors", [
    _only("m.", "rng."),
    _only("opt.", "rng."),
    _only("rng."),
    {**_only("opt.", "rng."), "ema.conv.weight": np.zeros(1, np.float32)},
], ids=["sin_optimizador", "sin_modelo", "vacio", "solo_ema"])
def test_sc_v6_dos_ckpt_sin_modelo_o_sin_optimizador_no_pasan(tensors):
    same = _ckpt(tensors=tensors)
    assert st.compare_checkpoints(same, same, need_scaler=True)["ok"] is False


def test_sc_v6_publica_cuantos_tensores_compara():
    res = st.compare_checkpoints(_ckpt(), _ckpt(), need_scaler=True)
    assert res["model"]["n_tensors"] == 3 and res["optimizer"]["n_tensors"] == 2


def test_sc_v6_pesos_exportados_vacios_no_pasan(tmp_path):
    for name, weights in (("llenos", {"w": np.ones(2, np.float32)}), ("vacios", {})):
        for run in ("a", "b"):
            d = tmp_path / name / run
            d.mkdir(parents=True)
            (d / bt.CKPT).write_bytes(_ckpt())
            (d / bt.WEIGHTS).write_bytes(st.st_io.dump(weights, {}))
        res = st._compare_runs(tmp_path / name / "a", tmp_path / name / "b", need_scaler=True, epochs=4)
        assert res["weights"]["n_tensors"] == len(weights) and res["ok"] is bool(weights)


_STOP = {"bad": 1, "best_epoch": 3, "best_f1": 0.5, "val_collapse": None, "ema_updates": None}


@pytest.mark.parametrize("change", [
    {"bad": 2}, {"best_epoch": 4}, {"best_f1": 0.5000001}, {"val_collapse": {"epoch": 4}}, {"ema_updates": 40},
], ids=list(_STOP))
def test_sc_v6_la_parada_temprana_y_la_mejor_epoca_deben_coincidir(change):
    base = _ckpt(**_STOP, wall_s=1.0, curves=[{"seconds": 2.0}])
    # los segundos no se comparan
    same = st.compare_checkpoints(base, _ckpt(**_STOP, wall_s=9.0, curves=[{"seconds": 7.0}]), need_scaler=True)
    assert same["ok"] is True and same["progress"]["best_epoch"] == [3, 3], same
    res = st.compare_checkpoints(base, _ckpt(**{**_STOP, **change}), need_scaler=True)
    assert res["ok"] is False and res["progress"]["ok"] is False
    # un campo que sólo está en uno de los dos tampoco pasa
    key = next(iter(change))
    assert st.compare_checkpoints(_ckpt(), _ckpt(**{key: _STOP[key]}), need_scaler=True)["ok"] is False


@pytest.mark.parametrize("loaded", [
    lambda kw: None,  # la reanudación empieza de cero
    lambda kw: bt.CKPT if kw.get("resume") else None,  # el tercer tramo ignora `mid`
], ids=["empieza_de_cero", "ignora_mid"])
def test_sc_v7_sin_cargar_ckpt_y_luego_mid_no_pasa(monkeypatch, tmp_path, loaded):
    _fake_gpu4(monkeypatch, lambda _n: {}, loaded)
    row = st._sc_gpu4_one(SimpleNamespace(type="cpu"), tmp_path, "wasb")
    assert row["compare"]["ok"] is True and row["ok"] is False


@pytest.mark.parametrize(("short", "ok", "repeat_ok"), [
    (("seguido", "cortado"), False, True), (("repeat_b", "repeat_c"), True, False),
], ids=["principales", "repeticiones"])
def test_sc_v7_dos_tiradas_que_no_llegan_a_la_ultima_epoca_no_pasan(monkeypatch, tmp_path, short, ok, repeat_ok):
    _fake_gpu4(monkeypatch, lambda name: {"epoch": 3} if name in short else {})
    row = st._sc_gpu4_one(SimpleNamespace(type="cuda"), tmp_path, "wasb")
    assert row["ok"] is ok and row["repeat"]["ok"] is repeat_ok, row


@pytest.mark.parametrize(("repeats", "want", "shown"), [
    ([None] * 4, None, "null"),
    ([True] * 4, True, "true"),
    ([True, False, True, True], False, "false"),
], ids=["sin_cuda", "bien", "una_varia"])
def test_sc_v7_repeat_ok_en_la_seccion_y_en_la_linea_impresa(monkeypatch, tmp_path, no_gpu, capsys, repeats, want, shown):
    left = list(repeats)

    def fake_one(device, tmp, kind):
        r = left.pop(0)
        return {"ok": True, "max_abs_diff": 0.0, "pt_files": [], "model": kind,
                "repeat": None if r is None else {"ok": r}}

    monkeypatch.setattr(st, "_sc_gpu4_one", fake_one)
    assert st.run(tmp_path / "o", data=tmp_path, only=["SC-GPU4"]) == 0  # ni `ok` ni el código dependen de B–C
    res = _read(tmp_path / "o")["SC-GPU4"]
    assert res["repeat_ok"] is want and res["ok"] is True
    assert f"selftest SC-GPU4: OK (repeat_ok={shown})" in capsys.readouterr().out


@pytest.mark.parametrize(("first", "want"), [(True, None), (False, False)], ids=["bien_a_medias", "falso_se_queda"])
def test_sc_v7_repeat_ok_a_medias_es_nulo_salvo_que_ya_haya_un_falso(monkeypatch, tmp_path, no_gpu, first, want):
    left = [first, True]

    def fake_one(device, tmp, kind):
        if not left:
            raise KeyboardInterrupt  # corte con dos modelos medidos de cuatro
        return {"ok": True, "max_abs_diff": 0.0, "pt_files": [], "model": kind, "repeat": {"ok": left.pop(0)}}

    monkeypatch.setattr(st, "_sc_gpu4_one", fake_one)
    with pytest.raises(KeyboardInterrupt):
        st.run(tmp_path / "o", data=tmp_path, only=["SC-GPU4"])
    res = _read(tmp_path / "o")["SC-GPU4"]
    assert res["complete"] is False and len(res["rows"]) == 2
    assert res["repeat_ok"] is want


def _loaded(kw):
    """Fichero que carga cada llamada de `run_train`: ninguno sin reanudar, `ckpt` en el segundo tramo y `mid` en el
    tercero."""
    return (bt.CKPT if "stop_at" in kw else bt.MID) if kw.get("resume") else None


def _fake_gpu4(monkeypatch, spoil, loaded=_loaded):
    """`run_train` falso: cada tirada escribe su `ckpt` y **los mismos pesos exportados**. `spoil(nombre)` da los cambios
    del `ckpt` de esa tirada."""
    calls: list[str] = []

    def fake_train(spec, *, data, out, **kw):
        calls.append(data.name)
        mdir = bt.model_dir(data, "FM", spec, 0)
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / bt.WEIGHTS).write_bytes(st.st_io.dump({"w": np.ones(2, np.float32)}, {}))
        (mdir / (bt.WEIGHTS + ".card.json")).write_text("{}")
        (mdir / bt.CKPT).write_bytes(_ckpt(**spoil(data.name)))
        epoch = {"seguido": 4, "cortado": 3}.get(data.name, 2)
        (out / "train_status.json").write_text(json.dumps({"mlflow_run_id": None, "epoch_chosen": epoch}))
        return {"status": "partial", "epochs_done": 2, "resumed_from": loaded(kw)}

    monkeypatch.setattr(st, "make_clip", lambda root, *a, **k: (root / "b03" / "cache").mkdir(parents=True, exist_ok=True)
                        or {"gt": None, "check": None, "manifest": None})
    monkeypatch.setattr(bt, "run_train", fake_train)
    monkeypatch.setattr(bt, "read_state", lambda _p: {"epoch": 2, "mid": {"batch_in_epoch": 3}})
    monkeypatch.setattr(st.importlib.util, "find_spec", lambda _n: None)
    return calls


@pytest.mark.parametrize(("change", "ok"), [
    ({}, True),
    ({"tensors": _bump("m.conv.weight", 0.5)}, False),
    ({"tensors": _bump("opt.0.exp_avg", 0.5)}, False),
    (_scaler(scale=512.0), False),
], ids=["intacto", "modelo", "optimizador", "escalador"])
def test_sc_v7_estropear_el_cortado_hace_fallar_aunque_los_pesos_exportados_coincidan(monkeypatch, tmp_path, change, ok):
    calls = _fake_gpu4(monkeypatch, lambda name: change if name == "cortado" else {})
    row = st._sc_gpu4_one(SimpleNamespace(type="cpu"), tmp_path, "wasb")
    assert row["ok"] is ok and row["compare"]["ok"] is ok, row
    assert row["weights_max_abs_diff"] == 0.0
    assert row["max_abs_diff"] == max(row["model_max_abs_diff"], row["optimizer_max_abs_diff"])
    assert row["epoch_chosen"] == {"seguido": 4, "cortado": 3} and row["repeat"] is None
    assert calls == ["seguido", "cortado", "cortado", "cortado"]
    assert row["test_version"] == "SC-GPU4/v2"


def test_sc_v7_con_cuda_dos_tiradas_mas_dicen_cuanto_varia_la_gpu(monkeypatch, tmp_path):
    calls = _fake_gpu4(monkeypatch,
                       lambda name: {"tensors": _bump("m.conv.weight", 0.25)} if name == "repeat_c" else {})
    row = st._sc_gpu4_one(SimpleNamespace(type="cuda"), tmp_path, "wasb")
    assert calls == ["seguido", "cortado", "cortado", "cortado", "repeat_b", "repeat_c"]
    assert row["ok"] is True  # `ok` sólo depende de A frente al cortado
    assert row["repeat"]["model"]["max_abs_diff"] == 0.25 and row["repeat"]["ok"] is False
    assert row["repeat"]["optimizer"]["max_abs_diff"] == 0.0 == row["repeat"]["weights"]["max_abs_diff"]
    assert row["epoch_chosen"] == {"seguido": 4, "cortado": 3, "repeat_b": 2, "repeat_c": 2}


def test_sc_v7_un_nan_deja_la_diferencia_nula_en_la_fila_y_en_el_resumen(monkeypatch, tmp_path, no_gpu):
    _fake_gpu4(monkeypatch, lambda n: {"tensors": _bump("m.conv.weight", np.nan)} if n == "cortado" else {})
    assert st.run(tmp_path / "o", data=tmp_path, only=["SC-GPU4"], kinds=("wasb",)) == 1
    res = _read(tmp_path / "o")["SC-GPU4"]
    assert res["rows"][0]["max_abs_diff"] is None and res["max_abs_diff"] is None and res["ok"] is False
    assert res["test_version"] == "SC-GPU4/v2"


@pytest.mark.parametrize(("kind", "batch", "effective"), [("tracknetv2bg", 2, 4), ("wasb", 4, 4)])
def test_sc_gpu4_el_modelo_con_fondo_acumula_en_los_dos_entrenamientos(monkeypatch, tmp_path, kind, batch, effective):
    calls: list[tuple[int, int]] = []

    def fake_train(spec, *, data, out, batch, effective_batch, resume=False, **kw):
        calls.append((batch, effective_batch))
        mdir = bt.model_dir(data, "FM", spec, 0)
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / bt.WEIGHTS).write_bytes(st.st_io.dump({"w": np.zeros(1, np.float32)}, {}))
        (mdir / (bt.WEIGHTS + ".card.json")).write_text("{}")
        (mdir / bt.CKPT).write_bytes(_ckpt())
        (out / "train_status.json").write_text(json.dumps({"mlflow_run_id": None, "epoch_chosen": 1}))
        return {"status": "partial", "epochs_done": 2, "resumed_from": _loaded({"resume": resume, **kw})}

    monkeypatch.setattr(st, "make_clip", lambda root, *a, **k: (root / "b03" / "cache").mkdir(parents=True)
                        or {"gt": None, "check": None, "manifest": None})
    monkeypatch.setattr(bt, "run_train", fake_train)
    monkeypatch.setattr(bt, "read_state", lambda _p: {"epoch": 2, "mid": {"batch_in_epoch": 3}})
    monkeypatch.setattr(st.importlib.util, "find_spec", lambda _n: None)
    row = st._sc_gpu4_one(SimpleNamespace(type="cpu"), tmp_path, kind)
    assert calls == [(batch, effective)] * 4  # el seguido y los tres tramos del cortado
    assert row["batch"] == batch and row["effective_batch"] == effective and row["ok"] is True
