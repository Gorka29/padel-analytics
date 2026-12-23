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


_BASE = {"f1_4px_ideal": 1.0, "err_t_px": 2.0, "err_prev_px": 9.0, "err_next_px": 9.0, "f1_4px_bn_train": 0.5,
         "n_pred": 60, "n_windows": 64, "f1_8px": 0.9, "ok": False}


@pytest.mark.parametrize(("change", "cause"), [
    ({"f1_4px_ideal": 0.9}, "referencia"),
    ({"err_next_px": 1.0}, "desfase"),
    ({"err_prev_px": 1.0}, "desfase"),
    ({"f1_4px_bn_train": 0.95}, "batchnorm"),
    ({"diagnose": {"f1_4px": 0.97}}, "convergencia"),
    ({"n_pred": 64, "f1_8px": 0.96}, "localización"),
    ({}, "sin explicar"),
    ({"n_pred": 63, "f1_8px": 0.99}, "sin explicar"),
    ({"err_prev_px": 1.0, "f1_4px_bn_train": 1.0, "diagnose": {"f1_4px": 1.0}}, "desfase"),
    ({"f1_4px_ideal": 0.5, "err_prev_px": 1.0, "n_pred": 64, "f1_8px": 1.0}, "referencia"),
    ({"f1_4px_bn_train": 1.0, "diagnose": {"f1_4px": 1.0}, "n_pred": 64, "f1_8px": 1.0}, "batchnorm"),
    ({"f1_4px_ideal": None, "diagnose": {"error": "RuntimeError"}}, "sin explicar"),
])
def test_sc_j5_primera_causa_en_orden(change, cause):
    row = {**_BASE, **change}
    before = json.dumps(row, sort_keys=True)
    assert b03.overfit_verdict(row) == cause
    assert json.dumps(row, sort_keys=True) == before and row["ok"] is False  # la causa nunca aprueba
