"""T-292: SC-GPU2 v2 (clip sin saltos). SC-V1 a SC-V4 y la parte sin torch de SC-V5: la verdad es la del clip sintético
de la autoprueba."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from padel.bench import b03
from padel.detection import ball_predict as bp
from padel.detection import ball_selftest as st
from padel.detection import ball_train as bt
from padel.detection.ball_models import SPECS

HEATMAPS = ["wasb@288x512", "tracknetv2@288x512", "tracknetv2bg@288x512", "wasb@576x1024"]


def test_sc_v1_el_clip_v1_mezcla_tramos_en_seis_ventanas():
    ball, blob = st.scene_points(96, 3, "v1")
    assert st.mixed_windows(ball, blob, st.OVERFIT_WINDOWS) == [29, 30, 49, 50, 59, 60]
    assert st.mixed_windows(ball, None, st.OVERFIT_WINDOWS) == [29, 30, 59, 60]


def test_sc_v1_una_ventana_sin_pelota_tambien_mezcla():
    ball, blob = st.scene_points(96, 3, "v2")
    del ball[10]
    assert st.mixed_windows(ball, blob, st.OVERFIT_WINDOWS) == [9, 10, 11]


def test_sc_v2_el_clip_v2_no_mezcla_y_cuenta_64_ventanas():
    ball, blob = st.scene_points(96, 3, "v2")
    assert st.mixed_windows(ball, blob, st.OVERFIT_WINDOWS) == []
    idx = st.overfit_windows()
    assert len(idx) >= 60 and list(idx) == list(range(1, 65))
    with pytest.raises(ValueError, match=r"29, 30, 49, 50, 59, 60"):
        st.overfit_windows("v1")


def test_sc_v3_pasos_distancia_a_la_mancha_y_pelota_siempre_visible():
    ball, blob = st.scene_points(96, 3, "v2")
    assert sorted(ball) == sorted(blob) == list(range(96))
    b = np.array([ball[i] for i in range(66)])
    m = np.array([blob[i] for i in range(66)])
    step = np.hypot(*np.diff(b, axis=0).T)
    assert step.min() >= 8.0 and step.max() <= 60.0
    assert np.hypot(*(b - m).T).min() >= 100.0


@pytest.mark.parametrize("name", HEATMAPS)
def test_sc_v3_el_mapa_ideal_llega_a_1(name):
    assert st.ideal_f1(SPECS[name], st.clip_points(96, 3, path="v2"), st.overfit_windows()) == 1.0


@pytest.mark.parametrize("offset", [-1, 1])
def test_sc_v3_una_prediccion_desfasada_un_fotograma_no_aprueba_y_se_delata(offset):
    points = st.clip_points(96, 3, path="v2")
    idx = st.overfit_windows()
    pred = [points[int(t) + offset] for t in idx]
    assert st._f1(points, idx, pred, 4.0) == 0.0
    assert b03.overfit_verdict({"f1_4px_ideal": 1.0, **st.offset_errors(pred, points, idx)}) == "desfase"


def test_sc_v4_formula_v2_y_v1_intacto_sin_path():
    v2 = st.clip_points(96, 3, path="v2")
    want = {0: (200, 380), 16: (344, 220), 31: (479, 360.625), 32: (488, 380), 95: (1055, 360.625)}
    for i, (x, y) in want.items():
        assert v2[i] == pytest.approx((x * 1.5, y * 1.5), abs=1e-9)
    v1 = st.clip_points(96, 3)
    assert len(v1) == 96 and v1 == st.clip_points(96, 3, path="v1")
    old = {0: (347.05006317966473, 732.6882112114544), 16: (465.894150749197, 524.9355358250095),
           29: (562.4549718994421, 732.6882112114544), 30: (585.8856359366271, 534.8267533896005),
           59: (805.2559975768426, 534.8267533896005), 95: (424.8402240526079, 728.1139112258247)}
    for i, p in old.items():
        assert v1[i] == pytest.approx(p, abs=1e-9)
    with pytest.raises(ValueError, match="path"):
        st.clip_points(4, 3, path="v3")


def test_sc_v4_el_dibujo_sale_de_la_misma_fuente_que_la_verdad(tmp_path):
    cv2 = pytest.importorskip("cv2")
    st.make_clip(tmp_path, "Ov_2", n=33, seed=3, path="v2")
    ball, blob = st.scene_points(33, 3, "v2")
    img = cv2.imread(str(tmp_path / "b03" / "cache" / "Ov_2" / "frames" / "000016.jpg"), cv2.IMREAD_GRAYSCALE)
    bg = cv2.imread(str(tmp_path / "b03" / "cache" / "Ov_2" / "bg.png"), cv2.IMREAD_GRAYSCALE)
    (u, v), (mu, mv) = ((round(c / st.K) for c in p) for p in (ball[16], blob[16]))
    assert img[v, u] > 220
    assert float(img[mv, mu]) < 0.7 * float(bg[mv, mu])


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(bp, "pick_device", lambda want=None: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(bt, "git_commit", lambda: "c0ffee")


def test_sc_v5_la_seccion_lleva_la_version_a_medias_y_con_una_fila_en_error(monkeypatch, tmp_path, no_gpu):
    out = tmp_path / "out"

    def fake_row(device, tmp, name, *a):
        if name == next(iter(SPECS)):
            raise RuntimeError("sin memoria")
        raise KeyboardInterrupt

    monkeypatch.setattr(st, "_overfit_row", fake_row)
    with pytest.raises(KeyboardInterrupt):
        st.run(out, data=tmp_path, only=["SC-GPU2"])
    res = json.loads((out / "selftest.json").read_text(encoding="utf-8"))["SC-GPU2"]
    assert res["complete"] is False and res["rows"][0]["ok"] is False
    assert res["test_version"] == "SC-GPU2/v2"
    monkeypatch.setattr(st, "_overfit_row", lambda device, tmp, name, *a: {"model": name, "ok": True})
    assert st.run(out, data=tmp_path, only=["SC-GPU2"]) == 0
    assert json.loads((out / "selftest.json").read_text(encoding="utf-8"))["SC-GPU2"]["test_version"] == "SC-GPU2/v2"
