"""T-140 · SC-GPU1–SC-GPU4: modelos de mapa de calor, sobreajuste, exportación y reanudación (`pytest -m gpu`).

El runner de `pc3080` no lleva `pytest` (sólo ejecuta `padel bench|detect …`): los mismos escenarios corren allí con
`padel bench b03 selftest` (`padel.detection.ball_selftest`), que es lo que llaman estos tests.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def device():
    import cv2  # noqa: F401  (falla alto si falta el extra `gpu`)
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_sc_gpu1_formas_y_parametros(device):
    from padel.detection import ball_selftest as st

    r = st.sc_gpu1(device)
    assert r["ok"], r
    wasb = [x["params"] for x in r["rows"] if x["model"] == "wasb"]
    assert all(1.35e6 <= p <= 1.65e6 for p in wasb)


def test_sc_gpu3_exportacion_st_io_load_weights_forward(device, tmp_path):
    from padel.detection import ball_selftest as st

    r = st.sc_gpu3(device, tmp_path)
    assert r["ok"], r
    assert all(x["max_abs_diff"] <= 1e-6 and x["usage"] == "research_only" for x in r["rows"])


def test_sc_gpu2_sobreajuste_a_64_ventanas(device, tmp_path):
    from padel.detection import ball_selftest as st

    r = st.sc_gpu2(device, tmp_path)
    assert r["ok"], r


def test_yolo_etiqueta_y_decodificacion_son_inversas(device, tmp_path):
    """La caja que `TrainSet` da a YOLO, puesta como predicción, se decodifica al centro de la GT (< 0,05 px de 1080p),
    con y sin volteo: convención de píxel única (centro del píxel `(j, i)` en `(j, i)`)."""
    import numpy as np
    import torch

    from padel.detection import ball_predict as bp
    from padel.detection import ball_selftest as st
    from padel.detection import ball_train as bt
    from padel.detection.ball_models import SPECS

    spec = SPECS["yolo11s@1280"]
    clip = st.make_clip(tmp_path, "Yo_1", n=40, seed=1)
    cache = bp.Cache.load(tmp_path, "Yo_1")
    gt = clip["gt_obj"]
    t = next(f for f in range(2, 38) if f in gt.points)
    ds = bt.TrainSet(str(cache.dir), cache.index, [t], spec, gt.points, gt.sizes, seed=0, epoch=0, augment=False)
    _, lab = ds[0]
    cx, cy, w, h = (float(v) for v in lab[0])
    W, H = spec.width, spec.height
    pred = torch.zeros(1, 5, 1)  # (B, 4 + nc, anchors): xywh en píxeles de entrada y confianza
    pred[0, :, 0] = torch.tensor([cx * W, cy * H, w * W, h * H, 0.9])
    got = bp.decode_output(spec, pred, bp.original_box(spec))[0][0]
    assert np.hypot(got[0] - gt.points[t][0], got[1] - gt.points[t][1]) < 0.05
    assert got[2] == pytest.approx(0.9, abs=1e-3)


def test_sc_gpu4_corte_y_reanudacion_igual_que_seguido(device, tmp_path):
    from padel.detection import ball_selftest as st

    r = st.sc_gpu4(device, tmp_path)
    assert r["ok"], r
    assert r["max_abs_diff"] <= 1e-6 and r["pt_files"] == []
