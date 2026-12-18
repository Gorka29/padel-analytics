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


def test_sc_gpu4_corte_y_reanudacion_igual_que_seguido(device, tmp_path):
    from padel.detection import ball_selftest as st

    r = st.sc_gpu4(device, tmp_path)
    assert r["ok"], r
    assert r["max_abs_diff"] <= 1e-6 and r["pt_files"] == []
