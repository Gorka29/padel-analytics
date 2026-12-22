"""T-140 · SC-M1 (con y sin pelota), SC-T1 (umbrales), SC-V1 (validación), SC-B1 (IC) y SC-D2 (ventanas)."""

from __future__ import annotations

import numpy as np
import pytest

from padel.bench import b03
from padel.bench.ball import ball_counts
from padel.sim import Camera, simulate_rally


def cam_1080() -> Camera:
    c = Camera.default()
    K = c.K.copy()
    K[:2] *= 1.5
    return Camera(K=K, R=c.R, C=c.C, width=1920, height=1080)


# --- SC-M1 ---------------------------------------------------------------------------------------------------------
def test_sc_m1_seis_casos_a_mano():
    gt = [(100, 100), (100, 100), None, (50, 50), None, None]
    pred = [(103, 100), (150, 100), (5, 5), None, None, (1, 1)]
    usable = np.array([True, True, True, True, True, False])  # el último es «sin etiqueta»
    c = b03.split_counts(gt, pred, 1080, 8.0, usable)
    assert (c["with_ball"]["tp"], c["with_ball"]["fp"], c["with_ball"]["fn"], c["with_ball"]["frames"]) == (1, 1, 2, 3)
    assert (c["no_ball"]["fp"], c["no_ball"]["frames"]) == (1, 2)
    assert c["no_ball"]["fp_per_1000"] == pytest.approx(500.0)
    assert c["no_ball"]["specificity"] == pytest.approx(0.5)
    assert c["no_ball"]["recall"] is None and c["no_ball"]["precision"] == 0.0
    assert (c["all"]["tp"], c["all"]["fp"], c["all"]["fn"], c["all"]["frames"]) == (1, 2, 2, 5)
    assert c["with_ball"]["precision"] == pytest.approx(0.5)
    assert c["with_ball"]["recall"] == pytest.approx(1 / 3)


def test_sc_m1_vacio_limpio_da_precision_nula_y_sin_fotogramas_vacios_fp1000_nulo():
    c = b03.split_counts([None, None], [None, None], 1080, 8.0)
    assert c["no_ball"]["precision"] is None and c["no_ball"]["fp_per_1000"] == 0.0
    c = b03.split_counts([(1, 1)], [(1, 1)], 1080, 8.0)
    assert c["no_ball"]["fp_per_1000"] is None and c["no_ball"]["specificity"] is None


@pytest.mark.parametrize("tol", [4.0, 8.0, 15.0])
def test_sc_m1_veinte_rallies_degradados_suman_exactamente_ball_counts(tol):
    cam = cam_1080()
    rng = np.random.default_rng(7)
    gt, pred = [], []
    for seed in range(20):
        r = simulate_rally(seed, cam=cam, detections=False)
        uv = cam.project(r.ball_xyz)
        for p in uv:
            g = (float(p[0]), float(p[1])) if 0 <= p[0] < 1920 and 0 <= p[1] < 1080 else None
            gt.append(g)
            if g is not None and rng.random() < 0.10:
                pred.append(None)  # hueco
            elif g is not None:
                pred.append((g[0] + rng.normal(0, 1.5), g[1] + rng.normal(0, 1.5)))
            elif rng.random() < 0.05:
                pred.append((float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080))))  # FP
            else:
                pred.append(None)
    c = b03.split_counts(gt, pred, 1080, tol)
    ref = ball_counts(gt, pred, 1080, tol)
    for k in ("tp", "fp", "fn"):
        assert c["with_ball"][k] + c["no_ball"][k] == c["all"][k] == int(getattr(ref, k).sum())
    assert c["with_ball"]["frames"] + c["no_ball"]["frames"] == len(gt) == c["all"]["frames"]
    assert c["no_ball"]["fn"] == 0 and c["no_ball"]["tp"] == 0


# --- SC-T1 ---------------------------------------------------------------------------------------------------------
def _curve(table):
    def ev(t):
        p, r = table[t]
        f1 = None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)
        return {"precision": p, "recall": r, "f1": f1}

    return ev


def test_sc_t1_umbrales_a_mano_con_empates():
    table = {  # umbral → (precisión, recall)
        0.1: (0.60, 0.95),
        0.3: (0.82, 0.90),
        0.5: (0.90, 0.85),
        0.7: (0.96, 0.60),
        0.9: (0.99, 0.30),
    }
    out = b03.choose_thresholds(list(table), _curve(table))
    f1s = {t: 2 * p * r / (p + r) for t, (p, r) in table.items()}
    assert out["f1opt"]["threshold"] == max(f1s, key=f1s.get) == 0.5
    assert out["strict"]["threshold"] == 0.7  # el menor con P ≥ 0,95
    assert out["lax"]["threshold"] == 0.3  # mayor recall con P ≥ 0,80 (0,1 no llega a 0,80)
    assert out["lax"]["recall"] == 0.90

    # empate de F1: gana el umbral más alto; empate de recall en `lax`: también el más alto
    tie = {0.2: (0.8, 0.8), 0.4: (0.8, 0.8), 0.6: (0.5, 0.5)}
    out = b03.choose_thresholds(list(tie), _curve(tie))
    assert out["f1opt"]["threshold"] == 0.4 and out["lax"]["threshold"] == 0.4


def test_sc_t1_sin_umbral_con_precision_pedida_es_no_alcanzable_con_la_mejor_p():
    table = {0.2: (0.50, 0.9), 0.5: (0.70, 0.7), 0.8: (0.78, 0.4)}
    out = b03.choose_thresholds(list(table), _curve(table))
    for k in ("strict", "lax"):
        assert out[k]["threshold"] is None and out[k]["reason"] == "no alcanzable en validación"
        assert out[k]["best_precision"] == 0.78
    assert out["f1opt"]["threshold"] is not None


def test_sc_t1_umbrales_candidatos_son_los_scores_distintos():
    assert b03.threshold_grid([0.5, 0.5004, 0.25, float("nan"), 0.9]) == [0.25, 0.5, 0.9]
    with pytest.raises(ValueError):
        b03.choose_thresholds([], lambda t: {})


# --- SC-V1 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [45934, 53953])
def test_sc_v1_bloques_disjuntos_con_huecos_y_deterministas(n):
    vb = b03.validation_blocks(n)
    assert vb == b03.validation_blocks(n)
    assert len(vb["val"]) == 5 and all(b - a == 1350 for a, b in vb["val"])
    for k, (a, b) in enumerate(vb["val"]):
        assert vb["gaps"][2 * k] == (a - 150, a) and vb["gaps"][2 * k + 1] == (b, b + 150)
        assert abs((a + b) / 2 - (k + 0.5) * n / 5) <= 1
    for (_, b1), (a2, _) in zip(vb["val"], vb["val"][1:]):
        assert a2 - b1 > 2 * 150  # los huecos de dos bloques vecinos no se tocan
    tr, va = b03.split_indices(n)
    assert len(va) == 5 * 1350 and not set(tr) & set(va)
    gap_idx = {i for a, b in vb["gaps"] for i in range(a, b)}
    assert not gap_idx & set(tr) and not gap_idx & set(va)
    assert len(tr) + len(va) + len(gap_idx) == n


def test_sc_v1_un_clip_test_en_train_es_error_antes_de_leer():
    split = {"F": "train", "M": "test"}
    b03.assert_train_clips(split, ["F"])
    with pytest.raises(ValueError, match="test"):
        b03.assert_train_clips(split, ["F", "M"])
    with pytest.raises(ValueError, match="manifiesto"):
        b03.assert_train_clips(split, ["X"])


def test_sc_v1_clip_demasiado_corto_para_los_bloques():
    with pytest.raises(ValueError):
        b03.validation_blocks(3000)


# --- SC-B1 ---------------------------------------------------------------------------------------------------------
def test_sc_b1_ic_contiene_el_puntual_determinista_y_un_bloque_es_none():
    rng = np.random.default_rng(3)
    n = 9000
    tp = (rng.random(n) < 0.7).astype(float)
    vals = np.stack([tp, 1 - tp], 1)

    def rate(s):
        return s[0] / (s[0] + s[1])

    ci = b03.block_ci(vals, rate, block=900)
    assert ci is not None and ci[0] <= tp.mean() <= ci[1] and ci[1] - ci[0] < 0.1
    assert ci == b03.block_ci(vals, rate, block=900)
    assert b03.block_ci(vals[:900], rate, block=900) is None
    assert b03.block_ci(vals[:1], rate, block=900) is None


def test_sc_b1_row_cis_trae_f1_recall_y_fp_por_mil():
    gt = [(10.0, 10.0) if i % 2 == 0 else None for i in range(4500)]
    pred = [(11.0, 10.0) if i % 4 == 0 else ((5.0, 5.0) if i % 10 == 1 else None) for i in range(4500)]
    ci = b03.row_cis(gt, pred, 1080, 8.0)
    for k in ("f1", "recall_with_ball", "fp_per_1000"):
        assert ci[k] is not None and ci[k][0] <= ci[k][1]
    assert ci["recall_with_ball"][0] <= 0.5 <= ci["recall_with_ball"][1]
    assert b03.row_cis(gt[:900], pred[:900], 1080, 8.0)["f1"] is None


# --- SC-D2 ---------------------------------------------------------------------------------------------------------
def test_sc_d2_ventanas_sin_bordes_ni_cortes():
    ok = b03.windows_ok(20, cuts=[7, 14])
    bad = {0, 19, 6, 7, 13, 14}
    assert {i for i in range(20) if not ok[i]} == bad
    assert len(ok) == 20 and ok.dtype == bool
    assert b03.windows_ok(5).tolist() == [False, True, True, True, False]
    assert b03.windows_ok(0).tolist() == []
    # un corte en el borde no rompe nada más
    assert {i for i in range(10) if not b03.windows_ok(10, cuts=[0])[i]} == {0, 9}


def test_sc_d2_los_sin_ventana_cuentan_como_fn_si_hay_pelota():
    n = 20
    ok = b03.windows_ok(n, cuts=[10])
    gt = [(50.0 + i, 50.0) for i in range(n)]
    pred = [g if ok[i] else None for i, g in enumerate(gt)]  # predictor perfecto donde hay ventana
    c = b03.split_counts(gt, pred, 1080, 8.0)
    assert c["with_ball"]["fn"] == int((~ok).sum()) == 4 and c["with_ball"]["tp"] == 16
    assert len(pred) == len(gt)


# --- T-286 · SC-T2 y SC-T3: sin predicciones el umbral sale null, no 0,95 -------------------------------------------------
def test_sc_t2_sin_predicciones_en_ningun_umbral_el_umbral_es_null():
    from padel.detection.ball_predict import VAL_GRID

    def ev(_t):
        return {"precision": None, "recall": 0.0, "f1": 0.0}

    out = b03.choose_thresholds(list(VAL_GRID), ev)
    f = out["f1opt"]
    assert f["threshold"] is None and f["reason"] == "ninguna predicción con ningún umbral"
    assert f["f1"] == 0.0 and f["recall"] == 0.0 and f["precision"] is None
    assert out["strict"]["threshold"] is None and out["lax"]["threshold"] is None


def test_sc_t2_best_f1_de_un_rally_de_padel_sim_sin_candidatos():
    from helpers.ball_render import ball_uv_series, scaled_camera

    from padel.bench import b03_result
    from padel.detection.ball_predict import best_f1

    cam = scaled_camera(1920, 1080)
    truth = ball_uv_series(cam, simulate_rally(0, fps=60.0, cam=cam, detections=False).ball_xyz)
    n = len(truth)
    assert any(p is not None for p in truth)
    split = b03_result.Split(gt=[None if p is None else (float(p[0]), float(p[1])) for p in truth],
                             usable=np.ones(n, bool), cands={f: [] for f in range(n)}, segments=[(0, n)], height=1080)
    res = best_f1(split)
    assert res["threshold"] is None and res["f1"] == 0.0 and res["precision"] is None  # antes: 0,95


def test_sc_t3_f1_cero_con_predicciones_gana_el_umbral_mas_alto_con_predicciones():
    def ev(t):
        if t <= 0.3:  # predicciones, todas fuera de τ
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        return {"precision": None, "recall": 0.0, "f1": 0.0}

    grid = [0.1, 0.2, 0.3, 0.35, 0.5, 0.95]
    f = b03.choose_thresholds(grid, ev)["f1opt"]
    assert f["threshold"] == 0.3 and f["precision"] == 0.0
