"""T-141 SC7 (gate (b)) y SC8: método de dos etapas sobre audio sintético y regresión logística."""

from __future__ import annotations

import json

import numpy as np
from audio_synth import TOL_S, synth_cache

from padel.audio.hits import (
    FEATURE_NAMES,
    N_FEATURES,
    LogisticModel,
    detect_hits,
    label_candidates,
    rtau_combos,
    rtau_counts,
)
from padel.audio.onsets import choose_best
from padel.bench.ball import prf
from padel.bench.windows import match_windows

TRAIN = tuple(range(1, 21))
TEST = tuple(range(21, 48))


def _train(seeds):
    xs, ys, parts = [], [], []
    for s in seeds:
        c, w, _ = synth_cache(s, True)
        xs.append(c.feats)
        ys.append(label_candidates(c.cand_t, w, TOL_S))
        parts.append((c, w))
    model = LogisticModel.fit(np.vstack(xs), np.concatenate(ys))
    tot = sum(rtau_counts(c.cand_t, model.predict_proba(c.feats), w, TOL_S) for c, w in parts)
    return model, rtau_combos()[choose_best(tot)]


def test_sc7_gate_metodo_con_senuelos_f1_a_20ms():
    model, (r, tau) = _train(TRAIN)
    tp = fp = fn = 0
    for s in TEST:
        c, w, _ = synth_cache(s, True)
        m = match_windows(w, detect_hits(c, model, r, tau), TOL_S)
        tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
    assert tp + fn >= 150
    f1 = prf(tp, fp, fn)["f1"]
    assert f1 >= 0.95, (r, tau, tp, fp, fn, f1)


def test_los_rasgos_separan_golpe_de_senuelo_y_no_hay_nan_en_el_modelo():
    c, w, _ = synth_cache(10, True)
    assert c.feats.shape == (len(c.cand_t), N_FEATURES) == (len(c.cand_t), len(FEATURE_NAMES))
    y = label_candidates(c.cand_t, w, TOL_S)
    assert 0 < y.sum() < len(y)
    f = dict(zip(FEATURE_NAMES, c.feats.T, strict=True))
    # los golpes llevan mucha más energía por encima de 2 kHz que el conjunto de los no golpes
    hi = f["frac_2_4k"] + f["frac_4_8k"] + f["frac_8_16k"]
    assert np.nanmedian(hi[y == 1]) > np.nanmedian(hi[y == 0]) + 0.2
    model = LogisticModel.fit(c.feats, y)
    assert model.n_filled == int((~np.isfinite(c.feats)).sum()) > 0  # los NaN de borde se cuentan
    assert np.isfinite(model.predict_proba(c.feats)).all()


def test_etiquetas_ventana_ampliada_varios_candidatos_son_positivos():
    t = np.array([0.9, 1.0, 1.04, 1.06, 2.0])
    y = label_candidates(t, [(1.0, 1.0)], 0.05)
    assert y.tolist() == [0, 1, 1, 0, 0]  # 1,06 a 60 ms queda fuera; 1,04 y 1,0 son positivos a la vez
    assert label_candidates(t, [], 0.05).sum() == 0


def test_rtau_counts_coincide_con_el_calculo_directo():
    c, w, _ = synth_cache(10, True)
    model, _ = _train(TRAIN[:6])
    p = model.predict_proba(c.feats)
    got = rtau_counts(c.cand_t, p, w, TOL_S)
    combos = rtau_combos()
    for i in (0, 30, 91, 150, 200, 272):
        r, tau = combos[i]
        from padel.audio.hits import select_hits

        assert got[i].tolist() == list(match_windows(w, select_hits(c.cand_t, p, r, tau), TOL_S).counts)
    inside = rtau_counts(c.cand_t, p, w, TOL_S, zone=(0.0, 1e9))
    assert (inside == got).all()
    empty = rtau_counts(c.cand_t, p, w, TOL_S, zone=(1e8, 1e9))
    assert (empty[:, 0] == 0).all() and (empty[:, 1] == 0).all() and (empty[:, 2] == len(w)).all()


# ---------------------------------------------------------------------------------------------------------------
# SC8: LogisticModel


def _penalized_grad(model: LogisticModel, X, y):
    Xs, _ = model.transform(X)
    p = 1 / (1 + np.exp(-(Xs @ model.coef + model.bias)))
    g_w = Xs.T @ (p - y) + model.lam * model.coef
    g_b = np.sum(p - y)
    return np.concatenate([[g_b], g_w])


def test_sc8_logistica_alcanza_el_optimo_l2_y_ida_y_vuelta_bit_a_bit():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(3000, 6)) * np.array([1, 5, 0.2, 1, 30, 1]) + np.array([0, 3, -1, 0, 100, 2])
    w_true = np.array([1.5, -0.8, 0.5, 0.0, 1.0, -2.0])
    z = ((X - X.mean(0)) / X.std(0)) @ w_true - 1.0
    y = (rng.random(3000) < 1 / (1 + np.exp(-z))).astype(float)  # etiquetas con ruido
    model = LogisticModel.fit(X, y, lam=1.0)
    assert np.linalg.norm(_penalized_grad(model, X, y)) < 1e-6
    # recupera el signo de los pesos verdaderos con datos suficientes
    assert np.sign(model.coef[[0, 1, 2, 4, 5]]).tolist() == [1, -1, 1, 1, -1]
    back = LogisticModel.from_dict(json.loads(json.dumps(model.to_dict())))
    assert back.predict_proba(X).tobytes() == model.predict_proba(X).tobytes()
    assert model.to_dict()["usage"] == "research_only"


def test_logistica_columna_constante_y_nan_se_rellenan_con_la_media():
    X = np.array([[1.0, 5.0], [2.0, np.nan], [3.0, 5.0], [4.0, 5.0], [np.nan, 5.0], [6.0, 5.0]])
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    model = LogisticModel.fit(X, y)
    assert model.n_filled == 2 and np.isfinite(model.coef).all()
    p = model.predict_proba(X)
    assert np.isfinite(p).all() and p[-1] > p[0]
    assert np.isfinite(model.predict_proba(np.array([[np.inf, np.nan]]))).all()
