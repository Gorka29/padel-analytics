"""T-141 SC5/SC6: línea base de onsets (flujo espectral sin entrenamiento) sobre audio sintético; y piezas sueltas."""

from __future__ import annotations

import numpy as np
import pytest
from audio_synth import TOL_S, synth_cache

from padel.audio.onsets import (
    analyze,
    baseline_combos,
    baseline_counts,
    choose_best,
    detect_onsets,
    local_maxima,
    suppress,
)
from padel.bench.ball import prf
from padel.bench.windows import match_windows

TRAIN = tuple(range(1, 11))
TEST = tuple(range(11, 21))


def _fit(seeds, decoys):
    combos = baseline_combos()
    tot = sum(baseline_counts(c.peak_t, c.peak_z, w, TOL_S, combos)
              for c, w, _ in (synth_cache(s, decoys) for s in seeds))
    return combos[choose_best(tot)]


def _f1(seeds, params, decoys):
    d, r = params
    tp = fp = fn = 0
    for s in seeds:
        c, w, _ = synth_cache(s, decoys)
        m = match_windows(w, detect_onsets(c.peak_t, c.peak_z, d, r), TOL_S)
        tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
    return prf(tp, fp, fn)["f1"], tp + fn


def test_sc5_linea_base_sin_senuelos_f1_alto():
    params = _fit(TRAIN, decoys=False)
    f1, n_hits = _f1(TEST, params, decoys=False)
    assert n_hits >= 60
    assert f1 >= 0.95, (params, f1)


def test_sc6_los_senuelos_muerden_a_la_linea_base():
    params = _fit(TRAIN, decoys=True)
    f1, _ = _f1(TEST, params, decoys=True)
    assert f1 <= 0.85, (params, f1)


def test_supresion_deja_el_de_mayor_z_y_el_primero_en_empate():
    t = np.array([0.00, 0.05, 0.10, 0.30, 0.34])
    z = np.array([3.0, 5.0, 4.0, 2.0, 2.0])
    # r = 0,12: 0,05 (5) suprime a 0,00 y 0,10; 0,30 y 0,34 empatan: queda el primero
    assert suppress(t, z, 0.12).tolist() == [1, 3]
    assert suppress(t, z, 0.03).tolist() == [0, 1, 2, 3, 4]
    assert suppress(np.zeros(0), np.zeros(0), 0.1).size == 0


def test_maximos_locales_con_meseta():
    z = np.array([0.0, 1.0, 3.0, 3.0, 1.0, 5.0, 0.5, 0.0])
    assert local_maxima(z, 1.0).tolist() == [2, 5]
    assert local_maxima(z, 4.0).tolist() == [5]


def test_clip_en_silencio_sin_nan_ni_detecciones():
    fe = analyze(np.zeros(48000, dtype=np.float32), 48000, 0.0)
    assert np.isfinite(fe.z).all() and np.isfinite(fe.z_hi).all()
    assert local_maxima(fe.z, 1.0).size == 0


def test_instante_en_tiempo_de_video_con_t0():
    rng = np.random.default_rng(0)
    x = 0.01 * rng.standard_normal(48000).astype(np.float32)
    x[24000:24050] += 0.5 * rng.standard_normal(50).astype(np.float32)
    a, b = analyze(x, 48000, 0.0), analyze(x, 48000, 1.25)
    ia, ib = local_maxima(a.z, 5.0), local_maxima(b.z, 5.0)
    assert ia.tolist() == ib.tolist() and ia.size >= 1
    assert abs(float(a.frame_time(ia[0])) - 0.5) < 0.012
    assert float(b.frame_time(ib[0])) == pytest.approx(float(a.frame_time(ia[0])) + 1.25)


def test_rejilla_y_desempate_menor_r_luego_mayor_delta():
    combos = baseline_combos()
    assert len(combos) == 120
    assert combos[0][1] == 0.08 and combos[0][0] > combos[1][0]
    same = np.tile(np.array([[5, 1, 1]]), (120, 1))
    assert choose_best(same) == 0
    best = same.copy()
    best[7] = [6, 1, 0]
    assert choose_best(best) == 7
