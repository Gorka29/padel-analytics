"""T-141 SC9–SC11: protocolo de validación cruzada por grupos sin fugas, determinismo, IC por rally y veredicto."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from audio_synth import TOL_S, synth_cache

from padel.audio.hits import ClipCache
from padel.audio.onsets import detect_onsets
from padel.audio.protocol import (
    LotoResult,
    RallyData,
    loto_baseline,
    loto_method,
    reference_center,
    summarize,
    to_json,
    verdict,
)
from padel.bench.stats import bootstrap_ci, f1_from_counts, group_sums
from padel.bench.windows import match_windows

GROUPS = {"gA": (1, 2), "gB": (4, 5), "gC": (6, 7), "gD": (9, 10)}


def _rallies(groups=GROUPS):
    out = []
    for g, seeds in groups.items():
        for s in seeds:
            c, w, _ = synth_cache(s, True)
            out.append(RallyData(rally_id=f"{g}-s{s}", group=g, windows=w, cache=c))
    return out


@pytest.fixture(scope="module")
def base_runs():
    rallies = _rallies()
    return rallies, loto_baseline(rallies, TOL_S), loto_method(rallies, TOL_S)


def test_sc9_cada_pliegue_entrena_con_exactamente_los_otros_grupos(base_runs):
    _, base, meth = base_runs
    for res in (base, meth):
        assert set(res.folds) == set(GROUPS)
        for g, f in res.folds.items():
            assert f["train_groups"] == sorted(set(GROUPS) - {g})
    assert set(meth.models) == set(GROUPS)


def test_sc9_sin_fugas_cambiar_audio_y_ventanas_del_grupo_de_test_no_toca_su_pliegue(base_runs):
    _, base, meth = base_runs
    other = _rallies({"gA": (13, 14), "gB": GROUPS["gB"], "gC": GROUPS["gC"], "gD": GROUPS["gD"]})
    base2, meth2 = loto_baseline(other, TOL_S), loto_method(other, TOL_S)
    # el pliegue que predice gA (entrenado sin gA) es idéntico aunque gA sea otro: parámetros y modelo
    assert base2.folds["gA"] == base.folds["gA"]
    assert {k: v for k, v in meth2.folds["gA"].items()} == meth.folds["gA"]
    assert json.dumps(meth2.models["gA"].to_dict()) == json.dumps(meth.models["gA"].to_dict())
    # control positivo: los pliegues de los demás sí ven gA y cambian
    assert json.dumps(meth2.models["gB"].to_dict()) != json.dumps(meth.models["gB"].to_dict())


def test_cada_rally_se_predice_con_los_parametros_de_su_pliegue(base_runs):
    rallies, base, _ = base_runs
    for r in rallies:
        f = base.folds[r.group]
        det = detect_onsets(r.cache.peak_t, r.cache.peak_z, f["delta"], f["r_s"])
        assert base.dets[r.rally_id].tolist() == det.tolist()
        assert base.counts[r.rally_id] == match_windows(r.windows, det, TOL_S).counts


def test_el_metodo_supera_a_la_linea_base_en_sintetico_con_senuelos(base_runs):
    rallies, base, meth = base_runs
    f1 = {k: summarize(rallies, v, n_boot=50)["total"]["f1"] for k, v in (("b", base), ("m", meth))}
    assert f1["m"] > f1["b"] + 0.1, f1
    assert f1["m"] >= 0.9, f1


def test_sc10_misma_entrada_mismos_bytes_e_ic_igual_al_bootstrap_de_los_contadores(base_runs):
    rallies, _, meth = base_runs
    again = loto_method(rallies, TOL_S)
    assert to_json(summarize(rallies, meth, n_boot=200)) == to_json(summarize(rallies, again, n_boot=200))
    s = summarize(rallies, meth, n_boot=200)
    ids = [r.rally_id for r in rallies]
    counts = np.array([meth.counts[i] for i in ids], dtype=float)
    _, sums = group_sums(counts, ids)  # bloque = rally
    ci = bootstrap_ci(sums, f1_from_counts, n_boot=200, seed=0)
    assert s["total"]["f1_ci95"] == [round(ci[0], 4), round(ci[1], 4)]
    assert s["total"]["n_rallies"] == len(rallies)
    assert sum(g["n_hits"] for g in s["per_group"].values()) == s["total"]["n_hits"]
    assert set(s["per_group"]) == set(GROUPS)


def test_ic_remuestrea_rallies_no_golpes():
    """Un grupo de 2 rallies tiene IC (2 bloques); un grupo de 1 rally no (None, no un intervalo inventado)."""
    c, w, _ = synth_cache(1, True)
    rallies = [RallyData(f"r{i}", "G" if i < 2 else "H", w, c) for i in range(3)]
    res = LotoResult("x", {r.rally_id: np.zeros(0) for r in rallies},
                     {"r0": (3, 1, 1), "r1": (4, 0, 2), "r2": (5, 1, 0)}, {})
    s = summarize(rallies, res, n_boot=100)
    assert s["per_group"]["G"]["f1_ci95"] is not None
    assert s["per_group"]["H"]["f1_ci95"] is None
    assert (s["per_group"]["G"]["tp"], s["per_group"]["G"]["fp"], s["per_group"]["G"]["fn"]) == (7, 1, 3)


def test_zona_evaluada_descarta_detecciones_fuera_igual_para_los_dos_metodos(base_runs):
    rallies, _, _ = base_runs
    r0 = rallies[0]
    cut = r0.windows[2][0] - 0.2  # sólo se evalúa lo que cae antes del tercer golpe
    zoned = [replace(r, zone=(0.0, cut)) if r is r0 else r for r in rallies]
    for fn in (loto_baseline, loto_method):
        res = fn(zoned, TOL_S)
        assert (res.dets[r0.rally_id] <= cut).all()


def test_referencia_centro_mas_menos_50ms():
    c = ClipCache(48000, 0.0, 0.0025, 3.0, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 15)))
    r = RallyData("r", "g", ((1.0, 1.2),), c)
    # centro 1,1: 1,14 está a 40 ms (TP); 1,17 a 70 ms del centro pero dentro de la ventana (FP para la referencia)
    assert reference_center([r], {"r": np.array([1.14])})["r"] == (1, 0, 0)
    assert reference_center([r], {"r": np.array([1.17])})["r"] == (0, 1, 1)
    assert match_windows(r.windows, [1.17], 0.05).counts == (1, 0, 0)


@pytest.mark.parametrize(
    "f1, lo, groups, expected",
    [
        (0.85, 0.80, [0.70, 0.9], "viable"),
        (0.8499, 0.80, [0.70, 0.9], "no viable aún"),
        (0.85, 0.7999, [0.70, 0.9], "no viable aún"),
        (0.85, 0.80, [0.6999, 0.9], "no viable aún"),
        (0.95, None, [0.9], "no viable aún"),
        (0.95, 0.9, [0.9, float("nan")], "no viable aún"),
        (0.95, 0.9, [], "no viable aún"),
    ],
)
def test_sc11_veredicto_en_la_frontera(f1, lo, groups, expected):
    assert verdict(f1, lo, groups) == expected


def _result_with_counts(per_rally):
    """RallyData/LotoResult con contadores fijos: 2 torneos, rallies idénticos salvo el último."""
    c, w, _ = synth_cache(1, True)
    rallies = [RallyData(f"r{i}", "G" if i % 2 == 0 else "H", w, c) for i in range(len(per_rally))]
    res = LotoResult("m", {r.rally_id: np.zeros(0) for r in rallies},
                     {r.rally_id: tuple(k) for r, k in zip(rallies, per_rally, strict=True)}, {})
    return rallies, res


def test_veredicto_con_valores_sin_redondear_en_la_frontera():
    from padel.audio.protocol import verdict_from_result

    # 20 rallies: TP 17000, FP+FN 6001 -> F1 = 0,849979 (se redondea a 0,8500 pero NO alcanza 0,85)
    rows = [(850, 150, 150)] * 19 + [(850, 150, 151)]
    rallies, res = _result_with_counts(rows)
    s = summarize(rallies, res, n_boot=50)
    assert s["total"]["f1"] == 0.85  # el redondeo a 4 decimales lo deja en la frontera
    assert verdict(s["total"]["f1"], 0.84, [0.85, 0.85]) == "viable"  # el bug: con el valor redondeado pasa
    out = verdict_from_result(rallies, res, n_boot=50)
    assert out["f1"] < 0.85 and out["label"] == "no viable aún"
    # 6000 exactos: F1 = 0,85 y sí es viable
    rallies, res = _result_with_counts([(850, 150, 150)] * 20)
    assert verdict_from_result(rallies, res, n_boot=50)["label"] == "viable"
