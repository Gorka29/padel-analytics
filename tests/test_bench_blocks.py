"""T-132: bootstrap por bloques de las métricas de tracking (SC15-SC17)."""

from __future__ import annotations

import numpy as np
import pytest

from padel.bench import tracking


def make_sequence(n: int, seed: int = 3, n_gt: int = 4, n_fp_ids: int = 9):
    """GT de 4 jugadores y predicciones con fallos, ids rotos a mitad de camino, falsos positivos y ruido."""
    rng = np.random.default_rng(seed)
    gt_xy = np.stack([np.c_[2 + 6 * g / n_gt + np.sin(np.arange(n) / (40 + 7 * g)),
                            3 + 4 * g + np.cos(np.arange(n) / (55 + 5 * g))] for g in range(n_gt)], axis=1)
    frames = []
    for k in range(n):
        ids, xy = [], []
        for g in range(n_gt):
            if rng.random() < 0.08:
                continue
            pid = 100 * g + (k // 700)  # el id se rompe cada 700 f -> IDSW e IDF1 < 1
            if rng.random() < 0.01:
                pid += 50  # cambio puntual
            ids.append(pid)
            xy.append(gt_xy[k, g] + rng.normal(0, 0.12, 2))
        if rng.random() < 0.3:
            ids.append(1000 + int(rng.integers(0, n_fp_ids)))
            xy.append(rng.uniform(0, 10, 2) * [1, 2])
        frames.append((list(range(n_gt)), gt_xy[k], ids, np.array(xy).reshape(-1, 2)))
    return tracking.from_points(frames)


@pytest.fixture(scope="module")
def seq():
    return make_sequence(3000)


def test_sc15_partes_con_pesos_1_igualan_tracking_metrics(seq):
    blocks = tracking.block_ids(np.arange(len(seq)))
    parts = tracking.block_parts(seq, blocks)
    got = tracking.resample_metrics(parts)
    ref = tracking.tracking_metrics(seq)
    for k in ("IDF1", "HOTA", "IDSW", "MOTA"):
        assert got[k] == pytest.approx(ref[k], abs=1e-9), k
    assert ref["IDF1"] < 0.98 and ref["IDSW"] > 3  # la secuencia sí tiene qué medir


@pytest.mark.parametrize("n", [1, 7, 900, 1500])
def test_sc15_secuencias_pequenas_y_vacias(n):
    s = make_sequence(n, seed=n)
    parts = tracking.block_parts(s, tracking.block_ids(np.arange(n)))
    got, ref = tracking.resample_metrics(parts), tracking.tracking_metrics(s)
    for k in ("IDF1", "HOTA", "IDSW", "MOTA"):
        assert got[k] == pytest.approx(ref[k], abs=1e-9), k


def test_sc15_sin_predicciones_ni_gt():
    no_pred = tracking.from_points([([0, 1], np.zeros((2, 2)), [], np.zeros((0, 2)))] * 5)
    parts = tracking.block_parts(no_pred, np.zeros(5, int))
    got, ref = tracking.resample_metrics(parts), tracking.tracking_metrics(no_pred)
    assert (got["IDF1"], got["HOTA"], got["IDSW"], got["MOTA"]) == (0.0, 0.0, 0.0, ref["MOTA"])
    no_gt = tracking.from_points([([], np.zeros((0, 2)), [3], np.zeros((1, 2)))] * 5)
    p2 = tracking.block_parts(no_gt, np.zeros(5, int))
    assert np.isnan(tracking.resample_metrics(p2)["IDF1"]) and np.isnan(tracking.resample_metrics(p2)["HOTA"])


def test_sc16_remuestreo_concreto_igual_a_concatenar_con_ids_conservados(seq):
    blocks = tracking.block_ids(np.arange(len(seq)))
    assert blocks.max() + 1 == 3
    parts = tracking.block_parts(seq, blocks)
    mult = np.array([2.0, 0.0, 1.0])
    concat = [f for b, k in zip((0, 1, 2), mult, strict=True) for _ in range(int(k))
              for f in [seq[i] for i in np.flatnonzero(blocks == b)]]
    got = tracking.resample_metrics(parts, mult)["IDF1"]
    assert got == pytest.approx(tracking.identity(concat)["IDF1"], abs=1e-12)
    # IDSW y MOTA: contadores de la pasada global sumados por bloque; con todos los pesos a 1 son los de CLEAR
    ones = tracking.resample_metrics(parts)
    assert ones["IDSW"] == tracking.clear(seq)["IDSW"] == parts.idsw.sum()
    assert tracking.resample_metrics(parts, mult)["IDSW"] == 2 * parts.idsw[0] + parts.idsw[2]


def test_sc17_particion_en_bloques():
    assert tracking.block_ids(np.arange(3000)).tolist() == [0] * 900 + [1] * 900 + [2] * 1200
    assert tracking.block_ids(np.arange(3250)).max() == 3  # resto de 550 ≥ 450: bloque propio
    assert tracking.block_ids(np.arange(2700)).max() == 2
    assert tracking.block_ids(np.arange(100)).tolist() == [0] * 100  # un solo bloque
    assert tracking.block_ids([]).size == 0
    idx = np.arange(5000, 5000 + 1900)  # el bloque se cuenta desde el primer fotograma del clip
    assert tracking.block_ids(idx).tolist() == [0] * 900 + [1] * 1000


def test_sc17_un_bloque_no_da_ic_y_el_ic_es_determinista(seq):
    one = tracking.block_parts(seq[:300], tracking.block_ids(np.arange(300)))
    assert tracking.block_bootstrap(one, n_boot=50) == dict.fromkeys(("IDF1", "HOTA", "IDSW", "MOTA"))
    parts = tracking.block_parts(seq, tracking.block_ids(np.arange(len(seq))))
    a = tracking.block_bootstrap(parts, n_boot=300)
    assert a == tracking.block_bootstrap(parts, n_boot=300)
    assert a != tracking.block_bootstrap(parts, n_boot=300, seed=1)
    pt = tracking.resample_metrics(parts)
    for k, ci in a.items():
        assert ci is not None and ci[0] <= ci[1], k
    assert a["IDF1"][0] <= pt["IDF1"] <= a["IDF1"][1] + 0.05


def _fragmented(n: int, every: int):
    """2 jugadores perfectos (sin ruido ni fallos) con un ID nuevo cada `every` fotogramas."""
    frames = []
    for k in range(n):
        xy = np.array([[2.0 + 0.001 * k, 5.0], [8.0 - 0.001 * k, 15.0]])
        ids = [2 * (k // every), 2 * (k // every) + 1]
        frames.append(([0, 1], xy, ids, xy.copy()))
    return tracking.from_points(frames)


def _diag(parts, n_boot=400):
    dg: dict = {}
    ci = tracking.block_bootstrap(parts, n_boot=n_boot, diagnostics=dg)
    return tracking.resample_metrics(parts), ci, dg


@pytest.mark.parametrize("every", [50, 2000, 100000])
def test_ic_sin_recorte_idf1_idsw_mota_contienen_el_punto_y_hota_se_marca(every):
    """El IC se devuelve tal cual (BC sin recorte). IDF1/IDSW/MOTA lo contienen; el de HOTA (alineamiento fijo,
    remuestreo sesgado al alza) puede no contenerlo, y entonces `point_outside` lo dice."""
    s = _fragmented(18000, every)  # 20 bloques: con 3 el remuestreo degenera y el sesgo no se ve
    pt, ci, dg = _diag(tracking.block_parts(s, tracking.block_ids(np.arange(len(s)))))
    for k in ("IDF1", "IDSW", "MOTA"):
        assert ci[k][0] <= pt[k] <= ci[k][1], (k, pt[k], ci[k])
    for k in ("IDF1", "HOTA", "IDSW", "MOTA"):  # el flag es coherente con el IC devuelto
        assert dg[k]["point_outside"] == (not (ci[k][0] <= pt[k] <= ci[k][1])), k
    if every == 50:
        assert pt["IDF1"] < 0.05
        assert ci["HOTA"][0] > pt["HOTA"]  # sin recorte: el extremo inferior queda POR ENCIMA del punto
        assert dg["HOTA"] == {"z0": dg["HOTA"]["z0"], "z0_saturated": True, "point_outside": True}
        assert dg["HOTA"]["z0"] < -3  # saturado en el límite 0,5/n_boot
        assert not dg["IDF1"]["point_outside"]


def test_ic_sin_recorte_secuencia_con_ruido_marca_hota_fuera():
    seq = make_sequence(12000)  # 13 bloques
    pt, ci, dg = _diag(tracking.block_parts(seq, tracking.block_ids(np.arange(len(seq)))))
    assert ci["HOTA"][0] > pt["HOTA"] and dg["HOTA"]["point_outside"] and dg["HOTA"]["z0_saturated"]
    for k in ("IDF1", "IDSW", "MOTA"):
        assert ci[k][0] <= pt[k] <= ci[k][1] and not dg[k]["point_outside"], k


def test_bc_corrige_el_sesgo_conocido_y_es_simetrico_sin_sesgo():
    """z0 = Φ⁻¹(P[remuestreo < punto]) y extremos Φ(2·z0 ± z) calculados a mano a partir de los mismos remuestreos."""
    from scipy.stats import norm
    seq = make_sequence(12000)
    parts = tracking.block_parts(seq, tracking.block_ids(np.arange(len(seq))))
    n_boot = 400
    pt, ci, dg = _diag(parts, n_boot)
    rng = np.random.default_rng(tracking.BOOTSTRAP_SEED)
    idx = rng.integers(0, parts.n_blocks, size=(n_boot, parts.n_blocks))
    ws = np.stack([np.bincount(r, minlength=parts.n_blocks) for r in idx]).astype(float)
    a = np.array([tracking.resample_metrics(parts, w)["IDSW"] for w in ws])
    p0 = ((a < pt["IDSW"]).sum() + 0.5 * (a == pt["IDSW"]).sum()) / n_boot
    z0 = float(norm.ppf(p0))
    z = float(norm.ppf(0.975))
    lo, hi = np.percentile(a, [100 * norm.cdf(2 * z0 - z), 100 * norm.cdf(2 * z0 + z)])
    assert dg["IDSW"]["z0"] == pytest.approx(z0)
    assert ci["IDSW"] == (pytest.approx(lo), pytest.approx(hi))
    assert not dg["IDSW"]["z0_saturated"]


def test_ic_dos_bloques_y_metricas_nan():
    s = tracking.from_points([([], np.zeros((0, 2)), [1], np.array([[5.0, 5.0]]))] * 1800)  # sin GT
    parts = tracking.block_parts(s, tracking.block_ids(np.arange(1800)))
    assert parts.n_blocks == 2
    dg: dict = {}
    ci = tracking.block_bootstrap(parts, n_boot=50, diagnostics=dg)
    assert ci["IDF1"] is None and ci["HOTA"] is None and ci["MOTA"] is None  # NaN: sin IC
    assert ci["IDSW"] == (0.0, 0.0) and set(dg) == {"IDSW"}
    s2 = make_sequence(1800)  # dos bloques con datos: IC finito, sin error
    p2 = tracking.block_parts(s2, tracking.block_ids(np.arange(1800)))
    assert p2.n_blocks == 2
    assert all(v is not None and v[0] <= v[1] for v in tracking.block_bootstrap(p2, n_boot=100).values())


def test_theta_no_finito_con_remuestreos_finitos_usa_percentiles_simples(monkeypatch):
    """Rama `not isfinite(theta)`: IC por percentiles planos del remuestreo y sin diagnóstico BC para esa métrica."""
    seq = make_sequence(12000)
    parts = tracking.block_parts(seq, tracking.block_ids(np.arange(len(seq))))
    real = tracking.resample_metrics

    def fake(p, weights=None, bijection=None):
        m = real(p, weights, bijection)
        if weights is None:
            m["IDF1"] = float("nan")  # el punto no es finito, los remuestreos sí
        return m

    monkeypatch.setattr(tracking, "resample_metrics", fake)
    n_boot = 200
    dg: dict = {}
    ci = tracking.block_bootstrap(parts, n_boot=n_boot, diagnostics=dg)
    rng = np.random.default_rng(tracking.BOOTSTRAP_SEED)
    idx = rng.integers(0, parts.n_blocks, size=(n_boot, parts.n_blocks))
    ws = np.stack([np.bincount(r, minlength=parts.n_blocks) for r in idx]).astype(float)
    from scipy.optimize import linear_sum_assignment
    bij = linear_sum_assignment(-parts.co.sum(axis=0))  # biyección fija de la secuencia entera
    a = np.array([real(parts, w, bij)["IDF1"] for w in ws])
    lo, hi = np.percentile(a, [2.5, 97.5])
    assert ci["IDF1"] == (pytest.approx(lo), pytest.approx(hi))
    assert "IDF1" not in dg and {"HOTA", "IDSW", "MOTA"} <= set(dg)


def _many_ids(n: int = 3000):
    """T-240 SC8: 400 ids GT (4 por tramo de 30 f) y 2000 ids de predicción (cambian cada 6 f) + falsos positivos."""
    rng = np.random.default_rng(8)
    base = np.array([[2.0, 4.0], [4.0, 6.0], [6.0, 14.0], [8.0, 16.0]])
    frames = []
    for k in range(n):
        gt = base + rng.normal(0, 0.05, (4, 2))
        gids = [4 * (k // 30) + j for j in range(4)]
        pids = [4 * (k // 6) + j for j in range(4)]
        pxy = gt + rng.normal(0, 0.1, (4, 2))
        keep = rng.random(4) > 0.05
        pids = [p for p, kk in zip(pids, keep, strict=True) if kk]
        pxy = pxy[keep]
        if rng.random() < 0.2:
            pids.append(100000 + k)
            pxy = np.vstack([pxy, [[0.2, 19.0]]])
        frames.append((gids, gt, pids, pxy))
    return tracking.from_points(frames)


def test_sc8_partes_dispersas_igualan_las_metricas_y_ocupan_poco():
    s = _many_ids()
    parts = tracking.block_parts(s, tracking.block_ids(np.arange(len(s))))
    got, ref = tracking.resample_metrics(parts), tracking.tracking_metrics(s)
    assert parts.n_gt_ids == 400
    for k in ("IDF1", "HOTA", "IDSW", "MOTA"):
        assert got[k] == pytest.approx(ref[k], abs=1e-9), k
    assert got["FP"] == ref["CLR_FP"]
    assert ref["CLR_FP"] > 100 and ref["IDSW"] > 100  # hay qué medir
    assert parts.h_vals.nbytes + parts.co_vals.nbytes < 50e6
    assert parts.co.shape == (parts.n_blocks, 400, parts.n_co_cols)  # la vista densa se conserva


def test_sc9_block_bootstrap_metricas_por_omision_y_con_fp():
    from scipy.stats import norm
    seq = make_sequence(12000)
    parts = tracking.block_parts(seq, tracking.block_ids(np.arange(len(seq))))
    n_boot = 400
    dg0: dict = {}
    ci0 = tracking.block_bootstrap(parts, n_boot=n_boot, diagnostics=dg0)
    assert set(ci0) == {"IDF1", "HOTA", "IDSW", "MOTA"} and "FP" not in dg0
    dg: dict = {}
    ci = tracking.block_bootstrap(parts, n_boot=n_boot, diagnostics=dg, metrics=(*tracking.BLOCK_METRICS, "FP"))
    assert set(ci) == {"IDF1", "HOTA", "IDSW", "MOTA", "FP"}
    assert {k: ci[k] for k in ci0} == ci0  # añadir una métrica no cambia las demás
    rng = np.random.default_rng(tracking.BOOTSTRAP_SEED)
    idx = rng.integers(0, parts.n_blocks, size=(n_boot, parts.n_blocks))
    ws = np.stack([np.bincount(r, minlength=parts.n_blocks) for r in idx]).astype(float)
    a = ws @ parts.fp
    pt = float(parts.fp.sum())
    assert pt > 0
    p0 = ((a < pt).sum() + 0.5 * (a == pt).sum()) / n_boot
    z0, z = float(norm.ppf(p0)), float(norm.ppf(0.975))
    lo, hi = np.percentile(a, [100 * norm.cdf(2 * z0 - z), 100 * norm.cdf(2 * z0 + z)])
    assert ci["FP"] == (pytest.approx(lo), pytest.approx(hi))
    assert tracking.resample_metrics(parts)["FP"] == pt
