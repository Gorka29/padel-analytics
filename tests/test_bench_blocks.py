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


@pytest.mark.parametrize("every", [50, 2000, 100000])
def test_hallazgo_ic_idf1_hota_contiene_el_punto_con_ids_fragmentados(every):
    """El IC no puede quedar por encima del punto (sesgo de Jensen al recalcular la biyección)."""
    s = _fragmented(18000, every)  # 20 bloques: con 3 el remuestreo degenera y el sesgo no se ve
    parts = tracking.block_parts(s, tracking.block_ids(np.arange(len(s))))
    pt = tracking.resample_metrics(parts)
    ci = tracking.block_bootstrap(parts, n_boot=400)
    for k in ("IDF1", "HOTA", "IDSW", "MOTA"):
        assert ci[k][0] <= pt[k] <= ci[k][1], (k, pt[k], ci[k])
    if every == 50:
        assert pt["IDF1"] < 0.05  # IDs fragmentados: el caso donde el IC recalculado quedaba por encima del punto


def test_hallazgo_ic_contiene_el_punto_en_la_secuencia_con_ruido():
    seq = make_sequence(12000)  # 13 bloques; con el IC anterior el punto quedaba por debajo (IDF1 y HOTA)
    parts = tracking.block_parts(seq, tracking.block_ids(np.arange(len(seq))))
    pt, ci = tracking.resample_metrics(parts), tracking.block_bootstrap(parts, n_boot=400)
    for k in ci:
        assert ci[k][0] <= pt[k] <= ci[k][1], (k, pt[k], ci[k])
