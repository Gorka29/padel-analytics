"""T-039 SC8 y SC9: bootstrap por bloques contiguos (mediana), pareado, y retardo de decorrelación."""

from __future__ import annotations

import numpy as np

from padel.bench.stats import (
    block_bootstrap_ci,
    count_unpaired,
    decorrelation_lag,
    paired_block_bootstrap_ci,
)


def ar1(rng, n, phi=0.9):
    """AR(1) estacionario con innovación N(0, 1): mediana real 0."""
    x = np.empty(n)
    x[0] = rng.normal(0, 1 / np.sqrt(1 - phi**2))
    e = rng.normal(0, 1, n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_sc8_coverage_blocks_vs_iid():
    rng = np.random.default_rng(0)
    n_series, n_blocks, size = 100, 40, 100
    blocks = np.repeat(np.arange(n_blocks), size)
    hit_block = hit_iid = 0
    for _ in range(n_series):
        x = ar1(rng, n_blocks * size)
        lo, hi = block_bootstrap_ci(x, blocks, np.median, n_boot=200, seed=1)
        hit_block += lo <= 0.0 <= hi
        lo, hi = block_bootstrap_ci(x, np.arange(x.size), np.median, n_boot=200, seed=1)
        hit_iid += lo <= 0.0 <= hi
    assert hit_block / n_series >= 0.85, hit_block
    assert hit_iid / n_series <= 0.6, hit_iid  # el test distingue: el iid es falsamente estrecho


def test_sc8_decorrelation_lag_of_ar1():
    # 0,9^k < 0,1  =>  k = 22. Una sola serie de 20.000 obs. cae en 22 ± 2,2 (sd medida en 40 realizaciones: rango
    # 18–27, mediana 22, media 22,6; el ruido de la ACF muestral, no del estimador): se comprueba la mediana de 20.
    rng = np.random.default_rng(0)
    lags = [decorrelation_lag(ar1(rng, 20_000)) for _ in range(20)]
    assert None not in lags
    assert abs(float(np.median(lags)) - 22) <= 3, lags
    assert all(15 <= k <= 30 for k in lags), lags


def test_decorrelation_lag_ignores_nan_pairs_and_degenerate_series():
    x = ar1(np.random.default_rng(1), 20_000)
    x[::7] = np.nan  # los NaN no se rellenan: sólo cuentan los pares finitos
    lag = decorrelation_lag(x)
    assert lag is not None and abs(lag - 22) <= 4, lag
    assert decorrelation_lag(np.ones(100)) is None  # sin varianza
    assert decorrelation_lag(np.array([1.0, 2.0])) is None  # demasiado corta
    assert decorrelation_lag(np.full(50, np.nan)) is None


def test_sc9_paired_difference_is_exact_for_a_shift():
    x = ar1(np.random.default_rng(2), 4000)
    blocks = np.repeat(np.arange(40), 100)
    lo, hi = paired_block_bootstrap_ci(x + 0.05, x, blocks, np.median, n_boot=300, seed=3)
    assert abs(lo - 0.05) < 1e-12 and abs(hi - 0.05) < 1e-12


def test_sc9_independent_arms_give_an_interval_around_zero():
    rng = np.random.default_rng(4)
    a, b = ar1(rng, 4000), ar1(rng, 4000)
    blocks = np.repeat(np.arange(40), 100)
    lo, hi = paired_block_bootstrap_ci(a, b, blocks, np.median, n_boot=300, seed=3)
    assert lo < 0.0 < hi and hi - lo > 0.1


def test_sc9_fewer_than_two_blocks_is_none():
    x = np.arange(10.0)
    assert block_bootstrap_ci(x, np.zeros(10, int), np.median, n_boot=50, seed=0) is None
    assert paired_block_bootstrap_ci(x, x, np.zeros(10, int), np.median, n_boot=50, seed=0) is None
    # sólo un bloque con datos finitos tras descartar los NaN
    y = x.copy()
    y[7:] = np.nan  # quedan 5 observaciones en el bloque 0 y 2 en el 1
    assert block_bootstrap_ci(y, np.repeat([0, 1], 5), np.median, n_boot=50, seed=0) is not None
    y[:5] = np.nan  # sólo queda el bloque 1
    assert block_bootstrap_ci(y, np.repeat([0, 1], 5), np.median, n_boot=50, seed=0) is None


def test_sc9_nan_in_one_arm_drops_the_pair_and_counts_it():
    rng = np.random.default_rng(5)
    a, b = ar1(rng, 2000), ar1(rng, 2000)
    blocks = np.repeat(np.arange(20), 100)
    a2 = a.copy()
    a2[37] = np.nan
    b2 = b.copy()
    b2[900] = np.nan
    assert count_unpaired(a2, b2) == 2
    got = paired_block_bootstrap_ci(a2, b2, blocks, np.median, n_boot=100, seed=7)
    keep = np.ones(2000, bool)
    keep[[37, 900]] = False
    want = paired_block_bootstrap_ci(a[keep], b[keep], blocks[keep], np.median, n_boot=100, seed=7)
    assert got == want


def test_block_bootstrap_is_deterministic_and_stat_is_pluggable():
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, 3000)
    blocks = np.repeat(np.arange(30), 100)
    def p95(v):
        return float(np.percentile(v, 95))

    one = block_bootstrap_ci(x, blocks, p95, n_boot=100, seed=11)
    assert one == block_bootstrap_ci(x, blocks, p95, n_boot=100, seed=11)
    assert one[0] < np.percentile(x, 95) < one[1]
