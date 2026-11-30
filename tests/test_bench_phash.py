"""Tests del pHash (T-131): SC5/SC6 a nivel de función, fotogramas planos y entradas inválidas."""

from __future__ import annotations

import numpy as np
import pytest

from padel.bench.phash import hamming, hamming_matrix, near_duplicates, phash, to_hex

H, W = 360, 640


def synth(seed: int) -> np.ndarray:
    """Suma de 6 gaussianas + gradiente, valores en [30, 220] (uint8, H×W)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = rng.uniform(0, 1) * xx / W + rng.uniform(0, 1) * yy / H
    for _ in range(6):
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        sy, sx = rng.uniform(20, 90), rng.uniform(20, 120)
        img = img + rng.uniform(-1.5, 1.5) * np.exp(-((yy - cy) ** 2 / sy**2 + (xx - cx) ** 2 / sx**2))
    img = (img - img.min()) / (img.max() - img.min())
    return (30 + 190 * img).astype(np.uint8)


def degrade(f: np.ndarray, seed: int) -> np.ndarray:
    """Brillo ×1,05, ruido σ=2, redondeo uint8 y reducción 2×2 por media."""
    rng = np.random.default_rng(1000 + seed)
    x = np.clip(f.astype(np.float64) * 1.05, 0, 255) + rng.normal(0, 2, f.shape)
    x = np.rint(np.clip(x, 0, 255)).astype(np.uint8).astype(np.float64)
    x = x.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    return np.rint(x).astype(np.uint8)


def test_distinct_frames_have_no_near_pairs():
    ha = np.array([phash(synth(s)) for s in range(60)], dtype=np.uint64)
    hb = np.array([phash(synth(s)) for s in range(1000, 1060)], dtype=np.uint64)
    d = hamming_matrix(ha, hb)
    assert (d <= 6).sum() == 0
    print("SC5 distancia mínima train-test:", int(d.min()))


def test_degraded_copy_stays_within_6_bits():
    ds = [hamming(phash(synth(s)), phash(degrade(synth(s), s))) for s in range(20)]
    print("SC6 distancias:", ds)
    assert max(ds) <= 6


def test_degraded_copy_is_found_among_distractors():
    a = np.array([phash(synth(s)) for s in range(30)], dtype=np.uint64)
    b = np.array([phash(degrade(synth(7), 7))] + [phash(synth(s)) for s in range(2000, 2010)],
                 dtype=np.uint64)
    pairs = near_duplicates(a, b)
    assert [(i, j) for i, j, _ in pairs] == [(7, 0)]


def test_hamming_matrix_matches_python_popcount():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2**63, 7, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    b = rng.integers(0, 2**63, 5, dtype=np.uint64)
    d = hamming_matrix(a, b, block_bytes=8 * 5 * 2)  # fuerza varios bloques
    for i in range(7):
        for j in range(5):
            assert d[i, j] == bin(int(a[i]) ^ int(b[j])).count("1")


def test_flat_frames_are_skipped():
    assert phash(np.zeros((H, W), np.uint8)) is None
    assert phash(np.full((H, W, 3), 128, np.uint8)) is None


def test_rgb_equals_gray_for_neutral_colour_and_hex_width():
    g = synth(3)
    rgb = np.stack([g, g, g], axis=-1)
    assert phash(rgb) == phash(g)
    assert len(to_hex(phash(g))) == 16


def test_invalid_inputs():
    with pytest.raises(ValueError):
        phash(np.zeros((H, W), np.float32))
    with pytest.raises(ValueError):
        phash(np.zeros((H, W, 4), np.uint8))
    with pytest.raises(ValueError):
        phash(np.zeros((16, W), np.uint8))
