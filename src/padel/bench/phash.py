"""pHash de 64 bits (DCT) para el control de casi-duplicados entre splits (T-131).

Sólo numpy/scipy. Pasos: gris (luma BT.601) → reducción por área a 32×32 → DCT-II ortonormal →
bloque 8×8 de baja frecuencia → bit = coeficiente > mediana. La reducción por bloques promedia los
mismos píxeles al reescalar a la mitad, así que el hash es casi invariante a ese cambio.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn

SIZE = 32
DCT = 8
FLAT_STD = 1.0  # desviación típica mínima (niveles) de la miniatura para hashear
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _gray(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame)
    if a.dtype != np.uint8:
        raise ValueError(f"fotograma uint8 esperado, no {a.dtype}")
    if a.ndim == 2:
        g = a.astype(np.float64)
    elif a.ndim == 3 and a.shape[2] == 3:
        g = a.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    else:
        raise ValueError(f"forma de fotograma no soportada: {a.shape}")
    if g.shape[0] < SIZE or g.shape[1] < SIZE:
        raise ValueError(f"fotograma demasiado pequeño ({g.shape}); mínimo {SIZE}×{SIZE}")
    return g


def thumbnail(frame: np.ndarray) -> np.ndarray:
    """Miniatura 32×32 por media de bloques (float64)."""
    g = _gray(frame)
    h, w = g.shape
    out = g
    for axis, n in ((0, h), (1, w)):
        edges = np.linspace(0, n, SIZE + 1).astype(int)
        sums = np.add.reduceat(out, edges[:-1], axis=axis)
        out = sums / np.diff(edges).reshape((-1, 1) if axis == 0 else (1, -1))
    return out


def phash(frame: np.ndarray) -> int | None:
    """pHash uint64 del fotograma, o None si es plano (std de la miniatura < 1 nivel)."""
    t = thumbnail(frame)
    if float(t.std()) < FLAT_STD:
        return None
    c = dctn(t, type=2, norm="ortho")[:DCT, :DCT].ravel()
    bits = c > np.median(c)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def to_hex(h: int) -> str:
    return f"{h:016x}"


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def hamming_matrix(a: np.ndarray, b: np.ndarray, block_bytes: int = 64_000_000) -> np.ndarray:
    """Matriz (len(a), len(b)) de distancias de Hamming entre arrays uint64, por bloques de filas."""
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    out = np.empty((len(a), len(b)), dtype=np.uint16)
    if len(a) == 0 or len(b) == 0:
        return out
    rows = max(1, block_bytes // (8 * len(b)))
    for i in range(0, len(a), rows):
        x = a[i:i + rows, None] ^ b[None, :]
        out[i:i + rows] = _POP[x.view(np.uint8).reshape(*x.shape, 8)].sum(axis=-1)
    return out


def near_duplicates(a: np.ndarray, b: np.ndarray, max_hamming: int = 6) -> list[tuple[int, int, int]]:
    """Pares (i, j, distancia) con Hamming ≤ max_hamming, ordenados por distancia."""
    d = hamming_matrix(a, b)
    ii, jj = np.nonzero(d <= max_hamming)
    res = [(int(i), int(j), int(d[i, j])) for i, j in zip(ii, jj, strict=True)]
    return sorted(res, key=lambda t: (t[2], t[0], t[1]))
