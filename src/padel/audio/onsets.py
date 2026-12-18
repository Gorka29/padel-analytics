"""Front-end común y línea base de onsets (T-141): flujo espectral logarítmico + normalización por clip + picos.

Todos los parámetros están en segundos y se convierten con `sr` (invariante de unidades):
- STFT con ventana de Hann de `WIN_S` (512 muestras a 48 kHz) y salto de `HOP_S` = 2,5 ms.
- `SF[n] = Σ_k max(0, log1p(γ|X[n,k]|) − log1p(γ|X[n−1,k]|))` en la banda `[F_LO, F_HI]` (el AAC corta por encima).
- `z[n] = (SF[n] − mediana_local_±0,25 s[n]) / (1,4826·MAD_clip + ε)`: sólo audio del propio clip, sin etiquetas.
- Picos: máximo local de `z` con `z ≥ δ`; supresión de no máximos con refractario `r`: de dos picos a menos de `r`
  queda el de mayor `z` (empate: el primero). Instante = centro del fotograma del pico, en tiempo del vídeo.

Línea base = esto con `(δ, r)` elegidos en los datos de entrenamiento (`BASELINE_DELTAS`, `BASELINE_REFRACTORY_S`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter

from padel.bench.windows import match_windows

WIN_S = 512 / 48000
HOP_S = 0.0025
GAMMA = 100.0
F_LO = 30.0
F_HI = 16000.0
F_HI_BAND_LO = 2000.0  # flujo «sólo agudos» (2–16 kHz)
MEDIAN_HALF_S = 0.25
EPS = 1e-6
MIN_PEAK_Z = 1.0  # el menor δ de la rejilla: los picos con z menor no se guardan

BASELINE_DELTAS = tuple(float(v) for v in np.geomspace(1.0, 50.0, 40))
BASELINE_REFRACTORY_S = (0.08, 0.12, 0.20)


@dataclass
class Frontend:
    sr: int
    t0_s: float
    win: int
    hop: int
    freqs: np.ndarray  # (K,) Hz
    mag: np.ndarray  # (N, K) float32, |X|
    z: np.ndarray  # (N,) z del flujo en [F_LO, F_HI]
    z_hi: np.ndarray  # (N,) z del flujo en [F_HI_BAND_LO, F_HI]

    @property
    def hop_s(self) -> float:
        return self.hop / self.sr

    def frame_time(self, n) -> np.ndarray:
        """Tiempo del vídeo (s) del centro del fotograma `n`."""
        return self.t0_s + (np.asarray(n, dtype=float) * self.hop + self.win / 2.0) / self.sr


def frame_params(sr: int) -> tuple[int, int]:
    return max(2, round(WIN_S * sr)), max(1, round(HOP_S * sr))


def stft_mag(x: np.ndarray, sr: int, chunk: int = 4096) -> np.ndarray:
    """|STFT| (N, K) float32 con ventana de Hann; sin relleno (N = 0 si el clip es más corto que la ventana)."""
    win, hop = frame_params(sr)
    x = np.asarray(x, dtype=np.float32)
    if len(x) < win:
        return np.zeros((0, win // 2 + 1), dtype=np.float32)
    frames = sliding_window_view(x, win)[::hop]
    hann = np.hanning(win + 2)[1:-1].astype(np.float32)
    out = np.empty((len(frames), win // 2 + 1), dtype=np.float32)
    for a in range(0, len(frames), chunk):
        out[a:a + chunk] = np.abs(np.fft.rfft(frames[a:a + chunk] * hann, axis=1))
    return out


def spectral_flux(mag: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    band = (freqs >= f_lo) & (freqs <= f_hi)
    if len(mag) == 0 or not band.any():
        return np.zeros(len(mag))
    lg = np.log1p(GAMMA * mag[:, band].astype(np.float64))
    sf = np.zeros(len(mag))
    sf[1:] = np.maximum(np.diff(lg, axis=0), 0.0).sum(axis=1)
    return sf


def normalize_flux(sf: np.ndarray, hop_s: float) -> np.ndarray:
    """z = (SF − mediana local ±0,25 s) / (1,4826·MAD del clip + ε); sin NaN aunque el clip sea silencio."""
    if len(sf) == 0:
        return np.zeros(0)
    half = max(1, round(MEDIAN_HALF_S / hop_s))
    med = median_filter(sf, size=2 * half + 1, mode="nearest")
    resid = sf - med
    mad = float(np.median(np.abs(resid - np.median(resid))))
    return resid / (1.4826 * mad + EPS)


def analyze(samples: np.ndarray, sr: int, t0_s: float = 0.0) -> Frontend:
    """Front-end completo de un clip mono: STFT, flujo y normalización."""
    win, hop = frame_params(sr)
    mag = stft_mag(samples, sr)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    hop_s = hop / sr
    z = normalize_flux(spectral_flux(mag, freqs, F_LO, F_HI), hop_s)
    z_hi = normalize_flux(spectral_flux(mag, freqs, F_HI_BAND_LO, F_HI), hop_s)
    return Frontend(sr=sr, t0_s=float(t0_s), win=win, hop=hop, freqs=freqs, mag=mag, z=z, z_hi=z_hi)


def local_maxima(z: np.ndarray, min_z: float) -> np.ndarray:
    """Índices de máximos locales de `z` (en una meseta, el primero) con `z >= min_z`."""
    if len(z) < 3:
        return np.zeros(0, dtype=int)
    m = (z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]) & (z[1:-1] >= min_z)
    return np.flatnonzero(m) + 1


def suppress(t: np.ndarray, score: np.ndarray, r_s: float) -> np.ndarray:
    """Supresión de no máximos: índices (ordenados por tiempo) que sobreviven; `t` ascendente.

    De dos picos a menos de `r_s` queda el de mayor puntuación; con empate, el primero.
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    if n == 0:
        return np.zeros(0, dtype=int)
    order = np.lexsort((t, -np.asarray(score, dtype=float)))
    alive = np.ones(n, dtype=bool)
    keep = []
    for i in order:
        if not alive[i]:
            continue
        keep.append(i)
        lo = np.searchsorted(t, t[i] - r_s, side="right")
        hi = np.searchsorted(t, t[i] + r_s, side="left")
        alive[lo:hi] = False
    return np.sort(np.asarray(keep, dtype=int))


def detect_onsets(peak_t: np.ndarray, peak_z: np.ndarray, delta: float, r_s: float) -> np.ndarray:
    """Instantes (s) de los onsets de la línea base a partir de los picos guardados de un clip."""
    sel = peak_z >= delta
    t, zz = peak_t[sel], peak_z[sel]
    return t[suppress(t, zz, r_s)]


def baseline_combos() -> list[tuple[float, float]]:
    """Rejilla `(δ, r)` en el orden del desempate: menor `r` primero y, a igual `r`, mayor `δ`."""
    return [(d, r) for r in BASELINE_REFRACTORY_S for d in sorted(BASELINE_DELTAS, reverse=True)]


def baseline_counts(
    peak_t: np.ndarray, peak_z: np.ndarray, windows: Sequence[tuple[float, float]], tol_s: float,
    combos: Sequence[tuple[float, float]] | None = None,
) -> np.ndarray:
    """(tp, fp, fn) de un rally para cada `(δ, r)` de la rejilla: array (len(combos), 3)."""
    combos = baseline_combos() if combos is None else combos
    out = np.zeros((len(combos), 3), dtype=np.int64)
    for i, (d, r) in enumerate(combos):
        out[i] = match_windows(windows, detect_onsets(peak_t, peak_z, d, r), tol_s).counts
    return out


def choose_best(counts: np.ndarray) -> int:
    """Índice de la fila con mayor F1 micro de `counts` (C, 3) = suma de (tp, fp, fn); empate → la primera fila.

    Con las filas en el orden de `baseline_combos()` el empate recae en el menor `r` y, después, el mayor `δ`.
    """
    tp, fp, fn = counts[:, 0].astype(float), counts[:, 1].astype(float), counts[:, 2].astype(float)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1.0), 0.0)
    return int(np.argmax(f1))
