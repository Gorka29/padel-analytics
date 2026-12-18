"""Método de dos etapas para golpes por audio (T-141): candidatos por flujo espectral + regresión logística.

Etapa 1: candidatos = picos de `z >= Z_CAND` con refractario `CAND_REFRACTORY_S` (alto recall; constantes del módulo,
no se ajustan). Etapa 2: 15 rasgos por candidato, todos relativos (insensibles a la ganancia) y con ventanas en
segundos; `LogisticModel` (IRLS con L2) da la probabilidad de golpe; la detección es supresión de no máximos con
refractario `r` y umbral `tau` (los elige `padel.audio.protocol` fuera de muestra).

Un rasgo no calculable (ventana fuera del clip) es NaN en la caché y el modelo lo rellena con la media de
entrenamiento contándolo (`n_filled`); nunca entra un NaN en el cálculo.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from padel.audio.onsets import MIN_PEAK_Z, Frontend, analyze, local_maxima, suppress
from padel.bench.windows import match_windows

Z_CAND = 2.0
CAND_REFRACTORY_S = 0.03
POST_S = 0.02  # ventana «tras el pico» de los rasgos espectrales
PRE_S = 0.02  # ventana «antes del pico» del contraste de ataque
ATTACK_S = 0.005
TAIL_END_S = 0.10
ENV_BLOCK_S = 0.001
ENV_SEARCH_S = 0.01
DECAY_MAX_S = 0.2
CREST_HALF_S = 0.01
NEIGHBOR_CAP_S = 1.0
_TINY = 1e-12
_BANDS_HZ = ((30.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 16000.0))

FEATURE_NAMES = (
    "frac_lt1k", "frac_1_2k", "frac_2_4k", "frac_4_8k", "frac_8_16k", "log_centroid_hz", "log_flatness",
    "attack_db", "log_decay_s", "tail_db", "crest", "z", "z_hi", "log_prev_s", "log_next_s",
)
N_FEATURES = len(FEATURE_NAMES)


@dataclass
class ClipCache:
    """Lo que sale del audio de un clip sin etiquetas: picos de la línea base y candidatos con sus rasgos."""

    sr: int
    t0_s: float
    hop_s: float
    duration_s: float
    peak_t: np.ndarray  # (P,) s, máximos locales de z con z >= MIN_PEAK_Z
    peak_z: np.ndarray  # (P,)
    cand_t: np.ndarray  # (C,) s
    cand_z: np.ndarray  # (C,)
    feats: np.ndarray  # (C, 15), NaN donde no es calculable

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {"sr": np.array(self.sr), "t0_s": np.array(self.t0_s), "hop_s": np.array(self.hop_s),
                "duration_s": np.array(self.duration_s), "peak_t": self.peak_t, "peak_z": self.peak_z,
                "cand_t": self.cand_t, "cand_z": self.cand_z, "feats": self.feats}

    @classmethod
    def from_npz_dict(cls, d) -> ClipCache:
        return cls(sr=int(d["sr"]), t0_s=float(d["t0_s"]), hop_s=float(d["hop_s"]),
                   duration_s=float(d["duration_s"]), peak_t=np.asarray(d["peak_t"]),
                   peak_z=np.asarray(d["peak_z"]), cand_t=np.asarray(d["cand_t"]),
                   cand_z=np.asarray(d["cand_z"]), feats=np.asarray(d["feats"]))


def _db(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10((num + _TINY) / (den + _TINY))


def candidate_features(fe: Frontend, x: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Rasgos (C, 15) de los candidatos en los fotogramas `ci` del front-end `fe` sobre las muestras `x`."""
    n_frames = len(fe.z)
    n_c = len(ci)
    out = np.full((n_c, N_FEATURES), np.nan)
    if n_c == 0:
        return out
    hop_s, sr = fe.hop_s, fe.sr
    w_post = max(1, round(POST_S / hop_s))
    w_pre = max(1, round(PRE_S / hop_s))
    w_att = max(1, round(ATTACK_S / hop_s))
    w_tail = max(w_post + 1, round(TAIL_END_S / hop_s))
    ci = np.asarray(ci, dtype=int)

    t = fe.frame_time(ci)
    out[:, 11] = fe.z[ci]
    out[:, 12] = fe.z_hi[ci]
    dprev = np.diff(t, prepend=-np.inf)
    dnext = np.diff(t, append=np.inf)
    out[:, 13] = np.log(np.minimum(dprev, NEIGHBOR_CAP_S))
    out[:, 14] = np.log(np.minimum(dnext, NEIGHBOR_CAP_S))

    # --- rasgos de fotogramas (espectro y energía) ---
    ok = (ci - w_pre >= 0) & (ci + w_tail <= n_frames)
    if ok.any():
        n = ci[ok]
        p = fe.mag.astype(np.float64) ** 2
        band = (fe.freqs >= _BANDS_HZ[0][0]) & (fe.freqs <= _BANDS_HZ[-1][1])
        e_tot = p[:, band].sum(axis=1)
        s = p[n[:, None] + np.arange(w_post)[None, :]].sum(axis=1)  # (m, K)
        total = s[:, band].sum(axis=1)
        for b, (lo, hi) in enumerate(_BANDS_HZ):
            m = (fe.freqs >= lo) & (fe.freqs < hi if b < len(_BANDS_HZ) - 1 else fe.freqs <= hi)
            out[ok, b] = s[:, m].sum(axis=1) / (total + _TINY)
        sb, fb = s[:, band], fe.freqs[band]
        out[ok, 5] = np.log((sb * fb).sum(axis=1) / (total + _TINY) + _TINY)
        out[ok, 6] = np.log(sb + _TINY).mean(axis=1) - np.log(sb.mean(axis=1) + _TINY)
        after = e_tot[n[:, None] + np.arange(w_att)[None, :]].mean(axis=1)
        before = e_tot[n[:, None] - w_pre + np.arange(w_pre)[None, :]].mean(axis=1)
        out[ok, 7] = _db(after, before)
        first = e_tot[n[:, None] + np.arange(w_post)[None, :]].mean(axis=1)
        late = e_tot[n[:, None] + w_post + np.arange(w_tail - w_post)[None, :]].mean(axis=1)
        out[ok, 9] = _db(late, first)

    # --- rasgos en el dominio del tiempo (envolvente de 1 ms y factor de cresta) ---
    x = np.asarray(x, dtype=np.float64)
    blk = max(1, round(ENV_BLOCK_S * sr))
    nb = len(x) // blk
    env = np.sqrt((x[: nb * blk].reshape(nb, blk) ** 2).mean(axis=1)) if nb else np.zeros(0)
    c = np.round((t - fe.t0_s) * sr).astype(int)  # muestra del centro del fotograma
    b0 = c // blk
    half_b = max(1, round(ENV_SEARCH_S / ENV_BLOCK_S))
    max_b = round(DECAY_MAX_S / ENV_BLOCK_S)
    for i in range(n_c):
        lo = b0[i] - half_b
        if lo < 0 or b0[i] + half_b + max_b > nb:
            continue
        pb = lo + int(np.argmax(env[lo:b0[i] + half_b + 1]))
        seg = env[pb:pb + max_b]
        below = np.flatnonzero(seg < 0.1 * seg[0])
        k = int(below[0]) if below.size else max_b
        out[i, 8] = np.log(max(k, 1) * blk / sr)
    half = max(1, round(CREST_HALF_S * sr))
    okc = (c - half >= 0) & (c + half <= len(x))
    if okc.any():
        seg = x[c[okc][:, None] + np.arange(-half, half)[None, :]]
        out[okc, 10] = np.abs(seg).max(axis=1) / (np.sqrt((seg ** 2).mean(axis=1)) + _TINY)
    return out


def build_cache(samples: np.ndarray, sr: int, t0_s: float = 0.0) -> ClipCache:
    """Audio de un clip (mono, tiempo de vídeo desde `t0_s`) → picos de la línea base, candidatos y rasgos."""
    fe = analyze(samples, sr, t0_s)
    idx = local_maxima(fe.z, MIN_PEAK_Z)
    peak_t, peak_z = fe.frame_time(idx), fe.z[idx]
    sel = peak_z >= Z_CAND
    ci = idx[sel][suppress(peak_t[sel], peak_z[sel], CAND_REFRACTORY_S)]
    return ClipCache(
        sr=sr, t0_s=float(t0_s), hop_s=fe.hop_s, duration_s=len(samples) / sr, peak_t=peak_t, peak_z=peak_z,
        cand_t=fe.frame_time(ci), cand_z=fe.z[ci], feats=candidate_features(fe, samples, ci))


def label_candidates(
    cand_t: np.ndarray, windows: Sequence[tuple[float, float]], pad_s: float
) -> np.ndarray:
    """1 si el candidato cae en alguna ventana ampliada `pad_s`; varios candidatos en una ventana son todos positivos."""
    if len(cand_t) == 0 or len(windows) == 0:
        return np.zeros(len(cand_t), dtype=np.int8)
    w = np.asarray(windows, dtype=float)
    t = np.asarray(cand_t, dtype=float)[:, None]
    inside = (t >= w[None, :, 0] - pad_s - 1e-9) & (t <= w[None, :, 1] + pad_s + 1e-9)
    return inside.any(axis=1).astype(np.int8)


def _sigmoid(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a, -35.0, 35.0)))


@dataclass
class LogisticModel:
    """Regresión logística con L2 (λ sin penalizar el sesgo) sobre rasgos estandarizados; IRLS determinista."""

    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    bias: float
    lam: float = 1.0
    n_filled: int = 0  # valores NaN rellenados con la media al entrenar

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, int]:
        X = np.asarray(X, dtype=float)
        bad = ~np.isfinite(X)
        Xs = (np.where(bad, self.mean[None, :], X) - self.mean[None, :]) / self.std[None, :]
        return Xs, int(bad.sum())

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, lam: float = 1.0, max_iter: int = 50, tol: float = 1e-8
            ) -> LogisticModel:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        d = X.shape[1]
        finite = np.isfinite(X)
        cnt = finite.sum(axis=0)
        mean = np.where(cnt > 0, np.where(finite, X, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)
        Xf = np.where(finite, X, mean[None, :])
        std = Xf.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        model = cls(mean=mean, std=std, coef=np.zeros(d), bias=0.0, lam=float(lam),
                    n_filled=int((~finite).sum()))
        Xs = (Xf - mean[None, :]) / std[None, :]
        A = np.hstack([np.ones((len(Xs), 1)), Xs])
        pen = np.full(d + 1, lam)
        pen[0] = 0.0
        prior = float(np.clip(y.mean() if len(y) else 0.5, 1e-3, 1 - 1e-3))
        beta = np.zeros(d + 1)
        beta[0] = np.log(prior / (1 - prior))

        def objective(b: np.ndarray) -> float:
            a = A @ b
            return float(np.sum(np.logaddexp(0.0, a) - y * a) + 0.5 * np.sum(pen * b * b))

        cur = objective(beta)
        for _ in range(max_iter):
            p = _sigmoid(A @ beta)
            grad = A.T @ (p - y) + pen * beta
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
            step = np.linalg.solve(H + 1e-12 * np.eye(d + 1), grad)
            t = 1.0
            while t > 1e-10:
                new = objective(beta - t * step)
                if new <= cur + 1e-12 * abs(cur):
                    break
                t *= 0.5
            beta = beta - t * step
            cur = objective(beta)
            if float(np.max(np.abs(t * step))) < tol:
                break
        model.bias, model.coef = float(beta[0]), beta[1:].copy()
        return model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs, _ = self.transform(X)
        return _sigmoid(Xs @ self.coef + self.bias)

    def to_dict(self, usage: str = "research_only") -> dict:
        """Sólo pesos y escalas (JSON puro); `usage` anota la licencia de los datos con que se entrenó."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "coef": self.coef.tolist(),
                "bias": float(self.bias), "lam": float(self.lam), "n_filled": int(self.n_filled), "usage": usage}

    @classmethod
    def from_dict(cls, d: dict) -> LogisticModel:
        return cls(mean=np.array(d["mean"], float), std=np.array(d["std"], float), coef=np.array(d["coef"], float),
                   bias=float(d["bias"]), lam=float(d["lam"]), n_filled=int(d.get("n_filled", 0)))


def detect_hits(cache: ClipCache, model: LogisticModel, r_s: float, tau: float) -> np.ndarray:
    """Instantes (s) de golpe: probabilidad → supresión de no máximos (refractario `r_s`) → umbral `tau`."""
    if len(cache.cand_t) == 0:
        return np.zeros(0)
    return select_hits(cache.cand_t, model.predict_proba(cache.feats), r_s, tau)


def select_hits(cand_t: np.ndarray, p: np.ndarray, r_s: float, tau: float) -> np.ndarray:
    keep = suppress(cand_t, p, r_s)
    keep = keep[p[keep] >= tau]
    return cand_t[keep]


R_GRID = (0.08, 0.12, 0.20)  # s
TAU_GRID = tuple(round(0.05 + 0.01 * i, 2) for i in range(91))  # 0,05 … 0,95


def rtau_combos() -> list[tuple[float, float]]:
    """Rejilla `(r, τ)` en el orden del desempate: menor `r` primero y, a igual `r`, mayor `τ`."""
    return [(r, tau) for r in R_GRID for tau in sorted(TAU_GRID, reverse=True)]


def rtau_counts(
    cand_t: np.ndarray, p: np.ndarray, windows: Sequence[tuple[float, float]], tol_s: float,
    zone: tuple[float, float] | None = None,
) -> np.ndarray:
    """(tp, fp, fn) de un rally para cada `(r, τ)` de `rtau_combos()` con las probabilidades `p`: (len(combos), 3).

    Las detecciones fuera de `zone` se descartan. Si dos `τ` seleccionan las mismas detecciones se reutiliza el
    resultado (mismo número exacto, no una aproximación).
    """
    out = np.zeros((len(R_GRID) * len(TAU_GRID), 3), dtype=np.int64)
    taus_desc = sorted(TAU_GRID, reverse=True)
    i = 0
    for r in R_GRID:
        keep = suppress(cand_t, p, r) if len(cand_t) else np.zeros(0, dtype=int)
        kt, kp = cand_t[keep], p[keep]
        if zone is not None:
            inz = (kt >= zone[0]) & (kt <= zone[1])
            kt, kp = kt[inz], kp[inz]
        last_n, last = -1, None
        for tau in taus_desc:
            sel = kp >= tau
            n_sel = int(sel.sum())
            if n_sel != last_n:
                last = match_windows(windows, kt[sel], tol_s).counts
                last_n = n_sel
            out[i] = last
            i += 1
    return out
