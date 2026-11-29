"""Métricas de detección de pelota (protocolo §3): P/R/F1 a 4, 8 y 15 px normalizados a 1080p + AP.

Reglas:
- Un TP como máximo por fotograma y GT (una pelota por fotograma).
- Las distancias se normalizan a 1080p: d_1080 = d · 1080 / alto_de_imagen.
- Fotograma sin pelota visible y con predicción → FP. Con pelota y sin predicción → FN.
  Con ambas pero a más de la tolerancia → FP y FN (la predicción está en otro sitio).
- Error de posición (media, mediana, % < 5 px) sólo sobre los TP de la tolerancia de referencia.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

TOLERANCES_PX = (4.0, 8.0, 15.0)
REFERENCE_HEIGHT = 1080


@dataclass
class BallCounts:
    """Contadores por fotograma (para agregarlos por rally en el bootstrap)."""

    tp: np.ndarray  # (N,) 0/1
    fp: np.ndarray
    fn: np.ndarray


def _xy(p) -> tuple[float, float] | None:
    if p is None:
        return None
    return (float(p[0]), float(p[1]))


def ball_distances(
    gt: Sequence, pred: Sequence, image_height: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (hay_gt, hay_pred, distancia normalizada a 1080p; NaN si falta alguno)."""
    if len(gt) != len(pred):
        raise ValueError(f"GT y predicción con distinto número de fotogramas ({len(gt)} ≠ {len(pred)})")
    if image_height <= 0:
        raise ValueError("image_height debe ser > 0")
    scale = REFERENCE_HEIGHT / image_height
    has_gt = np.array([g is not None for g in gt])
    has_pr = np.array([p is not None for p in pred])
    d = np.full(len(gt), np.nan)
    for k, (g, p) in enumerate(zip(gt, pred, strict=True)):
        if g is not None and p is not None:
            g, p = _xy(g), _xy(p)
            d[k] = np.hypot(g[0] - p[0], g[1] - p[1]) * scale
    return has_gt, has_pr, d


def ball_counts(gt, pred, image_height: int, tol_px: float) -> BallCounts:
    has_gt, has_pr, d = ball_distances(gt, pred, image_height)
    tp = has_gt & has_pr & (d <= tol_px)
    fp = has_pr & ~tp
    fn = has_gt & ~tp
    return BallCounts(tp.astype(int), fp.astype(int), fn.astype(int))


def prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    """P/R/F1; NaN (→ null) si el denominador es 0: no medible no es lo mismo que 0."""
    nan = float("nan")
    p = tp / (tp + fp) if tp + fp else nan
    r = tp / (tp + fn) if tp + fn else nan
    d = 2 * tp + fp + fn
    return {"precision": p, "recall": r, "f1": 2 * tp / d if d else nan}


def average_precision(gt, pred, conf: Sequence[float], image_height: int, tol_px: float) -> float:
    """AP (interpolación en todos los puntos) ordenando las predicciones por confianza.

    Sin GT con pelota el recall no está definido → NaN. Con confianzas empatadas se respeta el
    orden de los fotogramas (orden estable), como hacen las implementaciones habituales.
    """
    has_gt, has_pr, d = ball_distances(gt, pred, image_height)
    n_gt = int(has_gt.sum())
    if n_gt == 0:
        return float("nan")
    conf = np.asarray(conf, float)
    order = [k for k in np.argsort(-conf, kind="stable") if has_pr[k]]
    if not order:
        return 0.0
    is_tp = np.array([has_gt[k] and d[k] <= tol_px for k in order], float)
    ctp = np.cumsum(is_tp)
    cfp = np.cumsum(1 - is_tp)
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp)
    # envolvente monótona y área bajo la curva P-R
    mrec = np.concatenate([[0.0], recall, [recall[-1]]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))


def ball_metrics(
    gt, pred, image_height: int, conf: Sequence[float] | None = None,
    tolerances: Sequence[float] = TOLERANCES_PX, position_tol_px: float = 8.0,
) -> dict[str, float]:
    """Todas las métricas de pelota del protocolo para una secuencia."""
    out: dict[str, float] = {}
    for tol in tolerances:
        c = ball_counts(gt, pred, image_height, tol)
        m = prf(c.tp.sum(), c.fp.sum(), c.fn.sum())
        key = f"{tol:g}px"
        out[f"precision@{key}"] = m["precision"]
        out[f"recall@{key}"] = m["recall"]
        out[f"f1@{key}"] = m["f1"]
        if conf is not None:
            out[f"ap@{key}"] = average_precision(gt, pred, conf, image_height, tol)
    _, _, d = ball_distances(gt, pred, image_height)
    tp_d = d[np.isfinite(d) & (d <= position_tol_px)]
    out["pos_err_mean_px"] = float(tp_d.mean()) if tp_d.size else float("nan")
    out["pos_err_median_px"] = float(np.median(tp_d)) if tp_d.size else float("nan")
    out["pos_err_lt5px_frac"] = float((tp_d < 5).mean()) if tp_d.size else float("nan")
    return out
