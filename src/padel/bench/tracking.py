"""Métricas de tracking multi-objeto: HOTA, IDF1 y CLEAR-MOT (MOTA, ID switches, fragmentaciones).

Reimplementación en numpy/scipy de las definiciones que usa TrackEval (Luiten et al., IJCV 2021;
Ristani et al. 2016; Bernardin y Stiefelhagen 2008). No se copia código: TrackEval no es dependencia
(la comparación cruzada con su implementación es T-136; decisión en ADR-010).

Entrada común: una secuencia de fotogramas, cada uno con los ids de GT, los ids predichos y una
matriz de similitud S ∈ [0, 1] (GT × predicción). Dos constructores:
- `from_boxes`: S = IoU de bounding boxes (píxeles).
- `from_points`: S = max(0, 1 − d / (2·umbral)) con d en metros sobre la pista. Con el umbral del
  protocolo (0,5 m), CLEAR e IDF1 (que emparejan con S ≥ 0,5) aceptan d ≤ 0,5 m, y HOTA integra
  sobre α ∈ {0,05 … 0,95}, es decir, distancias de 0,95 m a 0,05 m.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)  # 19 umbrales, como TrackEval
MATCH_THRESHOLD = 0.5  # similitud mínima para CLEAR e IDF1
_EPS = np.finfo(float).eps


@dataclass
class TrackFrame:
    gt_ids: np.ndarray  # (G,) enteros
    pred_ids: np.ndarray  # (P,) enteros
    sim: np.ndarray  # (G, P) en [0, 1]


def _frame(gt_ids, pred_ids, sim) -> TrackFrame:
    g = np.asarray(gt_ids, dtype=int).reshape(-1)
    p = np.asarray(pred_ids, dtype=int).reshape(-1)
    s = np.asarray(sim, dtype=float).reshape(len(g), len(p))
    if len(set(g.tolist())) != len(g) or len(set(p.tolist())) != len(p):
        raise ValueError("ids repetidos en un mismo fotograma")
    if s.size and (np.nanmin(s) < 0 or np.nanmax(s) > 1 or np.isnan(s).any()):
        raise ValueError("la similitud debe estar en [0, 1]")
    return TrackFrame(g, p, s)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre cajas (N,4) y (M,4) en formato x1, y1, x2, y2."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def from_boxes(frames: Sequence[tuple]) -> list[TrackFrame]:
    """frames: [(gt_ids, gt_boxes (G,4), pred_ids, pred_boxes (P,4)), ...]."""
    return [_frame(gi, pi, box_iou(gb, pb)) for gi, gb, pi, pb in frames]


def point_similarity(gt_xy, pred_xy, threshold_m: float = 0.5) -> np.ndarray:
    gt_xy = np.asarray(gt_xy, float).reshape(-1, 2)
    pred_xy = np.asarray(pred_xy, float).reshape(-1, 2)
    d = np.linalg.norm(gt_xy[:, None, :] - pred_xy[None, :, :], axis=-1)
    return np.clip(1.0 - d / (2.0 * threshold_m), 0.0, 1.0)


def from_points(frames: Sequence[tuple], threshold_m: float = 0.5) -> list[TrackFrame]:
    """frames: [(gt_ids, gt_xy (G,2), pred_ids, pred_xy (P,2)), ...] en metros de pista."""
    return [_frame(gi, pi, point_similarity(gx, px, threshold_m)) for gi, gx, pi, px in frames]


def _index(frames: list[TrackFrame]):
    gt_u = np.unique(np.concatenate([f.gt_ids for f in frames] or [np.zeros(0, int)]))
    pr_u = np.unique(np.concatenate([f.pred_ids for f in frames] or [np.zeros(0, int)]))
    gmap = {v: i for i, v in enumerate(gt_u.tolist())}
    pmap = {v: i for i, v in enumerate(pr_u.tolist())}
    idx = [
        (np.array([gmap[v] for v in f.gt_ids.tolist()], int),
         np.array([pmap[v] for v in f.pred_ids.tolist()], int))
        for f in frames
    ]
    return len(gt_u), len(pr_u), idx


def hota(frames: list[TrackFrame]) -> dict[str, float]:
    """HOTA, DetA, AssA, LocA (medias sobre α) y HOTA(α=0,5)."""
    ng, npr, idx = _index(frames)
    n_gt_dets = sum(len(f.gt_ids) for f in frames)
    n_pr_dets = sum(len(f.pred_ids) for f in frames)
    if n_gt_dets == 0:  # sin GT no hay nada que medir: NaN (→ null en el resultado), no 0 ni 1
        nan = float("nan")
        return {"HOTA": nan, "DetA": nan, "AssA": nan, "LocA": nan, "HOTA@0.5": nan}
    if n_pr_dets == 0:  # GT sin ninguna predicción: todo FN (LocA como TrackEval: 1 sin TP)
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 1.0, "HOTA@0.5": 0.0}

    # 1) puntuación de alineamiento global entre pares de ids (sim-IoU acumulada)
    pmc = np.zeros((ng, npr))
    gt_count = np.zeros(ng)
    pr_count = np.zeros(npr)
    for f, (gi, pi) in zip(frames, idx, strict=True):
        gt_count[gi] += 1
        pr_count[pi] += 1
        if f.sim.size:
            denom = f.sim.sum(0)[None, :] + f.sim.sum(1)[:, None] - f.sim
            sim_iou = np.where(denom > _EPS, f.sim / np.where(denom > _EPS, denom, 1), 0.0)
            pmc[np.ix_(gi, pi)] += sim_iou
    gas = pmc / (gt_count[:, None] + pr_count[None, :] - pmc)

    # 2) emparejamiento por fotograma maximizando alineamiento global × similitud
    na = len(ALPHAS)
    tp = np.zeros(na)
    loc = np.zeros(na)
    matches = np.zeros((na, ng, npr))
    for f, (gi, pi) in zip(frames, idx, strict=True):
        if not f.sim.size:
            continue
        score = gas[np.ix_(gi, pi)] * f.sim
        r, c = linear_sum_assignment(-score)
        s = f.sim[r, c]
        for a, alpha in enumerate(ALPHAS):
            ok = s >= alpha - _EPS
            tp[a] += ok.sum()
            loc[a] += s[ok].sum()
            matches[a, gi[r[ok]], pi[c[ok]]] += 1

    # 3) métricas por α
    fn = n_gt_dets - tp
    fp = n_pr_dets - tp
    det_a = tp / np.maximum(1.0, tp + fn + fp)
    ass_a = np.zeros(na)
    for a in range(na):
        m = matches[a]
        ass_iou = m / np.maximum(1.0, gt_count[:, None] + pr_count[None, :] - m)
        ass_a[a] = (m * ass_iou).sum() / max(1.0, tp[a])
    # como TrackEval: max(1e-10, loc) / max(1e-10, TP) → 1 en los α sin ningún TP
    loc_a = np.maximum(1e-10, loc) / np.maximum(1e-10, tp)
    h = np.sqrt(det_a * ass_a)
    i05 = int(np.argmin(np.abs(ALPHAS - 0.5)))
    return {
        "HOTA": float(h.mean()), "DetA": float(det_a.mean()), "AssA": float(ass_a.mean()),
        "LocA": float(loc_a.mean()), "HOTA@0.5": float(h[i05]),
    }


def identity(frames: list[TrackFrame], threshold: float = MATCH_THRESHOLD) -> dict[str, float]:
    """IDF1, IDP, IDR con la biyección global de ids que maximiza los IDTP."""
    ng, npr, idx = _index(frames)
    n_gt = sum(len(f.gt_ids) for f in frames)
    n_pr = sum(len(f.pred_ids) for f in frames)
    co = np.zeros((ng, npr))
    for f, (gi, pi) in zip(frames, idx, strict=True):
        if f.sim.size:
            co[np.ix_(gi, pi)] += f.sim >= threshold - _EPS
    idtp = 0.0
    if co.size:
        r, c = linear_sum_assignment(-co)
        idtp = float(co[r, c].sum())
    idfn, idfp = n_gt - idtp, n_pr - idtp
    if n_gt == 0:
        nan = float("nan")
        return {"IDF1": nan, "IDP": nan, "IDR": nan, "IDTP": 0.0, "IDFN": 0.0, "IDFP": idfp}
    return {
        "IDF1": 2 * idtp / max(1.0, 2 * idtp + idfn + idfp),
        "IDP": idtp / max(1.0, idtp + idfp),
        "IDR": idtp / max(1.0, idtp + idfn),
        "IDTP": idtp, "IDFN": idfn, "IDFP": idfp,
    }


def clear(frames: list[TrackFrame], threshold: float = MATCH_THRESHOLD) -> dict[str, float]:
    """MOTA, MOTP, ID switches y fragmentaciones (CLEAR-MOT), con la semántica de TrackEval.

    - Emparejamiento por fotograma con preferencia (bonus) por el par del fotograma anterior.
    - Los fotogramas sin GT o sin ninguna predicción no cuentan como «anterior»: se saltan sin
      romper la continuidad (como `clear.py`).
    - IDSW: un GT emparejado con un id distinto del último con que lo estuvo.
    - Frag: por GT, (nº de veces que pasa de no seguido a seguido) − 1, sumado.
    - MOTA = (TP − FP − IDSW) / nº de GT; sin GT → NaN.
    """
    ng, _, idx = _index(frames)
    n_gt = sum(len(f.gt_ids) for f in frames)
    n_pr = sum(len(f.pred_ids) for f in frames)
    tp = idsw = 0
    motp = 0.0
    last = np.full(ng, -1)  # último id predicho emparejado alguna vez con cada GT
    prev = np.full(ng, -1)  # emparejado en el último fotograma evaluado (continuidad y Frag)
    starts = np.zeros(ng, int)  # transiciones «no seguido → seguido» por GT
    for f, (gi, pi) in zip(frames, idx, strict=True):
        if len(gi) == 0 or len(pi) == 0:
            continue
        score = f.sim + 1000.0 * (prev[gi][:, None] == pi[None, :])
        score[f.sim < threshold - _EPS] = 0
        r, c = linear_sum_assignment(-score)
        ok = f.sim[r, c] >= threshold - _EPS
        r, c = r[ok], c[ok]
        g_m, p_m = gi[r], pi[c]
        tp += len(r)
        motp += float(f.sim[r, c].sum())
        sw = (last[g_m] >= 0) & (last[g_m] != p_m)
        idsw += int(sw.sum())
        last[g_m] = p_m
        not_prev = prev < 0
        prev = np.full(ng, -1)
        prev[g_m] = p_m
        starts += not_prev & (prev >= 0)
    frag = int(np.sum(starts[starts > 0] - 1))
    fn, fp = n_gt - tp, n_pr - tp
    return {
        "MOTA": (tp - fp - idsw) / n_gt if n_gt else float("nan"),
        "MOTP": motp / tp if tp else float("nan"),
        "IDSW": float(idsw), "Frag": float(frag),
        "CLR_TP": float(tp), "CLR_FN": float(fn), "CLR_FP": float(fp),
    }


def tracking_metrics(frames: list[TrackFrame]) -> dict[str, float]:
    return {**hota(frames), **identity(frames), **clear(frames)}
