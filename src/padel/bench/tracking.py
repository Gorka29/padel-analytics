"""Métricas de tracking multi-objeto: HOTA, IDF1 y CLEAR-MOT (MOTA, ID switches, fragmentaciones).

Reimplementación en numpy/scipy de las definiciones que usa TrackEval (Luiten et al., IJCV 2021;
Ristani et al. 2016; Bernardin y Stiefelhagen 2008). No se copia código: TrackEval no es dependencia
de producto (decisión en ADR-010). La comparación cruzada vive en los tests (T-136): `tests/test_trackeval_crosscheck.py`
compara estas métricas con TrackEval a 1e-6 (referencia congelada en `tests/data/trackeval_t136.json`; el extra
opcional `[bench]` sólo lo usan los tests vivos y el CI). Diferencias deliberadas: sin GT, NaN donde TrackEval da 0.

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
from scipy.stats import norm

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
            co[np.ix_(gi, pi)] += f.sim >= threshold  # sin eps, como TrackEval (T-136, D4); CLEAR y HOTA sí lo llevan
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


def idsw_events(frames: list[TrackFrame], threshold: float = MATCH_THRESHOLD) -> list[tuple[int, int, int, int]]:
    """Cada ID switch de `clear`, con su misma pasada: `(k, g, p_old, p_new)`, con `k` la posición en `frames` y los
    ids ORIGINALES de `frames` (no los densos): la identidad GT `g` que estaba emparejada con la predicción `p_old`
    pasa a emparejarse con `p_new` (T-259)."""
    ng, _, idx = _index(frames)
    last = np.full(ng, -1)
    last_id = [0] * ng  # id original de la última predicción emparejada con cada GT
    prev = np.full(ng, -1)
    out: list[tuple[int, int, int, int]] = []
    for k, (f, (gi, pi)) in enumerate(zip(frames, idx, strict=True)):
        if len(gi) == 0 or len(pi) == 0:
            continue
        score = f.sim + 1000.0 * (prev[gi][:, None] == pi[None, :])
        score[f.sim < threshold - _EPS] = 0
        r, c = linear_sum_assignment(-score)
        ok = f.sim[r, c] >= threshold - _EPS
        r, c = r[ok], c[ok]
        g_m, p_m = gi[r], pi[c]
        for j in np.flatnonzero((last[g_m] >= 0) & (last[g_m] != p_m)):
            out.append((k, int(f.gt_ids[r[j]]), last_id[int(g_m[j])], int(f.pred_ids[c[j]])))
        for j, g in enumerate(g_m.tolist()):
            last_id[g] = int(f.pred_ids[c[j]])
        last[g_m] = p_m
        prev = np.full(ng, -1)
        prev[g_m] = p_m
    return out


def idsw_frames(frames: list[TrackFrame], threshold: float = MATCH_THRESHOLD) -> list[int]:
    """Posición (en `frames`) de cada ID switch de `clear`, con su misma pasada (T-132: diagnóstico del control)."""
    return [k for k, *_ in idsw_events(frames, threshold)]


# ---------------------------------------------------------------------------------------------------------------
# Bootstrap por bloques (T-132, ADR-021). Para clips largos sin rallies marcados (PT100): el bloque es una ventana
# de 900 f (30 s a 30 fps). Cada métrica se descompone en partes aditivas por bloque; un remuestreo suma las
# partes con multiplicidad y recalcula la métrica.
#   - IDF1: coocurrencias GT×pred por bloque; el punto usa la biyección óptima de la secuencia completa. En el IC
#     la biyección se FIJA a esa (recalcularla en cada remuestreo sesga el IC al alza: máximo de funciones lineales
#     = convexo, Jensen). IC condicionado a esa biyección. Exacta es la descomposición aditiva, no el IC.
#   - IDSW y MOTA: contadores por fotograma de la pasada CLEAR sobre la secuencia completa.
#   - HOTA: emparejamiento por fotograma con el alineamiento global de la secuencia completa (FIJO); por
#     remuestreo se recomputan DetA y AssA. Condicionado a ese alineamiento (se declara en los informes).
# ---------------------------------------------------------------------------------------------------------------

BLOCK_FRAMES = 900
BOOTSTRAP_SEED = 132
BLOCK_METRICS = ("IDF1", "HOTA", "IDSW", "MOTA")


def block_ids(frame_idx, size: int = BLOCK_FRAMES) -> np.ndarray:
    """Bloque de cada fotograma: `(índice − primero) // size`; un resto de menos de `size/2` se une al anterior."""
    idx = np.asarray(frame_idx, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    rel = idx - idx[0]
    b = rel // size
    last = int(b.max())
    if last > 0 and int(rel.max()) - last * size + 1 < size / 2:
        b = np.where(b == last, last - 1, b)
    return b


@dataclass
class BlockParts:
    """Partes aditivas por bloque. Las coocurrencias y los emparejamientos de HOTA se guardan por PAR observado
    (T-240: con ids por tramo la matriz densa `(B, G, P)` no cabe en memoria); los pares no observados valen 0 y no
    aportan a ninguna suma, así que el resultado es el mismo que con matrices densas."""

    n_blocks: int
    gt_dets: np.ndarray  # (B,)
    pr_dets: np.ndarray  # (B,)
    n_gt_ids: int  # G
    n_co_cols: int  # C1: predicciones con alguna coocurrencia (índice compacto de `co_pairs[:, 1]`)
    co_pairs: np.ndarray  # (K1, 2) (g, c1) observados con sim ≥ umbral
    co_vals: np.ndarray  # (B, K1)
    tp: np.ndarray  # (B,) CLEAR
    fp: np.ndarray  # (B,)
    idsw: np.ndarray  # (B,)
    h_tp: np.ndarray  # (B, A)
    h_loc: np.ndarray  # (B, A)
    h_pairs: np.ndarray  # (K2, 2) (g, c2) con algún emparejamiento de HOTA (c2 compacto)
    h_vals: np.ndarray  # (B, A, K2)
    h_gtc: np.ndarray  # (B, G) apariciones de cada GT
    h_prc: np.ndarray  # (B, C2) apariciones de cada predicción de las columnas de HOTA

    @property
    def co(self) -> np.ndarray:
        """Matriz densa `(B, G, C1)` de coocurrencias, a petición (tests y diagnóstico; no se usa en el bootstrap)."""
        out = np.zeros((self.n_blocks, self.n_gt_ids, self.n_co_cols))
        if len(self.co_pairs):
            out[:, self.co_pairs[:, 0], self.co_pairs[:, 1]] = self.co_vals
        return out


def _unique_pairs(g: np.ndarray, p: np.ndarray, n_p: int) -> tuple[np.ndarray, np.ndarray]:
    """Pares únicos (g, p) en orden lexicográfico y el índice de cada entrada en ellos."""
    key = g.astype(np.int64) * max(n_p, 1) + p.astype(np.int64)
    u, inv = np.unique(key, return_inverse=True)
    return np.stack([u // max(n_p, 1), u % max(n_p, 1)], axis=1).astype(np.int64), inv.reshape(-1)


def block_parts(frames: list[TrackFrame], blocks, threshold: float = MATCH_THRESHOLD) -> BlockParts:
    blocks = np.asarray(blocks, dtype=np.int64).reshape(-1)
    if len(blocks) != len(frames):
        raise ValueError("blocks y frames con distinta longitud")
    nb = int(blocks.max()) + 1 if len(blocks) else 0
    ng, npr, idx = _index(frames)
    na = len(ALPHAS)
    gt_dets = np.zeros(nb)
    pr_dets = np.zeros(nb)
    gtc = np.zeros((nb, ng))
    prc = np.zeros((nb, npr))
    # alineamiento global de HOTA (como `hota`)
    pmc = np.zeros((ng, npr))
    gcount = np.zeros(ng)
    pcount = np.zeros(npr)
    for f, (gi, pi) in zip(frames, idx, strict=True):
        gcount[gi] += 1
        pcount[pi] += 1
        if f.sim.size:
            denom = f.sim.sum(0)[None, :] + f.sim.sum(1)[:, None] - f.sim
            pmc[np.ix_(gi, pi)] += np.where(denom > _EPS, f.sim / np.where(denom > _EPS, denom, 1), 0.0)
    gas = pmc / np.maximum(gcount[:, None] + pcount[None, :] - pmc, _EPS) if ng and npr else pmc
    tp = np.zeros(nb)
    fp = np.zeros(nb)
    idsw = np.zeros(nb)
    ev_b: list[np.ndarray] = []
    ev_g: list[np.ndarray] = []
    ev_p: list[np.ndarray] = []
    ev_s: list[np.ndarray] = []
    co_b: list[np.ndarray] = []
    co_g: list[np.ndarray] = []
    co_p: list[np.ndarray] = []
    last = np.full(ng, -1)
    prev = np.full(ng, -1)
    for f, (gi, pi), b in zip(frames, idx, blocks, strict=True):
        gt_dets[b] += len(gi)
        pr_dets[b] += len(pi)
        gtc[b, gi] += 1
        prc[b, pi] += 1
        if not f.sim.size:
            fp[b] += len(pi)
            continue
        rr, cc = np.nonzero(f.sim >= threshold)  # las mismas coocurrencias que `identity` (sin eps, T-136 D4)
        co_b.append(np.full(len(rr), b))
        co_g.append(gi[rr])
        co_p.append(pi[cc])
        r, c = linear_sum_assignment(-(gas[np.ix_(gi, pi)] * f.sim))  # HOTA
        ev_b.append(np.full(len(r), b))
        ev_g.append(gi[r])
        ev_p.append(pi[c])
        ev_s.append(f.sim[r, c])
        score = f.sim + 1000.0 * (prev[gi][:, None] == pi[None, :])  # CLEAR (como `clear`)
        score[f.sim < threshold - _EPS] = 0
        r2, c2 = linear_sum_assignment(-score)
        ok = f.sim[r2, c2] >= threshold - _EPS
        g_m, p_m = gi[r2[ok]], pi[c2[ok]]
        tp[b] += len(g_m)
        fp[b] += len(pi) - len(g_m)
        idsw[b] += int(((last[g_m] >= 0) & (last[g_m] != p_m)).sum())
        last[g_m] = p_m
        prev = np.full(ng, -1)
        prev[g_m] = p_m

    def cat(x: list[np.ndarray], dtype=np.int64) -> np.ndarray:
        return np.concatenate(x) if x else np.zeros(0, dtype)

    # coocurrencias del IDF1: sólo pares observados y columnas con alguna
    cb, cg, cp = cat(co_b), cat(co_g), cat(co_p)
    cols1 = np.unique(cp)
    cmap1 = np.full(max(npr, 1), -1, dtype=np.int64)
    cmap1[cols1] = np.arange(len(cols1))
    co_pairs, inv = _unique_pairs(cg, cmap1[cp], len(cols1))
    co_vals = np.zeros((nb, len(co_pairs)))
    np.add.at(co_vals, (cb, inv), 1.0)
    # emparejamientos de HOTA por α
    eb, eg, ep, es = cat(ev_b), cat(ev_g), cat(ev_p), cat(ev_s, float)
    ok0 = es >= ALPHAS[0] - _EPS
    cols2 = np.unique(ep[ok0])
    cmap = np.full(max(npr, 1), -1, dtype=np.int64)
    cmap[cols2] = np.arange(len(cols2))
    h_pairs, inv2 = _unique_pairs(eg[ok0], cmap[ep[ok0]], len(cols2))
    pos = np.full(len(es), -1, dtype=np.int64)
    pos[np.flatnonzero(ok0)] = inv2
    h_tp = np.zeros((nb, na))
    h_loc = np.zeros((nb, na))
    h_vals = np.zeros((nb, na, len(h_pairs)))
    for a, alpha in enumerate(ALPHAS):
        k = es >= alpha - _EPS
        np.add.at(h_tp[:, a], eb[k], 1.0)
        np.add.at(h_loc[:, a], eb[k], es[k])
        np.add.at(h_vals[:, a], (eb[k], pos[k]), 1.0)
    return BlockParts(nb, gt_dets, pr_dets, ng, len(cols1), co_pairs, co_vals, tp, fp, idsw, h_tp, h_loc, h_pairs,
                      h_vals, gtc, prc[:, cols2])


def _hota_from_parts(h_tp, h_loc, h_vals, h_pairs, gtc, prc, n_gt: float, n_pr: float) -> dict[str, float]:
    """HOTA y compañía desde las partes sumadas (con la misma convención de casos límite que `hota`).
    `h_vals` (A, K2) y `h_pairs` (K2, 2): sólo los pares observados (los demás tienen m = 0)."""
    if n_gt == 0:
        nan = float("nan")
        return {"HOTA": nan, "DetA": nan, "AssA": nan, "LocA": nan}
    if n_pr == 0:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 1.0}
    fn, fpp = n_gt - h_tp, n_pr - h_tp
    det_a = h_tp / np.maximum(1.0, h_tp + fn + fpp)
    denom = np.maximum(1.0, gtc[h_pairs[:, 0]][None, :] + prc[h_pairs[:, 1]][None, :] - h_vals)
    ass_a = (h_vals * (h_vals / denom)).sum(axis=1) / np.maximum(1.0, h_tp)
    loc_a = np.maximum(1e-10, h_loc) / np.maximum(1e-10, h_tp)
    return {"HOTA": float(np.sqrt(det_a * ass_a).mean()), "DetA": float(det_a.mean()),
            "AssA": float(ass_a.mean()), "LocA": float(loc_a.mean())}


def _dense_co(parts: BlockParts, w: np.ndarray) -> np.ndarray:
    """Matriz `(G, C1)` de coocurrencias sumadas con pesos `w`."""
    co = np.zeros((parts.n_gt_ids, parts.n_co_cols))
    if len(parts.co_pairs):
        co[parts.co_pairs[:, 0], parts.co_pairs[:, 1]] = w @ parts.co_vals
    return co


def resample_metrics(parts: BlockParts, weights=None, bijection=None) -> dict[str, float]:
    """IDF1, HOTA, IDSW, MOTA y FP con cada bloque contado `weights[b]` veces (por omisión 1: la secuencia entera).

    `bijection` = `(filas, columnas)` de la biyección GT↔predicción para el IDF1 (índices de `parts.co`); por omisión
    se recalcula con los pesos (óptima de la secuencia remuestreada)."""
    w = np.ones(parts.n_blocks) if weights is None else np.asarray(weights, float).reshape(-1)
    n_gt, n_pr = float(w @ parts.gt_dets), float(w @ parts.pr_dets)
    idtp = 0.0
    if parts.n_gt_ids and parts.n_co_cols:
        if bijection is None:
            co = _dense_co(parts, w)
            r, c = linear_sum_assignment(-co)
            idtp = float(co[r, c].sum())
        else:
            col_of = np.full(parts.n_gt_ids, -1, dtype=np.int64)
            col_of[np.asarray(bijection[0], dtype=np.int64)] = np.asarray(bijection[1], dtype=np.int64)
            in_bij = col_of[parts.co_pairs[:, 0]] == parts.co_pairs[:, 1]
            idtp = float((w @ parts.co_vals)[in_bij].sum())
    idf1 = 2 * idtp / max(1.0, 2 * idtp + (n_gt - idtp) + (n_pr - idtp)) if n_gt else float("nan")
    h = _hota_from_parts(
        w @ parts.h_tp, w @ parts.h_loc, np.tensordot(w, parts.h_vals, axes=(0, 0)), parts.h_pairs,
        w @ parts.h_gtc, w @ parts.h_prc, n_gt, n_pr)
    tp, fp, sw = float(w @ parts.tp), float(w @ parts.fp), float(w @ parts.idsw)
    return {"IDF1": idf1, "HOTA": h["HOTA"], "IDSW": sw, "FP": fp,
            "MOTA": (tp - fp - sw) / n_gt if n_gt else float("nan")}


def block_bootstrap(parts: BlockParts, n_boot: int = 2000, seed: int = BOOTSTRAP_SEED, level: float = 0.95,
                    chunk: int = 100, diagnostics: dict[str, dict] | None = None,
                    metrics: tuple[str, ...] = BLOCK_METRICS) -> dict[str, tuple[float, float] | None]:
    """IC de IDF1, HOTA, IDSW y MOTA remuestreando bloques. Con < 2 bloques: None.

    Percentiles con corrección de sesgo (BC, sin aceleración): `z0 = Φ⁻¹(P[remuestreo < punto])` y extremos en los
    cuantiles `Φ(2·z0 ± z)`. IDF1 con biyección fija y HOTA con alineamiento fijo (IC condicionales). El IC se devuelve
    TAL CUAL: no se recorta para contener el punto. HOTA (`m²/(g+p−m)`, convexa en los pesos) sesga el remuestreo al
    alza y BC puede no corregirlo (z0 saturado): entonces el punto puede quedar fuera del IC. Si se pasa `diagnostics`,
    se rellena por métrica con `z0`, `z0_saturated` (p0 en el límite 0,5/n_boot o 1−0,5/n_boot) y `point_outside`.
    """
    if parts.n_blocks < 2:
        return dict.fromkeys(metrics)
    full = _dense_co(parts, np.ones(parts.n_blocks))
    bij = linear_sum_assignment(-full) if full.size else None
    point = resample_metrics(parts)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, parts.n_blocks, size=(n_boot, parts.n_blocks))
    mult = np.zeros((n_boot, parts.n_blocks))
    np.add.at(mult, (np.repeat(np.arange(n_boot), parts.n_blocks), idx.ravel()), 1.0)
    vals: dict[str, list[float]] = {k: [] for k in metrics}
    for s in range(0, n_boot, chunk):
        for w in mult[s:s + chunk]:
            m = resample_metrics(parts, w, bij)
            for k in metrics:
                vals[k].append(m[k])
    out: dict[str, tuple[float, float] | None] = {}
    for k, v in vals.items():
        a = np.asarray(v)
        a = a[np.isfinite(a)]
        if a.size < n_boot // 2:
            out[k] = None
            continue
        theta = point[k]
        if not np.isfinite(theta):
            lo, hi = np.percentile(a, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
            out[k] = (float(lo), float(hi))
            continue
        p0 = (float((a < theta).sum()) + 0.5 * float((a == theta).sum())) / a.size
        p0c = min(max(p0, 0.5 / a.size), 1 - 0.5 / a.size)
        z0 = float(norm.ppf(p0c))
        z = float(norm.ppf((1 + level) / 2))
        lo, hi = np.percentile(a, [100 * norm.cdf(2 * z0 - z), 100 * norm.cdf(2 * z0 + z)])
        out[k] = (float(lo), float(hi))
        if diagnostics is not None:
            diagnostics[k] = {"z0": z0, "z0_saturated": bool(p0c != p0),
                              "point_outside": bool(not (lo <= theta <= hi))}
    return out
