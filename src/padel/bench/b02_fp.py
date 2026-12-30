"""T-245: de dónde salen los FP a nivel cero de B-02 y cuánto cambian las cifras con la semilla de `simdet`. Sin E/S.

`scripts/research/pt100_b02_fp.py` carga este módulo POR RUTA con el `padel` de T-240 (commit `329271e`), así que sólo
puede usar lo que ya existía entonces.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from padel.bench import b02, pt100, tracking
from padel.bench import gt_identity as gi
from padel.tracking.players import ground_position

# En orden de precedencia: gana la primera que se cumple. `otro` es el resto, así que la lista es exhaustiva.
CAUSES = ("gt_no4", "salto_15f", "sin_deteccion", "origen_ignorado", "apoyo_1_tobillo", "apoyo_0_tobillos",
          "apoyo_2_tobillos", "otro")
ON_DETECTION_M = 1e-6  # una predicción a más de esto de todo punto de apoyo no está sobre ninguna detección
ANKLE_CONF = 0.5  # el `min_kp_conf` de `ground_position`
ANKLES = (15, 16)
SEEDS = (132, 133, 134, 135, 136)  # las semillas 0–4 del criterio; la 0 es `simdet.SEED`, la de T-240


def seed_summary(values, ci95) -> dict[str, Any]:
    """Media, mínimo y máximo sobre las semillas, y cuántas caen fuera del IC95 (por bloques) de la semilla 0."""
    v = np.asarray(values, float)
    out = None if ci95 is None else int(((v < ci95[0]) | (v > ci95[1])).sum())
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n_outside_ci95": out}


def order_changes(cells: dict) -> list[dict[str, Any]]:
    """`cells`: celda → {semilla: (IDF1 nuestro, IDF1 del otro)}. Celdas donde alguna semilla no tiene el signo de
    nuestro − otro de la semilla 0; un empate exacto cuenta como cambio y se nombra."""
    out = []
    for cell, by_seed in cells.items():
        sign = {s: float(np.sign(by_seed[s][0] - by_seed[s][1])) for s in SEEDS}
        changed = [s for s in SEEDS if sign[s] == 0 or sign[s] != sign[SEEDS[0]]]
        if changed:
            out.append({"cell": list(cell), "seeds": changed, "ties": [s for s in SEEDS if sign[s] == 0]})
    return out


def fp_events(frames: list, threshold: float = tracking.MATCH_THRESHOLD) -> list[tuple[int, int]]:
    """Cada FP de `tracking.clear`, con su misma pasada: `(k, j)` = posición en `frames` e índice de la predicción."""
    ng, _, idx = tracking._index(frames)
    prev = np.full(ng, -1)
    out: list[tuple[int, int]] = []
    for k, (f, (ids_g, ids_p)) in enumerate(zip(frames, idx, strict=True)):
        if len(ids_g) == 0 or len(ids_p) == 0:
            out += [(k, j) for j in range(len(ids_p))]
            continue
        score = f.sim + 1000.0 * (prev[ids_g][:, None] == ids_p[None, :])
        score[f.sim < threshold - tracking._EPS] = 0
        r, c = linear_sum_assignment(-score)
        ok = f.sim[r, c] >= threshold - tracking._EPS
        r, c = r[ok], c[ok]
        matched = set(c.tolist())
        out += [(k, j) for j in range(len(ids_p)) if j not in matched]
        prev = np.full(ng, -1)
        prev[ids_g[r]] = ids_p[c]
    return out


def visible_ankles(det) -> int:
    kps = det.keypoints
    if kps is None or len(kps) < 17:
        return 0
    return sum(1 for i in ANKLES if kps[i][2] >= ANKLE_CONF)


def _off(a: np.ndarray, g: np.ndarray) -> bool:
    """¿El apoyo está tan lejos de la GT que `clear` no los emparejaría? (la misma comparación)."""
    sim = tracking.point_similarity(g, a, tracking.MATCH_THRESHOLD)[0, 0]
    return bool(sim < tracking.MATCH_THRESHOLD - tracking._EPS)


def classify_fp(clip: pt100.Pt100Clip, ident: gi.GTIdentity, det_frames: list, seq, b_y: float) -> dict[str, Any]:
    """Causa de cada FP `[tramos]` de `seq`. `det_frames` son las detecciones de ENTRADA (nivel cero: la detección `i`
    de un fotograma es el jugador `i` de la GT).

    `records`: un dict por FP (`frame`, `pred`, `cause`, `conditions`, `support_gap_m`); `exclusive`: cuántos por
    causa; `conditions`: cuántos cumplen cada condición por separado; `support_gap_m`: mediana y máximo de la distancia
    entre el apoyo de la detección de origen y su GT."""
    calib, cam = b02._calibration(clip, b_y)
    dets = {fd.frame: fd.players for fd in det_frames}
    breaks = list(ident.breaks)
    near_break = gi.exclusion_mask(clip.lo, clip.hi, breaks)
    for f in seq.frame_idx.tolist():
        n_det, n_gt = len(dets.get(f, [])), len(clip.frames.get(f, []))
        if n_det != n_gt:
            raise ValueError(f"fotograma {f}: {n_det} detecciones y {n_gt} jugadores en la GT (nivel cero)")
    events = fp_events(tracking.from_points(b02.by_segment(seq, breaks), tracking.MATCH_THRESHOLD))
    cache: dict[int, list] = {}
    records = []
    for k, j in events:
        f = int(seq.frame_idx[k])
        p = np.asarray(seq.frames[k][3][j], float)
        gt = clip.frames.get(f, [])
        if f not in cache:
            cache[f] = [ground_position(d, calib, cam) for d in dets.get(f, [])]
        cands = [(float(np.linalg.norm(p - a)), i) for i, a in enumerate(cache[f]) if a is not None]
        dist, s = min(cands) if cands else (float("inf"), None)
        met = set()
        if len(gt) != gi.N_LABELS:
            met.add("gt_no4")
        if near_break[f - clip.lo]:
            met.add("salto_15f")
        if dist > ON_DETECTION_M:
            met.add("sin_deteccion")
        gap = None
        if s is not None:
            pl = gt[s]
            a = cache[f][s]
            g = pt100.to_ours(pl.loc, b_y)
            gap = float(np.linalg.norm(a - g))
            if ident.labels.get(f, {}).get(pl.ann_id, -1) < 0 or not pt100.inside_extent(clip, pl.loc)[0]:
                met.add("origen_ignorado")
            if _off(a, g):
                n = visible_ankles(dets[f][s])
                met.add(f"apoyo_{n}_{'tobillo' if n == 1 else 'tobillos'}")
        cause = next((c for c in CAUSES if c in met), "otro")
        met.add(cause)
        records.append({"frame": f, "pred": j, "cause": cause, "conditions": sorted(met), "support_gap_m": gap})
    gaps = [r["support_gap_m"] for r in records if r["support_gap_m"] is not None]
    return {"total": len(records), "records": records,
            "exclusive": {c: sum(r["cause"] == c for r in records) for c in CAUSES},
            "conditions": {c: sum(c in r["conditions"] for r in records) for c in CAUSES},
            "support_gap_m": {"median": float(np.median(gaps)) if gaps else None,
                              "max": max(gaps) if gaps else None}}
