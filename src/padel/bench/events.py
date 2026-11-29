"""Métricas de eventos (golpe, bote, pared): P/R/F1 con tolerancia temporal (protocolo §3).

Emparejamiento húngaro en el tiempo, por tipo de evento, con coste |Δfotogramas|; un par cuenta
como TP si |Δ| ≤ tolerancia (por defecto ±2 fotogramas ≈ ±67 ms a 30 fps). Para los botes con
posición en pista se informa además del error espacial en metros.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from padel.bench.ball import prf

EVENT_TOL_FRAMES = 2


@dataclass(frozen=True)
class Event:
    frame: int
    kind: str  # "hit" | "bounce" | "wall"
    xy: tuple[float, float] | None = None  # posición en pista (m), si se conoce


@dataclass
class EventMatch:
    tp: list[tuple[Event, Event]]  # (gt, pred)
    fp: list[Event]
    fn: list[Event]


def match_events(
    gt: Sequence[Event], pred: Sequence[Event], tol_frames: int = EVENT_TOL_FRAMES
) -> EventMatch:
    tp: list[tuple[Event, Event]] = []
    fp: list[Event] = []
    fn: list[Event] = []
    for kind in sorted({e.kind for e in gt} | {e.kind for e in pred}):
        g = [e for e in gt if e.kind == kind]
        p = [e for e in pred if e.kind == kind]
        used_g, used_p = set(), set()
        if g and p:
            dt = np.abs(np.array([e.frame for e in g])[:, None] - np.array([e.frame for e in p]))
            big = 10**9
            cost = np.where(dt <= tol_frames, dt, big).astype(float)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c, strict=True):
                if dt[i, j] <= tol_frames:
                    tp.append((g[i], p[j]))
                    used_g.add(i)
                    used_p.add(j)
        fn += [e for i, e in enumerate(g) if i not in used_g]
        fp += [e for j, e in enumerate(p) if j not in used_p]
    return EventMatch(tp, fp, fn)


def event_metrics(
    gt: Sequence[Event], pred: Sequence[Event], fps: float | None = None,
    tol_frames: int = EVENT_TOL_FRAMES,
) -> dict[str, float]:
    out: dict[str, float] = {}
    kinds = sorted({e.kind for e in gt} | {e.kind for e in pred})
    allm = match_events(gt, pred, tol_frames)
    for kind in ["all", *kinds]:
        def sel(e, kind=kind):
            return kind == "all" or e.kind == kind

        # el emparejamiento ya es por tipo: basta filtrar el global
        s = prf(sum(sel(g) for g, _ in allm.tp), sum(map(sel, allm.fp)), sum(map(sel, allm.fn)))
        out[f"event_precision[{kind}]"] = s["precision"]
        out[f"event_recall[{kind}]"] = s["recall"]
        out[f"event_f1[{kind}]"] = s["f1"]
    dts = [abs(p.frame - g.frame) for g, p in allm.tp]
    out["event_dt_mean_frames"] = float(np.mean(dts)) if dts else float("nan")
    if fps:
        out["event_dt_mean_ms"] = out["event_dt_mean_frames"] * 1000.0 / fps
    dxy = [
        float(np.hypot(g.xy[0] - p.xy[0], g.xy[1] - p.xy[1]))
        for g, p in allm.tp if g.kind == "bounce" and g.xy is not None and p.xy is not None
    ]
    out["bounce_err_mean_m"] = float(np.mean(dxy)) if dxy else float("nan")
    return out
