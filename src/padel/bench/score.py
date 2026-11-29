"""Puntuación de una predicción frente al GT, ambos en `detections.jsonl` (T-005).

El GT usa el mismo formato que la predicción: la pelota etiquetada con `conf = 1`, los jugadores
con su id de GT en `track_id`, y los rallies en la cabecera: `extra.rallies = [[inicio, fin], …]`
(fotogramas, ambos incluidos). Los eventos van en JSON aparte:
`{"events": [{"frame": 12, "kind": "bounce", "xy": [3.1, 15.2]}, …]}`.

Alineamiento por número de fotograma: un fotograma del GT sin predicción cuenta como «sin
detecciones»; los fotogramas predichos que no están en el GT no se evalúan (se informa de cuántos).
Si la predicción declara `image_size` o `fps`, deben coincidir con los del GT (si no, las
coordenadas o los números de fotograma estarían en otra escala y todo saldría FP + FN en silencio).

Sólo se mide lo que tiene sentido: sin pelota en el GT no hay bloque de pelota; sin jugadores en el
GT no hay bloque de tracking (se anota en `info["skipped"]`). Los fotogramas y eventos fuera de todo
rally cuentan en las métricas puntuales pero no son unidad de remuestreo del bootstrap.

El tracking se evalúa aquí con IoU de cajas en píxeles; el emparejamiento en coordenadas de pista
con 0,5 m (`tracking.from_points`) lo usará B-02 sobre PadelTracker100 (T-132).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import ball as ballm
from padel.bench import events as evm
from padel.bench import stats, tracking
from padel.bench.result import metric
from padel.io import read_detections
from padel.types import FrameDetections

OUTSIDE = "fuera"


def rally_ids(frames: Sequence[int], rallies: Sequence[Sequence[int]] | None) -> list[str]:
    """Id de rally de cada fotograma. Fuera de todo rally → "fuera" (excluido del bootstrap)."""
    if not rallies:
        return ["r0"] * len(frames)
    ranges = []
    for k, r in enumerate(rallies):
        if len(r) != 2 or r[1] < r[0]:
            raise ValueError(f"rally inválido: {r}")
        ranges.append((int(r[0]), int(r[1]), f"r{k}"))
    out = []
    for f in frames:
        hit = [rid for a, b, rid in ranges if a <= f <= b]
        if len(hit) > 1:
            raise ValueError(f"el fotograma {f} está en varios rallies")
        out.append(hit[0] if hit else OUTSIDE)
    return out


def load_events(path: str | Path) -> list[evm.Event]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for e in d["events"]:
        xy = e.get("xy")
        out.append(evm.Event(int(e["frame"]), str(e["kind"]), tuple(xy) if xy is not None else None))
    return out


def _ball_block(gt: list[FrameDetections], pred: dict[int, FrameDetections], height: int,
                groups: list[str], seed: int) -> dict[str, Any]:
    g = [(f.ball.u, f.ball.v) if f.ball else None for f in gt]
    pf = [pred.get(f.frame) for f in gt]
    p = [(x.ball.u, x.ball.v) if x is not None and x.ball else None for x in pf]
    conf = [x.ball.conf if x is not None and x.ball else 0.0 for x in pf]
    raw = ballm.ball_metrics(g, p, height, conf=conf)
    out: dict[str, Any] = {}
    for tol in ballm.TOLERANCES_PX:
        key = f"{tol:g}px"
        c = ballm.ball_counts(g, p, height, tol)
        _, sums = stats.group_sums(np.c_[c.tp, c.fp, c.fn], groups, exclude=[OUTSIDE])
        out[f"ball_f1@{key}"] = metric(raw[f"f1@{key}"],
                                       stats.bootstrap_ci(sums, stats.f1_from_counts, seed=seed))
        out[f"ball_recall@{key}"] = metric(
            raw[f"recall@{key}"], stats.bootstrap_ci(sums, stats.recall_from_counts, seed=seed))
        out[f"ball_precision@{key}"] = metric(raw[f"precision@{key}"])
        out[f"ball_ap@{key}"] = metric(raw[f"ap@{key}"])
    for k in ("pos_err_mean_px", "pos_err_median_px", "pos_err_lt5px_frac"):
        out[f"ball_{k}"] = metric(raw[k])
    return out


def _tracking_block(gt: list[FrameDetections], pred: dict[int, FrameDetections]) -> dict[str, Any]:
    seq = []
    for f in gt:
        pf = pred.get(f.frame)
        pp = [] if pf is None else pf.players
        gp = f.players
        if any(x.track_id is None for x in gp) or any(x.track_id is None for x in pp):
            raise ValueError(f"fotograma {f.frame}: tracking necesita `track_id` en GT y predicción")
        seq.append(([x.track_id for x in gp], [x.bbox for x in gp] or np.zeros((0, 4)),
                    [x.track_id for x in pp], [x.bbox for x in pp] or np.zeros((0, 4))))
    m = tracking.tracking_metrics(tracking.from_boxes(seq))
    keys = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "IDP", "IDR", "MOTA", "MOTP", "IDSW", "Frag")
    return {f"track_{k}": metric(m[k]) for k in keys}


def _events_block(gt_ev, pred_ev, rallies, fps, seed) -> dict[str, Any]:
    raw = evm.event_metrics(gt_ev, pred_ev, fps=fps)
    m = evm.match_events(gt_ev, pred_ev)
    rows = [(1, 0, 0)] * len(m.tp) + [(0, 1, 0)] * len(m.fp) + [(0, 0, 1)] * len(m.fn)
    ev_frames = [g.frame for g, _ in m.tp] + [e.frame for e in m.fp] + [e.frame for e in m.fn]
    ci = None
    if rows:
        groups = rally_ids(ev_frames, rallies)  # el rally del evento, por su fotograma
        _, sums = stats.group_sums(np.array(rows), groups, exclude=[OUTSIDE])
        ci = stats.bootstrap_ci(sums, stats.f1_from_counts, seed=seed)
    out = {k: metric(v) for k, v in raw.items()}
    out["event_f1[all]"] = metric(raw["event_f1[all]"], ci)
    return out


def score(
    gt_path: str | Path,
    pred_path: str | Path,
    *,
    events_gt: str | Path | None = None,
    events_pred: str | Path | None = None,
    latency_ms: Sequence[Sequence[float]] | None = None,
    warmup_s: float = stats.WARMUP_S,
    components: Sequence[str] = ("ball", "tracking", "events", "latency"),
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Devuelve (métricas, información del alineamiento)."""
    gh, gt = read_detections(gt_path)
    ph, pr = read_detections(pred_path)
    if gh.image_size is None:
        raise ValueError("el GT necesita `image_size` en la cabecera (normalización a 1080p)")
    if ph.image_size is not None and tuple(ph.image_size) != tuple(gh.image_size):
        raise ValueError(
            f"image_size de la predicción {ph.image_size} ≠ GT {gh.image_size}: reescala las "
            "coordenadas en el adaptador antes de puntuar"
        )
    if ph.fps is not None and gh.fps is not None and abs(ph.fps - gh.fps) > 1e-6 * gh.fps:
        raise ValueError(f"fps de la predicción ({ph.fps}) ≠ GT ({gh.fps}): fotogramas desalineados")
    pred = {f.frame: f for f in pr}
    frames = [f.frame for f in gt]
    rallies = gh.extra.get("rallies")
    groups = rally_ids(frames, rallies)
    info: dict[str, Any] = {
        "gt_frames": len(gt),
        "pred_frames_matched": sum(f in pred for f in frames),
        "pred_frames_unlabeled": len(set(pred) - set(frames)),
        "rallies": len(set(groups) - {OUTSIDE}),
        "skipped": [],
    }
    out: dict[str, Any] = {}
    if "ball" in components:
        if any(f.ball is not None for f in gt):
            out.update(_ball_block(gt, pred, gh.image_size[1], groups, seed))
        else:
            info["skipped"].append("ball: el GT no tiene pelota")
    if "tracking" in components:
        if any(f.players for f in gt):
            out.update(_tracking_block(gt, pred))
        else:
            info["skipped"].append("tracking: el GT no tiene jugadores")
    if "events" in components and events_gt is not None and events_pred is not None:
        out.update(_events_block(load_events(events_gt), load_events(events_pred), rallies,
                                 gh.fps, seed))
    if "latency" in components and latency_ms is not None:
        out["latency_ms"] = stats.latency_summary(latency_ms, warmup_s=warmup_s)
    return out, info
