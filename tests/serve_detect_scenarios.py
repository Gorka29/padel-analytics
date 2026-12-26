"""Observación de jugadores y puntuación de saques sobre los partidos con fase previa (T-300, diseño D7 y D8)."""

from __future__ import annotations

import functools

import numpy as np
from rally_scenarios import Match, build_match, degrade

from padel.analytics.serves import ServeParams, ServeResult, detect_serves
from padel.court import CourtCalibration

TOL_S = 0.5
CLOSE_S = 0.2
_NAMES = ("P1", "P2", "P3", "P4")


@functools.cache
def match(m: int, fps: float = 25.0) -> Match:
    return build_match(m, fps, preserve=True)


@functools.cache
def observe_players(m: int, fps: float, rep: int, sigma_px: float = 2.5, p_drop: float = 0.10,
                    burst_per_min: float = 1.0, burst_s: tuple[float, float] = (0.5, 1.0)) -> np.ndarray:
    """(n, 4, 2): pies proyectados con la cámara, ruido en píxeles y vuelta a pista con la homografía; en cada
    fotograma con probabilidad `p_drop` falta un jugador, más ráfagas por jugador; orden barajado."""
    mt = match(m, fps)
    cam = mt.cam
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    rng = np.random.default_rng([26, m, 2000 + rep])
    n = len(mt.t)
    xy = np.stack([mt.players_xy[p] for p in _NAMES], axis=1)
    uv = cam.project(xy.reshape(-1, 2)) + rng.normal(0.0, sigma_px, (n * 4, 2))
    out = calib.to_court(uv).reshape(n, 4, 2)
    lost = np.flatnonzero(rng.random(n) < p_drop)
    out[lost, rng.integers(4, size=len(lost))] = np.nan
    for player in range(4):
        for _ in range(rng.poisson(burst_per_min * n / fps / 60.0)):
            a = int(rng.integers(n))
            out[a : a + round(float(rng.uniform(*burst_s)) * fps), player] = np.nan
    order = np.argsort(rng.random((n, 4)), axis=1)
    return np.take_along_axis(out, order[:, :, None], axis=1)


@functools.cache
def degraded(m: int, fps: float, rep: int, drop_serves: bool = False):
    return degrade(match(m, fps), rep, drop_serves=drop_serves)[0]


DEFAULT = ServeParams()


def detect(m: int, rep: int, ball: bool, fps: float = 25.0, params: ServeParams = DEFAULT,
           drop_serves: bool = False) -> ServeResult:
    mt = match(m, fps)
    feet = observe_players(m, fps, rep)
    if not ball:
        return detect_serves(mt.t, feet, params=params)
    return detect_serves(mt.t, feet, events=degraded(m, fps, rep, drop_serves), ball_seen=mt.seen, params=params)


def pair_up(truth_t: list[float], det_t: list[float], tol_s: float) -> dict[int, int]:
    """Uno a uno, el más cercano: pares a ≤ `tol_s` ordenados por |Δt|, luego t de la verdad y de la detección."""
    pairs = sorted((abs(a - b), a, b, i, j) for i, a in enumerate(truth_t) for j, b in enumerate(det_t)
                   if abs(a - b) <= tol_s)
    out: dict[int, int] = {}
    used: set[int] = set()
    for *_, i, j in pairs:
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def evaluate_serves(mt: Match, result: ServeResult, tol_s: float = TOL_S) -> dict[str, int]:
    """Recuentos de un partido; `rates` los convierte en las cifras de SC1–SC4."""
    truth, det = mt.serves, result.serves
    pairs = pair_up([s.t for s in truth], [s.t for s in det], tol_s)
    matched_det = set(pairs.values())
    first = {"first", "first_fault"}
    c = {"n": len(truth), "n_first": sum(s.kind in first for s in truth),
         "n_second": sum(s.kind == "second" for s in truth), "ok": len(pairs),
         "ok_first": sum(truth[i].kind in first for i in pairs),
         "ok_second": sum(truth[i].kind == "second" for i in pairs),
         "det": len(det), "det_first": sum(s.kind in first for s in det),
         "det_second": sum(s.kind == "second" for s in det),
         "det_ok_first": sum(det[j].kind in first for j in matched_det),
         "det_ok_second": sum(det[j].kind == "second" for j in matched_det),
         "close": sum(abs(truth[i].t - det[j].t) <= CLOSE_S for i, j in pairs.items()),
         "half_ok": sum(truth[i].half == det[j].half for i, j in pairs.items()),
         "side_ok": sum(truth[i].side == det[j].side for i, j in pairs.items()),
         "faults": 0, "faults_ok": 0, "points": len({s.point for s in truth})}
    second_of = {s.point: i for i, s in enumerate(truth) if s.kind == "second"}
    for i, s in enumerate(truth):
        if s.kind != "first_fault":
            continue
        c["faults"] += 1
        j, k = pairs.get(i), pairs.get(second_of[s.point])
        c["faults_ok"] += (j is not None and k is not None and det[j].kind == "first_fault"
                           and det[k].kind == "second" and det[j].point == det[k].point)
    by_truth: dict[int, set[int]] = {}
    by_det: dict[int, set[int]] = {}
    for i, j in pairs.items():
        by_truth.setdefault(truth[i].point, set()).add(det[j].point)
        by_det.setdefault(det[j].point, set()).add(truth[i].point)
    c["double"] = sum(len(v) >= 2 for v in by_truth.values())
    c["merged"] = sum(len(v) >= 2 for v in by_det.values())
    return c


def total(counts: list[dict[str, int]]) -> dict[str, int]:
    return {k: sum(c[k] for c in counts) for k in counts[0]}


def rates(c: dict[str, int]) -> dict[str, float]:
    def div(a: int, b: int) -> float:
        return a / b if b else 0.0

    return {"recall": div(c["ok"], c["n"]), "recall_first": div(c["ok_first"], c["n_first"]),
            "recall_second": div(c["ok_second"], c["n_second"]), "precision": div(c["ok"], c["det"]),
            "precision_first": div(c["det_ok_first"], c["det_first"]),
            "precision_second": div(c["det_ok_second"], c["det_second"]), "close": div(c["close"], c["ok"]),
            "half": div(c["half_ok"], c["ok"]), "side": div(c["side_ok"], c["ok"]),
            "faults": div(c["faults_ok"], c["faults"]), "merged": div(c["merged"], c["points"])}


def evaluate_set(matches: range, rep: int, ball: bool, fps: float = 25.0, params: ServeParams = DEFAULT,
                 drop_serves: bool = False) -> dict[str, int]:
    """Recuentos sumados de varios partidos para una `rep`."""
    return total([evaluate_serves(match(m, fps), detect(m, rep, ball, fps, params, drop_serves)) for m in matches])


def mean_rates(per_rep: list[dict[str, int]]) -> dict[str, float]:
    """«Media»: media de las cifras agregadas de cada `rep`."""
    r = [rates(c) for c in per_rep]
    return {k: float(np.mean([x[k] for x in r])) for k in r[0]}
