"""Puntos desde saques en simulación (T-301, escenarios SC1–SC8 del diseño).

Partidos `build_match(m, preserve=True)`, jugadores observados y eventos degradados de T-300. La verdad de un punto va
de su PRIMER saque (`Match.serves`) a `RallyTruth.t_end` y la mitad ganadora sale de `Match.transforms` (el ganador de
`RallyTruth` no se refleja al girar el rally).

Cuatro variantes: sin alterar, hueco de pelota a mitad del punto (`hole`), saque siguiente quitado (`drop`) y sin
pelota (`noball`: saques sólo con jugadores y puntos sin eventos). Lo que no depende de los umbrales de parada
(partido, `player_tracks`, saques) se calcula una sola vez por partido y `rep`.
"""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import replace

import numpy as np
from rally_scenarios import SIDES_SIM, Match, _rally
from serve_detect_scenarios import degraded, match, observe_players

from padel.analytics.serve_points import ServePointParams, points_from_serves
from padel.analytics.serves import ServeResult, player_tracks, serves_from_tracks
from padel.bench.serve_marks import PointMark
from padel.bench.serve_points_real import EmittedPoint, assign_points, score_points

VARIANTS = ("clean", "hole", "drop", "noball")
REPS = range(5)
TOL_S = 0.5
DEFAULT = ServePointParams()
JOIN_ALL = replace(DEFAULT, stop_s=float("inf"))  # control de SC7: unir todo
FIRST_ONLY = replace(DEFAULT, stop_speed_ms=float("inf"), stop_s=0.5)  # control de SC7: sólo el primer fragmento


def truth_points(mt: Match) -> list[PointMark]:
    """Una «marca» por punto: del primer saque al fin del rally, con la mitad que gana ya reflejada."""
    first: dict[int, float] = {}
    for s in mt.serves:
        first.setdefault(s.point, s.t)
    out = []
    for k, r in enumerate(mt.truth):
        near = (r.winner == "T1") != mt.transforms[k][1]
        out.append(PointMark(k, first[k], r.t_end, "cercana" if near else "lejana", "", "", ""))
    return out


def holes(mt: Match, rep: int) -> dict[int, tuple[float, float]]:
    """`{punto: (a, b)}`: hueco de 3–6 s sin pelota en cada rally que dura al menos `g + 3` s."""
    rng = np.random.default_rng([26, mt.m, 3000 + rep])
    out = {}
    for k, r in enumerate(mt.truth):
        g, u = float(rng.uniform(3.0, 6.0)), float(rng.random())
        duration = r.t_end - r.t0
        if duration >= g + 3.0:
            a = r.t0 + 1.5 + u * (duration - g - 3.0)
            out[k] = (a, a + g)
    return out


def removed_points(mt: Match, rep: int) -> set[int]:
    off = int(np.random.default_rng([26, mt.m, 4000 + rep]).integers(1, 3))
    return {k for k in range(1, len(mt.truth)) if (k - off) % 2 == 0}


def _serves(mt: Match, tracks, events, seen) -> ServeResult:
    return serves_from_tracks(mt.t, tracks, events, seen)


def case(m: int, fps: float, rep: int, variants: tuple[str, ...]) -> tuple:
    """`(partido, tracks, {variante: (saques, eventos, pelota vista, puntos afectados)})`."""
    mt = match(m, fps)
    tracks = player_tracks(mt.t, observe_players(m, fps, rep))
    events = degraded(m, fps, rep)
    every = set(range(len(mt.truth)))
    out = {}
    clean = None
    if {"clean", "drop"} & set(variants):
        clean = _serves(mt, tracks, events, mt.seen)
    for v in variants:
        if v == "clean":
            out[v] = (clean, events, mt.seen, every)
        elif v == "drop":
            gone = removed_points(mt, rep)
            times = [s.t for s in mt.serves if s.point in gone]
            kept = [s for s in clean.serves if all(abs(s.t - x) > TOL_S for x in times)]
            out[v] = (replace(clean, serves=kept), events, mt.seen, {k - 1 for k in gone})
        elif v == "hole":
            gaps = holes(mt, rep)
            seen = mt.seen.copy()
            for a, b in gaps.values():
                seen[(mt.t >= a) & (mt.t < b)] = False
            cut = [e for e in events if not any(a <= e.t < b for a, b in gaps.values())]
            out[v] = (_serves(mt, tracks, cut, seen), cut, seen, set(gaps))
        elif v == "noball":
            out[v] = (serves_from_tracks(mt.t, tracks), None, None, every)
        else:
            raise ValueError(f"variante desconocida: {v}")
    return mt, tracks, out


def split_faults(mt: Match, truth: list[PointMark], emitted: list[EmittedPoint]) -> int:
    """SC2: puntos con primer saque fallado que solapan con dos o más emitidos."""
    faulted = {x.point for x in mt.serves if x.kind == "first_fault"}
    return sum(sum(min(m.fin, p.end) > max(m.inicio, p.start) for p in emitted) >= 2
               for k, m in enumerate(truth) if k in faulted)


def _emitted(mt: Match, tracks, data: tuple, params: ServePointParams) -> list[EmittedPoint]:
    serves, events, seen, _ = data
    result = points_from_serves(serves, mt.t, tracks, events, seen, SIDES_SIM, params)
    return [EmittedPoint(p.point.start, p.point.end, p.serve_times, p.point.loser_half) for p in result.points]


def split_job(args: tuple[int, float, list[ServePointParams]]) -> list[list[int]]:
    """SC2 de un partido: `[por parámetros][por rep]`. Vacía las cachés al acabar (son 130 partidos a dos fps)."""
    m, fps, params = args
    out: list[list[int]] = [[] for _ in params]
    for rep in REPS:
        mt, tracks, data = case(m, fps, rep, ("clean",))
        truth = truth_points(mt)
        for row, p in zip(out, params):
            row.append(split_faults(mt, truth, _emitted(mt, tracks, data["clean"], p)))
    for cached in (match, observe_players, degraded, _rally):
        cached.cache_clear()
    return out


def evaluate_case(mt: Match, tracks, data: tuple, params: ServePointParams) -> dict[str, int]:
    """Recuentos de un partido y una `rep` para una variante."""
    affected = data[3]
    emitted = _emitted(mt, tracks, data, params)
    truth = truth_points(mt)
    s = score_points(truth, emitted, cut_s=-np.inf, tol_s=1.0, fp_margin_s=np.inf)
    assign = assign_points([(m.inicio, m.fin) for m in truth], [(p.start, p.end) for p in emitted])
    c = {"n": len(truth), "emitted": s["emitted"], "tp": s["tp"], "fp": s["fp"], "affected": len(affected),
         "end_ok": 0, "start_ok": 0, "winner_ok": 0, "winner_wrong": 0, "winner_unknown": 0,
         "split": split_faults(mt, truth, emitted)}
    seen_points: set[int] = set()
    for k, (m, j) in enumerate(zip(truth, assign)):
        point = None if j is None else emitted[j]
        if point is not None:
            if j not in seen_points:  # el inicio sólo vale para la primera verdad de su emitido
                c["start_ok"] += abs(point.start - m.inicio) <= TOL_S
            seen_points.add(j)
            c["end_ok"] += k in affected and abs(point.end - m.fin) <= TOL_S
        if point is None or point.loser_half is None:
            c["winner_unknown"] += 1
        else:
            winner = "cercana" if point.loser_half == "far" else "lejana"
            c["winner_ok" if winner == m.ganador else "winner_wrong"] += 1
    return c


def _job(args: tuple) -> list[dict[str, dict[str, int]]]:
    m, fps, rep, requests = args
    variants = tuple(dict.fromkeys(v for _, vs in requests for v in vs))
    mt, tracks, data = case(m, fps, rep, variants)
    return [{v: evaluate_case(mt, tracks, data[v], params) for v in vs} for params, vs in requests]


def evaluate(matches: range, requests: list[tuple[ServePointParams, tuple[str, ...]]], fps: float = 25.0,
             pool: Executor | None = None) -> list[dict[str, list[dict[str, int]]]]:
    """Por cada petición `(parámetros, variantes)`, los recuentos de cada variante sumados sobre `matches` por `rep`.

    Con `pool` se reparte por partido y `rep`; el resultado es el mismo que en serie (el orden lo fija la lista)."""
    jobs = [(m, fps, rep, requests) for m in matches for rep in REPS]
    res = list(map(_job, jobs) if pool is None else pool.map(_job, jobs))
    n = len(REPS)
    out = []
    for i, (_, variants) in enumerate(requests):
        by_variant = {}
        for v in variants:
            rows = [[res[k * n + rep][i][v] for k in range(len(matches))] for rep in REPS]
            by_variant[v] = [{key: sum(c[key] for c in row) for key in row[0]} for row in rows]
        out.append(by_variant)
    return out


def mean(per_rep: list[dict[str, int]], num: str, den: str) -> float:
    """Media de las 5 `rep` de `num / den`."""
    return float(np.mean([c[num] / c[den] if c[den] else 0.0 for c in per_rep]))


def precision(per_rep: list[dict[str, int]]) -> float:
    return float(np.mean([c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0 for c in per_rep]))


REQUESTS = [(DEFAULT, ("clean", "hole", "drop", "noball")), (JOIN_ALL, ("drop",)), (FIRST_ONLY, ("hole",))]


def figures(results: list[dict]) -> dict[str, object]:
    """Las cifras de SC1–SC7 a partir de `evaluate(..., REQUESTS)`."""
    main, join, first = results
    clean = main["clean"]
    return {
        "SC1 recall": mean(clean, "tp", "n"), "SC1 precision": precision(clean),
        "SC1 inicio": mean(clean, "start_ok", "n"), "SC2 partidos": [c["split"] for c in clean],
        "SC4 fin": mean(clean, "end_ok", "n"), "SC4 ganador ok": mean(clean, "winner_ok", "n"),
        "SC4 ganador mal": mean(clean, "winner_wrong", "n"),
        "SC4 ganador desconocido": mean(clean, "winner_unknown", "n"),
        "SC5 fin con hueco": mean(main["hole"], "end_ok", "affected"),
        "SC6 fin sin saque siguiente": mean(main["drop"], "end_ok", "affected"),
        "SC7 unir todo en SC6": mean(join["drop"], "end_ok", "affected"),
        "SC7 primer fragmento en SC5": mean(first["hole"], "end_ok", "affected"),
        "fin sin pelota": mean(main["noball"], "end_ok", "affected"),
    }


_MINIMUM = {"SC1 recall": 0.97, "SC1 precision": 0.97, "SC1 inicio": 0.95, "SC4 fin": 0.85,
            "SC5 fin con hueco": 0.80, "SC6 fin sin saque siguiente": 0.80}
_MAXIMUM = {"SC7 unir todo en SC6": 0.10, "SC7 primer fragmento en SC5": 0.10}


def failures(f: dict[str, object]) -> dict[str, object]:
    """Umbrales incumplidos («SCn cifra» → valor). El ganador y el fin sin pelota son informativos."""
    out = {k: f[k] for k, v in _MINIMUM.items() if f[k] < v}
    out.update({k: f[k] for k, v in _MAXIMUM.items() if f[k] > v})
    if any(f["SC2 partidos"]):
        out["SC2 partidos"] = f["SC2 partidos"]
    return out
