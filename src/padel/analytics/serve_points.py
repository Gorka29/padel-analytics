"""Puntos a partir de los saques (T-301, diseño D1–D3): un punto entre dos saques consecutivos.

El primer saque de cada `Serve.point` abre el punto; desde el último (`play_start`) hasta el primer saque del punto
siguiente se buscan el fin y el ganador:

1. Parada: racha de fotogramas CONOCIDOS (≥ 3 filas de jugador finitas en `t` y en `t ± calm_half_s`) con la rapidez
   por debajo de `stop_speed_ms` durante al menos `stop_s`. Sin datos la rapidez de `serves` es 0 y no vale.
2. Los fragmentos de `segment_rallies` de la ventana se unen mientras no haya una parada entre ellos; un hueco sin
   jugadores conocidos no es una parada ni permite unir, y se declara (`unverified_gap`).
3. Causa, mitad y regla salen sólo de `detect_points` sobre el segmento unido. Sin evidencia de pelota, la parada
   fecha el fin (`end_source = "players_stop"`) y nunca da un ganador.

No importa `padel.sim`, no lee `sim_truth` ni `BallEvent.player`. Determinista, en segundos sobre `t`. Con los saques
`no_data` los puntos son `None` (nunca una lista vacía ni los de T-026). Valores por defecto ajustados sólo en
simulación (partidos 10–19, ver `docs/progress/T-301.md`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from padel.analytics.points import Point, PointRules, Sides, detect_points
from padel.analytics.rallies import RallyRules, RallySegment, segment_rallies
from padel.analytics.serves import PlayerTracks, ServeResult
from padel.tracking.ball import BallEvent

SCHEMA = "padel.serve_points/1"
END_SOURCES = ("ball", "players_stop", "none")
_SLACK_S = 1e-3  # `Serve.t` va redondeado a 1e-4: sin holgura, el golpe del saque puede quedar fuera de su ventana
_KNOWN_ROWS = 3
_EPS = 1e-9


@dataclass(frozen=True)
class ServePointParams:
    """Umbrales de la parada (m/s, s) y fracción mínima de fotogramas conocidos en un hueco (fija)."""

    stop_speed_ms: float = 5.0
    stop_s: float = 4.0
    known_frac: float = 0.5


@dataclass(frozen=True)
class ServePoint:
    point: Point  # el de T-022, con `start` = primer saque
    serve_times: tuple[float, ...]  # 1 o 2
    play_start: float  # último saque
    end_source: str  # "ball" | "players_stop" | "none"
    n_fragments: int  # fragmentos de rally unidos
    unverified_gap: bool  # se cortó en un hueco sin jugadores conocidos

    def to_dict(self) -> dict[str, Any]:
        return {"point": self.point.to_dict(), "serve_times": [float(x) for x in self.serve_times],
                "play_start": float(self.play_start), "end_source": self.end_source,
                "n_fragments": int(self.n_fragments), "unverified_gap": bool(self.unverified_gap)}


@dataclass
class ServePointsResult:
    status: str  # el de `ServeResult`
    reason: str | None
    points: list[ServePoint] | None
    params: ServePointParams

    def to_dict(self) -> dict[str, Any]:
        points = None if self.points is None else [p.to_dict() for p in self.points]
        return {"schema": SCHEMA, "status": self.status, "reason": self.reason, "points": points,
                "params": asdict(self.params)}


def _known(t: np.ndarray, tracks: PlayerTracks | None, half_s: float) -> np.ndarray:
    """(n,) fotogramas con ≥ 3 filas finitas en `t` y en `t ± half_s` (dentro de la secuencia)."""
    if tracks is None or not len(t):
        return np.zeros(len(t), bool)
    rows = np.zeros(len(t), int)
    for r in range(tracks.s.shape[1]):
        x = tracks.s[:, r, 0]
        rows += np.isfinite(x) & np.isfinite(np.interp(t - half_s, t, x)) & np.isfinite(np.interp(t + half_s, t, x))
    return (rows >= _KNOWN_ROWS) & (t - half_s >= t[0] - _EPS) & (t + half_s <= t[-1] + _EPS)


def _stops(t: np.ndarray, tracks: PlayerTracks | None, known: np.ndarray,
           params: ServePointParams) -> list[tuple[float, float]]:
    """Paradas `(inicio, fin)` de al menos `stop_s`."""
    if tracks is None:
        return []
    slow = known & (tracks.speed <= params.stop_speed_ms)
    edges = np.flatnonzero(np.diff(np.r_[False, slow, False].astype(int)))
    return [(float(t[a]), float(t[b - 1])) for a, b in zip(edges[::2], edges[1::2])
            if t[b - 1] - t[a] >= params.stop_s - _EPS]


def _join(fragments: Sequence[RallySegment], play_start: float, t: np.ndarray, known: np.ndarray,
          stops: list[tuple[float, float]], params: ServePointParams) -> tuple[list[RallySegment], bool]:
    """Fragmentos que forman el punto y si se cortó en un hueco sin jugadores conocidos."""
    used: list[RallySegment] = []
    prev = play_start
    for f in fragments:
        if any(min(b, f.start) - max(a, prev) >= params.stop_s - _EPS for a, b in stops):
            return used, False
        if f.start - prev >= params.stop_s - _EPS:
            gap = known[np.searchsorted(t, prev - _EPS) : np.searchsorted(t, f.start + _EPS, side="right")]
            if len(gap) and gap.mean() < params.known_frac:
                return used, True
        used.append(f)
        prev = max(prev, f.end)
    return used, False


def _stop_end(stops: list[tuple[float, float]], after: float, limit: float, stop_s: float) -> float | None:
    """Inicio (nunca antes de `after`) de la primera parada con ≥ `stop_s` por delante y dentro de la ventana."""
    for a, b in stops:
        start = max(a, after)
        if min(b, limit) - start >= stop_s - _EPS:
            return start
    return None


def points_from_serves(serves: ServeResult, t: np.ndarray, tracks: PlayerTracks | None,
                       events: Sequence[BallEvent] | None, ball_seen: np.ndarray | None, sides: Sides | None,
                       params: ServePointParams = ServePointParams(), rally_rules: RallyRules | None = None,
                       point_rules: PointRules | None = None) -> ServePointsResult:
    """Puntos de una secuencia a partir de sus saques (ver el docstring del módulo).

    `t`, `events` y `ball_seen` como en `detect_points`; sin eventos o sin presencia no hay evidencia de pelota.
    `tracks` son los de `player_tracks` con los que se sacaron los saques. Sin `sides` el ganador es «unknown»."""
    if serves.status != "ok":
        return ServePointsResult(serves.status, serves.reason, None, params)
    rr = rally_rules or RallyRules()
    t = np.asarray(t, float)
    seen = None if ball_seen is None else np.asarray(ball_seen, bool)
    ball = events is not None and seen is not None
    evs = sorted(events, key=lambda e: e.t) if ball else []
    known = _known(t, tracks, serves.params.calm_half_s)
    stops = _stops(t, tracks, known, params)
    groups: dict[int, list[float]] = {}
    for s in serves.serves:
        groups.setdefault(s.point, []).append(s.t)
    ordered = sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])

    out: list[ServePoint] = []
    for i, times in enumerate(ordered):
        start, play_start = times[0], times[-1]
        lo = play_start - _SLACK_S
        hi = ordered[i + 1][0] - _SLACK_S if i + 1 < len(ordered) else np.inf
        a, b = np.searchsorted(t, lo), np.searchsorted(t, hi)
        limit = max(float(t[b - 1]), play_start) if b > a else play_start
        used: list[RallySegment] = []
        unverified = False
        point = None
        if ball:
            window = [e for e in evs if lo <= e.t < hi]
            fragments = segment_rallies(window, t[a:b], seen[a:b], rr)
            used, unverified = _join(fragments, play_start, t, known, stops, params)
        if used:
            last = used[-1]
            joined = RallySegment(start=lo, end=last.end, closed_at=last.closed_at, rule=last.rule,
                                  end_evidence=last.end_evidence, n_hits=sum(f.n_hits for f in used),
                                  n_inferred_hits=sum(f.n_inferred_hits for f in used))
            [point] = detect_points([joined], window, t[a:b], seen[a:b], sides or [], point_rules, rr)
        if point is not None and point.evidence != "none":
            source, end, closed = "ball", point.end, point.closed_at
        else:
            after = play_start
            if point is not None:
                after = max([play_start] + [e.t for e in window if e.kind == "hit" and e.t <= point.closed_at])
            stopped = _stop_end(stops, after, limit, params.stop_s)
            if stopped is not None:
                source, end = "players_stop", stopped
            else:
                source = "none"
                end = point.end if point is not None else min(play_start + rr.end_after_hit_s, limit)
            closed = point.closed_at if point is not None else end
        end = max(end, play_start)
        if point is None:
            point = Point(start=start, end=end, closed_at=end, cause="unknown", loser_half=None, winner="unknown",
                          rule="lost_ball", evidence="none", last_hit_t=None, last_hit_half=None)
        point = replace(point, start=float(start), end=float(end), closed_at=float(max(closed, end)))
        out.append(ServePoint(point, tuple(times), play_start, source, len(used), unverified))
    return ServePointsResult(serves.status, serves.reason, out, params)
