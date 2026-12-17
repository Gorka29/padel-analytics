"""Fin, causa y pareja ganadora de cada punto por reglas (T-022).

Parte de `segment_rallies` (T-026), que sigue decidiendo **qué** es un punto (inicio, cierre y recuento). Para cada
segmento se relee los eventos de `[start, closed_at]`, se reconstruye **cómo acabó** con la cadena de eventos tras
el último golpe y la mitad que pierde se traduce a pareja con la entrada `sides` («qué pareja ocupa la mitad
cercana desde cuándo»). Todo en segundos sobre `t` real; determinista (sin RNG); sólo `numpy`. No importa
`padel.sim`, no lee `sim_truth` y no abre vídeo.

Física 2D que se usa (sólo elige entre hipótesis de **fecha**; ninguna altura ni velocidad sale como medida):

1. Las paredes son verticales: un rebote en pared sólo cambia la velocidad horizontal, un bote en el suelo
   multiplica la vertical por la restitución `e`. Los intervalos entre botes consecutivos forman una serie
   geométrica de razón `e` aunque haya paredes entre medias: con dos botes `a`, `b`, el bote anterior extrapolado
   es `prev = t_a − (t_b − t_a)/e`.
2. Vuelo del golpe hasta el 1.er bote (`T₁ = t₁ − T`): `Δt₁₂ = e·(T₁ + 2z/(g·T₁))`, con `z` la altura del golpe.
   Despejada, `ẑ` sólo se compara con una cota de plausibilidad (`max_hit_height_m`); nunca se publica.
3. La pelota que muere en la red cae desde ≤ 0,92 m: caída libre ≈ 0,43 s (`net_lead_s`).
4. Una pelota de pista vecina bota fuera de la pista: esos eventos no cuentan (`court_margin_m`).

Reglas (lista cerrada de `Point.rule`): `net_bounce`, `net_after_wall`, `first_bounce_lost_wall`,
`wall_before_bounce`, `first_bounce_lost`, `second_bounce_lost`, `second_bounce`, `out_after_hit`,
`single_receiver_bounce`, `lost_ball`, `inconsistent`, `inconsistent_tail`, `unknown_side`.

Con una ambigüedad declarada (un solo bote del receptor, fin sin eventos ni pelota, `no_hit_long` sin candidato,
eventos incoherentes) o mitad o pareja desconocida el ganador es «unknown»: nunca se adivina. La presencia de pelota
sólo desempata «fuera» frente a «pérdida»; nunca fecha un fin.

Cada `Point` lleva además su último golpe (T-267): `last_hit_t` (sólo si es un golpe detectado y válido; `None` si
es inferido por cambio de mitad o reetiquetado tras una pared) y `last_hit_half`. No cambian ninguna regla.

`segments` debe venir de `segment_rallies(events, t, ball_seen, rally_rules)` con las mismas entradas y el mismo
`rally_rules` que se pasan a `detect_points`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from padel.analytics.rallies import (
    RallyRules,
    RallySegment,
    _clean_presence,
    _half,
    _HalfState,
    _hit_validator,
    _other,
)
from padel.tracking.ball import BallEvent

_NET_Y = 10.0
_G = 9.81
_KINDS = ("hit", "bounce", "wall")
_PAIRS = ("T1", "T2")

Sides = Sequence[tuple[float, str]]  # [(t_desde, pareja en la mitad cercana "T1"|"T2"), ...], t_desde no decreciente

# regla → (causa, evidencia por defecto)
_EVIDENCE = {
    "net_bounce": "observed", "net_after_wall": "inferred", "first_bounce_lost_wall": "extrapolated",
    "wall_before_bounce": "observed", "first_bounce_lost": "extrapolated", "second_bounce_lost": "extrapolated",
    "second_bounce": "observed", "out_after_hit": "inferred", "single_receiver_bounce": "inferred",
    "lost_ball": "none", "inconsistent": "none", "inconsistent_tail": "none", "unknown_side": "none",
}


@dataclass(frozen=True)
class PointRules:
    """Supuestos y umbrales de la detección de puntos (segundos, metros); ver el docstring del módulo."""

    restitution: float = 0.75  # e del suelo supuesto (sólo cocientes de tiempos entre botes)
    first_bounce_lost_s: float = 0.25  # prev > T + esto ⇒ el primer bote visto es el 2.º (se perdió el 1.º)
    max_hit_height_m: float = 3.5  # cota de ẑ: golpe ≤ 2,2 m + ~1,3 m por la fluctuación de ±2 fotogramas
    event_jitter_s: float = 0.1  # tolerancia de orden entre eventos (pared vs. bote extrapolado)
    net_band_m: float = 0.3  # bote con |y − 10| < esto = pelota muerta junto a la red
    net_lead_s: float = 0.43  # red: fin = 1.er bote junto a la red − caída libre desde 0,92 m
    net_after_wall_s: float = 2.0  # ventana tras una pared del receptor para «golpe perdido a la red»
    out_after_hit_s: float = 0.8  # fuera / pérdida: fin = golpe + esto (= RallyRules.end_after_hit_s)
    out_window_s: float = 1.0  # ventana tras el golpe para mirar la presencia …
    out_min_seen_s: float = 0.3  # … pelota vista ≥ esto en ella ⇒ «fuera»; si no, «pérdida» (desconocido)
    court_margin_m: float = 0.5  # botes/paredes con court_xy fuera de [−m, 10+m]×[−m, 20+m] se ignoran
    max_relabels: int = 3  # golpes perdidos tras pared que se pueden inferir por punto


@dataclass(frozen=True)
class Point:
    """Un punto detectado. Tiempos en s sobre el `t` de la entrada."""

    start: float  # = segment.start (saque)
    end: float  # fin reconstruido, recortado a [max(start, T), closed_at]
    closed_at: float  # = segment.closed_at
    cause: str  # "double_bounce" | "net" | "out" | "direct_wall" | "unknown"
    loser_half: str | None  # "near" | "far" | None
    winner: str  # "T1" | "T2" | "unknown"
    rule: str  # regla que decidió (lista cerrada)
    evidence: str  # "observed" | "extrapolated" | "inferred" | "none"
    # Último golpe del punto (T-267): `last_hit_t` sólo si es un golpe detectado y válido (None si es inferido por
    # cambio de mitad o reetiquetado tras una pared); `last_hit_half` es su mitad, detectado o no.
    last_hit_t: float | None
    last_hit_half: str | None  # "near" | "far" | None

    def to_dict(self) -> dict[str, Any]:
        return {"start": float(self.start), "end": float(self.end), "closed_at": float(self.closed_at),
                "cause": str(self.cause), "loser_half": None if self.loser_half is None else str(self.loser_half),
                "winner": str(self.winner), "rule": str(self.rule), "evidence": str(self.evidence),
                "last_hit_t": None if self.last_hit_t is None else float(self.last_hit_t),
                "last_hit_half": None if self.last_hit_half is None else str(self.last_hit_half)}


@dataclass(frozen=True)
class _Item:
    t: float
    kind: str
    ev: BallEvent
    half: str | None
    y: float


@dataclass
class _Replay:
    state: _HalfState
    real: bool  # el último golpe T es un golpe detectado y válido (no inferido)
    cand_pos: int | None  # posición (en `items`) del evento que fijó el candidato de fin de T-026


def _usable(ev: BallEvent, margin: float) -> bool:
    xy = ev.court_xy
    if xy is None or _half(ev) is None:
        return False
    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return False
    return (math.isfinite(x) and math.isfinite(y)
            and -margin <= x <= 10.0 + margin and -margin <= y <= 20.0 + margin)


def _segment_items(evs: Sequence[tuple[float, int, BallEvent]], times: np.ndarray, seg: RallySegment,
                   valid: Callable[[float], bool], margin: float) -> list[_Item]:
    """Eventos de `[start, closed_at]` en orden `(t, índice)`: golpes válidos desde el que abre el punto, botes y
    paredes utilizables (con `court_xy` finito, dentro de la pista con margen y mitad conocida)."""
    lo = int(np.searchsorted(times, seg.start, side="left"))
    hi = int(np.searchsorted(times, seg.closed_at, side="right"))
    items: list[_Item] = []
    started = False
    for te, _, e in evs[lo:hi]:
        if e.kind == "hit":
            if not valid(te):
                continue
            started = True
        elif not started or not _usable(e, margin):
            continue
        xy = e.court_xy
        y = float(xy[1]) if xy is not None and _half(e) is not None else float("nan")
        items.append(_Item(te, e.kind, e, _half(e), y))
    return items


def _replay(items: Sequence[_Item], rr: RallyRules, first_hit: tuple[float, str] | None = None) -> _Replay:
    """Reproduce la máquina de mitades de T-026 sobre los eventos del punto (golpes ya validados)."""
    st = _HalfState(rr.infer_hits, rr.net_bounce_lead_s)
    real, mark, cand_pos = False, 0, None
    if first_hit is not None:
        st.hit(first_hit[0], first_hit[1])
    for pos, it in enumerate(items):
        if it.kind == "hit":
            st.hit(it.t, it.half)
            real, mark, cand_pos = True, st.n_inferred, None
        else:
            had = st.cand is not None
            st.other(it.ev)
            if not had and st.cand is not None:
                cand_pos = pos
    return _Replay(st, real and st.n_inferred == mark, cand_pos)


def _clip_sides(sides: Sides) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    prev = -math.inf
    for item in sides:
        t0, pair = item
        t0 = float(t0)
        if pair not in _PAIRS:
            raise ValueError(f"pareja inválida en sides: {pair!r}")
        if not math.isfinite(t0) or t0 < prev:
            raise ValueError("sides: t_desde debe ser finito y no decreciente")
        prev = t0
        out.append((t0, pair))
    return out


def _winner(loser_half: str | None, start: float, sides: list[tuple[float, str]]) -> str:
    if loser_half is None:
        return "unknown"
    near_pair = None
    for t0, pair in sides:
        if t0 <= start:
            near_pair = pair
    if near_pair is None:
        return "unknown"
    far_pair = "T2" if near_pair == "T1" else "T1"
    return far_pair if loser_half == "near" else near_pair


def _verdict(seg: RallySegment, items: list[_Item], rp: _Replay, rr: RallyRules, pr: PointRules,
             t: np.ndarray, clean: np.ndarray, dt: float) -> tuple[float, str, str | None, str]:
    """`(end, cause, loser_half, rule)` de un punto; tabla de decisión del diseño."""
    st = rp.state
    T, H = st.T, st.H
    if H is None:
        return seg.end, "unknown", None, "unknown_side"
    R = _other(H)
    chain = [it for it in items if it.kind != "hit" and it.t > T]
    bounces_r = [it for it in chain if it.kind == "bounce" and it.half == R]

    def near_net(it: _Item) -> bool:
        return abs(it.y - _NET_Y) < pr.net_band_m

    ev = st.evidence
    if ev == "bounce_hitter_side":
        b = next((it for it in chain if it.kind == "bounce" and it.half == H), None)
        if b is None:
            return seg.end, "unknown", None, "inconsistent"
        if near_net(b):
            return b.t - pr.net_lead_s, "net", H, "net_bounce"
        return b.t, "unknown", None, "inconsistent"
    if ev == "wall_before_bounce":
        w0 = float(st.cand)  # type: ignore[arg-type]
        for it in chain:
            if it.kind == "bounce" and it.half == R and near_net(it) and w0 < it.t < w0 + pr.net_after_wall_s:
                return it.t - pr.net_lead_s, "net", R, "net_after_wall"
        after = [it for it in bounces_r if it.t > w0]
        if rp.real and len(after) >= 2:
            ta, tb = after[0].t, after[1].t
            prev = ta - (tb - ta) / pr.restitution
            if T + pr.first_bounce_lost_s < prev < w0 + pr.event_jitter_s:
                return ta, "double_bounce", R, "first_bounce_lost_wall"
        return w0, "direct_wall", H, "wall_before_bounce"
    if ev == "second_bounce" and len(bounces_r) >= 2:
        ta, tb = bounces_r[0].t, bounces_r[1].t
        if rp.real:
            prev = ta - (tb - ta) / pr.restitution
            if prev - T > pr.first_bounce_lost_s:
                return ta, "double_bounce", R, "first_bounce_lost"
            t1 = ta - T
            if t1 > 0:
                z_hat = ((tb - ta) / pr.restitution - t1) * _G * t1 / 2.0
                if z_hat > pr.max_hit_height_m:
                    return ta + (tb - ta) / (1.0 + pr.restitution), "double_bounce", R, "second_bounce_lost"
        return tb, "double_bounce", R, "second_bounce"
    if ev == "after_last_hit":
        if any(it.half == H for it in chain):
            return seg.end, "unknown", None, "inconsistent_tail"
        if not chain:
            lo = int(np.searchsorted(t, T, side="right"))
            hi = int(np.searchsorted(t, T + pr.out_window_s, side="right"))
            seen_s = float(clean[lo:hi].sum()) * dt
            if seg.rule == "no_hit_long" or seen_s < pr.out_min_seen_s:
                return T + pr.out_after_hit_s, "unknown", None, "lost_ball"
            return T + pr.out_after_hit_s, "out", H, "out_after_hit"
        if len(bounces_r) == 1:
            return bounces_r[0].t, "unknown", None, "single_receiver_bounce"
    return seg.end, "unknown", None, "inconsistent_tail"


def detect_points(segments: Sequence[RallySegment], events: Sequence[BallEvent], t: np.ndarray,
                  ball_seen: np.ndarray, sides: Sides, rules: PointRules | None = None,
                  rally_rules: RallyRules | None = None) -> list[Point]:
    """Fin, causa y pareja ganadora de cada segmento (ver el docstring del módulo).

    `segments` son los de `segment_rallies(events, t, ball_seen, rally_rules)`. `ValueError` si `t` no es 1-D finito
    y estrictamente creciente, `ball_seen` no tiene su longitud, algún evento tiene `t` no finito o `sides` es
    inválido (pareja ∉ {"T1", "T2"}, `t_desde` no finito o decreciente). Salida en el orden de `segments`.
    """
    pr = rules or PointRules()
    rr = rally_rules or RallyRules()
    t = np.asarray(t, float)
    seen = np.asarray(ball_seen, bool)
    if t.ndim != 1 or seen.shape != t.shape:
        raise ValueError(f"t y ball_seen deben ser 1-D de la misma longitud: {t.shape} y {seen.shape}")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t debe ser finito y estrictamente creciente")
    evs = [(float(e.t), i, e) for i, e in enumerate(events) if e.kind in _KINDS]
    if any(not math.isfinite(x[0]) for x in evs):
        raise ValueError("los eventos deben tener t finito")
    evs.sort(key=lambda x: (x[0], x[1]))
    side_list = _clip_sides(sides)
    if len(t) == 0 or not segments:
        return []

    clean = _clean_presence(t, seen, rr.min_seen_run_s)
    valid = _hit_validator(t, clean, rr)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    times = np.array([x[0] for x in evs], float)

    out: list[Point] = []
    for seg in segments:
        items = _segment_items(evs, times, seg, valid, pr.court_margin_m)
        rp = _replay(items, rr)
        relabeled = False
        for _ in range(pr.max_relabels):
            st = rp.state
            if st.evidence != "wall_before_bounce" or st.H is None or rp.cand_pos is None:
                break
            w0, R = float(st.cand), _other(st.H)  # type: ignore[arg-type]
            nxt = next((it for it in items[rp.cand_pos + 1:]
                        if not (it.kind == "wall" and it.half == R)
                        and not (it.kind == "bounce" and abs(it.y - _NET_Y) < pr.net_band_m)), None)
            if nxt is None or nxt.half != st.H or nxt.kind == "hit":
                break
            t_new = 0.5 * (w0 + nxt.t)
            items = [it for it in items if it.t > t_new]
            rp = _replay(items, rr, first_hit=(t_new, R))
            relabeled = True
        end, cause, loser, rule = _verdict(seg, items, rp, rr, pr, t, clean, dt)
        end = float(min(max(end, max(seg.start, rp.state.T)), seg.closed_at))
        evidence = _EVIDENCE[rule]
        if relabeled and evidence in ("observed", "extrapolated"):
            evidence = "inferred"
        out.append(Point(start=float(seg.start), end=end, closed_at=float(seg.closed_at), cause=cause,
                         loser_half=loser, winner=_winner(loser, seg.start, side_list), rule=rule,
                         evidence=evidence,
                         last_hit_t=float(rp.state.T) if rp.real else None,
                         last_hit_half=rp.state.H))
    return out


def points_to_dict(points: Sequence[Point], rules: PointRules) -> dict[str, Any]:
    """`{"rules": {...}, "points": [...]}`: JSON puro; declara los supuestos físicos usados."""
    return {"rules": {k: (int(v) if isinstance(v, int) and not isinstance(v, bool) else float(v))
                      for k, v in asdict(rules).items()},
            "points": [p.to_dict() for p in points]}
