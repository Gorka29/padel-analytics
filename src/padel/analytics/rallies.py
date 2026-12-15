"""Inicio y fin de rally por reglas de tiempo (T-026).

Entrada: eventos de pelota (`padel.tracking.ball.BallEvent`: golpe, bote, pared) y presencia de pelota por
fotograma, vengan de donde vengan (la verdad de un simulador, un detector degradado o `track_ball`).

- **Cuándo se cierra** un rally lo deciden las reglas del título, con umbrales configurables en segundos sobre
  el tiempo real `t`: «`no_hit_s` sin golpe y `no_ball_s` sin pelota» o «`max_no_hit_s` sin golpe».
- **Cuándo acabó** lo fecha una máquina de mitades de la pista: el primer evento que cierra el punto tras el
  último golpe (2.º bote del receptor, pared antes del bote, bote en la mitad del que golpea = pelota a la red).
  El instante de cierre de las reglas llega ~2 s tarde y no sirve como fin. Sin evidencia, el fin es el último
  golpe + `end_after_hit_s` y la salida lo declara (`end_evidence = "after_last_hit"`): T-022 lo sustituirá.
- **Un golpe sólo abre o alarga un rally si después se ve la pelota** (fracción `open_min_seen` de fotogramas
  con pelota limpia en `[t, t + open_window_s]`), y las rachas de pelota más cortas que `min_seen_run_s` no
  cuentan como presencia (detecciones falsas sueltas).
- Un **golpe inferido** (cambio de mitad tras un bote del receptor) alarga la regla de tiempo pero se cuenta
  aparte y nunca se suma a `n_hits`. Un evento de mitad desconocida nunca se reparte a una mitad.

La salida declara la regla que cerró y la evidencia del fin, nunca la causa del punto ni un ganador (T-022).
No importa `padel.sim`, no lee `sim_truth` ni abre vídeo. Determinista (sin RNG). Sólo `numpy`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from padel.tracking.ball import BallEvent
from padel.types import FrameDetections

_KINDS = ("hit", "bounce", "wall")
_NET_Y = 10.0


@dataclass(frozen=True)
class RallyRules:
    """Umbrales de la segmentación (segundos, fracciones); ver el docstring del módulo."""

    no_hit_s: float = 2.5  # regla 1: s sin golpe …
    no_ball_s: float = 1.0  # … y s sin pelota
    max_no_hit_s: float = 5.0  # regla 2: s sin golpe
    open_window_s: float = 1.0  # ventana tras un golpe para validarlo
    open_min_seen: float = 0.5  # fracción de fotogramas con pelota en esa ventana
    min_seen_run_s: float = 0.09  # rachas de pelota vista más cortas (n·dt) no cuentan
    net_bounce_lead_s: float = 0.35  # red: fin = bote en la mitad del que golpea − esto
    end_after_hit_s: float = 0.8  # sin evidencia: fin = último golpe + esto (T-022 lo sustituye)
    infer_hits: bool = True  # golpe inferido por cambio de mitad (aceptado por el PO)


@dataclass(frozen=True)
class RallySegment:
    """Un rally segmentado. Tiempos en s sobre el `t` de la entrada."""

    start: float  # instante del golpe que abre
    end: float  # fin estimado
    closed_at: float  # instante en que saltó la regla
    rule: str  # "no_hit_no_ball" | "no_hit_long" | "end_of_data"
    end_evidence: str  # "second_bounce" | "wall_before_bounce" | "bounce_hitter_side" | "after_last_hit"
    n_hits: int  # golpes detectados y válidos (saque incluido); nunca cuenta los inferidos
    n_inferred_hits: int

    def to_dict(self) -> dict[str, Any]:
        return {"start": float(self.start), "end": float(self.end), "closed_at": float(self.closed_at),
                "rule": str(self.rule), "end_evidence": str(self.end_evidence),
                "n_hits": int(self.n_hits), "n_inferred_hits": int(self.n_inferred_hits)}


def ball_presence(frames: Sequence[FrameDetections]) -> tuple[np.ndarray, np.ndarray]:
    """`(t, vista)` de una lista de fotogramas: `vista[k] = frames[k].ball is not None`."""
    t = np.array([f.t for f in frames], float)
    seen = np.array([f.ball is not None for f in frames], bool)
    return t, seen


def _clean_presence(t: np.ndarray, seen: np.ndarray, min_run_s: float) -> np.ndarray:
    """Presencia sin las rachas de `True` cuya duración `n·dt` (dt = mediana de `diff(t)`) es < `min_run_s`."""
    clean = seen.copy()
    if len(t) < 2:
        return clean
    dt = float(np.median(np.diff(t)))
    k, n = 0, len(seen)
    while k < n:
        if not seen[k]:
            k += 1
            continue
        j = k
        while j < n and seen[j]:
            j += 1
        if (j - k) * dt < min_run_s:
            clean[k:j] = False
        k = j
    return clean


def _half(ev: BallEvent) -> str | None:
    """Mitad del evento: 'near' (y < 10), 'far' (y > 10) o None si es desconocida (nunca se inventa)."""
    xy = ev.court_xy
    if xy is None:
        return None
    try:
        y = float(xy[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not math.isfinite(y) or y == _NET_Y:
        return None
    return "near" if y < _NET_Y else "far"


def _other(h: str) -> str:
    return "far" if h == "near" else "near"


class _HalfState:
    """Máquina de mitades de un rally (ver docstring del módulo). Sólo se alimenta con eventos del rally."""

    def __init__(self, infer_hits: bool, net_lead_s: float):
        self.infer = infer_hits
        self.lead = net_lead_s
        self.T = -math.inf  # instante del último golpe (válido o inferido)
        self.H: str | None = None  # mitad del que golpeó
        self.pending = False  # golpe sin mitad ni anterior: la fija el primer bote
        self.nb = 0
        self.cand: float | None = None
        self.evidence = "after_last_hit"
        self.last_t = -math.inf  # último evento procesado (no ignorado)
        self.n_inferred = 0

    def hit(self, t: float, half: str | None) -> None:
        if half is not None:
            self.H, self.pending = half, False
        elif self.H is not None:
            self.H = _other(self.H)
        else:
            self.pending = True
        self.T = t
        self.nb = 0
        self.cand = None
        self.evidence = "after_last_hit"
        self.last_t = t

    def other(self, ev: BallEvent) -> None:
        """Bote o pared. Tras un candidato sólo un golpe válido real lo anula."""
        if self.cand is not None:
            return
        m = _half(ev)
        if m is None:
            return
        if self.H is None:
            if not (self.pending and ev.kind == "bounce"):
                return
            self.H, self.pending = _other(m), False
        if m == self.H and self.nb >= 1 and self.infer:
            self.T = 0.5 * (self.last_t + ev.t)
            self.H = _other(self.H)
            self.nb = 0
            self.n_inferred += 1
        if m != self.H:  # mitad del receptor
            if ev.kind == "bounce":
                self.nb += 1
                if self.nb == 2:
                    self.cand, self.evidence = ev.t, "second_bounce"
            elif self.nb == 0:
                self.cand, self.evidence = ev.t, "wall_before_bounce"
        elif self.nb == 0 and ev.kind == "bounce":  # bote en la mitad del que golpea: pelota a la red
            self.cand, self.evidence = ev.t - self.lead, "bounce_hitter_side"
        else:
            return
        self.last_t = ev.t

    def end(self, end_after_hit_s: float) -> tuple[float, str]:
        if self.cand is not None:
            return self.cand, self.evidence
        return self.T + end_after_hit_s, "after_last_hit"


def _hit_validator(t: np.ndarray, clean: np.ndarray, rules: RallyRules) -> Callable[[float], bool]:
    """`valid(te)`: un golpe en `te` es válido si se ve pelota limpia en `open_min_seen` de `[te, te + open_window_s]`.

    Lo comparten `segment_rallies` y `points.py` (la reproducción de T-022 valida golpes igual por construcción)."""
    cum = np.concatenate([[0], np.cumsum(clean)])

    def valid(te: float) -> bool:
        lo = int(np.searchsorted(t, te, side="left"))
        hi = int(np.searchsorted(t, te + rules.open_window_s, side="right"))
        if hi <= lo:
            return False
        return (cum[hi] - cum[lo]) / (hi - lo) >= rules.open_min_seen

    return valid


def segment_rallies(events: Sequence[BallEvent], t: np.ndarray, ball_seen: np.ndarray,
                    rules: RallyRules | None = None) -> list[RallySegment]:
    """Segmenta los rallies de un flujo de eventos y presencia de pelota (ver el docstring del módulo).

    `t` es finito y estrictamente creciente y `ball_seen` tiene su longitud; si no, `ValueError`.
    Los eventos `kind == "other"` se ignoran; se ordenan por `(t, índice de entrada)`.
    """
    rules = rules or RallyRules()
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
    if len(t) == 0:
        return []

    clean = _clean_presence(t, seen, rules.min_seen_run_s)
    last_seen = np.where(clean, t, -np.inf)
    last_seen = np.maximum.accumulate(last_seen)
    valid = _hit_validator(t, clean, rules)

    out: list[RallySegment] = []
    state: _HalfState | None = None
    start = 0.0
    n_hits = 0
    e_i = 0

    def close(rule: str, closed_at: float) -> None:
        end, evidence = state.end(rules.end_after_hit_s)
        end = min(max(end, max(start, state.T)), closed_at)
        out.append(RallySegment(start=start, end=float(end), closed_at=float(closed_at), rule=rule,
                                end_evidence=evidence, n_hits=n_hits, n_inferred_hits=state.n_inferred))

    for k in range(len(t)):
        tk = float(t[k])
        while e_i < len(evs) and evs[e_i][0] <= tk:
            te, _, ev = evs[e_i]
            e_i += 1
            if ev.kind == "hit":
                if not valid(te):
                    continue
                if state is None:
                    state = _HalfState(rules.infer_hits, rules.net_bounce_lead_s)
                    start, n_hits = te, 0
                n_hits += 1
                state.hit(te, _half(ev))
            elif state is not None:
                state.other(ev)
        if state is None:
            continue
        if tk - state.T >= rules.no_hit_s and tk - last_seen[k] >= rules.no_ball_s:
            close("no_hit_no_ball", tk)
            state = None
        elif tk - state.T >= rules.max_no_hit_s:
            close("no_hit_long", tk)
            state = None
    if state is not None:
        close("end_of_data", float(t[-1]))
    return out


def rallies_to_dict(segments: Sequence[RallySegment], rules: RallyRules) -> dict[str, Any]:
    """`{"rules": {...}, "rallies": [...]}`: JSON puro; la salida declara los umbrales usados."""
    return {"rules": {k: (bool(v) if isinstance(v, bool) else float(v)) for k, v in asdict(rules).items()},
            "rallies": [s.to_dict() for s in segments]}
