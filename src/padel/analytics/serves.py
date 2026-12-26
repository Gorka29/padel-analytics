"""Detector de saques a partir de la colocación y el movimiento de los jugadores (T-300, diseño D1–D6).

Entrada: los pies de las personas en metros de pista, fotograma a fotograma y SIN identidad, y opcionalmente los
eventos de pelota. Reglas, no un modelo aprendido:

1. Limpieza: sólo pies dentro de la pista con margen; con más de cuatro, el subconjunto con mejor formación.
2. Formación de saque: dos por mitad; en la mitad que saca uno detrás de la línea y el otro cerca de la red, y en la
   otra mitad al menos uno al fondo.
3. Armado: formación válida y los cuatro quietos. Ruptura: al menos dos se mueven casi a la vez (uno solo aborta).
4. La pelota sólo fecha y confirma; sola emite (`evidence = "ball"`) únicamente si faltan los jugadores.
5. Un segundo saque sale del mismo sitio, poco después y sin resto de por medio.

`confidence` es una puntuación ordinal (0–1) de cuánta evidencia hay, NO una probabilidad calibrada. No importa
`padel.sim` ni lee la verdad del simulador. Los parámetros por defecto son los de partida del diseño, SIN ajustar:
con ellos (y con cualquier combinación probada) no se llega a los umbrales de T-300 (a) y (b); ver
`docs/progress/T-300.md`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from typing import Any

import numpy as np

from padel.court import COURT_WIDTH, NET_Y, CourtCalibration, side_of
from padel.tracking.ball import BallEvent
from padel.tracking.players import ground_position
from padel.types import FrameDetections

SCHEMA = "padel.serves/1"
NO_DATA_REASONS = ("no_players_no_ball", "too_short")
_PARTNER_TYPICAL_M = 3.0  # distancia a la red del compañero del sacador (sólo para elegir entre > 4 personas)
_MAX_K_FORMATION = 6


@dataclass(frozen=True)
class ServeParams:
    """Umbrales: distancias en m, tiempos en s."""

    court_margin_m: float = 0.5
    server_min_net_m: float = 6.45
    partner_max_net_m: float = 5.0
    receiver_min_net_m: float = 6.0
    set_s: float = 0.6
    set_frac: float = 0.8
    still_min_s: float = 0.5
    still_radius_m: float = 0.3
    break_disp_m: float = 0.5
    break_min_players: int = 2
    break_window_s: float = 1.0
    break_delay_s: float = 0.4
    refractory_s: float = 2.0
    max_armed_s: float = 30.0
    track_max_m: float = 2.5
    hit_window_s: float = 0.6
    hit_max_dist_m: float = 1.5
    seen_window_s: float = 1.5
    seen_min: float = 0.2
    bounce_max_dist_m: float = 1.0
    bounce_before_s: tuple[float, float] = (0.2, 1.5)
    ball_no_hit_s: float = 3.0
    ball_lookback_s: float = 2.0
    second_max_dist_m: float = 1.5
    second_max_gap_s: float = 9.0
    rest_margin_s: float = 0.3
    gap_report_s: float = 5.0


@dataclass(frozen=True)
class Serve:
    t: float
    frame: int
    half: str  # "near" | "far"
    side: str  # "left" (x del sacador < 5) | "right"
    kind: str  # "first" | "first_fault" | "second"
    point: int
    evidence: str  # "players" | "ball" | "both"
    confidence: float
    server_xy: tuple[float, float]


@dataclass
class ServeResult:
    status: str  # "ok" | "no_data"
    reason: str | None
    serves: list[Serve] = field(default_factory=list)
    no_data_intervals: list[tuple[float, float]] = field(default_factory=list)
    rejected: int = 0  # candidatos de jugadores descartados por no verse la pelota después
    params: ServeParams = field(default_factory=ServeParams)

    def to_dict(self) -> dict[str, Any]:
        params = asdict(self.params)
        params["bounce_before_s"] = list(params["bounce_before_s"])
        return {"schema": SCHEMA, "status": self.status, "reason": self.reason,
                "serves": [{**asdict(s), "server_xy": list(s.server_xy)} for s in self.serves],
                "no_data_intervals": [list(i) for i in self.no_data_intervals], "rejected": self.rejected,
                "params": params}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ServeResult:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"esquema no soportado: {d.get('schema')!r}")
        params = dict(d["params"])
        params["bounce_before_s"] = tuple(params["bounce_before_s"])
        return cls(status=d["status"], reason=d["reason"],
                   serves=[Serve(**{**s, "server_xy": tuple(s["server_xy"])}) for s in d["serves"]],
                   no_data_intervals=[tuple(i) for i in d["no_data_intervals"]], rejected=d["rejected"],
                   params=ServeParams(**params))


def feet_from_frames(frames: Sequence[FrameDetections], calib: CourtCalibration) -> np.ndarray:
    """Pies en pista (n, K, 2) de todas las personas de cada fotograma, NaN en los huecos y sin identidad.

    K = máximo de personas en un fotograma (≥ 4). `calib` es la vista de `prepare` (con `k1 ≠ 0`,
    `ground_position` la rechaza). Un jugador sin apoyo fiable (pies fuera de la imagen) queda NaN."""
    cam = calib.camera() if calib.image_size is not None else None
    k = max(4, max((len(f.players) for f in frames), default=0))
    feet = np.full((len(frames), k, 2), np.nan)
    for i, fd in enumerate(frames):
        for j, det in enumerate(fd.players):
            xy = ground_position(det, calib, cam)
            if xy is not None:
                feet[i, j] = xy
    return feet


# ---------------------------------------------------------------------------------------- limpieza y formación
def _clean_feet(feet: np.ndarray, p: ServeParams) -> tuple[np.ndarray, np.ndarray]:
    """Pies válidos ordenados por (y, x) y con los NaN al final, y cuántos hay por fotograma."""
    x, y = feet[..., 0], feet[..., 1]
    m = p.court_margin_m
    with np.errstate(invalid="ignore"):
        ok = (x >= -m) & (x <= COURT_WIDTH + m) & (y >= -m) & (y <= 2 * NET_Y + m)
    x, y = np.where(ok, x, np.inf), np.where(ok, y, np.inf)
    order = np.lexsort((x, y), axis=-1)
    out = np.take_along_axis(np.stack([x, y], axis=-1), order[..., None], axis=1)
    return np.where(np.isfinite(out), out, np.nan), ok.sum(axis=1)


def _quad(q: np.ndarray, p: ServeParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cuartetos (m, 4, 2) ordenados por y → (mitad que saca: 0 cercana, 1 lejana, −1 ninguna; roles (m, 4, 2) =
    sacador, compañero, restadores de izquierda a derecha; clave para elegir entre subconjuntos)."""
    y = q[..., 1]
    two = (y[:, 1] < NET_Y) & (y[:, 2] >= NET_Y)
    nb, nf = NET_Y - y[:, 0], NET_Y - y[:, 1]
    fb, ff = y[:, 3] - NET_Y, y[:, 2] - NET_Y
    near = two & (nb >= p.server_min_net_m) & (nf <= p.partner_max_net_m) & (fb >= p.receiver_min_net_m)
    far = two & (fb >= p.server_min_net_m) & (ff <= p.partner_max_net_m) & (nb >= p.receiver_min_net_m)
    both = near & far
    near &= ~(both & (nf >= ff))
    far &= ~(both & (ff >= nf))
    half = np.where(near, 0, np.where(far, 1, -1))
    rec = np.where((half == 0)[:, None, None], q[:, 2:4], q[:, 0:2])
    rec = np.take_along_axis(rec, np.argsort(rec[..., 0], axis=1, kind="stable")[..., None], axis=1)
    server = np.where((half == 0)[:, None], q[:, 0], q[:, 3])
    partner = np.where((half == 0)[:, None], q[:, 1], q[:, 2])
    roles = np.concatenate([server[:, None], partner[:, None], rec], axis=1)
    depth = np.where(half == 0, nb + fb - np.abs(nf - _PARTNER_TYPICAL_M),
                     fb + nb - np.abs(ff - _PARTNER_TYPICAL_M))
    inside = ((q[..., 0] >= 0) & (q[..., 0] <= COURT_WIDTH) & (y >= 0) & (y <= 2 * NET_Y)).sum(axis=1)
    # primero cuántos están dentro de las líneas (cuatro jugadores dentro ganan a tres y un poste junto a la red,
    # aunque sólo con el poste haya formación); a igualdad, la formación válida de mayor puntuación
    key = 1000.0 * inside + np.where(half >= 0, depth, -500.0)
    return half, roles, key


def _formation(feet: np.ndarray, count: np.ndarray, p: ServeParams) -> tuple[np.ndarray, np.ndarray]:
    """Mitad de saque de cada fotograma y sus roles (NaN donde no hay formación)."""
    n = len(feet)
    half = np.full(n, -1)
    roles = np.full((n, 4, 2), np.nan)
    for c in range(4, _MAX_K_FORMATION + 1):
        idx = np.flatnonzero(count == c)
        if not len(idx):
            continue
        best = np.full(len(idx), -np.inf)
        for sub in combinations(range(c), 4):
            h, r, key = _quad(feet[idx][:, sub], p)
            better = key > best
            best = np.where(better, key, best)
            half[idx[better]] = h[better]
            roles[idx[better]] = r[better]
    return half, roles


# ------------------------------------------------------------------------------------------- armado y ruptura
def _windows(t: np.ndarray, length_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Índices (n, w) de la ventana `[t_k − length_s, t_k]` de cada fotograma y su máscara."""
    k = np.arange(len(t))
    start = np.searchsorted(t, t - length_s - 1e-9)
    w = int((k - start).max()) + 1
    idx = k[:, None] - np.arange(w)[None, :]
    return np.maximum(idx, 0), idx >= start[:, None]


def _median(a: np.ndarray) -> np.ndarray:
    """Mediana a lo largo del eje 1 sin contar NaN (NaN si no queda ninguno)."""
    s = np.sort(a, axis=1)  # los NaN quedan al final
    c = np.sum(~np.isnan(s), axis=1)
    lo = np.take_along_axis(s, np.maximum((c - 1) // 2, 0)[:, None], axis=1)[:, 0]
    hi = np.take_along_axis(s, (c // 2)[:, None] if s.shape[1] > 1 else np.zeros_like(c)[:, None], axis=1)[:, 0]
    return np.where(c > 0, (lo + hi) / 2, np.nan)


def _median3(a: np.ndarray) -> np.ndarray:
    """Mediana móvil de 3 fotogramas centrada (eje 0), sin contar NaN."""
    pad = np.full((1, *a.shape[1:]), np.nan)
    return _median(np.stack([np.concatenate([pad, a[:-1]]), a, np.concatenate([a[1:], pad])], axis=1))


@dataclass
class _Half:
    """Series de una mitad: fotogramas armables, posiciones armadas vigentes, desplazamientos y movidos."""

    valid: np.ndarray  # (n,) formación válida con esta mitad
    quiet: np.ndarray  # (n,) armable
    armed: np.ndarray  # (n, 4, 2) posiciones armadas vigentes (de la última armable)
    moved: np.ndarray  # (n, 4) desplazado más de `break_disp_m`


def _distances(feet: np.ndarray, anchor: np.ndarray, p: ServeParams) -> np.ndarray:
    """Distancia (L, 4) de cada posición armada al pie válido más cercano; NaN si no hay ninguno a `track_max_m`."""
    d = np.sqrt(((feet[:, None, :, :] - anchor[:, :, None, :]) ** 2).sum(axis=3))
    d = np.where(np.isnan(d), np.inf, d).min(axis=2)
    return np.where(d <= p.track_max_m, d, np.nan)


def _half_series(t, feet, half, roles, h: int, set_win, still_win, p: ServeParams) -> _Half:
    n = len(t)
    valid = half == h
    idx, mask = set_win
    frac = (valid[idx] & mask).sum(axis=1) / mask.sum(axis=1)
    enough = (frac >= p.set_frac - 1e-9) & (t - t[0] >= p.set_s - 1e-9)
    r = _median3(np.where(valid[:, None, None], roles, np.nan))
    idx, mask = still_win
    win = np.where(mask[:, :, None, None], r[idx], np.nan)
    med = _median(win)
    dev = np.sqrt(((win - med[:, None]) ** 2).sum(axis=3))
    still = (np.where(np.isnan(dev), 0.0, dev).max(axis=1) <= p.still_radius_m).all(axis=1)
    quiet = enough & still & np.isfinite(med).all(axis=(1, 2))
    last = np.maximum.accumulate(np.where(quiet, np.arange(n), 0))
    armed = med[last]
    moved = _median3(_distances(feet, armed, p)) > p.break_disp_m
    return _Half(valid, quiet, armed, moved)


@dataclass
class _Candidate:
    t: float  # candidato t_p = t_b − break_delay_s
    server: np.ndarray
    half: int
    n_moved: int
    formation_frac: float


def _player_candidates(t: np.ndarray, feet: np.ndarray, p: ServeParams) -> list[_Candidate]:
    """Máquina de estados armado → ruptura | aborto, saltando de tramo en tramo."""
    half, roles = _formation(*_clean_feet(feet, p), p)
    if not (half >= 0).any():
        return []
    clean, _ = _clean_feet(feet, p)
    set_win, still_win = _windows(t, p.set_s), _windows(t, p.still_min_s)
    halves = [_half_series(t, clean, half, roles, h, set_win, still_win, p) for h in (0, 1)]
    armable = np.flatnonzero(halves[0].quiet | halves[1].quiet)
    movers = [np.flatnonzero(x.moved.any(axis=1)) for x in halves]
    out: list[_Candidate] = []
    pos = 0
    while True:
        a = np.searchsorted(armable, pos)
        if a == len(armable):
            return out
        k = int(armable[a])
        h = 0 if halves[0].quiet[k] else 1
        s = halves[h]
        b = np.searchsorted(movers[h], k, side="right")
        limit = int(np.searchsorted(t, t[k] + p.max_armed_s, side="right"))
        if b == len(movers[h]) or movers[h][b] >= limit:
            pos = limit  # armado demasiado largo (o nadie se mueve más): se vuelve a armar
            continue
        j = int(movers[h][b])
        t_b = float(t[j])
        end = int(np.searchsorted(t, t_b + p.break_window_s + 1e-9, side="right"))
        anchor = s.armed[j]
        d = _distances(clean[max(j - 1, 0) : min(end + 1, len(t))], np.repeat(anchor[None], min(end + 1, len(t))
                                                                             - max(j - 1, 0), axis=0), p)
        inner = _median3(d)[j - max(j - 1, 0) : end - max(j - 1, 0)]
        n_moved = int((inner > p.break_disp_m).any(axis=0).sum())
        if n_moved >= p.break_min_players:
            back = int(np.searchsorted(t, t[k] - 2.0 - 1e-9))
            out.append(_Candidate(t=t_b - p.break_delay_s, server=anchor[0].copy(), half=h, n_moved=n_moved,
                                  formation_frac=float(s.valid[back : k + 1].mean())))
            pos = int(np.searchsorted(t, max(t_b - p.break_delay_s + p.refractory_s, t_b), side="right"))
        else:
            pos = end


# ------------------------------------------------------------------------------------------------------ pelota
def _xy(e: BallEvent) -> np.ndarray | None:
    return None if e.court_xy is None else np.asarray(e.court_xy, float)


def _near(e: BallEvent, xy: np.ndarray, dist: float) -> bool:
    q = _xy(e)
    return q is not None and float(np.hypot(*(q - xy))) <= dist


def _seen_frac(t: np.ndarray, ball_seen: np.ndarray, t0: float, p: ServeParams) -> float:
    a, b = np.searchsorted(t, [t0 - 1e-9, t0 + p.seen_window_s + 1e-9])
    return float(ball_seen[a:b].mean()) if b > a else 0.0


def _pre_bounce(bounces: list[BallEvent], t0: float, xy: np.ndarray, p: ServeParams) -> bool:
    lo, hi = p.bounce_before_s
    return any(lo - 1e-9 <= t0 - e.t <= hi + 1e-9 and _near(e, xy, p.bounce_max_dist_m) for e in bounces)


def _confidence(s_players: float, s_ball: float) -> float:
    return round(1.0 - (1.0 - 0.9 * s_players) * (1.0 - 0.9 * s_ball), 3)


def _raw_serve(t: float, half: str, evidence: str, confidence: float, xy: np.ndarray) -> Serve:
    side = "left" if xy[0] < COURT_WIDTH / 2 else "right"
    return Serve(t=round(float(t), 4), frame=0, half=half, side=side, kind="first", point=0, evidence=evidence,
                 confidence=confidence, server_xy=(round(float(xy[0]), 4), round(float(xy[1]), 4)))


def _from_players(cands, t, events, ball_seen, p: ServeParams) -> tuple[list[Serve], int]:
    hits = [e for e in events or [] if e.kind == "hit"]
    bounces = [e for e in events or [] if e.kind == "bounce"]
    out: list[Serve] = []
    rejected = 0
    for c in cands:
        near = [e for e in hits if abs(e.t - c.t) <= p.hit_window_s and _near(e, c.server, p.hit_max_dist_m)]
        hit = min(near, key=lambda e: (abs(e.t - c.t), e.t), default=None)
        t0 = c.t if hit is None else hit.t
        t0 = min(max(t0, float(t[0])), float(t[-1]))
        seen = None if ball_seen is None else _seen_frac(t, ball_seen, t0, p)
        if hit is None and seen is not None and seen < p.seen_min:
            rejected += 1
            continue
        s_p = 0.6 + 0.2 * (c.n_moved >= 3) + 0.2 * (c.formation_frac >= 0.9)
        s_b = 0.0
        if events is not None:
            s_b = (0.6 * (hit is not None) + 0.2 * _pre_bounce(bounces, t0, c.server, p)
                   + 0.2 * (seen is not None and seen >= 0.5))
        out.append(_raw_serve(t0, "near" if c.half == 0 else "far", "players" if hit is None else "both",
                              _confidence(s_p, s_b), c.server))
    return out, rejected


def _from_ball(t, has_players: np.ndarray, events, ball_seen, taken: list[Serve], p: ServeParams) -> list[Serve]:
    """Golpes con bote previo en la franja de saque, sin golpes antes y sin jugadores: `evidence = "ball"`."""
    hits = sorted((e for e in events or [] if e.kind == "hit"), key=lambda e: e.t)
    bounces = [e for e in events or [] if e.kind == "bounce"]
    out: list[Serve] = []
    for i, hit in enumerate(hits):
        xy = _xy(hit)
        if xy is None or abs(xy[1] - NET_Y) < p.server_min_net_m:
            continue
        if i and hit.t - hits[i - 1].t <= p.ball_no_hit_s:
            continue
        a, b = np.searchsorted(t, [hit.t - p.ball_lookback_s - 1e-9, hit.t + 1e-9])
        if b > a and (~has_players[a:b]).mean() <= 0.5:
            continue
        if any(abs(s.t - hit.t) < p.refractory_s for s in taken) or not _pre_bounce(bounces, hit.t, xy, p):
            continue
        seen = None if ball_seen is None else _seen_frac(t, ball_seen, hit.t, p)
        s_b = 0.8 + 0.2 * (seen is not None and seen >= 0.5)
        out.append(_raw_serve(hit.t, side_of(xy[1]), "ball", _confidence(0.0, s_b), xy))
    return out


# -------------------------------------------------------------------------------------------- primero y segundo
def _number(serves: list[Serve], events, p: ServeParams) -> list[Serve]:
    """Marca primeros fallados y segundos saques y numera los puntos (D6)."""
    hits = [e for e in events or [] if e.kind == "hit" and e.court_xy is not None]
    out: list[Serve] = []
    point = -1
    for s in serves:
        prev = out[-1] if out else None
        second = (prev is not None and prev.kind != "second" and prev.half == s.half
                  and float(np.hypot(prev.server_xy[0] - s.server_xy[0], prev.server_xy[1] - s.server_xy[1]))
                  <= p.second_max_dist_m
                  and s.t - prev.t <= p.second_max_gap_s
                  and not any(prev.t + p.rest_margin_s < e.t < s.t - p.rest_margin_s
                              and side_of(e.court_xy[1]) != s.half for e in hits))
        if second:
            out[-1] = replace(prev, kind="first_fault")
            out.append(replace(s, kind="second", point=point))
        else:
            point += 1
            out.append(replace(s, kind="first", point=point))
    return out


def _gaps(t: np.ndarray, has_players: np.ndarray, events, p: ServeParams) -> list[tuple[float, float]]:
    """Tramos de al menos `gap_report_s` sin jugadores y sin eventos."""
    bad = ~has_players
    if events:
        i = np.clip(np.searchsorted(t, [e.t for e in events]), 0, len(t) - 1)
        bad[i] = False
    edges = np.flatnonzero(np.diff(np.r_[False, bad, False].astype(int)))
    return [(round(float(t[a]), 4), round(float(t[b - 1]), 4)) for a, b in zip(edges[::2], edges[1::2])
            if t[b - 1] - t[a] >= p.gap_report_s]


def detect_serves(t: np.ndarray, feet: np.ndarray | None, events: Sequence[BallEvent] | None = None,
                  ball_seen: np.ndarray | None = None, params: ServeParams = ServeParams(),
                  frame_idx: np.ndarray | None = None) -> ServeResult:
    """Saques de una secuencia de fotogramas.

    `t` (n,) en segundos, estrictamente creciente. `feet` (n, K, 2) en metros de pista, K ≥ 4, NaN = hueco, en
    cualquier orden dentro del fotograma (o `None`). `events` son `BallEvent` (sólo se leen `t`, `kind` y
    `court_xy`); `ball_seen` (n,) bool. `frame_idx` es el número de fotograma que se publica (por defecto el índice).
    Sin datos devuelve `status = "no_data"` con un motivo de `NO_DATA_REASONS`, nunca cero saques."""
    t = np.asarray(t, float)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t debe ser finito y estrictamente creciente")
    n = len(t)
    if feet is not None:
        feet = np.asarray(feet, float)
        if feet.ndim != 3 or feet.shape[0] != n or feet.shape[1] < 4 or feet.shape[2] != 2:
            raise ValueError(f"feet debe ser (n, K >= 4, 2), no {feet.shape}")
    events = None if events is None else sorted(events, key=lambda e: e.t)
    if ball_seen is not None:
        ball_seen = np.asarray(ball_seen, bool)
    if n < 2 or t[-1] - t[0] < params.still_min_s:
        return ServeResult("no_data", "too_short", params=params)
    has_players = np.zeros(n, bool) if feet is None else _clean_feet(feet, params)[1] >= 3
    if not has_players.any() and not events:
        return ServeResult("no_data", "no_players_no_ball", params=params)
    cands = [] if feet is None else _player_candidates(t, feet, params)
    serves, rejected = _from_players(cands, t, events, ball_seen, params)
    serves += _from_ball(t, has_players, events, ball_seen, serves, params)
    serves = _number(sorted(serves, key=lambda s: s.t), events, params)
    idx = np.arange(n) if frame_idx is None else np.asarray(frame_idx)
    serves = [replace(s, frame=int(idx[np.argmin(np.abs(t - s.t))])) for s in serves]
    return ServeResult("ok", None, serves, _gaps(t, has_players, events, params), rejected, params)
