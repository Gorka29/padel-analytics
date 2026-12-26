"""Detector de saques a partir de la colocación y el movimiento de los jugadores (T-300, diseño D1–D6).

Entrada: los pies de las personas en metros de pista, fotograma a fotograma y SIN identidad, y opcionalmente los
eventos de pelota. Reglas, no un modelo aprendido:

1. Limpieza: sólo pies dentro de la pista con margen; con más de cuatro, el cuarteto con mejor formación.
2. Filas locales: los pies se unen entre fotogramas en cuatro filas SÓLO para promediar en el tiempo (no son P1–P4,
   no se publican y un cruce puede intercambiarlas); los huecos cortos se interpolan y la posición se suaviza.
3. Formación de saque: dos por mitad; en la mitad que saca uno detrás de la línea y el otro cerca de la red, y en la
   otra mitad al menos uno al fondo.
4. Armado: formación, los cuatro quietos (pendiente de la posición) y calma previa (nadie corriendo). Ruptura: dos se
   mueven casi a la vez, o el sacador sale y vuelve; si no, se aborta.
5. La pelota fecha y confirma; un golpe junto al sacador en formación basta aunque no se vea la quietud; sola emite
   (`evidence = "ball"`) únicamente si faltan los jugadores.
6. Un segundo saque sale del mismo sitio, poco después y sin intercambio de por medio; de tres enlazados entre sí
   sobra el de evidencia más débil.

`confidence` es una puntuación ordinal (0–1) de cuánta evidencia hay, NO una probabilidad calibrada. No importa
`padel.sim` ni lee la verdad del simulador. Los valores por defecto están ajustados en simulación (partidos 10–19,
ver `docs/progress/T-300.md`); la calma previa se apoya en la velocidad de los rallies simulados.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations, permutations
from math import isnan, sqrt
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
_ROW_START = ((2.5, 2.0), (7.5, 2.0), (2.5, 18.0), (7.5, 18.0))  # última posición inicial de cada fila local
_PERMS = tuple(permutations(range(4)))
_EPS = 1e-9
# clase de evidencia de un saque según la regla de D5 que lo emitió (mayor = más fuerte); no se publica
_RANK_FORMED_HIT = 0  # D5.2, golpe con formación
_RANK_BALL = _RANK_FORMED_HIT  # sólo pelota
_RANK_PLAYERS = 1  # D5.3, sólo jugadores
_RANK_PLAYERS_HIT = 2  # D5.1, jugadores con golpe


@dataclass(frozen=True)
class ServeParams:
    """Umbrales: distancias en m, tiempos en s, velocidades en m/s."""

    # limpieza y formación
    court_margin_m: float = 0.5
    server_min_net_m: float = 6.45
    partner_max_net_m: float = 5.0
    receiver_min_net_m: float = 6.0
    # filas locales y suavizado
    row_dist_cap_m: float = 6.0
    row_missing_cost_m: float = 2.0
    row_reset_m: float = 2.0
    row_reset_s: float = 0.4
    stray_gate_m: float = 1.0
    gap_max_s: float = 1.2
    smooth_half_s: float = 0.16
    # armado
    form_frac: float = 0.8
    still_s: float = 0.8
    still_speed_ms: float = 0.4
    calm_s: float = 3.0
    calm_speed_ms: float = 5.0
    calm_half_s: float = 0.2
    arm_gap_s: float = 0.3
    anchor_lag_s: float = 0.1
    # ruptura
    break_disp_m: float = 0.55
    break_min_players: int = 2
    break_window_s: float = 0.6
    break_pre_s: float = 0.4
    break_reach_s: float = 0.6
    return_s: float = 2.0
    return_disp_m: float = 0.6
    return_to_m: float = 0.3
    break_onset_frac: float = 0.4
    break_delay_s: float = 0.0
    refractory_s: float = 2.0
    # pelota
    hit_window_s: float = 0.8
    hit_max_dist_m: float = 1.0
    hit_form_s: float = 0.6
    hit_form_frac: float = 0.5
    hit_calm_lag_s: float = 0.3
    far_hit_s: float = 4.0
    far_hit_before_s: float = 0.15
    far_hit_dist_m: float = 2.0
    far_hit_veto: int = 2
    seen_window_s: float = 1.5
    seen_min: float = 0.2
    bounce_max_dist_m: float = 1.0
    bounce_before_s: tuple[float, float] = (0.2, 1.5)
    ball_no_hit_s: float = 3.0
    ball_lookback_s: float = 2.0
    # primer y segundo saque
    second_max_dist_m: float = 1.5
    second_max_gap_s: float = 9.0
    rest_margin_s: float = 0.3
    rest_min_hits: int = 2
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
    rejected: int = 0  # descartados por golpes lejanos, por no verse la pelota después o por sobrar en un trío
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


# ------------------------------------------------------------------------------------- filas locales y suavizado
def _four_feet(clean: np.ndarray, count: np.ndarray, p: ServeParams) -> np.ndarray:
    """(n, 4, 2): los pies de cada fotograma; con 5 o 6 personas, el cuarteto con mejor formación; con más, ninguno."""
    out = clean[:, :4].copy()
    out[count > _MAX_K_FORMATION] = np.nan
    for c in range(5, _MAX_K_FORMATION + 1):
        idx = np.flatnonzero(count == c)
        if not len(idx):
            continue
        best = np.full(len(idx), -np.inf)
        for sub in combinations(range(c), 4):
            q = clean[idx][:, sub]
            key = _quad(q, p)[2]
            better = key > best
            best = np.where(better, key, best)
            out[idx[better]] = q[better]
    return out


def _local_rows(t: np.ndarray, feet: np.ndarray, p: ServeParams) -> np.ndarray:
    """Une los pies entre fotogramas en 4 filas por coste mínimo contra la última posición de cada una.

    Con floats de Python y no con `numpy` por fotograma: con 4 × 4 distancias es unas tres veces más rápido."""
    ts, frames = t.tolist(), feet.tolist()
    last = [list(xy) for xy in _ROW_START]
    seen = [ts[0]] * 4
    out = []
    nan2 = [float("nan")] * 2
    for ti, f in zip(ts, frames):
        cost = []  # cost[pie][fila]
        for j, (x, y) in enumerate(f):
            if isnan(x):
                cost.append((p.row_missing_cost_m,) * 4)
                continue
            d = [sqrt((lx - x) * (lx - x) + (ly - y) * (ly - y)) for lx, ly in last]
            # fuera de las líneas y lejos de todas las filas: no es un jugador (un poste junto a la red ocuparía la
            # fila del que falta en ese fotograma)
            if (x < 0 or x > COURT_WIDTH or y < 0 or y > 2 * NET_Y) and min(d) > p.stray_gate_m:
                f[j] = nan2
                cost.append((p.row_missing_cost_m,) * 4)
            else:
                cost.append([min(v, p.row_dist_cap_m) for v in d])
        c0, c1, c2, c3 = zip(*cost)  # c_r[pie]: coste de ese pie en la fila r
        best, assign = float("inf"), _PERMS[0]
        for perm in _PERMS:  # empate: la primera permutación
            a, b, c, d = perm
            total = c0[a] + c1[b] + c2[c] + c3[d]
            if total < best:
                best, assign = total, perm
        row = [f[j] for j in assign]
        out.append(row)
        for r, (x, y) in enumerate(row):
            if isnan(x):
                continue
            lx, ly = last[r]
            jump = sqrt((x - lx) * (x - lx) + (y - ly) * (y - ly)) > p.row_reset_m
            w = 1.0 if jump or ti - seen[r] > p.row_reset_s else 0.5
            last[r] = [lx + w * (x - lx), ly + w * (y - ly)]
            seen[r] = ti
    return np.array(out)


def _interpolate(t: np.ndarray, rows: np.ndarray, p: ServeParams) -> np.ndarray:
    """Interpolación lineal de los huecos; los de más de `gap_max_s` quedan NaN."""
    out = rows.copy()
    for r in range(4):
        bad = np.isnan(rows[:, r, 0])
        if bad.all():
            continue
        for axis in range(2):
            out[:, r, axis] = np.interp(t, t[~bad], rows[~bad, r, axis])
        edges = np.flatnonzero(np.diff(np.r_[False, bad, False].astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            if t[b - 1] - t[a] >= p.gap_max_s - _EPS:
                out[a:b, r] = np.nan
    return out


def _smooth(t: np.ndarray, xy: np.ndarray, p: ServeParams) -> np.ndarray:
    """Media móvil centrada de ± `smooth_half_s` sin contar NaN (NaN donde la posición lo es)."""
    lo = np.searchsorted(t, t - p.smooth_half_s - _EPS)
    hi = np.searchsorted(t, t + p.smooth_half_s + _EPS, side="right")
    valid = ~np.isnan(xy)
    total = np.concatenate([np.zeros((1, 4, 2)), np.cumsum(np.where(valid, xy, 0.0), axis=0)])
    count = np.concatenate([np.zeros((1, 4, 2)), np.cumsum(valid, axis=0)])
    with np.errstate(invalid="ignore"):
        mean = (total[hi] - total[lo]) / (count[hi] - count[lo])
    return np.where(valid, mean, np.nan)


def _speed(t: np.ndarray, s: np.ndarray, p: ServeParams) -> np.ndarray:
    """(n,) rapidez de la fila más rápida entre `t − calm_half_s` y `t + calm_half_s` (0 sin datos o en los bordes)."""
    h = p.calm_half_s
    inside = (t - h >= t[0] - _EPS) & (t + h <= t[-1] + _EPS)
    ends = np.empty((2, len(t), 4, 2))
    for k, shift in enumerate((-h, h)):
        for r in range(4):
            for axis in range(2):
                ends[k, :, r, axis] = np.interp(t + shift, t, s[:, r, axis])
    v = np.sqrt(((ends[1] - ends[0]) ** 2).sum(axis=2)) / (2 * h)
    return np.where(inside, np.where(np.isnan(v), 0.0, v).max(axis=1), 0.0)


def _track_key(p: ServeParams) -> tuple:
    """Parámetros de los que depende `PlayerTracks`."""
    return (p.court_margin_m, p.server_min_net_m, p.partner_max_net_m, p.receiver_min_net_m, p.row_dist_cap_m,
            p.row_missing_cost_m, p.row_reset_m, p.row_reset_s, p.stray_gate_m, p.gap_max_s, p.smooth_half_s,
            p.calm_half_s)


@dataclass
class PlayerTracks:
    """Lo que se calcula de los jugadores sin mirar los umbrales de armado y ruptura (se puede reutilizar)."""

    key: tuple
    count: np.ndarray  # (n,) pies válidos por fotograma
    xy: np.ndarray  # (n, 4, 2) filas locales con los huecos cortos interpolados
    s: np.ndarray  # (n, 4, 2) filas suavizadas
    half: np.ndarray  # (n,) mitad que saca según la formación (−1 ninguna)
    server_row: np.ndarray  # (n,) fila del sacador
    speed: np.ndarray  # (n,) rapidez de la fila más rápida
    cache: dict = field(default_factory=dict)


def player_tracks(t: np.ndarray, feet: np.ndarray, params: ServeParams = ServeParams()) -> PlayerTracks:
    """Filas locales, suavizado, formación y rapidez de una secuencia (D2 y D3)."""
    clean, count = _clean_feet(feet, params)
    xy = _interpolate(t, _local_rows(t, _four_feet(clean, count, params), params), params)
    s = _smooth(t, xy, params)
    order = np.lexsort((s[..., 0], s[..., 1]), axis=-1)
    half = _quad(np.take_along_axis(s, order[..., None], axis=1), params)[0]
    server_row = np.where(half == 1, order[:, 3], order[:, 0])
    return PlayerTracks(_track_key(params), count, xy, s, half, server_row, _speed(t, s, params))


# ------------------------------------------------------------------------------------------- armado y ruptura
def _windows(t: np.ndarray, length_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Índices (n, w) de la ventana `[t_k − length_s, t_k]` de cada fotograma y su máscara."""
    k = np.arange(len(t))
    start = np.searchsorted(t, t - length_s - _EPS)
    w = int((k - start).max()) + 1
    idx = k[:, None] - np.arange(w)[None, :]
    return np.maximum(idx, 0), idx >= start[:, None]


def _quiet_window(t: np.ndarray, tr: PlayerTracks, p: ServeParams) -> tuple[np.ndarray, np.ndarray]:
    """(n, 4) módulo de la pendiente de cada fila en la ventana de quietud y (n, 2) fracción con cada mitad."""
    key = ("still", p.still_s)
    if key not in tr.cache:
        idx, mask = _windows(t, p.still_s)
        size = mask.sum(axis=1)
        tau = np.where(mask, t[idx], 0.0)
        tau = np.where(mask, tau - (tau.sum(axis=1) / size)[:, None], 0.0)
        win = np.where(mask[:, :, None, None], tr.xy[idx], 0.0)
        den = (tau**2).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = np.einsum("nw,nwra->nra", tau, win) / den[:, None, None]
        speed = np.sqrt((slope**2).sum(axis=2))
        frac = np.stack([((tr.half[idx] == h) & mask).sum(axis=1) / size for h in (0, 1)], axis=1)
        tr.cache[key] = (speed, frac)
    return tr.cache[key]


def _calm(t: np.ndarray, tr: PlayerTracks, p: ServeParams) -> np.ndarray:
    """(n,) nadie ha pasado de `calm_speed_ms` en `[t_k − calm_s, t_k]`."""
    key = ("calm", p.calm_s)
    if key not in tr.cache:
        idx, mask = _windows(t, p.calm_s)
        tr.cache[key] = np.where(mask, tr.speed[idx], 0.0).max(axis=1)
    return tr.cache[key] <= p.calm_speed_ms


def _armed(t: np.ndarray, tr: PlayerTracks, p: ServeParams) -> np.ndarray:
    speed, frac = _quiet_window(t, tr, p)
    with np.errstate(invalid="ignore"):
        still = (speed <= p.still_speed_ms).all(axis=1)
    share = frac[np.arange(len(t)), np.maximum(tr.half, 0)]
    return ((tr.half >= 0) & (share >= p.form_frac - _EPS) & still & (t - t[0] >= p.still_s - _EPS)
            & _calm(t, tr, p))


def _formation_share(t: np.ndarray, tr: PlayerTracks, h: int, t0: float, i: int) -> float:
    """Fracción de fotogramas con la formación de la mitad `h` en los 2 s anteriores a `t0` (hasta `i`)."""
    a = int(np.searchsorted(t, t0 - 2.0 - _EPS))
    return float((tr.half[a : i + 1] == h).mean()) if i >= a else 0.0


@dataclass
class _Candidate:
    t: float  # candidato t_p = t_b − break_delay_s
    server: np.ndarray
    half: int
    n_moved: int
    formation_frac: float


def _break(t: np.ndarray, tr: PlayerTracks, i: int, anchor: np.ndarray, p: ServeParams) -> tuple[float, int] | None:
    """Ruptura del armado que acaba en `i`: (instante de arranque, movidos) o `None` si se aborta."""
    a0 = int(np.searchsorted(t, t[i] - p.break_pre_s - _EPS))
    b0 = int(np.searchsorted(t, t[i] + p.break_reach_s + p.break_window_s + _EPS, side="right"))
    d = tr.s[a0:b0] - anchor
    dist = np.sqrt((d**2).sum(axis=2))
    with np.errstate(invalid="ignore"):
        over = dist > p.break_disp_m
    pad = np.zeros((1, 4), bool)
    moved = over & (np.concatenate([pad, over[:-1]]) | np.concatenate([over[1:], pad]))
    size = len(dist)
    first = np.where(moved.any(axis=0), moved.argmax(axis=0), size)
    order = np.sort(first)
    k = p.break_min_players - 1
    if order[k] < size and t[a0 + order[k]] - t[a0 + order[0]] <= p.break_window_s + _EPS:
        row = int(first.argmin())
        start = int(first[row])
        n_moved = int(((first < size) & (t[a0 + np.minimum(first, size - 1)] - t[a0 + start]
                                           <= p.break_window_s + _EPS)).sum())
    else:  # salida y vuelta del sacador (primer saque fallado que nadie resta)
        row = int(tr.server_row[i])
        start, n_moved = int(first[row]), 1
        if start == size:
            return None
        c = a0 + start
        e = int(np.searchsorted(t, t[c] + p.return_s - _EPS))
        away = np.sqrt(((tr.s[c:e, row] - anchor[row]) ** 2).sum(axis=1))
        peak = int(np.where(np.isnan(away), -np.inf, away).argmax())
        if not (away[peak] >= p.return_disp_m and (away[peak:] <= p.return_to_m).any()):
            return None
    while start > 0 and dist[start, row] > p.break_onset_frac * p.break_disp_m:
        start -= 1
    return float(t[a0 + start]), n_moved


def _player_candidates(t: np.ndarray, tr: PlayerTracks, p: ServeParams) -> list[_Candidate]:
    """Tramos armados → ruptura | aborto."""
    armed = np.flatnonzero(_armed(t, tr, p))
    out: list[_Candidate] = []
    pos = 0
    while True:
        a = int(np.searchsorted(armed, pos))
        if a == len(armed):
            return out
        i0 = i = int(armed[a])
        h = int(tr.half[i0])
        for nx in armed[a + 1 :]:
            if t[nx] - t[i] > p.arm_gap_s + _EPS or tr.half[nx] != h:
                break
            i = int(nx)
        pos = i + 1
        g = int(np.searchsorted(t, max(t[i] - p.anchor_lag_s, t[i0]) + _EPS, side="right")) - 1
        g0 = int(np.searchsorted(t, t[g] - p.still_s - _EPS))
        anchor = tr.xy[g0 : g + 1].mean(axis=0)
        broke = _break(t, tr, i, anchor, p)
        if broke is None:
            continue
        t_p = broke[0] - p.break_delay_s
        out.append(_Candidate(t=t_p, server=anchor[tr.server_row[i]].copy(), half=h, n_moved=broke[1],
                              formation_frac=_formation_share(t, tr, h, float(t[i]), i)))
        pos = max(pos, int(np.searchsorted(t, t_p + p.refractory_s)))


# ------------------------------------------------------------------------------------------------------ pelota
def _xy(e: BallEvent) -> np.ndarray | None:
    """Posición del evento; `None` si no la trae o no es finita (ni veta ni cuenta como resto)."""
    if e.court_xy is None:
        return None
    q = np.asarray(e.court_xy, float)
    return q if np.isfinite(q).all() else None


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


def _far_hits(hits: list[BallEvent], t0: float, xy: np.ndarray, p: ServeParams) -> int:
    """Golpes antes de `t0` lejos del sacador: hay un intercambio en marcha."""
    return sum(t0 - p.far_hit_s - _EPS <= e.t < t0 - p.far_hit_before_s and _xy(e) is not None
               and not _near(e, xy, p.far_hit_dist_m) for e in hits)


def _taken(serves: list[Serve], t0: float, p: ServeParams) -> bool:
    return any(abs(s.t - t0) < p.refractory_s for s in serves)


def _from_players(cands, t, tr: PlayerTracks | None, events, ball_seen,
                  p: ServeParams) -> tuple[list[Serve], list[int], int]:
    """Saques con jugadores: candidatos con golpe, golpes con formación y candidatos sin golpe, en ese orden.

    Devuelve también la clase de evidencia de cada saque (interna, para los tríos de D6) y los rechazados."""
    hits = [e for e in events or [] if e.kind == "hit"]
    bounces = [e for e in events or [] if e.kind == "bounce"]
    out: list[Serve] = []
    ranks: list[int] = []
    rejected = 0

    def emit(t0: float, half: int, xy: np.ndarray, hit: bool, n_moved: int, share: float, rank: int) -> None:
        t0 = min(max(t0, float(t[0])), float(t[-1]))
        s_p = 0.6 + 0.2 * (n_moved >= 3) + 0.2 * (share >= 0.9)
        s_b = 0.0
        if events is not None:
            seen = None if ball_seen is None else _seen_frac(t, ball_seen, t0, p)
            s_b = 0.6 * hit + 0.2 * _pre_bounce(bounces, t0, xy, p) + 0.2 * (seen is not None and seen >= 0.5)
        out.append(_raw_serve(t0, "near" if half == 0 else "far", "both" if hit else "players",
                              _confidence(s_p, s_b), xy))
        ranks.append(rank)

    rest = []
    for c in cands:  # 1) jugadores con golpe junto al sacador
        near = [e for e in hits if abs(e.t - c.t) <= p.hit_window_s and _near(e, c.server, p.hit_max_dist_m)]
        if not near:
            rest.append(c)
            continue
        hit = min(near, key=lambda e: (abs(e.t - c.t), e.t))
        if _far_hits(hits, hit.t, c.server, p) >= p.far_hit_veto:
            rejected += 1
        elif not _taken(out, hit.t, p):
            emit(hit.t, c.half, c.server, True, c.n_moved, c.formation_frac, _RANK_PLAYERS_HIT)

    calm = None if tr is None or not hits else _calm(t, tr, p)
    for e in hits if tr is not None else []:  # 2) golpe con formación, sin mirar quietud ni ruptura
        xy = _xy(e)
        if xy is None or abs(xy[1] - NET_Y) < p.server_min_net_m:
            continue
        h = 0 if xy[1] < NET_Y else 1
        a, b = np.searchsorted(t, [e.t - p.hit_form_s - _EPS, e.t + _EPS])
        formed = np.flatnonzero(tr.half[a:b] == h)
        if not len(formed) or len(formed) / (b - a) < p.hit_form_frac - _EPS:
            continue
        j = a + int(formed[-1])
        server = tr.s[j, tr.server_row[j]]
        k = max(int(np.searchsorted(t, e.t - p.hit_calm_lag_s + _EPS, side="right")) - 1, 0)
        if (not _near(e, server, p.hit_max_dist_m) or not calm[k] or _far_hits(hits, e.t, server, p)
                or _taken(out, e.t, p)):
            continue
        if ball_seen is not None and _seen_frac(t, ball_seen, e.t, p) < p.seen_min:
            rejected += 1
            continue
        emit(e.t, h, server, True, 0, _formation_share(t, tr, h, e.t, int(b) - 1), _RANK_FORMED_HIT)

    for c in rest:  # 3) sólo jugadores
        if _taken(out, c.t, p):
            continue
        t0 = min(max(c.t, float(t[0])), float(t[-1]))
        if (_far_hits(hits, c.t, c.server, p) >= p.far_hit_veto
                or (ball_seen is not None and _seen_frac(t, ball_seen, t0, p) < p.seen_min)):
            rejected += 1
            continue
        emit(c.t, c.half, c.server, False, c.n_moved, c.formation_frac, _RANK_PLAYERS)
    return out, ranks, rejected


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
        if _taken(taken + out, hit.t, p) or not _pre_bounce(bounces, hit.t, xy, p):
            continue
        seen = None if ball_seen is None else _seen_frac(t, ball_seen, hit.t, p)
        s_b = 0.8 + 0.2 * (seen is not None and seen >= 0.5)
        out.append(_raw_serve(hit.t, side_of(xy[1]), "ball", _confidence(0.0, s_b), xy))
    return out


# -------------------------------------------------------------------------------------------- primero y segundo
def _number(serves: list[Serve], ranks: list[int], events, p: ServeParams) -> tuple[list[Serve], int]:
    """Marca primeros fallados y segundos saques y numera los puntos (D6). Devuelve también cuántos descarta.

    Se empareja del último saque al primero: un punto tiene como mucho dos saques y el último de una tanda es el que
    se juega, así que lo que sobra (un bote sin saque, un *let*) queda delante, como punto propio. De tres saques
    enlazados entre sí sobra el de evidencia más débil (`ranks`; empate, el primero); si es el de en medio, se
    descarta."""
    hits = [e for e in events or [] if e.kind == "hit" and _xy(e) is not None]

    def linked(a: Serve, b: Serve) -> bool:
        return (a.half == b.half
                and float(np.hypot(a.server_xy[0] - b.server_xy[0], a.server_xy[1] - b.server_xy[1]))
                <= p.second_max_dist_m
                and b.t - a.t <= p.second_max_gap_s
                and sum(a.t + p.rest_margin_s < e.t < b.t - p.rest_margin_s and side_of(e.court_xy[1]) != b.half
                        for e in hits) < p.rest_min_hits)

    kinds: list[str | None] = ["first"] * len(serves)  # None: descartado
    j = len(serves) - 1
    while j > 0:
        first = j - 1  # con quién se empareja j
        if not linked(serves[first], serves[j]):
            j -= 1
            continue
        if j > 1 and linked(serves[j - 2], serves[j - 1]) and linked(serves[j - 2], serves[j]):
            trio = ranks[j - 2 : j + 1]
            weakest = trio.index(min(trio))
            if weakest == 2:  # j sobra: queda suelto
                j -= 1
                continue
            if weakest == 1:  # el de en medio se descarta
                kinds[j - 1], first = None, j - 2
        kinds[first], kinds[j] = "first_fault", "second"
        j = first - 1
    out: list[Serve] = []
    point = -1
    for s, kind in zip(serves, kinds):
        if kind is None:
            continue
        point += kind != "second"
        out.append(replace(s, kind=kind, point=point))
    return out, len(serves) - len(out)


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
    if n < 2 or t[-1] - t[0] < params.still_s - _EPS:
        return ServeResult("no_data", "too_short", params=params)
    tracks = None if feet is None else player_tracks(t, feet, params)
    return serves_from_tracks(t, tracks, events, ball_seen, params, frame_idx)


def serves_from_tracks(t: np.ndarray, tracks: PlayerTracks | None, events: Sequence[BallEvent] | None = None,
                       ball_seen: np.ndarray | None = None, params: ServeParams = ServeParams(),
                       frame_idx: np.ndarray | None = None) -> ServeResult:
    """Lo mismo que `detect_serves` con los jugadores ya preparados por `player_tracks` (para probar muchos umbrales
    sobre la misma secuencia). `t` es el de la preparación y dura al menos `still_s`."""
    if tracks is not None and tracks.key != _track_key(params):
        raise ValueError("los jugadores se prepararon con otros parámetros de limpieza, filas o suavizado")
    n = len(t)
    events = None if events is None else sorted(events, key=lambda e: e.t)
    if ball_seen is not None:
        ball_seen = np.asarray(ball_seen, bool)
        if ball_seen.shape != (n,):
            raise ValueError(f"ball_seen debe ser (n,) = ({n},), no {ball_seen.shape}")
    if frame_idx is not None and np.shape(frame_idx) != (n,):
        raise ValueError(f"frame_idx debe ser (n,) = ({n},), no {np.shape(frame_idx)}")
    # con más de `_MAX_K_FORMATION` personas el fotograma no da pies (D2): tampoco cuenta como fotograma con jugadores
    has_players = (np.zeros(n, bool) if tracks is None
                   else (tracks.count >= 3) & (tracks.count <= _MAX_K_FORMATION))
    if not has_players.any() and not events:
        return ServeResult("no_data", "no_players_no_ball", params=params)
    cands = [] if tracks is None else _player_candidates(t, tracks, params)
    serves, ranks, rejected = _from_players(cands, t, tracks, events, ball_seen, params)
    alone = _from_ball(t, has_players, events, ball_seen, serves, params)
    ordered = sorted(zip(serves + alone, ranks + [_RANK_BALL] * len(alone)), key=lambda sr: sr[0].t)
    serves, dropped = _number([s for s, _ in ordered], [r for _, r in ordered], events, params)
    rejected += dropped
    idx = np.arange(n) if frame_idx is None else np.asarray(frame_idx)
    serves = [replace(s, frame=int(idx[np.argmin(np.abs(t - s.t))])) for s in serves]
    return ServeResult("ok", None, serves, _gaps(t, has_players, events, params), rejected, params)
