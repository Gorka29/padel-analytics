"""Golpes por fusión de audio, trayectoria y turnos de pareja (T-037, ADR-038).

Paso puro y opcional entre `track_ball(...).events` y `shot_stats`: recibe los eventos de `track_ball` y devuelve una
lista del mismo tipo (`list[BallEvent]`). Con audio (`OnsetTrack`):

1. **Afina** un golpe de entrada al onset compatible más cercano (±`refine_s`).
2. **Rescata** golpes que `track_ball` perdió donde coinciden un onset, un cambio de velocidad de la pelota con
   detecciones reales y la pelota en la columna de un jugador. Los rescates se eligen para que las parejas alternen
   (programación dinámica, `_select_turns`).

Nunca borra un evento de entrada ni toca botes, paredes u `other`. Sin audio (`onsets=None`, o ningún onset por
encima de `min_score`) devuelve **los mismos objetos** de entrada. **El audio nunca decide solo un golpe:** todo golpe
que no es uno de entrada intacto pasa `support` (≥ `min_side` detecciones reales a cada lado dentro de `side_s`),
y con una ventana sin pelota de 1 s > 2·`side_s` uno de los dos lados cae entero en la ventana, así que
`FusionParams` rechaza `side_s ≥ 0,5` para que nadie rompa la garantía en silencio.

Hipótesis internas (nunca se publican; ADR-002 y ADR-005): el micrófono está en el centro óptico de la cámara, el golpe
suena a `hit_height_m` sobre el suelo y la pelota está en una columna vertical de `column_top_m` sobre el jugador.
Todo va en segundos con el periodo `Δ` medido de `t`. Sólo se usan detecciones reales (con la limpieza de
`track_ball`), nunca la interpolación. No lee `BallEvent.player` de la entrada, ni `sim_truth`, ni importa
`padel.audio`: el audio llega como `OnsetTrack` numérico en tiempo de vídeo. Determinista y sin RNG.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from padel.court import LENS_INPUT_MSG, CourtCalibration, side_of
from padel.tracking.ball import BallEvent, remove_outliers
from padel.types import PLAYER_IDS, team_of

_CONTACT_KINDS = ("hit", "bounce", "wall")
_TEAMS = ("T1", "T2")


@dataclass(frozen=True)
class OnsetTrack:
    """Onsets de audio sólo numéricos: `t` (s, tiempo del vídeo, ascendente) y `score` (z del flujo espectral)."""

    t: np.ndarray
    score: np.ndarray


@dataclass(frozen=True)
class FusionParams:
    """Parámetros de la fusión. Los siete ajustables (`min_score`, `refine_s`, `min_side`, `min_kink`, `kink_tol_s`,
    `max_ray_m`, `contact_guard_s`) salen de la pasada por coordenadas de T-037 en las semillas 0-19, SNR 10 dB
    (`scripts/experiments/hit_fusion_eval.py tune`, que parte de `START` de `tests/fusion_scenarios.py`). Esa tabla
    se midió con el código de la ronda 1, anterior a `side_ok` y al cambio de `_dedup` de la ronda 2, y los defectos
    no se han vuelto a ajustar desde entonces (la reserva 20-39 se midió con estos valores); no se tocan. El resto es
    física o supuestos del simulador."""

    min_score: float = 10.0
    sound_speed_ms: float = 343.0
    hit_height_m: float = 1.0
    refine_s: float = 0.1
    side_s: float = 0.2
    min_side: int = 4
    min_kink: float = 1.0
    min_speed_px_s: float = 30.0
    kink_scan_s: float = 0.1
    kink_tol_s: float = 0.02
    max_ray_m: float = 0.6
    column_top_m: float = 2.5
    contact_guard_s: float = 0.25
    min_hit_gap_s: float = 0.15
    turn_reset_s: float = 4.0
    radius_m: float = 2.0
    max_jump_px: float = 80.0

    def __post_init__(self):
        if not (0.0 < self.side_s < 0.5):
            raise ValueError(f"side_s debe estar en (0, 0,5) s (garantía de «el audio no decide solo»), no {self.side_s!r}")


# ---------------------------------------------------------------------------------------------- geometría
def _ray_dist(cam, uv, xy, column_top_m: float) -> float:
    """Distancia (m) entre la semirrecta de la cámara por `uv` (`s > 0`) y el segmento vertical
    `{(x, y, z): z ∈ [0, column_top_m]}`. Mínimo exacto de una cuadrática convexa en `(s, z)` sobre `[0, ∞) × [0, H]`."""
    d = np.linalg.solve(cam.K, np.array([float(uv[0]), float(uv[1]), 1.0])) @ cam.R
    d = d / np.linalg.norm(d)
    base = np.array([float(xy[0]), float(xy[1]), 0.0])
    w = np.asarray(cam.C, float) - base  # ray(s) − col(z) = w + s·d − z·ez
    ez = np.array([0.0, 0.0, 1.0])
    h = float(column_top_m)
    best = math.inf

    def dist(s: float, z: float) -> float:
        return float(np.linalg.norm(w + s * d - z * ez))

    # interior: minimiza |w + s d − z ez|² → [1, −dz; −dz, 1][s, z] = [−w·d, w·ez]
    dz = float(d @ ez)
    det = 1.0 - dz * dz
    if det > 1e-12:
        a, b = -float(w @ d), float(w @ ez)
        s = (a + dz * b) / det
        z = (dz * a + b) / det
        if s >= 0.0 and 0.0 <= z <= h:
            best = min(best, dist(s, z))
    # aristas: s = 0 (z libre), z = 0 y z = H (s libre ≥ 0)
    best = min(best, dist(0.0, min(max(float(w @ ez), 0.0), h)))
    for z in (0.0, h):
        best = min(best, dist(max(-float((w - z * ez) @ d), 0.0), z))
    return best


# ---------------------------------------------------------------------------------------------- turnos
@dataclass(frozen=True)
class _Item:
    """Un elemento de la secuencia de turnos. Fijo: golpe de salida con su pareja (`teams = (team,)`, o `()` si no
    tiene). Opcional: candidato a rescate con las parejas posibles (`teams`) y su `score`."""

    t: float
    fixed: bool
    teams: tuple[str, ...]
    score: float = 0.0


def _compatible(prev: tuple[str, bool] | None, team: str, fixed: bool) -> bool:
    """Dos golpes consecutivos son de parejas distintas; dos fijos seguidos de la misma pareja se admiten."""
    if prev is None:
        return True
    p_team, p_fixed = prev
    return p_team != team or (fixed and p_fixed)


def _select_turns(items: Sequence[_Item], turn_reset_s: float) -> dict[int, str]:
    """Qué opcionales se rescatan y con qué pareja (índice del elemento → pareja), por programación dinámica.

    Los elementos van ordenados por `t`. La lista se parte en tramos donde dos consecutivos distan más de
    `turn_reset_s`. En cada tramo se maximiza (nº de rescatados, Σ score) con las reglas: dos golpes consecutivos de
    la secuencia elegida son de parejas distintas; un fijo sin pareja reinicia la restricción; dos fijos
    consecutivos de la misma pareja se admiten; un opcional nunca es de la misma pareja que el golpe anterior ni el
    siguiente. Estado = (pareja del último, si era fijo), 5 estados con el libre: O(n). En un empate exacto se
    prefiere no rescatar y, después, T1 antes que T2 (las transiciones se ofrecen en ese orden y sólo una mejora
    estricta sustituye). Entre dos opcionales alternativos (que no pueden ir juntos) gana el más temprano.
    """
    chosen: dict[int, str] = {}
    start = 0
    n = len(items)
    for i in range(1, n + 1):
        if i < n and items[i].t - items[i - 1].t <= turn_reset_s:
            continue
        chosen.update(_select_segment(items, start, i))
        start = i
    return chosen


def _select_segment(items: Sequence[_Item], lo: int, hi: int) -> dict[int, str]:
    State = tuple[str, bool] | None
    dp: dict[State, tuple[tuple[int, float], tuple[tuple[int, str], ...]]] = {None: ((0, 0.0), ())}
    for i in range(lo, hi):
        it = items[i]
        new: dict[State, tuple[tuple[int, float], tuple[tuple[int, str], ...]]] = {}

        def offer(state, val, path, new=new):
            if state not in new or val > new[state][0]:
                new[state] = (val, path)

        if it.fixed:
            team = it.teams[0] if it.teams else None
            for state, (val, path) in dp.items():
                if team is None:
                    offer(None, val, path)
                elif _compatible(state, team, True):
                    offer((team, True), val, path)
        else:
            for state, (val, path) in dp.items():  # primero «no rescatar»: gana en un empate exacto
                offer(state, val, path)
            for team in _TEAMS:  # después T1 antes que T2
                for state, (val, path) in dp.items():
                    if team in it.teams and _compatible(state, team, False):
                        offer((team, False), (val[0] + 1, val[1] + it.score), (*path, (i, team)))
        dp = new
    best = None
    for val, path in dp.values():
        if best is None or val > best[0]:
            best = (val, path)
    return dict(best[1]) if best else {}


# ---------------------------------------------------------------------------------------------- escena
class _Scene:
    """Detecciones reales, cámara, jugadores y las puertas visuales (`support`, `kink`, rayo), con caché."""

    def __init__(self, t, uv, calib: CourtCalibration, player_pos: Mapping[str, np.ndarray], p: FusionParams):
        self.p = p
        self.t = t
        self.n = len(t)
        self.delta = float(np.median(np.diff(t))) if self.n > 1 else 1.0
        clean = remove_outliers(uv, max_jump_px=p.max_jump_px)
        real = np.isfinite(clean).all(axis=1)
        self.tr = t[real]
        self.ur = clean[real]
        self.cam = calib.camera()
        self.C = np.asarray(self.cam.C, float)
        self.player_pos = {pid: np.asarray(a, float) for pid, a in player_pos.items() if pid in PLAYER_IDS}
        self._fits: dict[int, tuple | None] = {}

    @staticmethod
    def _key(tau: float) -> int:
        return round(tau * 1e9)

    # -- jugadores
    def nearest_frame(self, tau: float) -> int:
        k = int(np.searchsorted(self.t, tau))
        if k <= 0:
            return 0
        if k >= self.n:
            return self.n - 1
        return k if self.t[k] - tau < tau - self.t[k - 1] else k - 1

    def pos(self, pid: str, tau: float) -> tuple[float, float] | None:
        a = self.player_pos.get(pid)
        if a is None or tau < self.t[0] - self.delta or tau > self.t[-1] + self.delta:
            return None
        xy = a[self.nearest_frame(tau)]
        if not np.all(np.isfinite(xy)):
            return None
        return float(xy[0]), float(xy[1])

    def assign(self, e: BallEvent) -> str | None:
        """Jugador que `shot_stats` asigna al golpe: el más cercano a `e.court_xy` en su mitad y a ≤ `radius_m`."""
        if e.court_xy is None:
            return None
        try:
            ex, ey = float(e.court_xy[0]), float(e.court_xy[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(ex) and math.isfinite(ey)):
            return None
        best: tuple[str, float] | None = None
        for pid in PLAYER_IDS:
            q = self.pos(pid, e.t)
            if q is None or side_of(q[1]) != side_of(ey):
                continue
            d = math.hypot(q[0] - ex, q[1] - ey)
            if d <= self.p.radius_m and (best is None or d < best[1]):
                best = (pid, d)
        return None if best is None else best[0]

    # -- audio
    def video_time(self, onset_t: float, xy) -> float:
        """Instante de vídeo de un onset: resta la propagación desde `(x, y, hit_height_m)` hasta la cámara."""
        src = np.array([float(xy[0]), float(xy[1]), self.p.hit_height_m])
        return float(onset_t - np.linalg.norm(self.C - src) / self.p.sound_speed_ms)

    # -- visión
    def _counts(self, tau: float) -> tuple[int, int, int, int]:
        tr, s = self.tr, self.p.side_s
        lo = int(np.searchsorted(tr, tau - s, "left"))
        ml = int(np.searchsorted(tr, tau, "left"))
        mr = int(np.searchsorted(tr, tau, "right"))
        hi = int(np.searchsorted(tr, tau + s, "right"))
        return lo, ml, mr, hi

    def support(self, tau: float) -> bool:
        lo, ml, mr, hi = self._counts(tau)
        return ml - lo >= self.p.min_side and hi - mr >= self.p.min_side

    def _fit(self, tau: float):
        """Parábolas de `u` y `v` a cada lado de `tau`: `(pos_in, vel_in, pos_out, vel_out)` o `None`."""
        key = self._key(tau)
        if key in self._fits:
            return self._fits[key]
        lo, ml, mr, hi = self._counts(tau)
        need = max(self.p.min_side, 2)
        out = None
        if ml - lo >= need and hi - mr >= need:
            sides = []
            for a, b in ((lo, ml), (mr, hi)):
                x = self.tr[a:b] - tau
                deg = min(2, len(x) - 1)
                coef = np.polyfit(x, self.ur[a:b], deg)
                sides.append((coef[-1], coef[-2]))
            out = (sides[0][0], sides[0][1], sides[1][0], sides[1][1])
        self._fits[key] = out
        return out

    def kink(self, tau: float) -> float:
        f = self._fit(tau)
        if f is None:
            return 0.0
        v_in, v_out = f[1], f[3]
        m = max(float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out)))
        if m < self.p.min_speed_px_s:
            return 0.0
        return float(np.linalg.norm(v_out - v_in)) / m

    def ball_uv(self, tau: float) -> tuple[float, float] | None:
        f = self._fit(tau)
        if f is None:
            return None
        c = (f[0] + f[2]) / 2.0
        return float(c[0]), float(c[1])

    def kink_ok(self, tau: float) -> bool:
        """`kink(tau) ≥ min_kink` y el máximo de `kink` en `tau ± kink_scan_s` cae a `kink_tol_s` de `tau`."""
        if self.kink(tau) < self.p.min_kink:
            return False
        j_max = math.floor(self.p.kink_scan_s / self.delta + 1e-9)
        best_j, best_k = 0, -1.0
        for j in sorted(range(-j_max, j_max + 1), key=abs):
            k = self.kink(tau + j * self.delta)
            if k > best_k + 1e-12:
                best_j, best_k = j, k
        return abs(best_j * self.delta) <= self.p.kink_tol_s

    def ray_dist(self, tau: float, xy) -> float:
        uv = self.ball_uv(tau)
        if uv is None:
            return math.inf
        return _ray_dist(self.cam, uv, xy, self.p.column_top_m)

    def side_ok(self, tau: float, xy) -> bool:
        """La pelota está en la misma mitad (`side_of`) que el jugador, como exige `assign`. Hipótesis interna: el
        rayo de la pelota cortado con el plano `hit_height_m` (la misma altura de la alineación del audio). Evita elegir
        a un jugador de la otra mitad cuyo rayo-columna pasa por encima de la pelota."""
        uv = self.ball_uv(tau)
        if uv is None:
            return False
        ground = self.cam.backproject_to_height([uv], self.p.hit_height_m)[0]
        return side_of(float(ground[1])) == side_of(float(xy[1]))

    def visual_ok(self, tau: float, xy) -> bool:
        return (self.support(tau) and self.kink_ok(tau)
                and self.ray_dist(tau, xy) <= self.p.max_ray_m and self.side_ok(tau, xy))

    def guard_ok(self, tau: float, events: Sequence[BallEvent], excluding: BallEvent | None = None) -> bool:
        """Ningún `hit`/`bounce`/`wall` (salvo `excluding`) a menos de `contact_guard_s` de `tau`."""
        g = self.p.contact_guard_s
        return not any(e.kind in _CONTACT_KINDS and e is not excluding and abs(e.t - tau) < g for e in events)


# ---------------------------------------------------------------------------------------------- validación
def _validate(events, t, uv, calib, player_pos, onsets) -> None:
    if calib.k1 != 0.0:
        raise ValueError(LENS_INPUT_MSG)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or (len(t) > 1 and not np.all(np.diff(t) > 0)):
        raise ValueError("t debe ser 1-D, finito y estrictamente creciente")
    if uv.shape != (len(t), 2):
        raise ValueError(f"uv debe tener forma ({len(t)}, 2), no {uv.shape}")
    for pid, a in player_pos.items():
        if np.shape(a) != (len(t), 2):
            raise ValueError(f"player_pos[{pid!r}] debe tener forma ({len(t)}, 2), no {np.shape(a)}")
    ts = [float(e.t) for e in events]
    if not all(math.isfinite(x) for x in ts) or any(b < a for a, b in itertools.pairwise(ts)):
        raise ValueError("los eventos deben venir con t finito y ordenados")
    ot, osc = np.asarray(onsets.t, float), np.asarray(onsets.score, float)
    if ot.ndim != 1 or ot.shape != osc.shape:
        raise ValueError("onsets.t y onsets.score deben ser 1-D y de igual longitud")
    if not (np.all(np.isfinite(ot)) and np.all(np.isfinite(osc))):
        raise ValueError("onsets.t y onsets.score deben ser finitos")
    if len(ot) > 1 and np.any(np.diff(ot) < 0):
        raise ValueError("onsets.t debe ser no decreciente")


def _dedup(cands: Sequence[dict], min_gap_s: float) -> list[dict]:
    """De dos candidatos demasiado juntos queda el de mayor `score` (empate: el anterior). Cada candidato se emite
    con el instante de la opción elegida, entre `key` y `key + spread`; por eso la separación exigida entre claves
    suma los dos `spread`, y dos rescates emitidos nunca quedan a menos de `min_gap_s`."""
    kept: list[dict] = []
    for c in sorted(cands, key=lambda c: (-c["score"], c["key"])):
        if all(abs(c["key"] - k["key"]) >= min_gap_s + c["spread"] + k["spread"] for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["key"])


# ---------------------------------------------------------------------------------------------- fusión
def fuse_hits(
    events: Sequence[BallEvent],
    t: np.ndarray,
    uv: np.ndarray,
    calib: CourtCalibration,
    player_pos: Mapping[str, np.ndarray],
    onsets: OnsetTrack | None,
    params: FusionParams | None = None,
) -> list[BallEvent]:
    """Afina y rescata golpes con el audio (ver el docstring del módulo). Misma lista de `BallEvent` que entra, más
    los golpes rescatados; con `onsets=None` (o sin onsets útiles) son los mismos objetos y en el mismo orden.

    `t`, `uv`, `calib` y `player_pos` son los que recibe `track_ball`; `uv` son las detecciones **crudas** (con NaN).
    `player_pos[pid]` es (N, 2) en metros, con NaN donde falta. Los eventos deben venir ordenados por `t`.
    """
    if onsets is None:
        return list(events)
    params = params or FusionParams()
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    _validate(events, t, uv, calib, player_pos, onsets)
    ot = np.asarray(onsets.t, float)
    osc = np.asarray(onsets.score, float)
    use = (osc >= params.min_score) & (ot >= t[0]) & (ot <= t[-1]) if len(t) else np.zeros(len(ot), bool)
    if not use.any():
        return list(events)
    scene = _Scene(t, uv, calib, player_pos, params)
    pool = [(float(a), float(b)) for a, b in zip(ot[use], osc[use], strict=True)]  # (t, score), no consumidos

    cur: list[BallEvent] = list(events)  # estado de salida: golpes movidos en su sitio

    # ---- 4. afinado
    for i, h in enumerate(events):
        if h.kind != "hit":
            continue
        pid = scene.assign(h)
        if pid is None:
            continue
        cands = []
        for k, (o_t, _s) in enumerate(pool):
            tv = scene.video_time(o_t, h.court_xy)
            if abs(tv - h.t) <= params.refine_s:
                cands.append((abs(tv - h.t), o_t, k, tv))
        cands.sort()
        for _d, _o, k, tv in cands:
            xy = scene.pos(pid, tv)
            if xy is None or not scene.visual_ok(tv, xy):
                continue
            if not scene.guard_ok(tv, cur, excluding=cur[i]):
                continue
            if any(j != i and cur[j].kind == "hit" and abs(cur[j].t - tv) < params.min_hit_gap_s
                   for j in range(len(cur))):
                continue
            lo_t, hi_t = sorted((h.t, tv))
            if any(j != i and lo_t < events[j].t < hi_t for j in range(len(events))):
                continue
            del pool[k]
            f = scene.nearest_frame(tv)
            if f != h.frame_idx:
                new = BallEvent(frame_idx=f, t=float(tv), kind="hit", uv=scene.ball_uv(tv),
                                court_xy=xy, player=pid)
                cur[i] = new
            break

    # ---- 5. candidatos a rescate
    cands_r: list[dict] = []
    for o_t, o_s in pool:
        options: dict[str, tuple[float, str, float, tuple[float, float]]] = {}
        for pid in PLAYER_IDS:
            q = scene.pos(pid, o_t)
            if q is None:
                continue
            tv = scene.video_time(o_t, q)
            xy = scene.pos(pid, tv)
            if xy is None or not scene.guard_ok(tv, cur):
                continue
            if any(e.kind == "hit" and abs(e.t - tv) < params.min_hit_gap_s for e in cur):
                continue
            if not scene.visual_ok(tv, xy):
                continue
            d = scene.ray_dist(tv, xy)
            team = team_of(pid)
            if team not in options or d < options[team][0]:
                options[team] = (d, pid, tv, xy)
        if options:
            tvs = [v[2] for v in options.values()]
            cands_r.append({"key": min(tvs), "spread": max(tvs) - min(tvs), "score": o_s, "options": options})
    kept = _dedup(cands_r, params.min_hit_gap_s)

    # ---- 6. turnos de pareja
    items: list[tuple[float, int, _Item, int]] = []  # (t, orden, item, índice de candidato o -1)
    for i, e in enumerate(cur):
        if e.kind == "hit":
            pid = scene.assign(e)
            teams = (team_of(pid),) if pid is not None else ()
            items.append((e.t, 0, _Item(e.t, True, teams), -1))
    for j, c in enumerate(kept):
        items.append((c["key"], 1, _Item(c["key"], False, tuple(sorted(c["options"])), c["score"]), j))
    items.sort(key=lambda x: (x[0], x[1]))
    pick = _select_turns([x[2] for x in items], params.turn_reset_s)

    # ---- 7. salida
    rescued: list[BallEvent] = []
    for idx, team in pick.items():
        c = kept[items[idx][3]]
        _d, pid, tv, xy = c["options"][team]
        rescued.append(BallEvent(frame_idx=scene.nearest_frame(tv), t=float(tv), kind="hit",
                                 uv=scene.ball_uv(tv), court_xy=xy, player=pid))
    merged = [(e.t, 0, k, e) for k, e in enumerate(cur)] + [(e.t, 1, k, e) for k, e in enumerate(rescued)]
    merged.sort(key=lambda x: x[:3])
    return [x[3] for x in merged]
