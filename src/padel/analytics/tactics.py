"""T-025: métricas tácticas: regiones respecto a la red, «la cuerda» y desplazamientos conjuntos de la pareja.

Consume `SmoothedTrack` (T-010) tal cual; sólo cuentan los fotogramas dentro de `segments` (observados o
interpolados). Todo en metros, segundos y m/s; los pesos usan el `t` real (`frame_weights`), nunca un fps a fuego.

**Regiones** (por jugador, distancia a la red `d = |y - NET_Y|`, sin recortar `y`):

| identificador | español         | regla                         |
|---------------|-----------------|-------------------------------|
| `too_close`   | demasiado cerca | `d < near_m` (2,25 m)         |
| `ideal`       | ideal           | `near_m <= d <= far_m`        |
| `back`        | fondo           | `d > far_m` (5,5 m)           |

**Cuerda** (por pareja): separación lateral `sep = |x_a - x_b|`.

| identificador | español                | regla                                  |
|---------------|------------------------|----------------------------------------|
| `narrow`      | demasiado juntos       | `sep < rope_min_m` (2,75 m)            |
| `on_rope`     | en cuerda              | `rope_min_m <= sep <= rope_max_m` (5,5)|
| `wide`        | demasiado separados    | `sep > rope_max_m`                     |

**Desplazamiento conjunto**: fotograma en que los dos compañeros tienen velocidad lateral `vx` del mismo signo y
cada uno con `|vx| >= joint_speed` (0,5 m/s, inclusivo).

**Modo de pareja** (ataque / mixto / defensa): el de `pair_positioning` (T-014), reutilizado sin recalcular.

Notas de lectura:

* Las regiones de T-025 (2,25 / 5,5 m de la red) NO son las zonas `net` / `transition` / `defense` de T-012/T-014
  (4 / 7 m). El modo de pareja sigue usando las zonas; conviven dos particiones de la profundidad con nombres
  distintos.
* «Sin dato» no es región ni estado: son `no_data_s` / `no_data_frames`. Un fotograma sin posición de algún
  compañero no suma a ninguna región de ese jugador ni a la cuerda de la pareja.
* Porcentajes: regiones sobre el tiempo con posición del jugador; cuerda sobre el tiempo con posición de los dos;
  conjunto sobre el tiempo con velocidad de los dos. `None` si el denominador es 0. `mean_sep_m` pondera cada
  fotograma por igual.
* Velocidad lateral: la de T-011 (recta de mínimos cuadrados en una ventana centrada de `vel_window_s` segundos, por
  tramo, sin cruzar cortes; los auxiliares de `movement.py` se importan, no se copian), sólo la columna `x`.
  Tramos de un fotograma no tienen velocidad (NaN) y se cuentan en `no_velocity_frames`.
* Sin histéresis en regiones ni cuerda (el criterio no la pide); el modo de pareja trae la suya.
* **Máscara de juego (T-321).** Con `mask` (bool `(N,)`) sólo suman sus fotogramas, con el peso del vídeo entero;
  `total_s` y los «sin dato» son los de la máscara. Para la velocidad lateral cada racha de `mask` es un tramo aparte:
  nada de fuera entra en el ajuste. El modo es `pair_positioning` con la misma máscara.

Modos de fallo: (1) sesgo a la baja de los desplazamientos conjuntos con ruido: la conjunción de dos velocidades
ruidosas cerca del umbral pierde fotogramas al arrancar y frenar juntos (medido: -1 a -5 fotogramas en 12 s con
2 px); (2) ruido real mayor de 2 px: la desviación de `vx` crece y un jugador parado puede superar `joint_speed`
(no medido por encima de 2 px; `joint_speed` y `vel_window_s` son configurables y se declaran en la salida);
(3) giros más cortos que la ventana (amagos < 0,4 s) se suavizan y pueden no llegar al umbral; (4) un jugador
quieto a < 0,5 m de un umbral reparte su tiempo entre dos regiones o estados.

Sólo `numpy`. Determinista (sumas en orden de fotograma), no lee `sim_truth`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from padel.analytics.heatmap import _check_segments, _in_segments, frame_weights
from padel.analytics.movement import _line_velocity, _window_size, _window_velocity
from padel.analytics.play_map import check_mask, mask_runs
from padel.analytics.positioning import MIN_DWELL_S, PairPositioning, pair_positioning
from padel.court import NET_Y
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS, TEAMS

REGIONS = ("too_close", "ideal", "back")  # demasiado cerca / ideal / fondo
ROPE_STATES = ("narrow", "on_rope", "wide")  # demasiado juntos / en cuerda / demasiado separados
NEAR_M, FAR_M = 2.25, 5.5
ROPE_MIN_M, ROPE_MAX_M = 2.75, 5.5
JOINT_SPEED = 0.5  # m/s
VEL_WINDOW_S = 0.4  # s


def _finite(name: str, v) -> float:
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{name} debe ser finito, no {v!r}")
    return f


@dataclass(frozen=True)
class TacticsParams:
    near_m: float
    far_m: float
    rope_min_m: float
    rope_max_m: float
    joint_speed: float
    vel_window_s: float
    min_dwell_s: float

    def to_dict(self) -> dict:
        return {
            "near_m": float(self.near_m),
            "far_m": float(self.far_m),
            "rope_min_m": float(self.rope_min_m),
            "rope_max_m": float(self.rope_max_m),
            "joint_speed": float(self.joint_speed),
            "vel_window_s": float(self.vel_window_s),
            "min_dwell_s": float(self.min_dwell_s),
        }


def _check_params(near_m, far_m, rope_min_m, rope_max_m, joint_speed, vel_window_s, min_dwell_s) -> TacticsParams:
    near, far = _finite("near_m", near_m), _finite("far_m", far_m)
    if not 0 <= near < far:
        raise ValueError(f"se exige 0 <= near_m < far_m, no {near_m!r}, {far_m!r}")
    rmin, rmax = _finite("rope_min_m", rope_min_m), _finite("rope_max_m", rope_max_m)
    if not 0 <= rmin < rmax:
        raise ValueError(f"se exige 0 <= rope_min_m < rope_max_m, no {rope_min_m!r}, {rope_max_m!r}")
    js = _finite("joint_speed", joint_speed)
    if js <= 0:
        raise ValueError(f"joint_speed debe ser > 0, no {joint_speed!r}")
    vw = _finite("vel_window_s", vel_window_s)
    if vw <= 0:
        raise ValueError(f"vel_window_s debe ser > 0, no {vel_window_s!r}")
    md = _finite("min_dwell_s", min_dwell_s)
    if md < 0:
        raise ValueError(f"min_dwell_s debe ser >= 0, no {min_dwell_s!r}")
    return TacticsParams(near, far, rmin, rmax, js, vw, md)


@dataclass(frozen=True)
class PlayerRegions:
    time_s: dict[str, float]  # claves de REGIONS
    pct: dict[str, float | None]  # % sobre `data_s`; None si `data_s == 0`
    data_s: float
    no_data_s: float
    no_data_frames: int
    total_s: float  # = data_s + no_data_s

    def to_dict(self) -> dict:
        return {
            "time_s": {r: float(self.time_s[r]) for r in REGIONS},
            "pct": {r: None if self.pct[r] is None else float(self.pct[r]) for r in REGIONS},
            "data_s": float(self.data_s),
            "no_data_s": float(self.no_data_s),
            "no_data_frames": int(self.no_data_frames),
            "total_s": float(self.total_s),
        }


@dataclass(frozen=True)
class RopeStats:
    mean_sep_m: float | None
    time_s: dict[str, float]  # claves de ROPE_STATES
    pct: dict[str, float | None]

    def to_dict(self) -> dict:
        return {
            "mean_sep_m": None if self.mean_sep_m is None else float(self.mean_sep_m),
            "time_s": {s: float(self.time_s[s]) for s in ROPE_STATES},
            "pct": {s: None if self.pct[s] is None else float(self.pct[s]) for s in ROPE_STATES},
        }


@dataclass(frozen=True)
class JointStats:
    joint_s: float
    pct: float | None
    data_s: float  # tiempo con velocidad lateral de los dos
    no_velocity_frames: int

    def to_dict(self) -> dict:
        return {
            "joint_s": float(self.joint_s),
            "pct": None if self.pct is None else float(self.pct),
            "data_s": float(self.data_s),
            "no_velocity_frames": int(self.no_velocity_frames),
        }


@dataclass(frozen=True)
class PairTactics:
    players: tuple[str, str]
    rope: RopeStats
    joint: JointStats
    data_s: float  # tiempo con posición de los dos
    no_data_s: float
    no_data_frames: int
    total_s: float
    mode: PairPositioning

    def to_dict(self) -> dict:
        return {
            "players": list(self.players),
            "rope": self.rope.to_dict(),
            "joint": self.joint.to_dict(),
            "data_s": float(self.data_s),
            "no_data_s": float(self.no_data_s),
            "no_data_frames": int(self.no_data_frames),
            "total_s": float(self.total_s),
            "mode": self.mode.to_dict(),
        }


@dataclass(frozen=True)
class TacticsReport:
    params: TacticsParams
    players: dict[str, PlayerRegions]
    teams: dict[str, PairTactics]

    def to_dict(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "players": {p: v.to_dict() for p, v in self.players.items()},
            "teams": {t: v.to_dict() for t, v in self.teams.items()},
        }


def _presence(sm: SmoothedTrack, pid: str) -> np.ndarray:
    """Máscara de fotogramas con posición (dentro de `segments`); valida el contrato de `SmoothedTrack`."""
    n = len(sm.times)
    if pid not in sm.positions:
        return np.zeros(n, dtype=bool)
    segs = sm.segments.get(pid, [])
    _check_segments(n, segs)
    inside = _in_segments(n, segs)
    pos = sm.positions[pid]
    for k in np.flatnonzero(inside):
        if not np.isfinite(pos[k]).all():
            raise ValueError(f"{pid}: posición no finita en el fotograma {int(k)} dentro de un tramo")
    return inside


def _region(d: float, near_m: float, far_m: float) -> str:
    if d < near_m:
        return "too_close"
    return "ideal" if d <= far_m else "back"


def region_labels(sm: SmoothedTrack, pid: str, near_m: float = NEAR_M, far_m: float = FAR_M) -> list[str | None]:
    """Región (`REGIONS`) del jugador por fotograma; `None` = sin posición.

    `ValueError` con umbrales inválidos, un tramo fuera de `[0, N)` o una posición no finita dentro de un tramo."""
    near, far = _finite("near_m", near_m), _finite("far_m", far_m)
    if not 0 <= near < far:
        raise ValueError(f"se exige 0 <= near_m < far_m, no {near_m!r}, {far_m!r}")
    inside = _presence(sm, pid)
    out: list[str | None] = [None] * len(sm.times)
    for k in np.flatnonzero(inside):
        out[int(k)] = _region(abs(float(sm.positions[pid][k, 1]) - NET_Y), near, far)
    return out


def lateral_velocity(
    sm: SmoothedTrack, pid: str, vel_window_s: float = VEL_WINDOW_S, mask=None
) -> np.ndarray:
    """Velocidad lateral `vx` (N,) en m/s del jugador; NaN fuera de tramos y en tramos de un fotograma.

    Estimador de T-011 con orden 1 por tramo (nunca cruza un corte). Con `mask` (T-321) los tramos se cortan además con
    sus rachas, y fuera de ellas es NaN."""
    w = _window_size(sm, vel_window_s, 1, 0.0)
    n_all = len(sm.times)
    if mask is not None:
        mask = check_mask(mask, n_all)
    vx = np.full(n_all, np.nan)
    inside = _presence(sm, pid)
    if not inside.any():
        return vx
    t_all = np.asarray(sm.times, float)
    pos = sm.positions[pid]
    segments = sm.segments.get(pid, [])
    if mask is not None:
        segments = [(max(k0, a), min(k1, b)) for k0, k1 in segments for a, b in mask_runs(mask)
                    if max(k0, a) <= min(k1, b)]
    for k0, k1 in segments:
        t, xy = t_all[k0 : k1 + 1], pos[k0 : k1 + 1]
        n = len(t)
        if n < 2:
            continue
        if n < w:
            vx[k0 : k1 + 1] = _line_velocity(t, xy)[0]
        else:
            vx[k0 : k1 + 1] = _window_velocity(t, xy, w, 1, vel_window_s / 2)[:, 0]
    return vx


def _player(labels: list[str | None], w: np.ndarray) -> PlayerRegions:
    time_s = {r: 0.0 for r in REGIONS}
    no_data_s, no_data_frames = 0.0, 0
    for k, lab in enumerate(labels):  # orden de fotograma: determinista
        if lab is None:
            no_data_s += float(w[k])
            no_data_frames += 1
        else:
            time_s[lab] += float(w[k])
    data_s = 0.0
    for r in REGIONS:
        data_s += time_s[r]
    pct = {r: (100.0 * time_s[r] / data_s if data_s > 0 else None) for r in REGIONS}
    return PlayerRegions(time_s, pct, data_s, no_data_s, no_data_frames, data_s + no_data_s)


def _pair(
    sm: SmoothedTrack,
    players: tuple[str, str],
    w: np.ndarray,
    present: dict[str, np.ndarray],
    vx: dict[str, np.ndarray],
    p: TacticsParams,
    mode: PairPositioning,
    frames,
) -> PairTactics:
    a, b = players
    both = present[a] & present[b]
    time_s = {s: 0.0 for s in ROPE_STATES}
    no_data_s, no_data_frames = 0.0, 0
    sep_sum, sep_n = 0.0, 0
    joint_s, vel_data_s, no_vel = 0.0, 0.0, 0
    for k in frames:  # orden de fotograma: determinista
        if not both[k]:
            no_data_s += float(w[k])
            no_data_frames += 1
            continue
        sep = abs(float(sm.positions[a][k, 0]) - float(sm.positions[b][k, 0]))
        sep_sum += sep
        sep_n += 1
        if sep < p.rope_min_m:
            time_s["narrow"] += float(w[k])
        elif sep <= p.rope_max_m:
            time_s["on_rope"] += float(w[k])
        else:
            time_s["wide"] += float(w[k])
        va, vb = vx[a][k], vx[b][k]
        if not (math.isfinite(va) and math.isfinite(vb)):
            no_vel += 1
            continue
        vel_data_s += float(w[k])
        s = p.joint_speed
        if (va >= s and vb >= s) or (va <= -s and vb <= -s):
            joint_s += float(w[k])
    data_s = 0.0
    for s in ROPE_STATES:
        data_s += time_s[s]
    pct = {s: (100.0 * time_s[s] / data_s if data_s > 0 else None) for s in ROPE_STATES}
    rope = RopeStats(sep_sum / sep_n if sep_n else None, time_s, pct)
    joint = JointStats(joint_s, 100.0 * joint_s / vel_data_s if vel_data_s > 0 else None, vel_data_s, no_vel)
    return PairTactics(tuple(players), rope, joint, data_s, no_data_s, no_data_frames, data_s + no_data_s, mode)


def tactical_stats(
    sm: SmoothedTrack,
    *,
    near_m: float = NEAR_M,
    far_m: float = FAR_M,
    rope_min_m: float = ROPE_MIN_M,
    rope_max_m: float = ROPE_MAX_M,
    joint_speed: float = JOINT_SPEED,
    vel_window_s: float = VEL_WINDOW_S,
    min_dwell_s: float = MIN_DWELL_S,
    mask=None,
) -> TacticsReport:
    """Regiones por jugador y cuerda, desplazamientos conjuntos y modo por pareja. Ver el docstring del módulo.

    `mask` (T-321): bool `(N,)`; con ella sólo cuentan esos fotogramas y la velocidad no cruza sus huecos. `None` =
    todos.

    `ValueError` con parámetros inválidos, `sm.times` no creciente, un tramo fuera de `[0, N)`, una posición no
    finita dentro de un tramo o una `mask` de otra forma o tipo. Los umbrales usados salen en `params`."""
    p = _check_params(near_m, far_m, rope_min_m, rope_max_m, joint_speed, vel_window_s, min_dwell_s)
    _window_size(sm, p.vel_window_s, 1, 0.0)  # valida ventana y `sm.times`
    n = len(sm.times)
    w = frame_weights(sm.times, [(0, n - 1)]) if n else np.zeros(0)
    if mask is not None:
        mask = check_mask(mask, n)
    frames = range(n) if mask is None else np.flatnonzero(mask).tolist()
    present = {pid: _presence(sm, pid) for pid in PLAYER_IDS}
    players = {}
    for pid in PLAYER_IDS:
        labels = region_labels(sm, pid, p.near_m, p.far_m)
        players[pid] = _player([labels[k] for k in frames], w[list(frames)])
    vx = {pid: lateral_velocity(sm, pid, p.vel_window_s, mask=mask) for pid in PLAYER_IDS}
    modes = pair_positioning(sm, p.min_dwell_s, mask=mask)
    teams = {t: _pair(sm, (a, b), w, present, vx, p, modes.teams[t], frames) for t, (a, b) in TEAMS.items()}
    return TacticsReport(p, players, teams)
