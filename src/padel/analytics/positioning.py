"""T-014: posicionamiento por pareja (ataque / mixto / defensa) y transiciones.

Consume `SmoothedTrack` (T-010) tal cual y la zona de cada jugador de `padel.analytics.heatmap.zone_labels`
(T-012, `padel.court.zone_of` sobre la `y` recortada a [0, 20]). Sólo cuentan los fotogramas dentro de `segments`.

Estado de la pareja en un fotograma (identificadores en inglés, el informe lo traduce al presentar):

| estado    | español | regla                                              |
|-----------|---------|----------------------------------------------------|
| `attack`  | ataque  | los dos jugadores en `net`                         |
| `defense` | defensa | los dos jugadores en `defense`                     |
| `mixed`   | mixto   | cualquier otro caso (incluye los dos en `transition`) |

«Sin dato» no es un estado: a algún jugador le falta posición (ni presente ni interpolado) y el fotograma se cuenta
en `no_data_frames` / `no_data_s`, sin sumar a ningún estado.

**Transición.** Es un cambio de estado cuyo estado nuevo dura al menos `min_dwell_s` segundos (con `t` real; por
defecto 0,5 s). Su instante es el primer fotograma del estado nuevo. Lo más corto no cuenta como estado nuevo y suma
al estado vigente (el confirmado antes): **el tiempo por estado es el del estado confirmado**, así que el tiempo por
estado y la lista de transiciones cuentan la misma historia (entre dos transiciones todo es del estado de la
primera). Si no hay ningún tramo confirmado (periodo más corto que `min_dwell_s` o todo parpadeo), cada fotograma
conserva su estado crudo y no hay transiciones.

**Huecos.** Los fotogramas sin dato son transparentes para la histéresis: lo que hay a los dos lados de un hueco se
encadena como si el hueco no estuviera (mismo estado a los dos lados = un solo tramo, sin transición) y su tiempo no
cuenta para la permanencia. Un hueco largo (descanso, cambio de lado con un jugador fuera de cámara) encadena igual
lo de los dos lados aunque haya pasado tiempo.

**Porcentaje** (`pct`) sobre el tiempo con dato (`data_s`), con `sin dato` excluido; `None` si `data_s == 0`.

**Tiempo.** `total_s` es el periodo completo con la regla del punto medio (`frame_weights` sobre `[(0, N - 1)]`),
no el `occupied_s` de T-012 (por jugador, sólo sus tramos) ni el `time_s` de T-011 (`Σ (t_fin - t_ini)` por tramo).
Con `t` uniforme y un jugador sin huecos, `data_s` de la pareja = `occupied_s` de cada jugador, pero no deben
mezclarse. Con menos de 2 fotogramas no hay periodo y todo pesa 0.

**Modo de fallo.** Un estado que dura ≈ `min_dwell_s` puede contar o no según el ruido (un umbral duro de
permanencia): quien presente las transiciones no debe darlas por exactas cuando hay estados de esa duración.

Sólo `numpy`. Determinista, sin aleatoriedad; no lee `sim_truth`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from padel.analytics.heatmap import frame_weights, zone_labels
from padel.analytics.play_map import check_mask
from padel.tracking.smoothing import SmoothedTrack
from padel.types import TEAMS

STATES = ("attack", "mixed", "defense")  # ataque / mixto / defensa
MIN_DWELL_S = 0.5
_EPS = 1e-9  # tolerancia de coma flotante en la permanencia (5 fotogramas a 25 fps = 0,2 s)


@dataclass(frozen=True)
class Transition:
    t_s: float  # `sm.times` del primer fotograma del estado nuevo
    frame: int  # `sm.frames` de ese fotograma
    from_state: str
    to_state: str

    def to_dict(self) -> dict:
        return {
            "t_s": float(self.t_s),
            "frame": int(self.frame),
            "from_state": str(self.from_state),
            "to_state": str(self.to_state),
        }


@dataclass(frozen=True)
class PairPositioning:
    players: tuple[str, str]
    time_s: dict[str, float]  # las tres claves de STATES siempre
    pct: dict[str, float | None]  # % sobre `data_s`; None si `data_s == 0`
    data_s: float  # tiempo con dato = Σ time_s
    no_data_s: float
    no_data_frames: int
    total_s: float  # = data_s + no_data_s
    transitions: tuple[Transition, ...]

    def to_dict(self) -> dict:
        return {
            "players": list(self.players),
            "time_s": {s: float(self.time_s[s]) for s in STATES},
            "pct": {s: None if self.pct[s] is None else float(self.pct[s]) for s in STATES},
            "data_s": float(self.data_s),
            "no_data_s": float(self.no_data_s),
            "no_data_frames": int(self.no_data_frames),
            "total_s": float(self.total_s),
            "transitions": [t.to_dict() for t in self.transitions],
        }


@dataclass(frozen=True)
class PositioningReport:
    min_dwell_s: float  # declarado en la salida
    teams: dict[str, PairPositioning]

    def to_dict(self) -> dict:
        return {"min_dwell_s": float(self.min_dwell_s), "teams": {k: v.to_dict() for k, v in self.teams.items()}}


def _check_dwell(min_dwell_s: float) -> float:
    d = float(min_dwell_s)
    if not math.isfinite(d) or d < 0:
        raise ValueError(f"min_dwell_s debe ser finito y >= 0, no {min_dwell_s!r}")
    return d


def _zones(sm: SmoothedTrack, pid: str) -> list[str | None]:
    """Zona por fotograma; un `pid` ausente de `sm.positions` cuenta como jugador sin tramos."""
    if pid not in sm.positions:
        return [None] * len(sm.times)
    return [None if lab is None else lab[1] for lab in zone_labels(sm, pid)]


def _raw_state(za: str | None, zb: str | None) -> str | None:
    if za is None or zb is None:
        return None
    if za == "net" and zb == "net":
        return "attack"
    if za == "defense" and zb == "defense":
        return "defense"
    return "mixed"


def _runs(raw: list[str | None], w: np.ndarray) -> list[tuple[str, float, list[int]]]:
    """Tramos de estado crudo: fotogramas con dato consecutivos (saltando los sin dato) con el mismo estado."""
    runs: list[tuple[str, float, list[int]]] = []
    for k, s in enumerate(raw):
        if s is None:
            continue
        if runs and runs[-1][0] == s:
            st, dur, ks = runs[-1]
            ks.append(k)
            runs[-1] = (st, dur + float(w[k]), ks)
        else:
            runs.append((s, float(w[k]), [k]))
    return runs


def _hysteresis(raw: list[str | None], w: np.ndarray, min_dwell_s: float):
    """Etiquetas confirmadas por fotograma y lista de `(índice del primer fotograma, desde, hasta)`."""
    runs = _runs(raw, w)
    confirmed = [dur >= min_dwell_s - _EPS for _, dur, _ in runs]
    if not any(confirmed):
        return list(raw), []
    labels: list[str | None] = [None] * len(raw)
    changes: list[tuple[int, str, str]] = []
    current = runs[confirmed.index(True)][0]
    for (state, _dur, ks), ok in zip(runs, confirmed, strict=True):
        if ok and state != current:
            changes.append((ks[0], current, state))
            current = state
        for k in ks:
            labels[k] = current
    return labels, changes


def _pair_labels(sm: SmoothedTrack, players: tuple[str, str], min_dwell_s: float):
    d = _check_dwell(min_dwell_s)
    za, zb = _zones(sm, players[0]), _zones(sm, players[1])
    raw = [_raw_state(a, b) for a, b in zip(za, zb, strict=True)]
    n = len(sm.times)
    w = frame_weights(sm.times, [(0, n - 1)]) if n else np.zeros(0)
    labels, changes = _hysteresis(raw, w, d)
    return labels, changes, w


def pair_states(sm: SmoothedTrack, players: tuple[str, str], min_dwell_s: float = MIN_DWELL_S) -> list[str | None]:
    """Etiqueta confirmada (`STATES`) de la pareja por fotograma; `None` = sin dato.

    `ValueError` si `min_dwell_s` no es finito o es negativo, si un tramo sale de `[0, N)` o si hay una posición no
    finita dentro de un tramo."""
    return _pair_labels(sm, players, min_dwell_s)[0]


def _play_labels(sm: SmoothedTrack, players: tuple[str, str], min_dwell_s: float, mask: np.ndarray):
    """Como `_pair_labels`, con la histéresis **por separado en cada racha** de `mask`: un estado empezado fuera no se
    arrastra y entre dos rachas no hay transición. Los pesos son los del vídeo entero."""
    za, zb = _zones(sm, players[0]), _zones(sm, players[1])
    raw = [_raw_state(a, b) for a, b in zip(za, zb, strict=True)]
    n = len(sm.times)
    w = frame_weights(sm.times, [(0, n - 1)]) if n else np.zeros(0)
    labels: list[str | None] = [None] * n
    changes: list[tuple[int, str, str]] = []
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
        run_labels, run_changes = _hysteresis(raw[a:b], w[a:b], min_dwell_s)
        labels[a:b] = run_labels
        changes += [(k + a, frm, to) for k, frm, to in run_changes]
    return labels, changes, w


def _pair(sm: SmoothedTrack, players: tuple[str, str], min_dwell_s: float, mask=None) -> PairPositioning:
    if mask is None:
        labels, changes, w = _pair_labels(sm, players, min_dwell_s)
        counted = range(len(labels))
    else:
        labels, changes, w = _play_labels(sm, players, min_dwell_s, mask)
        counted = np.flatnonzero(mask).tolist()
    time_s = {s: 0.0 for s in STATES}
    no_data_s = 0.0
    no_data_frames = 0
    for k in counted:  # suma en orden de fotograma: determinista
        lab = labels[k]
        if lab is None:
            no_data_s += float(w[k])
            no_data_frames += 1
        else:
            time_s[lab] += float(w[k])
    data_s = 0.0
    for s in STATES:
        data_s += time_s[s]
    pct = {s: (100.0 * time_s[s] / data_s if data_s > 0 else None) for s in STATES}
    trans = tuple(
        Transition(float(sm.times[k]), int(sm.frames[k]), frm, to) for k, frm, to in changes
    )
    return PairPositioning(tuple(players), time_s, pct, data_s, no_data_s, no_data_frames, data_s + no_data_s, trans)


def pair_positioning(sm: SmoothedTrack, min_dwell_s: float = MIN_DWELL_S, mask=None) -> PositioningReport:
    """Tiempo por estado (ataque / mixto / defensa), `sin dato` y transiciones de cada pareja de `TEAMS`.

    Ver el docstring del módulo para las reglas. `min_dwell_s` (segundos) se declara en la salida.

    `mask` (T-308): bool `(N,)`; con ella sólo cuentan esos fotogramas y la histéresis se aplica por separado en cada
    racha (entre dos puntos no hay transición). `total_s` pasa a ser el tiempo de la máscara. `None` = todos."""
    d = _check_dwell(min_dwell_s)
    if mask is not None:
        mask = check_mask(mask, len(sm.times))
    return PositioningReport(d, {t: _pair(sm, (a, b), d, mask) for t, (a, b) in TEAMS.items()})
