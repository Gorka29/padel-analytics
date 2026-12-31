"""Jugadas destacadas por gesto: brazos en V sostenidos (T-279).

Reglas geométricas sobre los keypoints COCO-17 de cada persona, sin modelo. Entrada en columnas (`People`): una fila
por persona y fotograma, sin identidad. Pasos:

1. Enlazar las filas de la misma persona entre fotogramas por el punto medio de la base de la caja. Esas filas no son
   P1–P4 ni se publican; no dependen del orden de la lista ni del tracker.
2. Medir: subida de cada muñeca respecto a su hombro, torso, y separación horizontal de muñecas y de hombros, con
   mediana en ±`window_s`; con menos de `min_samples` de alguna, el fotograma es desconocido (ni V ni lo contrario).
3. Hay V si la subida media y la peor superan una fracción del torso y las muñecas se abren más que los hombros.
4. Una racha la cierra un fotograma contrario o más de `max_unknown_s` de desconocido; vale si dura `min_duration_s`.
5. Fuera de la pista no es un gesto. El jugador es informativo y sale del tracker sólo con mayoría clara.

`attribute_gestures` marca el último punto de T-022 acabado antes del gesto. Límites: una celebración en V de 3 s es
indistinguible del gesto, de perfil la V se cierra y los umbrales están ajustados sólo en simulación (T-280). Sólo
`numpy` y módulos del núcleo.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np

from padel.analytics.points import Point
from padel.court import CourtCalibration, in_court
from padel.tracking.players import PlayerTrack, ground_position
from padel.types import FrameDetections, PlayerDetection

N_KEYPOINTS = 17
NO_DATA_REASONS = ("no_frames", "no_keypoints", "no_usable_arms", "no_points")


@dataclass(frozen=True)
class GestureParams:
    """Umbrales del detector. Tiempos en s; subidas en torsos y separación en anchos de hombros.

    Los cuatro primeros se ajustan en los partidos simulados 10–19 (`scripts/experiments/gestures_eval.py tune`)."""

    mean_up: float = 0.4  # subida media de las dos muñecas
    min_up: float = 0.15  # subida de la peor
    spread: float = 1.6  # separación de muñecas / separación de hombros
    min_duration_s: float = 1.2
    min_conf: float = 0.5
    window_s: float = 0.28  # semiancho de la mediana
    min_samples: int = 3
    max_unknown_s: float = 0.8
    court_margin_m: float = 0.3
    link_gate: float = 0.2  # distancia admitida entre fotogramas, en alturas de caja …
    link_speed: float = 3.0  # … más esto por segundo transcurrido
    link_max_gap_s: float = 0.5
    vote_share: float = 0.6  # fracción de los votos para nombrar al jugador
    vote_coverage: float = 0.5  # fotogramas de la racha con voto


@dataclass
class People:
    """Personas de todos los fotogramas en columnas."""

    t: np.ndarray  # (N,) instante de cada fotograma (s), estrictamente creciente
    frame: np.ndarray  # (M,) índice del fotograma de cada fila (posición en `t`), no decreciente
    bbox: np.ndarray  # (M, 4) x1, y1, x2, y2
    keypoints: np.ndarray  # (M, 17, 3) u, v, conf; NaN si la persona no trae 17 keypoints


def people_from_frames(frames: Sequence[FrameDetections]) -> People:
    """`People` desde los `FrameDetections` que devuelve `lens_input.prepare`."""
    t = np.array([fd.t for fd in frames], float)
    frame, boxes, kps = [], [], []
    empty = [(np.nan,) * 3] * N_KEYPOINTS
    for i, fd in enumerate(frames):
        for det in fd.players:
            frame.append(i)
            boxes.append(det.bbox)
            kp = det.keypoints
            kps.append(kp if kp is not None and len(kp) == N_KEYPOINTS else empty)
    return People(t, np.array(frame, int), np.array(boxes, float).reshape(-1, 4),
                  np.array(kps, float).reshape(-1, N_KEYPOINTS, 3))


@dataclass(frozen=True)
class Gesture:
    """Un gesto detectado: primer y último instante con V, posición en el suelo (m) y jugador (None si no se sabe)."""

    start: float
    end: float
    xy: tuple[float, float]
    player: str | None


@dataclass(frozen=True)
class GestureResult:
    """Con `status="no_data"` todo lo medido es None, nunca 0 ni lista vacía."""

    status: str  # "ok" | "no_data"
    reason: str | None  # de `NO_DATA_REASONS`
    params: GestureParams
    gestures: tuple[Gesture, ...] | None
    n_outside: int | None  # rachas en V de alguien fuera de la pista
    n_no_position: int | None  # rachas sin ningún punto de apoyo fiable
    measurable_s: float | None  # segundos con alguna persona medible


@dataclass
class Arms:
    """Medidas suavizadas, con las filas ordenadas por persona enlazada e instante."""

    rows: np.ndarray  # índice en `People` de cada fila ordenada
    track: np.ndarray
    t: np.ndarray
    values: np.ndarray  # (M, 5): subida izquierda, subida derecha, torso, sep. muñecas, sep. hombros (px)
    known: np.ndarray  # (M,) medible
    period: float  # s por fotograma
    has_keypoints: bool


def _forced_steps(t: np.ndarray, bounds: np.ndarray, foot: np.ndarray, p: GestureParams) -> dict[int, dict[int, int]]:
    """Fotogramas con un único reparto posible: tantas filas como el anterior y, dentro de la puerta, una sola
    anterior por fila y al revés. `{fotograma: {fila anterior: fila}}`, lo mismo que daría el reparto voraz."""
    counts = np.diff(bounds)
    dt = np.diff(t)
    frames = np.flatnonzero((counts[1:] == counts[:-1]) & (counts[1:] > 0) & (dt <= p.link_max_gap_s + 1e-9)) + 1
    out: dict[int, dict[int, int]] = {}
    for m in np.unique(counts[frames]).tolist():
        at = frames[counts[frames] == m]
        cur = bounds[at][:, None] + np.arange(m)
        prev = bounds[at - 1][:, None] + np.arange(m)
        delta = foot[cur][:, :, None] - foot[prev][:, None]
        d = (delta[..., 0] ** 2 + delta[..., 1] ** 2) ** 0.5 * 2.0 / (foot[cur, 2][:, :, None] + foot[prev, 2][:, None])
        gate = p.link_gate + p.link_speed * dt[at - 1][:, None, None]
        ok = d <= gate
        only = (ok.sum(axis=2) == 1).all(axis=1) & (ok.sum(axis=1) == 1).all(axis=1)
        # la potencia de numpy y la de Python difieren en 1 ulp: en el borde de la puerta decide el reparto voraz
        only &= (np.abs(d - gate) >= 1e-9).all(axis=(1, 2))
        before = np.take_along_axis(prev[only], ok[only].argmax(axis=2), axis=1)
        for i, a, b in zip(at[only].tolist(), before.tolist(), cur[only].tolist()):
            out[i] = dict(zip(a, b))
    return out


def link_people(people: People, params: GestureParams | None = None) -> np.ndarray:
    """Paso 1: número de persona enlazada de cada fila. Depende de las cajas (los keypoints sólo desempatan cajas
    idénticas), así que vale para varias versiones de los mismos keypoints (`measure_arms(links=…)`)."""
    params = params or GestureParams()
    n = len(people.t)
    bounds = np.searchsorted(people.frame, np.arange(n + 1))
    box = [tuple(b) for b in people.bbox.tolist()]
    foot = [((x1 + x2) / 2.0, y2, max(y2 - y1, 1.0)) for x1, y1, x2, y2 in box]
    forced = _forced_steps(np.asarray(people.t, float), bounds, np.array(foot, float).reshape(-1, 3), params)
    bounds = bounds.tolist()
    out = np.zeros(len(box), int)
    active: list[tuple[int, float, int]] = []  # (persona, instante, fila)
    n_tracks = 0
    times = people.t.tolist()
    for i, now in enumerate(times):
        step = forced.get(i)
        # sólo si las personas activas son justo las del fotograma anterior (sin ninguna perdida hace poco)
        if step is not None and len(active) == len(step) and all(seen == times[i - 1] for _, seen, _ in active):
            active = [(tid, now, step[last]) for tid, _, last in active]
            for tid, _, r in active:
                out[r] = tid
            continue
        rows = sorted(range(bounds[i], bounds[i + 1]), key=box.__getitem__)
        if any(box[a] == box[b] for a, b in pairwise(rows)):  # cajas idénticas: desempata el contenido
            rows.sort(key=lambda r: (box[r], people.keypoints[r].tobytes()))
        active = [a for a in active if now - a[1] <= params.link_max_gap_s + 1e-9]
        pairs = []
        for k, r in enumerate(rows):
            u, v, h = foot[r]
            for j, (_, seen, last) in enumerate(active):
                lu, lv, lh = foot[last]
                d = ((u - lu) ** 2 + (v - lv) ** 2) ** 0.5 * 2.0 / (h + lh)
                if d <= params.link_gate + params.link_speed * (now - seen):
                    pairs.append((d, box[r], box[last], k, j))
        pairs.sort()
        used_rows: set[int] = set()
        used_tracks: set[int] = set()
        for *_, k, j in pairs:
            if k not in used_rows and j not in used_tracks:
                used_rows.add(k)
                used_tracks.add(j)
                tid = active[j][0]
                out[rows[k]] = tid
                active[j] = (tid, now, rows[k])
        for k, r in enumerate(rows):
            if k not in used_rows:
                out[r] = n_tracks
                active.append((n_tracks, now, r))
                n_tracks += 1
    return out


def _raw_measures(kps: np.ndarray, min_conf: float) -> np.ndarray:
    ok = kps[:, :, 2] >= min_conf  # NaN → False
    u, v = kps[:, :, 0], kps[:, :, 1]
    su, sv = (u[:, 5] + u[:, 6]) / 2.0, (v[:, 5] + v[:, 6]) / 2.0
    hu, hv = (u[:, 11] + u[:, 12]) / 2.0, (v[:, 11] + v[:, 12]) / 2.0
    torso = np.hypot(su - hu, sv - hv)
    cols = [
        np.where(ok[:, 5] & ok[:, 9], v[:, 5] - v[:, 9], np.nan),
        np.where(ok[:, 6] & ok[:, 10], v[:, 6] - v[:, 10], np.nan),
        # torso 0 (keypoints degenerados) es una muestra perdida: sin escala todo parecería una V
        np.where(ok[:, [5, 6, 11, 12]].all(axis=1) & (torso > 0), torso, np.nan),
        np.where(ok[:, 9] & ok[:, 10], np.abs(u[:, 9] - u[:, 10]), np.nan),
        np.where(ok[:, 5] & ok[:, 6], np.abs(u[:, 5] - u[:, 6]), np.nan),
    ]
    return np.stack(cols, axis=1)


def measure_arms(people: People, params: GestureParams | None = None, links: np.ndarray | None = None) -> Arms:
    """Pasos 1 y 2. No depende de los umbrales: sirve para probar varios sobre las mismas medidas. `links` es lo que
    devuelve `link_people` para las mismas cajas."""
    p = params or GestureParams()
    t = np.asarray(people.t, float)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("people.t debe ser 1-D, finito y estrictamente creciente")
    period = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    has_kp = bool(np.any(~np.isnan(people.keypoints[:, :, 2])))
    m = len(people.frame)
    if m == 0:
        empty = np.zeros(0)
        return Arms(empty.astype(int), empty.astype(int), empty, np.zeros((0, 5)), empty.astype(bool), period, has_kp)
    track = link_people(people, p) if links is None else links
    rows = np.lexsort((people.frame, track))
    track, when = track[rows], t[people.frame[rows]]
    raw = np.vstack([_raw_measures(people.keypoints[rows], p.min_conf), np.full((1, 5), np.nan)])
    key = when - t[0] + track * (t[-1] - t[0] + 2.0 * p.window_s + 1.0)  # las ventanas no cruzan personas
    lo = np.searchsorted(key, key - p.window_s - 1e-6, side="left")
    hi = np.searchsorted(key, key + p.window_s + 1e-6, side="right")
    idx = lo[:, None] + np.arange(int((hi - lo).max()))
    window = raw[np.where(idx < hi[:, None], idx, m)]  # (M, W, 5); la fila m es NaN
    valid = np.cumsum(np.vstack([np.zeros(5, bool), ~np.isnan(raw[:m])]), axis=0)
    count = valid[hi] - valid[lo]  # muestras de cada ventana [lo, hi)
    window = np.sort(window, axis=1)  # los NaN quedan al final
    a = np.take_along_axis(window, (np.maximum(count - 1, 0) // 2)[:, None, :], axis=1)[:, 0]
    b = np.take_along_axis(window, (count // 2)[:, None, :], axis=1)[:, 0]
    return Arms(rows, track, when, (a + b) / 2.0, (count >= p.min_samples).all(axis=1), period, has_kp)


def _runs(arms: Arms, p: GestureParams) -> list[tuple[int, int]]:
    """Pasos 3 y 4: rachas `(primera, última)` posición en las filas ordenadas."""
    left, right, torso, wrists, shoulders = arms.values.T
    with np.errstate(invalid="ignore"):
        v = (arms.known & ((left + right) / 2.0 >= p.mean_up * torso) & (np.minimum(left, right) >= p.min_up * torso)
             & (wrists >= p.spread * shoulders))
    idx = np.flatnonzero(v)
    if not len(idx):
        return []
    contrary = np.cumsum(arms.known & ~v)
    cut = ((np.diff(arms.track[idx]) != 0) | (np.diff(contrary[idx]) != 0)
           | (np.diff(arms.t[idx]) > p.max_unknown_s + arms.period + 1e-6))
    first = idx[np.r_[True, cut]]
    last = idx[np.r_[cut, True]]
    long = arms.t[last] - arms.t[first] >= p.min_duration_s - 1e-6
    return list(zip(first[long].tolist(), last[long].tolist()))


def _position(people: People, row: int, calib: CourtCalibration, cam) -> np.ndarray | None:
    kps = people.keypoints[row]
    det = PlayerDetection(bbox=tuple(people.bbox[row].tolist()), conf=1.0,
                          keypoints=None if np.isnan(kps).all() else [tuple(k) for k in kps.tolist()])
    return ground_position(det, calib, cam)


def _vote(people: People, rows: np.ndarray, track: PlayerTrack, p: GestureParams) -> str | None:
    times = np.asarray(track.times, float)
    frames = people.frame[rows]
    votes = dict.fromkeys(track.bboxes, 0)
    total = 0
    for row, frame in zip(rows.tolist(), frames.tolist()):
        k = int(np.searchsorted(times, people.t[frame] - 1e-9))
        if k >= len(times) or abs(times[k] - people.t[frame]) > 1e-9:
            continue
        for pid, boxes in track.bboxes.items():
            if np.all(np.abs(boxes[k] - people.bbox[row]) <= 1e-6):
                votes[pid] += 1
                total += 1
                break
    if total < p.vote_coverage * (frames[-1] - frames[0] + 1):
        return None
    best = max(votes, key=votes.__getitem__)
    return best if votes[best] >= p.vote_share * total else None


def find_gestures(people: People, arms: Arms, calib: CourtCalibration, params: GestureParams | None = None,
                  track: PlayerTrack | None = None, positions: dict | None = None) -> GestureResult:
    """Pasos 3 a 6 sobre las medidas de `measure_arms(people)`. `positions` cachea el punto de apoyo por fila."""
    p = params or GestureParams()
    if calib.k1 != 0.0:
        raise ValueError("detect_gestures: calibración con distorsión (k1≠0); usa la vista de lens_input.prepare")
    reason = ("no_frames" if len(people.t) == 0 else "no_keypoints" if not arms.has_keypoints
              else "no_usable_arms" if not arms.known.any() else None)
    if reason is not None:
        return GestureResult("no_data", reason, p, None, None, None, None)
    cam = calib.camera() if calib.image_size is not None else None
    cache = {} if positions is None else positions
    gestures: list[Gesture] = []
    n_outside = n_no_position = 0
    for first, last in _runs(arms, p):
        rows = arms.rows[first:last + 1]
        for row in rows.tolist():
            if row not in cache:
                cache[row] = _position(people, row, calib, cam)
        found = [cache[row] for row in rows.tolist() if cache[row] is not None]
        if not found:
            n_no_position += 1
            continue
        xy = np.median(np.array(found), axis=0)
        if not in_court(xy, p.court_margin_m):
            n_outside += 1
            continue
        player = None if track is None else _vote(people, rows, track, p)
        gestures.append(Gesture(float(arms.t[first]), float(arms.t[last]), (float(xy[0]), float(xy[1])), player))
    gestures.sort(key=lambda g: (g.start, g.end, g.xy))
    measurable = len(np.unique(people.frame[arms.rows[arms.known]])) * arms.period
    return GestureResult("ok", None, p, tuple(gestures), n_outside, n_no_position, float(measurable))


def detect_gestures(people: People, calib: CourtCalibration, params: GestureParams | None = None,
                    track: PlayerTrack | None = None) -> GestureResult:
    """Gestos de brazos en V de `people`. `calib` es la vista de `prepare` (`ValueError` con `k1 ≠ 0`)."""
    return find_gestures(people, measure_arms(people, params), calib, params, track)


def attribute_gesture(gesture: Gesture, points: Sequence[Point], max_delay_s: float) -> tuple[int | None, str | None]:
    """`(índice del punto marcado, None)` o `(None, motivo)`. Se compara con `Point.end`, no con `closed_at`."""
    g = gesture.start
    if any(p.start <= g <= p.end for p in points):
        return None, "rally_in_progress"
    before = [i for i, p in enumerate(points) if p.end < g]
    if not before:
        return None, "no_previous_point"
    last = max(before, key=lambda i: points[i].end)
    if g - points[last].end > max_delay_s:
        return None, "too_late"
    return last, None


def attribute_gestures(result: GestureResult, points: Sequence[Point] | None, max_delay_s: float = 10.0) -> dict:
    """Destacados (un punto con sus gestos) y gestos rechazados con su motivo. `points` son los de T-022, o None si
    no se pudieron calcular. Sin datos, `highlights` y `rejected` son None."""
    if not (math.isfinite(max_delay_s) and max_delay_s >= 0):
        raise ValueError(f"max_delay_s debe ser finito y >= 0, no {max_delay_s!r}")
    reason = result.reason or ("no_points" if points is None else None)
    doc = {"status": "ok" if reason is None else "no_data", "reason": reason,
           "params": {"max_delay_s": float(max_delay_s), **asdict(result.params)},
           "measurable_s": result.measurable_s, "n_outside": result.n_outside,
           "n_no_position": result.n_no_position, "highlights": None, "rejected": None}
    if reason is not None:
        return doc
    marked: dict[int, list[dict]] = {}
    rejected = []
    for g in result.gestures:
        index, why = attribute_gesture(g, points, max_delay_s)
        item = {"start": g.start, "end": g.end, "player": g.player}
        if index is None:
            rejected.append({**item, "reason": why})
        else:
            marked.setdefault(index, []).append(item)
    doc["highlights"] = [{"point_index": i, "point": points[i].to_dict(), "gestures": marked[i]}
                         for i in sorted(marked)]
    doc["rejected"] = rejected
    return doc
