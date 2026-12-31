"""Escenario de medida de T-279: partidos 0–9 de T-026 con gestos de brazos en V y distractores.

No toca `build_match`: rellena los NaN de las pausas con `plan_pause` (sin saque fallado ni distractores; se ignoran
su pelota y sus eventos) y genera las detecciones en columnas (`People`) desde el esqueleto de `padel.sim`. El ruido
y las pérdidas de keypoints son de aquí, no de `sim.py`. Flujos de RNG propios:

- `[279, bloque, rep, 0]` calendario de gestos y distractores (bloque = 10 partidos);
- `[279, m, rep, 1]` ruido y pérdidas de keypoints;
- `[279, m, 2, k]` relleno de la pausa `k`;
- `[279, m, rep, 3]` oclusión de muñecas.

Lo usan los tests de T-279 y `scripts/experiments/gestures_eval.py`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np
from rally_scenarios import SIDES_SIM, Match, build_match

from padel import sim
from padel import sim_serve_phase as phase
from padel.analytics.gestures import People, attribute_gesture
from padel.analytics.points import detect_points
from padel.analytics.rallies import segment_rallies
from padel.court import CourtCalibration

PLAYERS = ("P1", "P2", "P3", "P4")
OUTSIDE = "X"
KP_NOISE_PX = 2.0
KP_DROP = 0.1
N_GESTURE_RALLIES = 60  # por bloque de 100 rallies (15 por jugador)
RALLIES_PER_MATCH = 10


@dataclass(frozen=True)
class Pose:
    """Intervalo `[start, end)` en el que una persona hace una pose."""

    kind: str  # `sim.ARM_KINDS`
    yaw: float
    start: float
    end: float


@dataclass(frozen=True)
class Gesture(Pose):
    """Gesto verdadero: V sostenida del jugador `who` tras el rally `rally` de su partido."""

    who: str
    rally: int


@dataclass(frozen=True)
class Distractor(Pose):
    what: str  # "one" | "head" | "short_rally" | "short_pause" | "outside"
    who: str  # jugador, o "X" (fuera de la pista)
    rally: int


@dataclass
class Scene:
    m: int
    rep: int
    match: Match  # con los jugadores presentes también en las pausas
    gestures: list[Gesture] = field(default_factory=list)
    distractors: list[Distractor] = field(default_factory=list)
    outsiders: list[tuple[int, int, tuple[float, float], Distractor]] = field(default_factory=list)  # f0, f1, xy


@functools.cache
def base_match(m: int) -> Match:
    """`build_match(m)` con las pausas rellenas (no depende de `rep`)."""
    match = build_match(m)
    fps = match.fps
    xy = np.stack([match.players_xy[p] for p in PLAYERS], axis=1)
    for k, (a, b) in enumerate(match.pauses):
        rng = np.random.default_rng([279, m, 2, k])
        p0 = server = None
        if k < len(match.truth):
            p0 = xy[b].copy()
            server = PLAYERS.index(match.events[match.truth[k].first_ev].player)
        start = xy[a - 1].copy() if a else np.array([phase._random_in(rng, y) for y in p0[:, 1]])
        xy[a:b] = phase.plan_pause(rng, fps, b - a, start, p0, server).players
    match.players_xy = {p: xy[:, i].copy() for i, p in enumerate(PLAYERS)}
    return match


def _outside_xy(rng: np.random.Generator, cam, pose: Distractor) -> tuple[float, float]:
    """A 0,8–2,5 m de un lateral o del fondo lejano, con los 17 keypoints dentro de la imagen."""
    while True:
        side = int(rng.integers(3))
        d = float(rng.uniform(0.8, 2.5))
        if side == 0:
            xy = (-d, float(rng.uniform(0.0, 20.0)))
        elif side == 1:
            xy = (10.0 + d, float(rng.uniform(0.0, 20.0)))
        else:
            xy = (float(rng.uniform(0.0, 10.0)), 20.0 + d)
        kps = sim.player_keypoints(cam, xy, arms=sim.ArmPose(pose.kind, pose.yaw))
        if all(c > 0 for _, _, c in kps):
            return xy


@functools.cache
def _calendar(block: int, rep: int) -> tuple[dict, dict]:
    """Calendario de un bloque: `(gestos, distractores)` por (partido dentro del bloque, rally). Los tiempos son
    relativos (retraso tras el fin del rally, o fracción del rally para los cortos durante él)."""
    rng = np.random.default_rng([279, block, rep, 0])
    n = 10 * RALLIES_PER_MATCH
    order = rng.permutation(n)
    with_gesture, without = order[:N_GESTURE_RALLIES], order[N_GESTURE_RALLIES:]
    who = rng.permutation(np.repeat(PLAYERS, N_GESTURE_RALLIES // 4))
    gestures = {}
    for slot, player in zip(with_gesture, who):
        gestures[divmod(int(slot), RALLIES_PER_MATCH)] = (str(player), float(rng.uniform(0.5, 4.0)),
                                                          float(rng.uniform(2.5, 4.0)),
                                                          float(rng.uniform(-45.0, 45.0)))
    distractors: dict[tuple[int, int], list[tuple]] = {}

    def add(slot: int, *item) -> None:
        distractors.setdefault(divmod(int(slot), RALLIES_PER_MATCH), []).append(item)

    long_kinds = rng.permutation(["one_left"] * 10 + ["one_right"] * 10 + ["head"] * 20)
    long_who = {}
    for slot, kind in zip(without, long_kinds):  # uno por pausa sin gesto
        player = str(PLAYERS[int(rng.integers(4))])
        long_who[int(slot)] = player
        add(slot, "head" if kind == "head" else "one", str(kind), player, float(rng.uniform(0.5, 4.0)), 3.0,
            float(rng.uniform(-45.0, 45.0)))
    short = rng.permutation(without)
    for i, slot in enumerate(short[:20]):
        in_rally = i < 10
        kind = "v" if i % 2 == 0 else "overhead"
        others = [p for p in PLAYERS if in_rally or p != long_who[int(slot)]]
        player = others[int(rng.integers(len(others)))]
        dur = float(rng.uniform(0.4, 1.0))
        when = float(rng.random()) if in_rally else float(rng.uniform(0.5, 4.0))
        add(slot, "short_rally" if in_rally else "short_pause", kind, player, when, dur,
            float(rng.uniform(-45.0, 45.0)))
    for slot in rng.permutation(without)[:20]:
        add(slot, "outside", "v", OUTSIDE, float(rng.uniform(0.5, 4.0)), 3.0, float(rng.uniform(-45.0, 45.0)))
    return gestures, distractors


def scene(m: int, rep: int = 0) -> Scene:
    """Gestos y distractores del partido `m` en la repetición `rep`."""
    match = base_match(m)
    block, mi = divmod(m, 10)
    gestures, distractors = _calendar(block, rep)
    out = Scene(m=m, rep=rep, match=match)
    rng = np.random.default_rng([279, m, rep, 4])  # posición de las personas de fuera
    for j, truth in enumerate(match.truth):
        if (mi, j) in gestures:
            who, delay, dur, yaw = gestures[(mi, j)]
            t0 = truth.t_end + delay
            out.gestures.append(Gesture("v", yaw, t0, t0 + dur, who, j))
        for what, kind, who, when, dur, yaw in distractors.get((mi, j), []):
            if what == "short_rally":
                t0 = truth.t0 + when * max(truth.t_end - truth.t0 - dur, 0.0)
            else:
                t0 = truth.t_end + when
            d = Distractor(kind, yaw, t0, t0 + dur, what, who, j)
            out.distractors.append(d)
            if what == "outside":
                a, b = match.pauses[j + 1]
                out.outsiders.append((a, b, _outside_xy(rng, match.cam, d), d))
    return out


# ---------------------------------------------------------------------------------------------------- columnas
def _person_columns(cam, t: np.ndarray, xy: np.ndarray, poses: list[Pose], v_angle: float):
    """(bbox (n, 4), keypoints (n, 17, 3)) de una persona en `n` fotogramas, como `make_frames`."""
    n = len(t)
    base = np.array([sim._SKELETON[i] for i in range(17)])
    local = np.tile(base, (n, 1, 1))  # (n, 17, 2): lateral, altura
    yaw = np.zeros(n)
    posed = np.zeros(n, bool)
    for p in poses:
        sel = (t >= p.start) & (t < p.end)
        local[sel] = sim._arm_skeleton(p.kind, v_angle)
        yaw[sel] = np.radians(p.yaw)
        posed[sel] = True
    lat, z = local[:, :, 0], local[:, :, 1].copy()
    z[:, 15:] = sim.ANKLE_HEIGHT
    pts = np.stack([xy[:, 0, None] + np.cos(yaw)[:, None] * lat,
                    xy[:, 1, None] + np.sin(yaw)[:, None] * lat, z], axis=2)
    uv = cam.project(pts.reshape(-1, 3)).reshape(n, 17, 2)
    u, v = uv[:, :, 0], uv[:, :, 1]
    inside = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    kps = np.stack([u, v, np.where(inside, 0.9, 0.0)], axis=2)
    half = 0.35
    corners = np.stack([np.stack([xy[:, 0] + sx * half, xy[:, 1], np.full(n, h)], axis=1)
                        for sx in (-1.0, 1.0) for h in (0.0, 1.8)], axis=1)
    cuv = cam.project(corners.reshape(-1, 3)).reshape(n, 4, 2)
    lo = np.clip(cuv.min(axis=1), 0, (cam.width, cam.height))
    hi = np.clip(cuv.max(axis=1), 0, (cam.width, cam.height))
    arm = np.clip(uv[:, 7:11], 0, (cam.width, cam.height))
    lo = np.where(posed[:, None], np.minimum(lo, arm.min(axis=1)), lo)
    hi = np.where(posed[:, None], np.maximum(hi, arm.max(axis=1)), hi)
    return np.concatenate([lo, hi], axis=1), kps


def clean_people(sc: Scene, v_angle: float = sim.V_ANGLE_DEG) -> tuple[People, np.ndarray]:
    """Detecciones sin ruido en columnas y, por fila, quién es (P1–P4 o "X"). Orden: fotograma y persona."""
    match = sc.match
    t = match.t
    frames, boxes, kps, names = [], [], [], []
    for p in PLAYERS:
        poses = [g for g in sc.gestures if g.who == p] + [d for d in sc.distractors if d.who == p]
        bb, kp = _person_columns(match.cam, t, match.players_xy[p], poses, v_angle)
        frames.append(np.arange(len(t)))
        boxes.append(bb)
        kps.append(kp)
        names.append(np.full(len(t), p))
    for a, b, xy, d in sc.outsiders:
        bb, kp = _person_columns(match.cam, t[a:b], np.tile(xy, (b - a, 1)), [d], v_angle)
        frames.append(np.arange(a, b))
        boxes.append(bb)
        kps.append(kp)
        names.append(np.full(b - a, OUTSIDE))
    frame = np.concatenate(frames)
    order = np.argsort(frame, kind="stable")
    people = People(t, frame[order], np.concatenate(boxes)[order], np.concatenate(kps)[order])
    return people, np.concatenate(names)[order]


def noisy(sc: Scene, people: People) -> People:
    """Ruido σ = 2 px y un 10 % de keypoints perdidos (`conf` 0); las cajas no se tocan."""
    rng = np.random.default_rng([279, sc.m, sc.rep, 1])
    kps = people.keypoints.copy()
    kps[:, :, :2] += rng.normal(0.0, KP_NOISE_PX, kps[:, :, :2].shape)
    kps[:, :, 2] = np.where(rng.random(kps.shape[:2]) < KP_DROP, 0.0, kps[:, :, 2])
    return People(people.t, people.frame, people.bbox, kps)


def occlude(sc: Scene, people: People, names: np.ndarray, seconds: float | None) -> People:
    """Muñecas con `conf` 0 durante `seconds` seguidos al azar dentro de cada gesto verdadero (None = todo él)."""
    rng = np.random.default_rng([279, sc.m, sc.rep, 3])
    kps = people.keypoints.copy()
    t = people.t[people.frame]
    for g in sc.gestures:
        u = float(rng.random())  # un sorteo por gesto: la ventana no depende de los demás
        a, b = g.start, g.end
        if seconds is not None:
            a = g.start + u * max(g.end - g.start - seconds, 0.0)
            b = a + seconds
        rows = np.flatnonzero((names == g.who) & (t >= a) & (t < b))
        kps[rows[:, None], [9, 10], 2] = 0.0
    return People(people.t, people.frame, people.bbox, kps)


# ------------------------------------------------------------------------------------------------- puntuación
NEAR = ("P1", "P2")  # en estos partidos T1 está siempre en la mitad cercana
MATCH_M = 1.0  # distancia máxima entre el gesto detectado y el jugador verdadero


def calibration(cam) -> CourtCalibration:
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def points_of(match: Match, events=None) -> list:
    """Puntos de T-022 con los eventos dados (por defecto, los de la verdad)."""
    events = match.events if events is None else events
    segments = segment_rallies(events, match.t, match.seen)
    return detect_points(segments, events, match.t, match.seen, SIDES_SIM)


def overlaps(point, rally) -> bool:
    return point.start <= rally.t_end and point.end >= rally.t0


def only_its_rally(match: Match, point, j: int) -> bool:
    return [i for i, r in enumerate(match.truth) if overlaps(point, r)] == [j]


def _near_in_time_and_space(sc: Scene, det, pose, xy: np.ndarray) -> bool:
    if det.start > pose.end or det.end < pose.start:
        return False
    a, b = max(det.start, pose.start), min(det.end, pose.end)
    sel = (sc.match.t >= a - 1e-9) & (sc.match.t <= b + 1e-9)
    where = xy[sel].mean(axis=0) if xy.ndim == 2 else xy
    return float(np.hypot(*(np.array(det.xy) - where))) <= MATCH_M


def truth_of(sc: Scene, det) -> Gesture | None:
    """Gesto verdadero al que corresponde una detección: solapa en el tiempo y está a ≤ 1 m del jugador."""
    return next((g for g in sc.gestures if _near_in_time_and_space(sc, det, g, sc.match.players_xy[g.who])), None)


def distractor_of(sc: Scene, det) -> str:
    """Tipo de distractor que explica una detección que no es un gesto verdadero ("otro" si ninguno)."""
    for d in sc.distractors:
        if d.who == OUTSIDE:
            xy = next(np.array(o[2]) for o in sc.outsiders if o[3] == d)
        else:
            xy = sc.match.players_xy[d.who]
        if _near_in_time_and_space(sc, det, d, xy):
            return d.what
    return "otro"


def score(sc: Scene, gestures, points, max_delay_s: float = 10.0) -> dict:
    """Cuenta las detecciones de un partido con la atribución a `points`.

    Un gesto verdadero está acertado si una detección le corresponde y ha dado marca. Una marca (punto marcado) es
    falsa si ninguno de sus gestos corresponde a uno verdadero."""
    match = sc.match
    marks: dict[int, list] = {}
    hits, detected, right_rally, unmarked, distractors = set(), set(), set(), {}, {}
    for det in gestures:
        index, reason = attribute_gesture(det, points, max_delay_s)
        g = truth_of(sc, det)
        if g is None:
            what = distractor_of(sc, det)
            distractors[what] = distractors.get(what, 0) + 1
        else:
            detected.add(g)
        if index is None:
            if g is not None:
                unmarked[reason] = unmarked.get(reason, 0) + 1
            continue
        marks.setdefault(index, []).append((det, g))
        if g is not None:
            hits.add(g)
            if only_its_rally(match, points[index], g.rally):
                right_rally.add(g)
    false_marks = sum(all(g is None for _, g in items) for items in marks.values())
    rally_marks = sum(any(r.t0 <= det.start <= r.t_end for det, _ in items for r in match.truth)
                      for items in marks.values())
    good = sum(any(g is not None and only_its_rally(match, points[i], g.rally) for _, g in items)
               for i, items in marks.items())
    return {"near": sum(g.who in NEAR for g in hits), "far": sum(g.who not in NEAR for g in hits),
            "n": len(sc.gestures), "detected": len(detected), "right_rally": len(right_rally), "marks": len(marks),
            "good_marks": good, "false_marks": false_marks, "rally_marks": rally_marks, "unmarked": unmarked,
            "distractors": distractors}


def add_scores(total: dict, part: dict) -> dict:
    """Suma en `total` las cifras de `part` (también las de los diccionarios por motivo y tipo)."""
    for k, v in part.items():
        if isinstance(v, dict):
            add_scores(total.setdefault(k, {}), v)
        else:
            total[k] = total.get(k, 0) + v
    return total


def to_frames(people: People, seed: int | None = None):
    """`FrameDetections` de unas columnas (con `seed`, las personas de cada fotograma barajadas)."""
    from padel.types import FrameDetections, PlayerDetection

    rng = None if seed is None else np.random.default_rng(seed)
    bounds = np.searchsorted(people.frame, np.arange(len(people.t) + 1))
    boxes, kps = people.bbox.tolist(), people.keypoints.tolist()
    out = []
    for i, t in enumerate(people.t.tolist()):
        rows = list(range(bounds[i], bounds[i + 1]))
        if rng is not None:
            rng.shuffle(rows)
        out.append(FrameDetections(frame=i, t=t, players=[
            PlayerDetection(bbox=tuple(boxes[r]), conf=0.9, keypoints=[tuple(k) for k in kps[r]])
            for r in rows]))
    return out
