"""Fase previa al saque para los partidos sintéticos (T-300, diseño D7): calendario, reflejos y pausas.

Funciones puras sobre los arrays de un partido; cada una consume sólo el `Generator` que recibe. No toca
`padel.sim`: la usa `tests/rally_scenarios.py:build_match(preserve=True)`, apagada por defecto.

Una pausa se construye del final hacia atrás: quietud en la posición de saque (P0) con botes previos; si hay primer
saque fallado, su golpe `g` s antes con la salida y vuelta de sacador y restador; antes, aproximación en línea recta
a P0; antes, los distractores (D1 bote sin saque, D2 jugador quieto al fondo) y un paseo por la propia mitad.
Lo que no cabe en la pausa se reduce a sus mínimos y, si aun así no cabe, se omite y se cuenta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from padel.court import COURT_LENGTH, COURT_WIDTH, NET_Y, G, ServiceBox
from padel.sim import NET_HEIGHT, _net_cross, _serve_target, _shot_velocity, simulate_ball

P_FAULT = 0.35  # probabilidad de primer saque fallado por punto
P_D1 = 0.3  # bote sin saque, por pausa
P_D2 = 0.3  # jugador quieto al fondo, por pausa
QUIET_S = (0.8, 2.0)
FAULT_GAP_S = (4.0, 8.0)
APPROACH_MS = (1.5, 3.0)
MAX_MS = 4.0  # rapidez tope al encajar
WALK_MS = (0.8, 2.0)
_DRIFT_M = 0.035  # amplitud por eje de la deriva en la quietud (norma ≤ 0,05 m)
_WALL_SWAP_X = {"left": "right", "right": "left"}
_WALL_SWAP_Y = {"back_near": "back_far", "back_far": "back_near"}


@dataclass(frozen=True)
class Slot:
    """Un punto del calendario: juego, punto dentro del juego, mitad y lado del sacador y si la pausa que lo
    precede es un cambio de lado."""

    game: int
    point: int
    half: str  # "near" | "far"
    side: str  # "left" (x < 5) | "right"
    change: bool


@dataclass
class ServeTruth:
    t: float
    frame: int
    half: str
    side: str
    kind: str  # "first" | "first_fault" | "second"
    point: int
    server_xy: tuple[float, float]


@dataclass
class PausePlan:
    """Lo que ocurre en una pausa, en tiempos relativos a su inicio y con los jugadores en el orden de P0."""

    players: np.ndarray  # (n, 4, 2)
    ball: dict[int, np.ndarray] = field(default_factory=dict)  # fotograma → xyz
    events: list[tuple[float, str, tuple[float, float]]] = field(default_factory=list)  # (t, "hit"|"bounce", xy)
    fault_t: float | None = None
    distractors: list[tuple[str, float, float]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def calendar(n_points: int, rng: np.random.Generator) -> list[Slot]:
    """Juegos de 4–6 puntos, pareja al saque alterna por juego, cambio de lado tras los juegos impares; dentro del
    juego el lado alterna empezando por la derecha del sacador (mitad cercana → x > 5; lejana → x < 5)."""
    first_half = int(rng.integers(2))  # mitad de la pareja que saca primero
    out: list[Slot] = []
    game = 0
    while len(out) < n_points:
        changes = (game + 1) // 2
        team = game % 2
        half = "near" if (first_half + team + changes) % 2 == 0 else "far"
        for p in range(int(rng.integers(4, 7))):
            right = p % 2 == 0
            side = "right" if right == (half == "near") else "left"
            out.append(Slot(game, p, half, side, change=p == 0 and game % 2 == 1))
        game += 1
    return out[:n_points]


def reflect_xy(xy: np.ndarray, flip_x: bool, flip_y: bool) -> np.ndarray:
    """Copia de `xy` (…, 2 o 3) reflejada respecto a la línea central (`flip_x`) y a la red (`flip_y`)."""
    out = np.array(xy, float)
    if flip_x:
        out[..., 0] = COURT_WIDTH - out[..., 0]
    if flip_y:
        out[..., 1] = COURT_LENGTH - out[..., 1]
    return out


def reflect_wall(wall: str | None, flip_x: bool, flip_y: bool) -> str | None:
    if flip_x:
        wall = _WALL_SWAP_X.get(wall, wall)
    if flip_y:
        wall = _WALL_SWAP_Y.get(wall, wall)
    return wall


def project_ball(cam, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(uv, visible): proyección de `xyz` (n, 3); no se ve detrás de la cámara ni fuera de la imagen."""
    xyz = np.atleast_2d(xyz)
    front = ((xyz - cam.C) @ cam.R.T)[:, 2] > 0
    with np.errstate(all="ignore"):
        uv = cam.project(xyz)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    return uv, front & inside


# ------------------------------------------------------------------------------------------------- jugadores
def _half_box(y: float) -> tuple[float, float, float, float]:
    return (0.3, 9.7, 0.3, 9.5) if y < NET_Y else (0.3, 9.7, 10.5, 19.7)


def _random_in(rng, y: float, depth: tuple[float, float] | None = None) -> np.ndarray:
    """Punto al azar en la mitad de `y`; con `depth`, a esa distancia de la red."""
    x0, x1, y0, y1 = _half_box(y)
    x = rng.uniform(x0, x1)
    if depth is None:
        return np.array([x, rng.uniform(y0, y1)])
    d = rng.uniform(*depth)
    return np.array([x, NET_Y - d if y < NET_Y else NET_Y + d])


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(*(a - b)))


class _Path:
    """Trayectoria de un jugador a trozos rectos: nudos (t, xy) con t no decreciente."""

    def __init__(self, start: np.ndarray):
        self.t = [0.0]
        self.xy = [np.array(start, float)]

    @property
    def end(self) -> np.ndarray:
        return self.xy[-1]

    def to(self, t: float, xy) -> None:
        self.t.append(max(float(t), self.t[-1]))
        self.xy.append(np.array(xy, float))

    def hold(self, t: float) -> None:
        self.to(t, self.end)

    def wander(self, rng, t_end: float, goal: np.ndarray, depth: tuple[float, float] | None = None) -> None:
        """Paseo por la mitad de `goal` hasta llegar a `goal` en `t_end`, sin quedarse parado."""
        while True:
            w = _random_in(rng, goal[1], depth)
            v = rng.uniform(*WALK_MS)
            t1 = self.t[-1] + _dist(self.end, w) / v
            if t1 + _dist(w, goal) / v >= t_end:
                break
            self.to(t1, w)
        self.to(t_end, goal)

    def sample(self, t: np.ndarray) -> np.ndarray:
        xy = np.array(self.xy)
        return np.column_stack([np.interp(t, self.t, xy[:, 0]), np.interp(t, self.t, xy[:, 1])])


def match_ends(end_xy: np.ndarray, p0: np.ndarray, change: bool) -> np.ndarray:
    """`end_xy` (4, 2) reordenado al orden de `p0`: la permutación de menor distancia total en la que cada jugador
    se queda en su mitad o, en un cambio de lado, cruza la red."""
    best, best_d = None, np.inf
    for perm in permutations(range(4)):
        src = end_xy[list(perm)]
        if not np.all(((src[:, 1] < NET_Y) != (p0[:, 1] < NET_Y)) == change):
            continue
        d = float(np.hypot(*(src - p0).T).sum())
        if d < best_d:
            best, best_d = src, d
    if best is None:
        raise ValueError("no hay emparejamiento de fin de rally a posición de saque")
    return best


# ---------------------------------------------------------------------------------------------------- pelota
def _bounces(rng, plan: PausePlan, fps: float, cam_xy: np.ndarray, t_from: float, t_to: float,
             n_wanted: int) -> None:
    """Hasta `n_wanted` botes del sacador en `cam_xy` dentro de `[t_from, t_to]`; el último 0,35–0,7 s antes de
    `t_to` y separados 0,6–1,0 s. La trayectoria se suelta desde 1,0–1,2 m en un fotograma exacto."""
    tb = t_to - rng.uniform(0.35, 0.7)
    times = []
    for _ in range(n_wanted):
        if tb < t_from:
            break
        times.append(tb)
        tb -= rng.uniform(0.6, 1.0)
    n = len(plan.players)
    stop = int(round(t_to * fps))
    for tb in times:  # del último al primero: cada uno se corta al soltar el siguiente
        h = rng.uniform(1.0, 1.2)
        r = max(int(np.floor((tb - np.sqrt(2 * h / G)) * fps)), 0)
        _ts, pos, ev = simulate_ball((*cam_xy, h), (0.0, 0.0, 0.0), 1.0, fps)
        for i in range(min(stop - r, len(pos))):
            if r + i < n:
                plan.ball[r + i] = pos[i]
        plan.events.append((r / fps + float(ev[0].t), "bounce", (float(cam_xy[0]), float(cam_xy[1]))))
        stop = r


def _fault_ball(rng, plan: PausePlan, fps: float, server_xy: np.ndarray, k_hit: int) -> np.ndarray:
    """Golpe fallado (red 1/3, fuera 2/3): trayectoria hasta el primer bote + 0,5 s; devuelve el punto del bote."""
    half = "near" if server_xy[1] < NET_Y else "far"
    sg = 1.0 if half == "near" else -1.0
    box = ServiceBox.for_server(server_xy)
    kind = "net" if rng.random() < 1 / 3 else "clear_out"
    for _ in range(500):
        b = _serve_target(rng, kind, box, half)
        p_h = np.array([server_xy[0], server_xy[1], rng.uniform(0.8, 1.2)])
        speed = rng.uniform(8.0, 22.0)
        v = _shot_velocity(p_h, b, float(np.hypot(b[0] - p_h[0], b[1] - p_h[1])) / speed)
        if v is None:
            continue
        if kind != "net":
            cross = _net_cross(p_h, v, sg)
            if cross is None or cross[1] < NET_HEIGHT + 0.05:
                continue
        _ts, pos, ev = simulate_ball(p_h, v, 3.0, fps)
        if ev and ev[0].kind == "bounce":
            break
    else:
        raise RuntimeError("fase de saque: no se pudo generar el primer saque fallado")
    t_hit = k_hit / fps
    for i in range(min(int((ev[0].t + 0.5) * fps) + 1, len(pos), len(plan.players) - k_hit)):
        plan.ball[k_hit + i] = pos[i]
    bxy = (float(ev[0].xyz[0]), float(ev[0].xyz[1]))
    plan.events.append((t_hit, "hit", (float(server_xy[0]), float(server_xy[1]))))
    plan.events.append((t_hit + float(ev[0].t), "bounce", bxy))
    return np.array(bxy)


def _bounce_spot(server_xy: np.ndarray) -> np.ndarray:
    return server_xy + np.array([0.3, 0.3 if server_xy[1] < NET_Y else -0.3])


# ------------------------------------------------------------------------------------------------------ pausa
def _d1_block(rng, p0: np.ndarray, server: int) -> dict:
    """Bote sin saque: formación P0 ± 0,5 m quieta, botes y el sacador que se va 2–4 m hacia la red."""
    ang, rad = rng.uniform(0, 2 * np.pi, 4), 0.5 * np.sqrt(rng.random(4))
    pos = p0 + np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    for i in range(4):
        x0, x1, y0, y1 = _half_box(p0[i, 1])
        pos[i] = np.clip(pos[i], (x0, y0), (x1, y1))
    hold = rng.uniform(1.0, 1.5)
    d, v = rng.uniform(2.0, 4.0), rng.uniform(1.0, 1.5)
    leave = max(2.0, d / v)
    a = rng.uniform(-np.pi / 4, np.pi / 4)
    toward = 1.0 if pos[server, 1] < NET_Y else -1.0
    out = pos.copy()
    out[server] = pos[server] + d * np.array([np.sin(a), toward * np.cos(a)])
    x0, x1, y0, y1 = _half_box(p0[server, 1])
    out[server] = np.clip(out[server], (x0, y0), (x1, y1))
    return {"kind": "D1", "start": pos, "end": out, "dur": hold + leave, "hold": hold,
            "bounces": int(rng.integers(1, 3))}


def _d2_block(rng, p0: np.ndarray) -> dict:
    """Un jugador quieto ≥ 3 s a ≥ 7 m de la red, su compañero también al fondo y los rivales paseando."""
    still = int(rng.integers(4))
    y = p0[still, 1]
    mate = next(i for i in range(4) if i != still and (p0[i, 1] < NET_Y) == (y < NET_Y))
    start, end = np.empty((4, 2)), np.empty((4, 2))
    for i in range(4):
        depth = (7.0, 9.5) if i == still else (6.0, 9.5) if i == mate else None
        start[i] = _random_in(rng, p0[i, 1], depth)
        end[i] = start[i] if i == still else _random_in(rng, p0[i, 1], depth)
    return {"kind": "D2", "start": start, "end": end, "dur": rng.uniform(3.0, 4.0), "still": still, "mate": mate}


def plan_pause(rng: np.random.Generator, fps: float, n: int, start: np.ndarray, p0: np.ndarray | None,
               server: int | None = None, fault: bool = False, d1: bool = False, d2: bool = False) -> PausePlan:
    """Una pausa de `n` fotogramas. `start` (4, 2) son las posiciones iniciales, ya en el orden de `p0` (ver
    `match_ends`); `p0` las de saque del rally siguiente (None en la última pausa: sólo paseo)."""
    t = np.arange(n) / fps
    plan = PausePlan(players=np.empty((n, 4, 2)))
    paths = [_Path(start[i]) for i in range(4)]
    if p0 is None:
        for i in range(4):
            paths[i].wander(rng, n / fps, _random_in(rng, start[i, 1]))
            plan.players[:, i] = paths[i].sample(t)
        return plan

    t_serve = n / fps
    quiet2 = rng.uniform(*QUIET_S)
    quiet1 = rng.uniform(*QUIET_S)
    gap = rng.uniform(*FAULT_GAP_S)
    speed = rng.uniform(*APPROACH_MS, 4)
    blocks = ([_d2_block(rng, p0)] if d2 else []) + ([_d1_block(rng, p0, server)] if d1 else [])

    def schedule(blocks, fault, q1, q2, g, v):
        """(t_fault, t_quiet, [(t0, t1) por bloque], t_libre) o None si no cabe."""
        k_fault = int(round((t_serve - g) * fps)) if fault else None
        t_quiet = k_fault / fps - q1 if fault else t_serve - q2
        deadline, goal = t_quiet, p0
        spans = []
        for blk in reversed(blocks):
            walk = max(_dist(blk["end"][i], goal[i]) / v[i] for i in range(4))
            t1 = deadline - walk
            spans.append((t1 - blk["dur"], t1))
            deadline, goal = t1 - blk["dur"], blk["start"]
        need = max(_dist(start[i], goal[i]) / v[i] for i in range(4))
        if deadline < need:
            return None
        return k_fault, t_quiet, spans[::-1], deadline

    full = (quiet1, quiet2, gap, speed)
    tight = (QUIET_S[0], QUIET_S[0], FAULT_GAP_S[0], np.full(4, MAX_MS))
    while True:
        for q1, q2, g, v in (full, tight):
            found = schedule(blocks, fault, q1, q2, g, v)
            if found is not None:
                break
        if found is not None:
            break
        if blocks:
            plan.skipped.append(blocks.pop(0)["kind"])
        elif fault:
            plan.skipped.append("fault")
            fault = False
        else:
            raise RuntimeError("fase de saque: la aproximación no cabe en la pausa")
    k_fault, t_quiet, spans, deadline = found

    # paseo y aproximación al primer destino (bloque o P0)
    goal = blocks[0]["start"] if blocks else p0
    for i in range(4):
        wpt = _random_in(rng, start[i, 1])
        t_a = deadline - _dist(wpt, goal[i]) / v[i]
        if t_a < _dist(start[i], wpt) / v[i]:  # no hay tiempo para pasear: en línea recta desde el principio
            paths[i].hold(max(deadline - _dist(start[i], goal[i]) / v[i], 0.0))
        else:
            paths[i].wander(rng, t_a, wpt)
        paths[i].to(deadline, goal[i])

    for j, (blk, (t0, t1)) in enumerate(zip(blocks, spans)):
        if blk["kind"] == "D1":
            for i in range(4):
                paths[i].hold(t0 + blk["hold"])
                paths[i].to(t1, blk["end"][i])
            _bounces(rng, plan, fps, _bounce_spot(blk["start"][server]), t0, t0 + blk["hold"], blk["bounces"])
            plan.distractors.append(("D1", t0, t1))
        else:
            for i in range(4):
                if i == blk["still"]:
                    paths[i].hold(t1)
                else:
                    depth = (6.0, 9.5) if i == blk["mate"] else None
                    paths[i].wander(rng, t1, blk["end"][i], depth)
            plan.distractors.append(("D2", t0, t1))
        nxt_t, nxt = (spans[j + 1][0], blocks[j + 1]["start"]) if j + 1 < len(blocks) else (t_quiet, p0)
        for i in range(4):
            paths[i].to(nxt_t, nxt[i])

    server_xy = p0[server]
    n_bounce = rng.integers(1, 4, 2)
    if fault:
        t_hit = k_fault / fps
        plan.fault_t = t_hit
        _bounces(rng, plan, fps, _bounce_spot(server_xy), t_quiet, t_hit, int(n_bounce[0]))
        bxy = _fault_ball(rng, plan, fps, server_xy, k_fault)
        box = ServiceBox.for_server(server_xy)
        receiver = next(i for i in range(4) if (p0[i, 1] < NET_Y) != (server_xy[1] < NET_Y)
                        and box.x0 <= p0[i, 0] <= box.x1)
        for i in range(4):
            paths[i].hold(t_hit)
        forward = np.array([0.0, 1.0 if server_xy[1] < NET_Y else -1.0])
        to_ball = bxy - p0[receiver]
        to_ball /= max(float(np.hypot(*to_ball)), 1e-9)
        v_out = rng.uniform(2.0, 3.0)
        for i, direction, dist in ((server, forward, rng.uniform(0.8, 2.0)),
                                   (receiver, to_ball, rng.uniform(0.5, 1.5))):
            x0, x1, y0, y1 = _half_box(p0[i, 1])
            out = np.clip(p0[i] + dist * direction, (x0, y0), (x1, y1))
            paths[i].to(t_hit + dist / v_out, out)
            paths[i].to(t_hit + 2 * dist / v_out, p0[i])
        t_second = max(t_serve - q2, max(p.t[-1] for p in paths))
    else:
        t_second = t_quiet
    _bounces(rng, plan, fps, _bounce_spot(server_xy), t_second, t_serve, int(n_bounce[1]))

    amp = rng.uniform(-_DRIFT_M, _DRIFT_M, (4, 2))
    period = rng.uniform(1.0, 2.0, 4)
    for i in range(4):
        paths[i].hold(t_serve)
        plan.players[:, i] = paths[i].sample(t)
        still = (t >= t_quiet) & np.all(np.abs(plan.players[:, i] - p0[i]) < 1e-9, axis=1)
        wave = np.sin(2 * np.pi * (t[still] - t[-1]) / period[i])  # cero en el último fotograma
        plan.players[still, i] += wave[:, None] * amp[i]
    return plan
