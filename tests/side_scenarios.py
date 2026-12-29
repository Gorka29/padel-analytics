"""Partidos sintéticos con lados estables para T-312: 24 puntos con pausas, cambios de mitad y dudas entre compañeros.

*Lado* = izquierda o derecha vista desde la propia mitad. Cada jugador se describe en coordenadas propias `(u, w)`
(`u` lateral visto desde su mitad, `w` distancia a la red) y se lleva a la pista según la mitad en la que esté; los
cruces entre compañeros son una señal que refleja `u`, y las salidas tras la valla, los encuentros y las calles de
los cambios de mitad sustituyen un trozo de una pausa.

GENERADOR CONGELADO desde su primer commit. Las semillas 600–619 son la reserva de QA.

Los sorteos no dependen de `fps` (cada trayectoria es una función del tiempo) y las condiciones se comprueban sobre
el muestreo maestro de 30 fps. Un sorteo que no las cumple se repite; si se agota el tope, error: nunca se descarta
una semilla.

Tipos (`kind`):
- `a`: 4 dudas entre compañeros por pareja; `b`: el mismo partido sin ellas.
- `c`: jugadas a la vista (australiana, coberturas, cruces de 3–20 s y dos puntos con los lados cambiados);
  `c_doubt`: además, un compañero sin ver durante esos dos puntos.
- `d1`: cambio de lado real a la vista; `d2`: el mismo cambio con un compañero sin ver (`manual` lo indica).
- `e_fast` / `e_slow`: T1 sin lados (cambia cada 4–10 s o cada 15–30 s); T2 como en `a`.
- `mix`: como `a`, con las dos parejas tras la valla en el mismo cambio de mitad.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from player_scenarios import FENCE_X, _Path

from padel.analytics.heatmap import frame_weights
from padel.analytics.play_map import play_frames
from padel.tracking.smoothing import smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

KINDS = ("a", "b", "c", "c_doubt", "d1", "d2", "e_fast", "e_slow", "mix")
MASTER_FPS = 30.0
N_POINTS = 24
POINT_S = (10.0, 20.0)
PAUSE_S = (10.0, 20.0)
LEAD_S = 8.0  # s antes del primer punto (el tracker se inicializa con los cuatro en su sitio)
TAIL_S = 3.0
CHANGE_PAUSES = (5, 11, 17)  # índice de la pausa tras los puntos 6, 12 y 18
DOUBT_PAUSES = 20  # pausas en las que puede haber duda: quedan ≥ 4 puntos enteros después
N_DOUBTS = 4  # por pareja
DOUBT_TYPES = ("fence", "join", "hidden")
DOUBT_P = (0.60, 0.25, 0.15)
SIDE_FRACTION = (0.80, 0.95)  # parte del juego en su lado (`a` y `b`)
MAX_SPEED = 8.0  # m/s
PARTNER_SEP_M = 1.0
RIVAL_SEP_M = 2.0
JOIN_SEP_M = 0.3
ROT = 0x312  # constante de los sorteos
BASE_TRIES = 300
LOCAL_TRIES = 200

_LEFT = {"P1": True, "P2": False, "P3": False, "P4": True}  # lado natural: el de la inicialización del tracker
_D_PAUSES = (8, 9, 10, 12, 13)


@dataclass
class SideMatch:
    t: np.ndarray
    truth: dict[str, np.ndarray]  # posición real por persona
    observed: dict[str, np.ndarray]  # NaN cuando no se ve
    points: list[tuple[float, float]]  # intervalos de juego
    doubts: list[tuple[str, str, float, float]]  # (pareja, clase, desde, hasta)
    changes: dict[str, list[float]]  # cambios de lado reales y persistentes (mitad del cruce)
    close: list[tuple[str, float, float]]  # tramos en que los compañeros se juntan a propósito

    @property
    def manual(self) -> dict[str, list[float]]:
        """La indicación a mano exacta de los cambios reales."""
        return {team: list(ts) for team, ts in self.changes.items() if ts}


def _ramp(t: np.ndarray, a: float, b: float) -> np.ndarray:
    s = np.clip((t - a) / (b - a), 0.0, 1.0)
    return (1.0 - np.cos(np.pi * s)) / 2.0


def _pulse(t: np.ndarray, on: float, off: float, width: float) -> np.ndarray:
    return _ramp(t, on, on + width) - _ramp(t, off, off + width)


class _Player:
    def __init__(self, pid: str):
        self.pid = pid
        self.team = "T1" if pid in TEAMS["T1"] else "T2"
        self.path: _Path | None = None
        self.flips: list[tuple[float, float, float]] = []  # (on, off, rampa): los dos compañeros, el mismo
        self.covers: list[tuple[float, float, float]] = []  # (on, off, rampa): sólo este jugador
        self.overrides: list[tuple[float, float, np.ndarray, np.ndarray]] = []  # (ta, tb, ts, xy)

    def base(self, t: np.ndarray, t_change: list[float]) -> np.ndarray:
        own = self.path(t)
        u, w = own[:, 0], own[:, 1]
        s = np.zeros(len(t))
        for on, off, width in self.flips:
            q = _pulse(t, on, off, width)
            s = s + q - 2 * s * q
        u = u + s * (10.0 - 2 * u)
        target = 6.0 if _LEFT[self.pid] else 4.0
        for on, off, width in self.covers:
            u = u + _pulse(t, on, off, width) * (target - u)
        swapped = np.searchsorted(np.asarray(t_change), t, side="right") % 2
        near = (swapped == 0) if self.team == "T1" else (swapped == 1)
        return np.c_[np.where(near, u, 10.0 - u), np.where(near, 10.0 - w, 10.0 + w)]

    def __call__(self, t: np.ndarray, t_change: list[float]) -> np.ndarray:
        out = self.base(t, t_change)
        for ta, tb, ts, xy in self.overrides:
            m = (t >= ta) & (t <= tb)
            if m.any():
                out[m, 0] = np.interp(t[m], ts, xy[:, 0])
                out[m, 1] = np.interp(t[m], ts, xy[:, 1])
        return out


class _Match:
    def __init__(self, seed: int, kind: str):
        self.seed, self.kind = seed, kind
        rng = np.random.default_rng((seed, ROT, 0))
        dur = rng.uniform(*POINT_S, N_POINTS)
        pause = rng.uniform(*PAUSE_S, N_POINTS - 1)
        self.p0 = [LEAD_S]
        self.p1 = [LEAD_S + dur[0]]
        for i in range(1, N_POINTS):
            self.p0.append(self.p1[-1] + pause[i - 1])
            self.p1.append(self.p0[-1] + dur[i])
        self.duration = self.p1[-1] + TAIL_S
        self.points = list(zip(self.p0, self.p1, strict=True))
        self.t_change = [self.p1[k] + 1.0 for k in CHANGE_PAUSES]
        self.t30 = np.arange(round(self.duration * MASTER_FPS)) / MASTER_FPS
        self.doubts: list[tuple[str, str, float, float]] = []
        self.changes: dict[str, list[float]] = {"T1": [], "T2": []}
        self.close: list[tuple[str, float, float]] = []
        self.hidden: list[tuple[str, float, float]] = []  # (persona, desde, hasta)

    # ------------------------------------------------------------------ partido base

    def _draw_base(self, rng) -> dict[str, _Player]:
        players = {p: _Player(p) for p in PLAYER_IDS}
        forms: dict[str, list[np.ndarray]] = {p: [] for p in PLAYER_IDS}
        unsided = self.kind.startswith("e_")
        for i in range(N_POINTS):
            game = i // 4
            serving = ("T1", "T2")[game % 2]
            server = TEAMS[serving][(game // 2) % 2]
            tau = rng.uniform(2.0, 4.0)
            for team, pids in TEAMS.items():
                deep = server if team == serving else pids[int(rng.integers(2))]
                if unsided and team == "T1":
                    deep = pids[0]  # sin cambios de profundidad: los cruces rápidos no se encuentran
                for p in pids:
                    u = rng.uniform(2.0, 3.2) if _LEFT[p] else rng.uniform(6.8, 8.0)
                    w = rng.uniform(6.5, 8.5) if p == deep else rng.uniform(2.4, 3.4)
                    forms[p].append(np.array([u, w]))
                serve_left = i % 2 == 1
                if team == serving and serve_left != _LEFT[server]:
                    for p in pids:
                        players[p].flips.append((self.p0[i] - 2.0, self.p0[i] + tau, 2.0))
                if rng.random() < 0.6:
                    who = pids[int(rng.integers(2))]
                    length = rng.uniform(2.0, 4.0)
                    lo, hi = self.p0[i] + 6.5, self.p1[i] - length - 2.0
                    if hi > lo:
                        on = rng.uniform(lo, hi)
                        players[who].covers.append((on, on + length, 1.5))
        for p in PLAYER_IDS:
            path = _Path(0.0, forms[p][0])
            for i in range(N_POINTS):
                path.wait(self.p0[i])
                path.wander(rng, self.p0[i], self.p1[i])
                path.wait(self.p1[i])
                if i + 1 < N_POINTS:
                    path.wait(self.p1[i] + rng.uniform(0.2, 1.5))
                    avail = self.p0[i + 1] - 2.2 - path.t
                    d = float(np.linalg.norm(forms[p][i + 1] - path.xy))
                    path.walk(forms[p][i + 1], max(d / avail, 1.2))
            path.wait(self.duration + 10.0)
            players[p].path = path
        return players

    # ------------------------------------------------------------------ comprobaciones

    def _sample(self, players, t: np.ndarray) -> dict[str, np.ndarray]:
        return {p: players[p](t, self.t_change) for p in PLAYER_IDS}

    def _observe(self, truth, t: np.ndarray) -> dict[str, np.ndarray]:
        obs = {p: v.copy() for p, v in truth.items()}
        for v in obs.values():
            v[(v[:, 0] > FENCE_X) | (v[:, 0] < -1.0)] = np.nan
        for p, a, b in self.hidden:
            obs[p][(t >= a) & (t < b)] = np.nan
        return obs

    def _valid(self, players, t: np.ndarray) -> bool:
        truth = self._sample(players, t)
        for v in truth.values():
            if np.any(np.linalg.norm(np.diff(v, axis=0), axis=1) * MASTER_FPS > MAX_SPEED):
                return False
        obs = self._observe(truth, t)
        for i, a in enumerate(PLAYER_IDS):
            for b in PLAYER_IDS[i + 1:]:
                d = np.linalg.norm(obs[a] - obs[b], axis=1)
                mates = players[a].team == players[b].team
                bad = d < (PARTNER_SEP_M if mates else RIVAL_SEP_M)
                if mates:
                    for team, ta, tb in self.close:
                        if team == players[a].team:
                            bad &= (t < ta) | (t > tb)
                if bad.any():
                    return False
        return True

    def _window(self, ta: float, tb: float) -> np.ndarray:
        a, b = np.searchsorted(self.t30, (ta - 1.0, tb + 1.0))
        return self.t30[a:b]

    def side_fractions(self, players) -> dict[str, float]:
        """Parte del juego que cada jugador pasa en su lado natural."""
        truth = self._sample(players, self.t30)
        play = play_frames(self.t30, self.points)
        out = {}
        for p, v in truth.items():
            swapped = np.searchsorted(np.asarray(self.t_change), self.t30, side="right") % 2
            near = (swapped == 0) if p in TEAMS["T1"] else (swapped == 1)
            u = np.where(near, v[:, 0], 10.0 - v[:, 0])
            out[p] = float(((u < 5.0) == _LEFT[p])[play].mean())
        return out

    def base(self) -> dict[str, _Player]:
        for attempt in range(BASE_TRIES):
            players = self._draw_base(np.random.default_rng((self.seed, ROT, 1, attempt)))
            self._add_change_walks(players, np.random.default_rng((self.seed, ROT, 2, attempt)))
            if not all(SIDE_FRACTION[0] <= f <= SIDE_FRACTION[1] for f in self.side_fractions(players).values()):
                continue
            if self._valid(players, self.t30):
                return players
        raise RuntimeError(f"side_match({self.seed}, {self.kind}): sin partido base válido")

    # ------------------------------------------------------------------ cambios de mitad y dudas

    def _pause_window(self, k: int) -> tuple[float, float]:
        return self.p1[k] + 0.2, self.p0[k + 1] - 2.2

    def _ends(self, players, team: str, ta: float, tb: float) -> dict[str, np.ndarray]:
        return {p: players[p].base(np.array([ta, tb]), self.t_change) for p in TEAMS[team]}

    def _set_override(self, player: _Player, ta: float, tb: float, ts, xy) -> None:
        player.overrides = [o for o in player.overrides if o[0] != ta]
        player.overrides.append((ta, tb, np.asarray(ts, float), np.asarray(xy, float)))

    def _lane_walk(self, players, team: str, k: int, rng, left_lanes: bool) -> None:
        """Cambio de mitad a la vista: cada compañero por su calle, lejos de los rivales."""
        ta, tb = self._pause_window(k)
        ends = self._ends(players, team, ta, tb)
        lanes = (0.6, 2.0) if left_lanes else (8.0, 9.4)
        order = sorted(TEAMS[team], key=lambda p: ends[p][0, 0])
        f = (0.0, rng.uniform(0.25, 0.32), rng.uniform(0.66, 0.74), 1.0)
        for p, lane in zip(order, lanes, strict=True):
            a, b = ends[p]
            self._set_override(players[p], ta, tb, ta + np.array(f) * (tb - ta), [a, (lane, a[1]), (lane, b[1]), b])

    def _near_team(self, team: str, k: int) -> bool:
        """¿Está la pareja en la mitad cercana justo antes de la pausa `k`?"""
        swaps = sum(c < k for c in CHANGE_PAUSES) % 2
        return (swaps == 0) == (team == "T1")

    def _add_change_walks(self, players, rng) -> None:
        for k in CHANGE_PAUSES:
            for team in TEAMS:
                self._lane_walk(players, team, k, rng, left_lanes=self._near_team(team, k))

    def _fence(self, players, team: str, k: int, rng, swap: bool) -> None:
        """Los dos salen tras la valla derecha y vuelven, cada uno por uno de los dos huecos (sorteado)."""
        ta, tb = self._pause_window(k)
        length = tb - ta
        ends = self._ends(players, team, ta, tb)
        order = sorted(TEAMS[team], key=lambda p: ends[p][0, 1])
        yc_out = 5.0 if ends[order[0]][0, 1] < 10 else 15.0
        yc_in = 5.0 if ends[order[0]][1, 1] < 10 else 15.0
        y_out = [yc_out - rng.uniform(0.8, 1.5), yc_out + rng.uniform(0.8, 1.5)]
        y_in = [yc_in - rng.uniform(0.8, 1.5), yc_in + rng.uniform(0.8, 1.5)]
        if swap:
            y_in = y_in[::-1]
        enter = rng.permutation([rng.uniform(0.59, 0.62), rng.uniform(0.66, 0.70)])
        for i, p in enumerate(order):
            a, b = ends[p]
            f = [0.0, rng.uniform(0.23, 0.27), 0.31, enter[i] - 0.03, enter[i], enter[i] + 0.06, 1.0]
            xy = [a, (10.3, y_out[i]), (11.6, y_out[i]), (11.6, y_in[i]), (11.05, y_in[i]), (10.3, y_in[i]), b]
            self._set_override(players[p], ta, tb, ta + np.array(f) * length, xy)

    def _join(self, players, team: str, k: int, rng, angle: float, left_lanes: bool) -> None:
        """Los dos se juntan a ≈ 0,3 m a la vista y se separan."""
        ta, tb = self._pause_window(k)
        ends = self._ends(players, team, ta, tb)
        a, b = TEAMS[team]
        mid = (ends[a][1] + ends[b][1]) / 2
        near = mid[1] < 10
        meet = np.array([np.clip(mid[0] + rng.uniform(-1.5, 1.5), 2.5, 7.5),
                         (10.0 - 1.0 * rng.uniform(3.5, 6.0)) if near else (10.0 + rng.uniform(3.5, 6.0))])
        off = JOIN_SEP_M / 2 * np.array([np.cos(angle), np.sin(angle)])
        if k not in CHANGE_PAUSES:
            f = np.array([0.0, rng.uniform(0.35, 0.42), rng.uniform(0.58, 0.65), 1.0])
            for p, m in ((a, meet + off), (b, meet - off)):
                self._set_override(players[p], ta, tb, ta + f * (tb - ta), [ends[p][0], m, m, ends[p][1]])
            return
        # cambio de mitad: primero por las calles y el encuentro, ya en la mitad nueva
        lanes = (0.6, 2.0) if left_lanes else (8.0, 9.4)
        order = sorted((a, b), key=lambda p: ends[p][0, 0])
        f = np.array([0.0, rng.uniform(0.18, 0.22), rng.uniform(0.48, 0.52), rng.uniform(0.64, 0.68),
                      rng.uniform(0.74, 0.78), 1.0])
        for p, lane in zip(order, lanes, strict=True):
            m = meet + off if p == a else meet - off
            start, end = ends[p]
            self._set_override(players[p], ta, tb, ta + f * (tb - ta),
                               [start, (lane, start[1]), (lane, meet[1]), m, m, end])

    def add_doubts(self, players) -> None:
        plan: dict[int, dict[str, str]] = {}
        draws: dict[tuple[str, int], tuple[bool, float, int, float]] = {}
        for ti, team in enumerate(TEAMS):
            rng = np.random.default_rng((self.seed, ROT, 3, ti))
            first = int(rng.choice(CHANGE_PAUSES))
            rest = rng.choice([k for k in range(DOUBT_PAUSES) if k != first], N_DOUBTS - 1, replace=False)
            for k in sorted([first, *(int(v) for v in rest)]):
                kind = DOUBT_TYPES[int(rng.choice(3, p=DOUBT_P))]
                plan.setdefault(k, {})[team] = kind
                draws[team, k] = (bool(rng.random() < 0.5), float(rng.uniform(0, 2 * np.pi)), int(rng.integers(2)),
                                  float(rng.uniform(1.5, 4.0)))
        for k in CHANGE_PAUSES:  # las dos parejas sin verse a la vez al cambiar de mitad: nadie sabría cuál es cuál
            if list(plan.get(k, {}).values()) == ["fence", "fence"]:
                plan[k]["T2"] = "join"
        if self.kind == "mix":
            plan[CHANGE_PAUSES[1]] = {"T1": "fence", "T2": "fence"}
            for ti, team in enumerate(TEAMS):
                draws.setdefault((team, CHANGE_PAUSES[1]), (bool(ti == 0), 0.0, 0, 2.0))
        for k in sorted(plan):
            self._pause_doubts(players, k, plan[k], draws)

    def _pause_doubts(self, players, k: int, todo: dict[str, str], draws) -> None:
        ta, tb = self._pause_window(k)
        saved = {p: list(players[p].overrides) for p in PLAYER_IDS}
        n_close, n_hidden = len(self.close), len(self.hidden)
        for attempt in range(LOCAL_TRIES):
            rng = np.random.default_rng((self.seed, ROT, 4, k, attempt))
            for p in PLAYER_IDS:
                players[p].overrides = list(saved[p])
            del self.close[n_close:]
            del self.hidden[n_hidden:]
            found = []
            lanes = {}
            if k in CHANGE_PAUSES:  # quien cambie de mitad andando se aparta de la valla que usa el otro
                for team in TEAMS:
                    other = "T2" if team == "T1" else "T1"
                    lanes[team] = True if todo.get(other) == "fence" else self._near_team(team, k)
                    self._lane_walk(players, team, k, rng, left_lanes=lanes[team])
            for team, kind in todo.items():
                swap, angle, who, gone = draws[team, k]
                if kind == "fence":
                    self._fence(players, team, k, rng, swap)
                    found.append((team, kind, ta, tb))
                elif kind == "join":
                    self._join(players, team, k, rng, angle, lanes.get(team, False))
                    self.close.append((team, ta, tb))
                    found.append((team, kind, ta, tb))
                else:
                    a = ta + rng.uniform(0.3, max(tb - ta - gone - 0.3, 0.4))
                    self.hidden.append((TEAMS[team][who], a, a + gone))
                    found.append((team, kind, a, a + gone))
            if self._valid(players, self._window(ta, tb)):
                self.doubts.extend(found)
                return
        raise RuntimeError(f"side_match({self.seed}, {self.kind}): sin dudas válidas en la pausa {k}: {todo}")

    # ------------------------------------------------------------------ jugadas y cambios de lado

    def _add_plays(self, players, rng) -> int:
        """(c): australiana, coberturas, cruces de 3–20 s y dos puntos seguidos con los lados cambiados.
        Devuelve el primero de esos dos puntos."""
        first = int(rng.integers(8, 15))
        lo, hi = self.p0[first] - 4.0, self.p1[first + 1] + 4.0
        for team, pids in TEAMS.items():
            players_of = [players[p] for p in pids]
            for player in players_of:  # los dos puntos, enteros: sin cruces de saque ni coberturas
                player.flips = [f for f in player.flips if f[1] + f[2] < lo or f[0] > hi]
                player.covers = [c for c in player.covers if c[1] + c[2] < lo or c[0] > hi]
            taken = [(lo, hi)]
            for _ in range(4):  # cruces
                length = rng.uniform(3.0, 20.0)
                for _try in range(100):
                    on = rng.uniform(self.p0[1], self.p1[-1] - length - 4.0)
                    if all(on + length + 4.0 < a or on > b + 4.0 for a, b in taken):
                        taken.append((on, on + length))
                        for player in players_of:
                            player.flips.append((on, on + length, 2.0))
                        break
            for player in players_of:
                player.flips.append((self.p0[first] + 0.5, self.p1[first + 1] - 2.5, 2.0))
            serving = [i for i in range(1, N_POINTS) if ("T1", "T2")[(i // 4) % 2] == team
                       and i not in (first - 1, first, first + 1, first + 2)]
            for i in rng.choice(serving, 3, replace=False):  # australiana: el compañero, al lado del que saca
                server = pids[((int(i) // 4) // 2) % 2]
                mate = pids[1 - pids.index(server)]
                if (int(i) % 2 == 1) != _LEFT[mate]:
                    players[mate].covers.append((self.p0[int(i)] - 3.0, self.p0[int(i)] + rng.uniform(2.0, 5.0), 1.5))
            for i in rng.choice([i for i in range(N_POINTS) if not first <= i <= first + 1], 4, replace=False):
                who = pids[int(rng.integers(2))]
                on = self.p0[int(i)] + rng.uniform(0.0, 3.0)
                if all(on > b + 1.5 or on + 7.0 < a for a, b, _ in players[who].covers):
                    players[who].covers.append((on, on + rng.uniform(2.0, 5.0), 1.5))
        return first

    def _add_persistent(self, players, team: str, t_from: float, width: float) -> None:
        for p in TEAMS[team]:
            players[p].flips.append((t_from, self.duration + 100.0, width))
        self.changes[team].append(t_from + width / 2)

    def modify(self, players, rng) -> None:
        """Las jugadas o los cambios de lado del tipo; `ValueError` si el sorteo no vale (se repite)."""
        kind = self.kind
        if kind in ("c", "c_doubt"):
            first = self._add_plays(players, rng)
            self._redo_walks(players, rng)
            if kind == "c_doubt":
                for pids in TEAMS.values():
                    gone = rng.uniform(1.5, 4.0)
                    a = rng.uniform(self.p0[first] + 4.0, self.p1[first + 1] - 4.0 - gone)
                    self.hidden.append((pids[int(rng.integers(2))], a, a + gone))
        elif kind in ("d1", "d2"):
            for team, pids in TEAMS.items():
                k = int(rng.choice(_D_PAUSES))
                t_from = self.p1[k] + 3.0
                self._add_persistent(players, team, t_from, 2.0)
                who = pids[int(rng.integers(2))]  # se sortea siempre: d1 y d2 son el mismo cambio
                if kind == "d2":
                    self.hidden.append((who, t_from - 0.5, t_from + 2.7))
                    self.doubts.append((team, "hidden", t_from - 0.5, t_from + 2.7))
            self._redo_walks(players, rng)
        elif kind.startswith("e_"):
            lo, hi = (4.0, 10.0) if kind == "e_fast" else (15.0, 30.0)
            t = self.p0[0]
            starts = []
            while (t := t + rng.uniform(lo, hi)) <= self.duration - 2.0:
                starts.append(t)
            for a, b in zip(starts[::2], [*starts[1::2], self.duration + 100.0], strict=False):
                for p in TEAMS["T1"]:
                    players[p].flips.append((a, b, 1.5))
            self.changes["T1"] = [s + 0.75 for s in starts]
            self._redo_walks(players, rng)

    def _redo_walks(self, players, rng) -> None:
        for p in PLAYER_IDS:
            players[p].overrides = []
        self._add_change_walks(players, rng)

    def build(self) -> dict[str, _Player]:
        players = self.base()
        if self.kind in ("a", "mix", "b"):
            if self.kind != "b":
                self.add_doubts(players)
            return players
        saved = {p: (list(players[p].flips), list(players[p].covers), list(players[p].overrides)) for p in PLAYER_IDS}
        for attempt in range(LOCAL_TRIES):
            for p in PLAYER_IDS:
                players[p].flips, players[p].covers, players[p].overrides = (list(v) for v in saved[p])
            self.changes = {"T1": [], "T2": []}
            self.doubts, self.hidden, self.close = [], [], []
            stream = KINDS.index("d1" if self.kind == "d2" else self.kind)
            self.modify(players, np.random.default_rng((self.seed, ROT, 5, stream, attempt)))
            if self._valid(players, self.t30):
                break
        else:
            raise RuntimeError(f"side_match({self.seed}, {self.kind}): sin jugadas válidas")
        if self.kind.startswith("e_"):
            self.add_doubts(players)
        return players


def side_match(seed: int, kind: str, fps: float = MASTER_FPS) -> SideMatch:
    """Un partido de `kind` (ver el docstring del módulo) muestreado a `fps`."""
    if kind not in KINDS:
        raise ValueError(f"tipo desconocido: {kind!r}")
    match = _Match(seed, kind)
    players = match.build()
    t = np.arange(round(match.duration * fps)) / fps
    truth = match._sample(players, t)
    return SideMatch(t, truth, match._observe(truth, t), match.points, sorted(match.doubts, key=lambda d: d[2]),
                     match.changes, match.close)


# ---------------------------------------------------------------------- pérdidas y medidas


def burst_losses(observed: dict[str, np.ndarray], t: np.ndarray, seed: int,
                 fraction: float = 0.10) -> dict[str, np.ndarray]:
    """Copia de `observed` sin un `fraction` de las detecciones de cada persona, en rachas de 0,2–2 s (SC13)."""
    out = {p: v.copy() for p, v in observed.items()}
    for i, v in enumerate(out.values()):
        rng = np.random.default_rng((seed, ROT, 6, i))
        lost = np.zeros(len(t), bool)
        while lost.mean() < fraction:
            a = rng.uniform(LEAD_S, t[-1])
            lost |= (t >= a) & (t < a + rng.uniform(0.2, 2.0))
        v[lost] = np.nan
    return out


def partner_heat(track, origin: dict[str, np.ndarray], points, calib) -> dict[str, float]:
    """Calor del compañero: fracción de los segundos del mapa de juego (T-305) de cada nombre que salen de
    detecciones de su compañero verdadero. `origin` es `origin_frames(track, frames)`."""
    sm = smooth_tracks(track, calib)
    play = play_frames(sm.times, points)
    out = {}
    for i, pid in enumerate(PLAYER_IDS):
        w = frame_weights(sm.times, sm.segments.get(pid, []))
        ok = play & np.isfinite(sm.positions[pid][:, 0])
        total = float(w[ok].sum())
        out[pid] = float(w[ok & (origin[pid] == (i ^ 1))].sum()) / total if total else 0.0
    return out


def rival_frames(origin: dict[str, np.ndarray]) -> int:
    """Fotogramas en los que algún nombre está en alguien de la otra pareja."""
    mixed = np.zeros(len(origin["P1"]), bool)
    for i, pid in enumerate(PLAYER_IDS):
        mixed |= (origin[pid] >= 0) & (origin[pid] // 2 != i // 2)
    return int(mixed.sum())
