"""Tracking persistente de los 4 jugadores en coordenadas reales de pista.

Estrategia (deliberadamente simple y robusta; el re-id con apariencia es opcional):
  1. Proyectar el punto de apoyo de cada detección al suelo con la homografía.
  2. Descartar personas fuera de la pista (público, árbitro, jugadores de pistas vecinas).
  3. Inicializar con un fotograma que tenga 2 jugadores en cada mitad:
     mitad cercana → P1 (izq) y P2 (der) = pareja T1; mitad lejana → P3, P4 = pareja T2.
  4. Asociación fotograma a fotograma con algoritmo húngaro sobre posición predicha
     (velocidad constante) + coste de apariencia + penalización por cruzar la red.
  5. Cambios de lado: una pareja cambia de mitad y se mantiene allí un tiempo mínimo.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from padel.court import NET_Y, CourtCalibration, in_court, side_of
from padel.types import PLAYER_IDS, TEAMS, FrameDetections

INF_COST = 1e6


@dataclass
class _Track:
    pid: str
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_t: float = 0.0
    embedding: np.ndarray | None = None


@dataclass
class SideChange:
    t: float
    frame: int
    team: str
    new_side: str


@dataclass
class PlayerTrack:
    """Salida: posición por fotograma de cada jugador (NaN cuando no se observó)."""

    times: np.ndarray  # (N,)
    frames: np.ndarray  # (N,)
    positions: dict[str, np.ndarray]  # pid -> (N, 2)
    side_changes: list[SideChange]
    bboxes: dict[str, np.ndarray] = field(default_factory=dict)  # pid -> (N, 4) en píxeles


class PlayerTracker:
    def __init__(
        self,
        calib: CourtCalibration,
        court_margin: float = 1.0,
        gate_m: float = 1.5,
        max_speed: float = 8.0,
        max_missing_s: float = 3.0,
        appearance_weight: float = 2.0,
        net_cross_penalty: float = 1.5,
        side_change_min_s: float = 5.0,
        vel_smoothing: float = 0.5,
        coast_tau_s: float = 0.2,
    ):
        self.calib = calib
        # Con image_size se recupera la cámara y se usa el punto de apoyo corregido (T-006);
        # sin ella, se cae al método antiguo (base-centro del bbox), sesgado por perspectiva.
        self._camera = None
        if calib.image_size is not None:
            try:
                self._camera = calib.camera
            except ValueError as exc:  # homografía real ruidosa o focal imposible
                warnings.warn(
                    f"No se pudo recuperar la cámara ({exc}); se usa la base del bbox", stacklevel=2
                )
        self.court_margin = court_margin
        self.gate_m = gate_m
        self.max_speed = max_speed
        self.max_missing_s = max_missing_s
        self.appearance_weight = appearance_weight
        self.net_cross_penalty = net_cross_penalty
        self.side_change_min_s = side_change_min_s
        self.vel_smoothing = vel_smoothing
        self.coast_tau_s = coast_tau_s

        self.tracks: dict[str, _Track] = {}
        self._times: list[float] = []
        self._frames: list[int] = []
        self._pos: dict[str, list[tuple[float, float]]] = {p: [] for p in PLAYER_IDS}
        self._bb: dict[str, list[tuple]] = {p: [] for p in PLAYER_IDS}
        self._team_side: dict[str, str] = {}
        self._pending_side: dict[str, tuple[str, float, int]] = {}
        self.side_changes: list[SideChange] = []

    # ------------------------------------------------------------------ utilidades
    def _coast(self, dt: float) -> float:
        """Tiempo efectivo de extrapolación con velocidad amortiguada: τ·(1 − e^(−dt/τ)), con
        τ = coast_tau_s. ≈ dt para oclusiones cortas y tope τ para largas (un jugador que
        deja de verse frena; no sigue en línea recta a velocidad constante)."""
        tau = self.coast_tau_s
        return tau * (1.0 - np.exp(-dt / tau)) if np.isfinite(tau) else dt

    def _project(self, fd: FrameDetections):
        out = []
        for det in fd.players:
            if self._camera is not None:
                xy = self._camera.foot_to_court(det.bbox, det.keypoints)
            else:
                xy = self.calib.to_court(det.foot_point())[0]
            if in_court(xy, self.court_margin):
                emb = np.asarray(det.embedding, float) if det.embedding is not None else None
                out.append((xy, det.conf, emb, det.bbox))
        return out

    @property
    def initialized(self) -> bool:
        return len(self.tracks) == 4

    def _try_init(self, dets, t: float) -> bool:
        if len(dets) < 4:
            return False
        dets = sorted(dets, key=lambda d: -d[1])[:4]
        near = sorted([d for d in dets if side_of(d[0][1]) == "near"], key=lambda d: d[0][0])
        far = sorted([d for d in dets if side_of(d[0][1]) == "far"], key=lambda d: d[0][0])
        if len(near) != 2 or len(far) != 2:
            return False
        self._init_bboxes = {}
        for pid, (xy, _, emb, bb) in zip(PLAYER_IDS, near + far):
            self.tracks[pid] = _Track(pid, np.array(xy), last_t=t, embedding=emb)
            self._init_bboxes[pid] = bb
        self._team_side = {"T1": "near", "T2": "far"}
        return True

    # ------------------------------------------------------------------ bucle principal
    def update(self, fd: FrameDetections) -> dict[str, tuple[float, float] | None]:
        dets = self._project(fd)
        result: dict[str, tuple[float, float] | None] = {p: None for p in PLAYER_IDS}

        if not self.initialized:
            bbs = {}
            if self._try_init(dets, fd.t):
                result = {p: tuple(self.tracks[p].pos) for p in PLAYER_IDS}
                bbs = self._init_bboxes
            self._record(fd, result, bbs)
            return result

        pids = list(self.tracks)
        bbs: dict[str, tuple] = {}
        if dets:
            cost = np.full((len(pids), len(dets)), INF_COST)
            for i, pid in enumerate(pids):
                tr = self.tracks[pid]
                dt = max(fd.t - tr.last_t, 1e-6)
                if dt > self.max_missing_s:
                    pred, gate = tr.pos, self.gate_m + self.max_speed * min(dt, 10.0)
                else:
                    # La velocidad constante sólo vale a corto plazo: más allá del horizonte la
                    # predicción se congela y la incertidumbre la cubre el crecimiento del gate.
                    pred = tr.pos + tr.vel * self._coast(dt)
                    gate = self.gate_m + self.max_speed * dt
                for j, (xy, _, emb, _bb) in enumerate(dets):
                    d = float(np.linalg.norm(xy - pred))
                    if d > gate:
                        continue
                    c = d
                    if side_of(xy[1]) != side_of(tr.pos[1]):
                        c += self.net_cross_penalty
                    if emb is not None and tr.embedding is not None:
                        cos = float(
                            emb
                            @ tr.embedding
                            / (np.linalg.norm(emb) * np.linalg.norm(tr.embedding) + 1e-9)
                        )
                        c += self.appearance_weight * (1.0 - cos)
                    cost[i, j] = c
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= INF_COST:
                    continue
                tr = self.tracks[pids[i]]
                xy, _, emb, bb = dets[j]
                bbs[tr.pid] = bb
                dt = max(fd.t - tr.last_t, 1e-6)
                new_vel = (xy - tr.pos) / dt if dt <= self.max_missing_s else np.zeros(2)
                a = self.vel_smoothing
                tr.vel = a * tr.vel + (1 - a) * new_vel
                speed = float(np.linalg.norm(tr.vel))
                if (
                    speed > self.max_speed
                ):  # una asignación ruidosa no puede dar velocidades imposibles
                    tr.vel *= self.max_speed / speed
                tr.pos = np.asarray(xy, float)
                tr.last_t = fd.t
                if emb is not None:
                    tr.embedding = emb if tr.embedding is None else 0.9 * tr.embedding + 0.1 * emb
                result[tr.pid] = (float(xy[0]), float(xy[1]))

        self._check_side_change(fd)
        self._record(fd, result, bbs)
        return result

    def _record(self, fd: FrameDetections, result, bbs) -> None:
        self._times.append(fd.t)
        self._frames.append(fd.frame)
        for p in PLAYER_IDS:
            self._pos[p].append(result[p] if result[p] is not None else (np.nan, np.nan))
            self._bb[p].append(tuple(bbs[p]) if p in bbs else (np.nan,) * 4)

    def _check_side_change(self, fd: FrameDetections) -> None:
        for team, (a, b) in TEAMS.items():
            mean_y = (self.tracks[a].pos[1] + self.tracks[b].pos[1]) / 2
            # Ambos jugadores deben estar claramente en la otra mitad.
            sides = {side_of(self.tracks[a].pos[1]), side_of(self.tracks[b].pos[1])}
            if len(sides) != 1 or abs(mean_y - NET_Y) < 1.0:
                self._pending_side.pop(team, None)
                continue
            side = sides.pop()
            if side == self._team_side[team]:
                self._pending_side.pop(team, None)
                continue
            if team not in self._pending_side:
                self._pending_side[team] = (side, fd.t, fd.frame)
            pside, t0, f0 = self._pending_side[team]
            if fd.t - t0 >= self.side_change_min_s:
                self._team_side[team] = pside
                self.side_changes.append(SideChange(t0, f0, team, pside))
                del self._pending_side[team]

    def team_side(self, team: str) -> str | None:
        return self._team_side.get(team)

    def result(self) -> PlayerTrack:
        return PlayerTrack(
            times=np.asarray(self._times),
            frames=np.asarray(self._frames),
            positions={p: np.asarray(v, float).reshape(-1, 2) for p, v in self._pos.items()},
            side_changes=list(self.side_changes),
            bboxes={p: np.asarray(v, float).reshape(-1, 4) for p, v in self._bb.items()},
        )


def track_players(calib: CourtCalibration, frames: list[FrameDetections], **kw) -> PlayerTrack:
    tracker = PlayerTracker(calib, **kw)
    for fd in frames:
        tracker.update(fd)
    return tracker.result()
