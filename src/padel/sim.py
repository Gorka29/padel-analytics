"""Simulador sintético: cámara pinhole fija + física simple de pelota y jugadores.

Sirve para (a) tests deterministas sin vídeo real y (b) que el agente de desarrollo
pueda validar cambios de algoritmo con ground truth exacto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padel.court import COURT_LENGTH, COURT_WIDTH, REFERENCE_POINTS
from padel.types import BallDetection, FrameDetections, PlayerDetection

G = 9.81


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray  # centro óptico en coordenadas de pista (x, y, z)
    width: int = 1280
    height: int = 720

    @classmethod
    def default(cls) -> Camera:
        """Cámara elevada 6 m detrás del fondo cercano (3 m por detrás del cristal).

        Encuadra la pista entera con margen (esquinas cercanas en v≈680 px, lejanas en
        v≈100 px) y a un jugador de 2,2 m de pie en el fondo lejano.
        """
        C = np.array([5.0, -3.0, 6.0])
        target = np.array([5.0, 5.0, 0.0])
        f = np.array(target - C)
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        R = np.vstack([right, down, f])  # filas: ejes de cámara en mundo
        K = np.array([[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]])
        return cls(K=K, R=R, C=C)

    def project(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] == 2:
            X = np.c_[X, np.zeros(len(X))]
        pc = (X - self.C) @ self.R.T
        uv = pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def reference_image_points(self) -> dict[str, tuple[float, float]]:
        return {
            name: tuple(self.project(np.array([*xy, 0.0]))[0])
            for name, xy in REFERENCE_POINTS.items()
        }


@dataclass
class TrueEvent:
    t: float
    kind: str  # "bounce" | "wall"
    xyz: tuple[float, float, float]
    wall: str | None = None


def simulate_ball(
    p0,
    v0,
    duration: float,
    fps: float = 30.0,
    restitution: float = 0.75,
    wall_restitution: float = 0.7,
    substeps: int = 20,
) -> tuple[np.ndarray, np.ndarray, list[TrueEvent]]:
    """Integra la pelota con gravedad, botes en el suelo y rebotes en las paredes."""
    p = np.array(p0, float)
    v = np.array(v0, float)
    dt = 1.0 / fps / substeps
    n = round(duration * fps)
    ts, pos, events = [], [], []
    t = 0.0
    for k in range(n):
        ts.append(k / fps)
        pos.append(p.copy())
        for _ in range(substeps):
            v[2] -= G * dt
            p += v * dt
            t += dt
            if p[2] < 0 and v[2] < 0:
                p[2] = -p[2]
                v[2] = -v[2] * restitution
                events.append(TrueEvent(t, "bounce", (p[0], p[1], 0.0)))
            for axis, lo, hi, names in (
                (1, 0.0, COURT_LENGTH, ("back_near", "back_far")),
                (0, 0.0, COURT_WIDTH, ("left", "right")),
            ):
                if p[axis] > hi and v[axis] > 0:
                    p[axis] = 2 * hi - p[axis]
                    v[axis] = -v[axis] * wall_restitution
                    events.append(TrueEvent(t, "wall", tuple(p), names[1]))
                elif p[axis] < lo and v[axis] < 0:
                    p[axis] = 2 * lo - p[axis]
                    v[axis] = -v[axis] * wall_restitution
                    events.append(TrueEvent(t, "wall", tuple(p), names[0]))
    return np.array(ts), np.array(pos), events


def player_bbox(cam: Camera, xy, height: float = 1.8, width: float = 0.7):
    """Bbox en imagen de un jugador de pie en (x, y)."""
    x, y = xy
    pts = np.array(
        [
            [x - width / 2, y, 0],
            [x + width / 2, y, 0],
            [x - width / 2, y, height],
            [x + width / 2, y, height],
        ]
    )
    uv = cam.project(pts)
    return (
        float(uv[:, 0].min()),
        float(uv[:, 1].min()),
        float(uv[:, 0].max()),
        float(uv[:, 1].max()),
    )


def make_frames(
    cam: Camera,
    times: np.ndarray,
    players_xy: dict[str, np.ndarray] | None = None,
    ball_xyz: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    ball_noise_px: float = 1.0,
    ball_drop_rate: float = 0.0,
    extra_people: list[tuple[float, float]] | None = None,
) -> list[FrameDetections]:
    """Convierte ground truth en detecciones como las daría el detector."""
    rng = rng or np.random.default_rng(0)
    frames = []
    for k, t in enumerate(times):
        players = []
        if players_xy:
            for xy in players_xy.values():
                if not np.isnan(xy[k]).any():
                    players.append(PlayerDetection(bbox=player_bbox(cam, xy[k]), conf=0.9))
        for xy in extra_people or []:
            players.append(PlayerDetection(bbox=player_bbox(cam, xy), conf=0.6))
        ball = None
        if ball_xyz is not None and rng.random() >= ball_drop_rate:
            u, v = cam.project(ball_xyz[k])[0] + rng.normal(0, ball_noise_px, 2)
            ball = BallDetection(float(u), float(v), 0.9)
        frames.append(FrameDetections(frame=k, t=float(t), players=players, ball=ball))
    return frames
