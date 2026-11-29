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
        """Cámara elevada detrás del fondo cercano, mirando al centro de la pista."""
        C = np.array([5.0, -3.0, 6.0])
        target = np.array([5.0, 9.0, 0.0])
        f = np.array(target - C)
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        R = np.vstack([right, down, f])  # filas: ejes de cámara en mundo
        K = np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]])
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


# Esqueleto COCO-17 de un jugador de pie, relativo a su posición en el suelo: (dx, dz) en metros.
# Orden COCO: nariz, ojos (2), orejas (2), hombros (2), codos (2), muñecas (2), caderas (2),
# rodillas (2), tobillos (2).
COCO17_OFFSETS = [
    (0.0, 1.70),
    (-0.03, 1.73),
    (0.03, 1.73),
    (-0.08, 1.70),
    (0.08, 1.70),
    (-0.20, 1.45),
    (0.20, 1.45),
    (-0.25, 1.15),
    (0.25, 1.15),
    (-0.25, 0.90),
    (0.25, 0.90),
    (-0.12, 0.95),
    (0.12, 0.95),
    (-0.12, 0.50),
    (0.12, 0.50),
    (-0.12, 0.08),
    (0.12, 0.08),
]
BODY_RADIUS = 0.20
BODY_HEIGHT = 1.80


def player_bbox(cam: Camera, xy, height: float = BODY_HEIGHT, radius: float = BODY_RADIUS):
    """Bbox en imagen de un jugador modelado como cilindro vertical (como lo vería un detector)."""
    x, y = xy
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.c_[x + radius * np.cos(ang), y + radius * np.sin(ang)]
    pts = np.vstack([np.c_[ring, np.zeros(len(ring))], np.c_[ring, np.full(len(ring), height)]])
    uv = cam.project(pts)
    return (
        float(uv[:, 0].min()),
        float(uv[:, 1].min()),
        float(uv[:, 0].max()),
        float(uv[:, 1].max()),
    )


def player_keypoints(cam: Camera, xy, conf: float = 0.9):
    """Keypoints COCO-17 (u, v, conf) de un jugador de pie de frente a la cámara."""
    x, y = xy
    pts = np.array([[x + dx, y, dz] for dx, dz in COCO17_OFFSETS])
    return [(float(u), float(v), conf) for u, v in cam.project(pts)]


def make_frames(
    cam: Camera,
    times: np.ndarray,
    players_xy: dict[str, np.ndarray] | None = None,
    ball_xyz: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    ball_noise_px: float = 1.0,
    ball_drop_rate: float = 0.0,
    extra_people: list[tuple[float, float]] | None = None,
    with_keypoints: bool = False,
    player_noise_px: float = 0.0,
    player_drop_rate: float = 0.0,
    appearance: dict[str, np.ndarray] | None = None,
    appearance_noise: float = 0.0,
) -> list[FrameDetections]:
    """Convierte ground truth en detecciones como las daría el detector."""
    rng = rng or np.random.default_rng(0)
    prng = np.random.default_rng(rng.integers(2**63))  # generador independiente para jugadores
    frames = []
    for k, t in enumerate(times):
        players = []
        if players_xy:
            for name, xy in players_xy.items():
                # Ruido de jugadores con su propio generador: no altera la secuencia de la pelota.
                if np.isnan(xy[k]).any():
                    continue
                if player_drop_rate > 0 and prng.random() < player_drop_rate:
                    continue
                bb = np.asarray(player_bbox(cam, xy[k]))
                if player_noise_px > 0:
                    bb = bb + prng.normal(0, player_noise_px, 4)
                kps = None
                if with_keypoints:
                    kps = player_keypoints(cam, xy[k])
                    if player_noise_px > 0:
                        kps = [
                            (
                                u + prng.normal(0, player_noise_px),
                                v + prng.normal(0, player_noise_px),
                                c,
                            )
                            for u, v, c in kps
                        ]
                emb = None
                if appearance is not None:  # descriptor de apariencia (re-ID) con ruido
                    e = np.asarray(appearance[name], float)
                    emb = list(e + prng.normal(0, appearance_noise, e.shape))
                players.append(
                    PlayerDetection(
                        bbox=tuple(map(float, bb)), conf=0.9, keypoints=kps, embedding=emb
                    )
                )
        for xy in extra_people or []:
            players.append(PlayerDetection(bbox=player_bbox(cam, xy), conf=0.6))
        ball = None
        if ball_xyz is not None and rng.random() >= ball_drop_rate:
            u, v = cam.project(ball_xyz[k])[0] + rng.normal(0, ball_noise_px, 2)
            ball = BallDetection(float(u), float(v), 0.9)
        frames.append(FrameDetections(frame=k, t=float(t), players=players, ball=ball))
    return frames
