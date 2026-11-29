"""Simulador sintético: cámara pinhole fija + física simple de pelota y jugadores.

Sirve para (a) tests deterministas sin vídeo real y (b) que el agente de desarrollo
pueda validar cambios de algoritmo con ground truth exacto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padel.court import ANKLE_HEIGHT, COURT_LENGTH, COURT_WIDTH, REFERENCE_POINTS, G
from padel.types import BallDetection, FrameDetections, PlayerDetection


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


def _next_collision(p: np.ndarray, v: np.ndarray):
    """Siguiente choque (dt, eje, nombre) desde (p, v), resolviendo la trayectoria exacta."""
    best = (np.inf, None, None)
    # suelo: z(t) = p_z + v_z t − g t²/2 = 0, raíz positiva
    disc = v[2] ** 2 + 2 * G * p[2]
    if disc >= 0:
        t_floor = (v[2] + np.sqrt(disc)) / G
        if t_floor > 1e-12:
            best = (t_floor, 2, "floor")
    for axis, lo, hi, names in ((1, 0.0, COURT_LENGTH, ("back_near", "back_far")),
                                (0, 0.0, COURT_WIDTH, ("left", "right"))):
        if v[axis] > 0:
            dt = (hi - p[axis]) / v[axis]
            name = names[1]
        elif v[axis] < 0:
            dt = (lo - p[axis]) / v[axis]
            name = names[0]
        else:
            continue
        # en una esquina, tras el primer choque el otro eje queda justo en el límite (dt ≈ 0,
        # incluso algo negativo por redondeo): es un choque inmediato, no se puede ignorar
        dt = max(dt, 0.0) if dt > -1e-9 else dt
        if 0.0 <= dt < best[0] and not (dt == 0.0 and axis == best[1]):
            best = (dt, axis, name)
    return best


def simulate_ball(
    p0,
    v0,
    duration: float,
    fps: float = 30.0,
    restitution: float = 0.75,
    wall_restitution: float = 0.7,
    min_bounce_speed: float = 0.2,
    floor_friction: float = 1.0,
    wall_friction: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, list[TrueEvent]]:
    """Pelota con gravedad, botes en el suelo y rebotes en las paredes, integrada de forma
    EXACTA: entre choques la trayectoria es la parábola analítica y cada choque se calcula en
    forma cerrada (sin error de integración, para que sirva de ground truth sub-píxel).

    Cuando la velocidad vertical tras un bote baja de `min_bounce_speed`, la pelota rueda.
    `floor_friction` / `wall_friction`: factor que multiplica las componentes tangenciales en
    cada choque (1 = sin rozamiento; una pelota real pierde parte de la velocidad horizontal).
    """
    p = np.array(p0, float)
    v = np.array(v0, float)
    n = round(duration * fps)
    ts = np.arange(n) / fps
    pos = np.empty((n, 3))
    events: list[TrueEvent] = []
    t = 0.0
    rolling = False
    k = 0
    while k < n:
        if rolling:
            dt_c, axis, name = np.inf, None, None
            for ax, lo, hi, names in ((1, 0.0, COURT_LENGTH, ("back_near", "back_far")),
                                      (0, 0.0, COURT_WIDTH, ("left", "right"))):
                if v[ax] != 0:
                    d = ((hi if v[ax] > 0 else lo) - p[ax]) / v[ax]
                    if -1e-9 < d < dt_c:
                        dt_c, axis, name = max(d, 0.0), ax, names[1] if v[ax] > 0 else names[0]
        else:
            dt_c, axis, name = _next_collision(p, v)
        t_c = t + dt_c
        # fotogramas antes del choque: posición analítica
        while k < n and ts[k] < t_c:
            a = ts[k] - t
            pos[k] = p + v * a
            if not rolling:
                pos[k, 2] -= 0.5 * G * a * a
            k += 1
        if k >= n or not np.isfinite(t_c):
            break
        # avanzar hasta el choque
        if not rolling:
            p = p + v * dt_c
            p[2] -= 0.5 * G * dt_c**2
            v = v + np.array([0.0, 0.0, -G * dt_c])
        else:
            p = p + v * dt_c
        t = t_c
        if axis == 2:
            p[2] = 0.0
            v[2] = -v[2] * restitution
            v[:2] *= floor_friction
            events.append(TrueEvent(t, "bounce", (p[0], p[1], 0.0)))
            if v[2] < min_bounce_speed:
                v[2] = 0.0
                rolling = True
        else:
            p[axis] = COURT_LENGTH if name == "back_far" else COURT_WIDTH if name == "right" else 0.0
            v[axis] = -v[axis] * wall_restitution
            v[[i for i in range(3) if i != axis]] *= wall_friction
            events.append(TrueEvent(t, "wall", tuple(p), name))
    return ts, pos, events


# Esqueleto COCO-17 de un jugador de 1,80 m de pie, mirando a la red: (lateral, altura) en m.
_SKELETON = {
    0: (0.0, 1.68), 1: (-0.04, 1.71), 2: (0.04, 1.71), 3: (-0.08, 1.69), 4: (0.08, 1.69),  # cara
    5: (-0.20, 1.47), 6: (0.20, 1.47), 7: (-0.25, 1.17), 8: (0.25, 1.17),  # hombros, codos
    9: (-0.27, 0.92), 10: (0.27, 0.92), 11: (-0.12, 0.97), 12: (0.12, 0.97),  # muñecas, caderas
    13: (-0.13, 0.52), 14: (0.13, 0.52), 15: (-0.13, ANKLE_HEIGHT), 16: (0.13, ANKLE_HEIGHT),
}


def player_skeleton(xy, height: float = 1.8) -> np.ndarray:
    """Keypoints COCO-17 en 3D (17×3) de un jugador de pie con los pies centrados en (x, y)."""
    x, y = xy
    k = height / 1.8
    return np.array([[x + lat * k, y, h * k if i < 15 else h] for i, (lat, h) in sorted(_SKELETON.items())])


def player_keypoints(cam: Camera, xy, height: float = 1.8, conf: float = 0.9):
    """Keypoints en imagen (u, v, conf); conf 0 para los que caen fuera de la imagen."""
    uv = cam.project(player_skeleton(xy, height))
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    return [(float(u), float(v), conf if ok else 0.0) for (u, v), ok in zip(uv, inside)]


def player_bbox(cam: Camera, xy, height: float = 1.8, width: float = 0.7, clip: bool = True):
    """Bbox en imagen de un jugador de pie en (x, y) (caja vertical de ancho `width`), recortado
    a la imagen como lo daría un detector real."""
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
    x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    if clip:
        x1, x2 = np.clip([x1, x2], 0, cam.width)
        y1, y2 = np.clip([y1, y2], 0, cam.height)
    return float(x1), float(y1), float(x2), float(y2)


def make_frames(
    cam: Camera,
    times: np.ndarray,
    players_xy: dict[str, np.ndarray] | None = None,
    ball_xyz: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    ball_noise_px: float = 1.0,
    ball_drop_rate: float = 0.0,
    extra_people: list[tuple[float, float]] | None = None,
    keypoints: bool = False,
) -> list[FrameDetections]:
    """Convierte ground truth en detecciones como las daría el detector."""
    rng = rng or np.random.default_rng(0)
    frames = []
    for k, t in enumerate(times):
        players = []
        if players_xy:
            for xy in players_xy.values():
                if not np.isnan(xy[k]).any():
                    kps = player_keypoints(cam, xy[k]) if keypoints else None
                    players.append(PlayerDetection(bbox=player_bbox(cam, xy[k]), conf=0.9, keypoints=kps))
        for xy in extra_people or []:
            players.append(PlayerDetection(bbox=player_bbox(cam, xy), conf=0.6))
        ball = None
        if ball_xyz is not None and rng.random() >= ball_drop_rate:
            u, v = cam.project(ball_xyz[k])[0] + rng.normal(0, ball_noise_px, 2)
            ball = BallDetection(float(u), float(v), 0.9)
        frames.append(FrameDetections(frame=k, t=float(t), players=players, ball=ball))
    return frames
