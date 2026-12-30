"""Simulador sintético: cámara pinhole fija + física simple de pelota y jugadores.

Sirve para (a) tests deterministas sin vídeo real y (b) que el agente de desarrollo
pueda validar cambios de algoritmo con ground truth exacto.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from padel.court import (  # noqa: F401  (BALL_DRAG_K y ball_drag_k se reexportan)
    ANKLE_HEIGHT,
    BALL_DRAG_K,
    COURT_LENGTH,
    COURT_WIDTH,
    NET_Y,
    REFERENCE_POINTS,
    G,
    ServiceBox,
    ball_drag_k,
    distort_points,
    side_of,
)
from padel.types import BallDetection, FrameDetections, PlayerDetection


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray  # centro óptico en coordenadas de pista (x, y, z)
    width: int = 1280
    height: int = 720
    k1: float = 0.0  # distorsión radial de la lente (T-269, ADR-031); 0 = pinhole puro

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

    @classmethod
    def corner(cls) -> Camera:
        """Segunda cámara (T-027): en el poste de la esquina cercana izquierda, 1,5 m fuera del lateral, 4 m
        detrás del fondo y 6,5 m de alto, mirando a (4; 6; 0) (inclinación 29,7°). Misma K que `default()`.

        Rompe la simetría de `default()` (centrada en x = 5) y deja la pared izquierda casi de canto. Proyecta
        las 4 esquinas del suelo dentro de la imagen con ≥ 29 px de margen; su centro óptico está a 6,6 m del
        de `default()`."""
        C = np.array([-1.5, -4.0, 6.5])
        target = np.array([4.0, 6.0, 0.0])
        f = np.array(target - C)
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        R = np.vstack([right, down, f])
        K = np.array([[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]])
        return cls(K=K, R=R, C=C)

    def rotated(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> Camera:
        """Copia de la cámara girada por su centro óptico (misma `K` y `C`), para simular que se mueve.

        Panorámica: giro de `pan_deg` alrededor del eje vertical del mundo (0, 0, 1). Inclinación: giro
        de `tilt_deg` alrededor del eje derecho de la cámara (`R[0]`, tras la panorámica si la hay).
        Alabeo (T-038): giro de `roll_deg` alrededor del eje óptico (`R[2]` tras la panorámica y la
        inclinación): el punto principal no se mueve y los puntos del suelo giran alrededor de él
        `-roll_deg` grados medidos con `atan2(v - c_y, u - c_x)` (con `+5` la imagen gira −5°, es decir,
        en sentido antihorario en pantalla con `v` hacia abajo). Con `roll_deg == 0` no se multiplica nada.
        Con la matriz de giro `Q` (Rodrigues) los ejes de la cámara pasan de `R` a `R @ Q.T`.
        """

        def rodrigues(axis: np.ndarray, deg: float) -> np.ndarray:
            a = np.asarray(axis, float)
            a = a / np.linalg.norm(a)
            th = math.radians(deg)
            Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)

        Q_pan = rodrigues(np.array([0.0, 0.0, 1.0]), pan_deg)
        Q_tilt = rodrigues(Q_pan @ self.R[0], tilt_deg)
        Q = Q_tilt @ Q_pan
        if roll_deg != 0.0:
            Q = rodrigues(Q @ self.R[2], roll_deg) @ Q
        return Camera(K=self.K.copy(), R=self.R @ Q.T, C=self.C.copy(), width=self.width,
                      height=self.height, k1=self.k1)

    def project(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] == 2:
            X = np.c_[X, np.zeros(len(X))]
        pc = (X - self.C) @ self.R.T
        uv = pc @ self.K.T
        uv = uv[:, :2] / uv[:, 2:3]
        if self.k1 != 0.0:
            uv = distort_points(uv, self.k1, (self.width, self.height))
        return uv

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
    drag_k: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[TrueEvent]]:
    """Pelota con gravedad, botes en el suelo y rebotes en las paredes. SIN arrastre (`drag_k=None`, por
    defecto) está integrada de forma EXACTA: entre choques la trayectoria es la parábola analítica y cada
    choque se calcula en forma cerrada (sin error de integración, para que sirva de ground truth sub-píxel).

    Cuando la velocidad vertical tras un bote baja de `min_bounce_speed`, la pelota rueda.
    `floor_friction` / `wall_friction`: factor que multiplica las componentes tangenciales en
    cada choque (1 = sin rozamiento; una pelota real pierde parte de la velocidad horizontal).

    `drag_k` (m⁻¹, ≥ 0; `padel.court.BALL_DRAG_K` para una pelota de pádel): arrastre cuadrático del aire
    p̈ = −k·|ṗ|·ṗ − g·ẑ (T-027). Entonces la verdad es NUMÉRICA (DOP853, rtol 1e-10, atol 1e-12) entre
    choques; los choques se detectan por eventos de la propia integración y se tratan igual. Con `None` el
    código es el de siempre, bit a bit (`SIM_VERSION` no cambia).
    """
    if drag_k is not None:
        if not (math.isfinite(drag_k) and drag_k >= 0):
            raise ValueError(f"drag_k debe ser un número >= 0, no {drag_k!r}")
        return _simulate_ball_drag(p0, v0, duration, fps, restitution, wall_restitution, min_bounce_speed,
                                   floor_friction, wall_friction, float(drag_k))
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


_WALLS = ((1, 0.0, "back_near", -1.0), (1, COURT_LENGTH, "back_far", 1.0),
          (0, 0.0, "left", -1.0), (0, COURT_WIDTH, "right", 1.0))  # (eje, valor, nombre, dirección hacia fuera)


_DRAG_MAX_STEPS = 100_000  # tope de vuelos+choques de `_simulate_ball_drag` (un tiro de 3 s tiene decenas)


def _simulate_ball_drag(p0, v0, duration, fps, restitution, wall_restitution, min_bounce_speed,
                        floor_friction, wall_friction, kd):
    """`simulate_ball` con arrastre cuadrático `kd`: cada vuelo entre choques se integra con DOP853 y eventos
    terminales (suelo y las 4 paredes); los fotogramas salen de la solución densa. Misma respuesta al choque."""
    from scipy.integrate import solve_ivp

    p = np.array(p0, float)
    v = np.array(v0, float)
    n = round(duration * fps)
    ts = np.arange(n) / fps
    pos = np.empty((n, 3))
    events: list[TrueEvent] = []
    t = 0.0
    rolling = False
    k = 0
    t_end = (ts[-1] + 1.0 / fps) if n else 0.0

    def rhs3(_t, y):
        sp = math.sqrt(y[3] * y[3] + y[4] * y[4] + y[5] * y[5])
        return [y[3], y[4], y[5], -kd * sp * y[3], -kd * sp * y[4], -kd * sp * y[5] - G]

    def rhs2(_t, y):
        sp = math.hypot(y[2], y[3])
        return [y[2], y[3], -kd * sp * y[2], -kd * sp * y[3]]

    def make_event(idx, value, sign):
        def f(_t, y):
            return y[idx] - value

        f.terminal = True
        f.direction = sign
        return f

    def floor_ev(_t, y):
        return y[2]

    floor_ev.terminal = True
    floor_ev.direction = -1.0
    wall_evs = [make_event(ax, val, sg) for ax, val, _name, sg in _WALLS]

    guard = 0
    while k < n:
        if guard >= _DRAG_MAX_STEPS:
            raise RuntimeError(f"simulate_ball(drag_k=...): más de {_DRAG_MAX_STEPS} choques/vuelos sin cubrir "
                               f"los {n} fotogramas (¿pelota atascada entre choques simultáneos?)")
        guard += 1
        # choque inmediato: sobre un plano de pared y moviéndose hacia fuera (esquinas, tras el primer choque)
        hit = None
        for i, (ax, val, name, sg) in enumerate(_WALLS):
            if abs(p[ax] - val) < 1e-9 and sg * v[ax] > 0:
                hit = (ax, name)
                break
        if hit is None:
            if rolling:
                sol = solve_ivp(rhs2, (t, t_end), [p[0], p[1], v[0], v[1]], method="DOP853", rtol=1e-10,
                                atol=1e-12, dense_output=True, events=wall_evs)
            else:
                sol = solve_ivp(rhs3, (t, t_end), [*p, *v], method="DOP853", rtol=1e-10, atol=1e-12,
                                dense_output=True, events=[floor_ev, *wall_evs])
            ev_t = [(float(te[0]), i) for i, te in enumerate(sol.t_events) if len(te)]
            t_c, which = min(ev_t) if ev_t else (np.inf, None)
            while k < n and ts[k] < t_c:
                y = sol.sol(ts[k])
                pos[k] = (y[0], y[1], 0.0) if rolling else y[:3]
                k += 1
            if k >= n or which is None:
                break
            y = sol.y[:, -1]
            t = t_c
            if rolling:
                p = np.array([y[0], y[1], 0.0])
                v = np.array([y[2], y[3], 0.0])
                ax, _val, name, _sg = _WALLS[which]
            else:
                p, v = y[:3].copy(), y[3:].copy()
                if which == 0:
                    ax, name = 2, "floor"
                else:
                    ax, _val, name, _sg = _WALLS[which - 1]
        else:
            ax, name = hit
        if ax == 2:
            p[2] = 0.0
            v[2] = -v[2] * restitution
            v[:2] *= floor_friction
            events.append(TrueEvent(t, "bounce", (p[0], p[1], 0.0)))
            if v[2] < min_bounce_speed:
                v[2] = 0.0
                rolling = True
        else:
            p[ax] = COURT_LENGTH if name == "back_far" else COURT_WIDTH if name == "right" else 0.0
            v[ax] = -v[ax] * wall_restitution
            v[[i for i in range(3) if i != ax]] *= wall_friction
            events.append(TrueEvent(t, "wall", tuple(p), name))
    return ts, pos, events


# Esqueleto COCO-17 de un jugador de 1,80 m de pie, mirando a la red: (lateral, altura) en m.
_SKELETON = {
    0: (0.0, 1.68), 1: (-0.04, 1.71), 2: (0.04, 1.71), 3: (-0.08, 1.69), 4: (0.08, 1.69),  # cara
    5: (-0.20, 1.47), 6: (0.20, 1.47), 7: (-0.25, 1.17), 8: (0.25, 1.17),  # hombros, codos
    9: (-0.27, 0.92), 10: (0.27, 0.92), 11: (-0.12, 0.97), 12: (0.12, 0.97),  # muñecas, caderas
    13: (-0.13, 0.52), 14: (0.13, 0.52), 15: (-0.13, ANKLE_HEIGHT), 16: (0.13, ANKLE_HEIGHT),
}


ARM_KINDS = ("v", "one_left", "one_right", "overhead", "head")
V_ANGLE_DEG = 35.0  # apertura de cada brazo de la V respecto a la vertical (T-279); no es una medida de personas
_ARM_KPS = (7, 8, 9, 10)  # codos y muñecas: lo que mueve una pose de brazos


@dataclass(frozen=True)
class ArmPose:
    """Pose de brazos de un jugador (T-279). `kind` ∈ `ARM_KINDS`; `yaw_deg` gira todo el esqueleto alrededor de
    la vertical con el convenio de `player_bbox` (antihorario visto desde arriba, x hacia y)."""

    kind: str
    yaw_deg: float = 0.0

    def __post_init__(self):
        if self.kind not in ARM_KINDS:
            raise ValueError(f"kind debe ser uno de {ARM_KINDS}, no {self.kind!r}")


def _arm_skeleton(kind: str, v_angle_deg: float = V_ANGLE_DEG) -> np.ndarray:
    """(17, 2) (lateral, altura) del esqueleto de 1,80 m con la pose `kind`. `v_angle_deg` sólo lo cambia la medida
    del límite de T-279 (`gestures_eval.py angles`)."""
    sk = np.array([_SKELETON[i] for i in range(17)])
    if kind == "head":
        sk[[7, 9, 8, 10]] = [(-0.45, 1.62), (-0.10, 1.72), (0.45, 1.62), (0.10, 1.72)]
        return sk
    angle = 0.0 if kind == "overhead" else math.radians(v_angle_deg)
    arms = []
    if kind != "one_right":
        arms.append((5, 7, 9, -1.0))  # brazo izquierdo de COCO
    if kind != "one_left":
        arms.append((6, 8, 10, 1.0))
    for shoulder, elbow, wrist, sign in arms:
        direction = np.array([sign * math.sin(angle), math.cos(angle)])
        upper = math.dist(_SKELETON[shoulder], _SKELETON[elbow])
        fore = math.dist(_SKELETON[elbow], _SKELETON[wrist])
        sk[elbow] = sk[shoulder] + upper * direction
        sk[wrist] = sk[elbow] + fore * direction
    return sk


def player_skeleton(xy, height: float = 1.8, *, ankle_height: float = ANKLE_HEIGHT,
                    arms: ArmPose | None = None) -> np.ndarray:
    """Keypoints COCO-17 en 3D (17×3) de un jugador de pie con los pies centrados en (x, y).

    `ankle_height` (T-038): altura z de los tobillos (keypoints 15 y 16); por defecto `ANKLE_HEIGHT`.
    `arms` (T-279): pose de brazos y giro; sin ella, los brazos abajo y mirando a la red."""
    x, y = xy
    k = height / 1.8
    if arms is None:
        return np.array([[x + lat * k, y, h * k if i < 15 else ankle_height]
                         for i, (lat, h) in sorted(_SKELETON.items())])
    sk = _arm_skeleton(arms.kind)
    th = math.radians(arms.yaw_deg)
    lat = sk[:, 0] * k
    z = sk[:, 1] * k
    z[15:] = ankle_height
    return np.c_[x + math.cos(th) * lat, y + math.sin(th) * lat, z]


def player_keypoints(cam: Camera, xy, height: float = 1.8, conf: float = 0.9, *,
                     ankle_height: float = ANKLE_HEIGHT, arms: ArmPose | None = None):
    """Keypoints en imagen (u, v, conf); conf 0 para los que caen fuera de la imagen."""
    uv = cam.project(player_skeleton(xy, height, ankle_height=ankle_height, arms=arms))
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    return [(float(u), float(v), conf if ok else 0.0) for (u, v), ok in zip(uv, inside)]


def player_bbox(cam: Camera, xy, height: float = 1.8, width: float = 0.7, clip: bool = True, *,
                depth: float = 0.0, paddle: float = 0.0, paddle_side: int = 1, yaw_deg: float = 0.0):
    """Bbox en imagen de un jugador de pie en (x, y) (caja vertical de ancho `width`), recortado
    a la imagen como lo daría un detector real.

    Variantes de cuerpo (T-038), todas apagadas por defecto (con ellas el resultado es el de 4 vértices):
    `depth` fondo del cuerpo en y (la caja pasa a tener `width × depth × height`, base centrada en xy);
    `paddle` pala extendida: dos puntos más a `width/2 + paddle` del eje, a 1,2 y 1,5 m de altura, del lado
    `paddle_side` (+1 → x mayor, −1 → x menor; otro valor → `ValueError`); `yaw_deg` giro del cuerpo
    alrededor de la vertical por (x, y), en sentido antihorario visto desde arriba (x hacia y)."""
    if paddle_side not in (1, -1):
        raise ValueError(f"paddle_side debe ser +1 o −1, no {paddle_side!r}")
    x, y = xy
    if depth > 0 or paddle > 0 or yaw_deg != 0:
        hw, hd = width / 2, depth / 2
        body = [[sx * hw, sy * hd, z] for z in (0.0, height) for sx in (-1, 1) for sy in (-1, 1)]
        if paddle > 0:
            body += [[paddle_side * (hw + paddle), 0.0, 1.2], [paddle_side * (hw + paddle), 0.0, 1.5]]
        body = np.array(body)
        th = math.radians(yaw_deg)
        c, s = math.cos(th), math.sin(th)
        pts = np.c_[x + c * body[:, 0] - s * body[:, 1], y + s * body[:, 0] + c * body[:, 1], body[:, 2]]
    else:
        pts = np.array(
            [
                [x - width / 2, y, 0],
                [x + width / 2, y, 0],
                [x - width / 2, y, height],
                [x + width / 2, y, height],
            ]
        )
    if cam.k1 != 0.0:
        # con lente los lados rectos del cuerpo se curvan: envolvente de la silueta, no de los vértices (T-270)
        n = len(pts)
        ii, jj = np.triu_indices(n, k=1)
        tt = np.linspace(0.0, 1.0, 33)[None, :, None]
        pts = (pts[ii][:, None, :] * (1.0 - tt) + pts[jj][:, None, :] * tt).reshape(-1, 3)
    uv = cam.project(pts)
    x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    if clip:
        x1, x2 = np.clip([x1, x2], 0, cam.width)
        y1, y2 = np.clip([y1, y2], 0, cam.height)
    return float(x1), float(y1), float(x2), float(y2)


def _person_bbox(cam: Camera, xy, pose: ArmPose | None):
    """`player_bbox`; con pose, unida a la proyección de codos y muñecas (recortada a la imagen)."""
    box = player_bbox(cam, xy)
    if pose is None:
        return box
    uv = cam.project(player_skeleton(xy, arms=pose)[list(_ARM_KPS)])
    u = np.clip(uv[:, 0], 0, cam.width)
    v = np.clip(uv[:, 1], 0, cam.height)
    return (min(box[0], float(u.min())), min(box[1], float(v.min())),
            max(box[2], float(u.max())), max(box[3], float(v.max())))


def _project_stack(cam: Camera, X: np.ndarray) -> np.ndarray:
    """`cam.project` sin lente de un lote (n, m, 3). `matmul` opera bloque (m, 3) a bloque, como las llamadas de una
    en una, así que da los mismos bits."""
    uv = ((X - cam.C) @ cam.R.T) @ cam.K.T
    return uv[..., :2] / uv[..., 2:3]


def _standing_people(cam: Camera, xy, n: int, keypoints: bool) -> list | None:
    """`(caja, keypoints)` sin pose de una persona en sus `n` primeras posiciones (None donde `xy` es NaN), con las
    operaciones de `player_bbox` y `player_keypoints` hechas en lote. None si no se puede hacer en lote con el mismo
    resultado (lente, o `xy` que no sea float64 (≥ n, 2)): entonces se va persona a persona."""
    if cam.k1 != 0.0 or not (isinstance(xy, np.ndarray) and xy.dtype == np.float64 and xy.ndim == 2
                             and xy.shape[1] == 2 and len(xy) >= n):
        return None
    present = ~np.isnan(xy[:n]).any(axis=1)
    x, y = xy[:n][present].T
    size = np.array([cam.width, cam.height])
    corners = np.zeros((len(x), 4, 3))
    corners[:, :, 0] = np.stack([x - 0.7 / 2, x + 0.7 / 2, x - 0.7 / 2, x + 0.7 / 2], axis=1)
    corners[:, :, 1] = y[:, None]
    corners[:, 2:, 2] = 1.8
    uv = _project_stack(cam, corners)
    boxes = np.concatenate([np.clip(uv.min(axis=1), 0, size), np.clip(uv.max(axis=1), 0, size)], axis=1)
    kps = [None] * len(x)
    if keypoints:
        body = player_skeleton((0.0, 0.0))  # (lateral, 0, altura): sólo se desplaza a cada posición
        pts = np.tile(body, (len(x), 1, 1))
        pts[:, :, 0] = x[:, None] + body[:, 0]
        pts[:, :, 1] = y[:, None]
        uv = _project_stack(cam, pts)
        conf = np.where(((uv >= 0) & (uv < size)).all(axis=2), 0.9, 0.0)
        columns = (uv[:, :, 0].tolist(), uv[:, :, 1].tolist(), conf.tolist())
        kps = [list(zip(*person)) for person in zip(*columns)]
    out: list = [None] * n
    for k, box, kp in zip(np.flatnonzero(present).tolist(), boxes.tolist(), kps):
        out[k] = (tuple(box), kp)
    return out


def _check_arms(n, players_xy, extra_people, keypoints, arms, extra_arms) -> None:
    if arms is not None:
        if not keypoints:
            raise ValueError("arms exige keypoints=True")
        for name, seq in arms.items():
            if name not in (players_xy or {}):
                raise ValueError(f"arms: jugador desconocido {name!r}")
            if len(seq) != n:
                raise ValueError(f"arms[{name!r}]: {len(seq)} entradas para {n} fotogramas")
    if extra_arms is not None:
        if len(extra_arms) != len(extra_people or []):
            raise ValueError("extra_arms necesita una secuencia por persona de extra_people")
        for seq in extra_arms:
            if len(seq) != n:
                raise ValueError(f"extra_arms: {len(seq)} entradas para {n} fotogramas")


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
    arms: dict[str, Sequence[ArmPose | None]] | None = None,
    extra_arms: Sequence[Sequence[ArmPose | None]] | None = None,
) -> list[FrameDetections]:
    """Convierte ground truth en detecciones como las daría el detector.

    T-279, apagado por defecto: `arms` (jugador → una entrada por fotograma, exige `keypoints=True`) y `extra_arms`
    (una secuencia por persona de `extra_people`; con ella esa persona lleva keypoints). Con pose, la caja es la
    unión de la de siempre y los codos y muñecas."""
    _check_arms(len(times), players_xy, extra_people, keypoints, arms, extra_arms)
    rng = rng or np.random.default_rng(0)
    n = len(times)
    standing = {name: _standing_people(cam, xy, n, keypoints) for name, xy in (players_xy or {}).items()}
    still: dict = {}  # las personas de `extra_people` no se mueven: se proyectan una vez por pose
    ball_uv = None
    if (cam.k1 == 0.0 and isinstance(ball_xyz, np.ndarray) and ball_xyz.dtype == np.float64 and ball_xyz.ndim == 2
            and ball_xyz.shape[1] == 3):
        ball_uv = _project_stack(cam, ball_xyz[:, None, :])[:, 0]
    frames = []
    for k, t in enumerate(times):
        players = []
        if players_xy:
            for name, xy in players_xy.items():
                pose = arms[name][k] if arms and name in arms else None
                if pose is None and standing[name] is not None:
                    if standing[name][k] is not None:
                        box, kps = standing[name][k]
                        players.append(PlayerDetection(bbox=box, conf=0.9, keypoints=kps))
                elif not np.isnan(xy[k]).any():
                    kps = player_keypoints(cam, xy[k], arms=pose) if keypoints else None
                    players.append(PlayerDetection(bbox=_person_bbox(cam, xy[k], pose), conf=0.9, keypoints=kps))
        for i, xy in enumerate(extra_people or []):
            pose = None if extra_arms is None else extra_arms[i][k]
            if (i, pose) not in still:
                still[i, pose] = (_person_bbox(cam, xy, pose),
                                  None if extra_arms is None else player_keypoints(cam, xy, arms=pose))
            box, kps = still[i, pose]
            players.append(PlayerDetection(bbox=box, conf=0.6, keypoints=None if kps is None else list(kps)))
        ball = None
        if ball_xyz is not None and rng.random() >= ball_drop_rate:
            uv = cam.project(ball_xyz[k])[0] if ball_uv is None else ball_uv[k]
            u, v = uv + rng.normal(0, ball_noise_px, 2)
            ball = BallDetection(float(u), float(v), 0.9)
        frames.append(FrameDetections(frame=k, t=float(t), players=players, ball=ball))
    return frames


# ---------------------------------------------------------------------------------------------
# Rallies completos (T-020): 4 jugadores + pelota con golpes alternos, botes, paredes y fin de punto.
#
# Planificador por golpe con muestreo por rechazo sobre la física exacta de `simulate_ball`; encima,
# una capa de rally con la red, la altura de las paredes, los jugadores y las reglas de fin de punto.
# `simulate_ball`, `make_frames`, `TrueEvent` y `Camera` no cambian. El orden de consumo de la RNG de
# verdad es parte del escenario: no se reordena sin subir `SIM_VERSION`.
# ---------------------------------------------------------------------------------------------

SIM_VERSION = 1
NET_HEIGHT = 0.88  # m, red en el centro (constante del simulador; court.py no cambia)
END_CAUSES = ("double_bounce", "net", "out", "direct_wall")
V_RUN = 7.5  # m/s, rapidez máxima de un jugador (por construcción exacta)

_PLAYERS = ("P1", "P2", "P3", "P4")
_TEAM_OF = {"P1": "T1", "P2": "T1", "P3": "T2", "P4": "T2"}
_ROWS = {"T1": (0, 1), "T2": (2, 3)}
_BOX = {"T1": (0.25, 9.75, 0.25, 9.5), "T2": (0.25, 9.75, 10.5, 19.75)}  # x0, x1, y0, y1
_MAX_TRIES = 200  # intentos de muestreo por golpe
_MAX_RESTARTS = 20  # reinicios del rally antes de rendirse
_MIN_NET_GAP = 0.2  # s mínimos entre el golpe final y el evento `net`
_TAIL = 1.0  # s de cola tras el fin del punto


def team_of(player: str) -> str:
    """Pareja de un jugador: P1, P2 → T1; P3, P4 → T2."""
    return _TEAM_OF[player]


def _other(team: str) -> str:
    return "T2" if team == "T1" else "T1"


def _sgn(team: str) -> float:
    """+1 si la pareja golpea desde y<10 (el receptor está en y>10); −1 si al revés."""
    return 1.0 if team == "T1" else -1.0


def wall_height(wall: str, along: float) -> float:
    """Altura (m) de la pared `wall` en la coordenada `along` (y para left/right, x para los fondos):
    4,0 m en los fondos y en los laterales a < 2 m o > 18 m del fondo; 3,0 m en el resto."""
    if wall in ("back_near", "back_far"):
        return 4.0
    if wall in ("left", "right"):
        return 4.0 if (along < 2.0 or along > 18.0) else 3.0
    raise ValueError(f"pared desconocida: {wall!r}")


@dataclass
class RallyEvent:
    t: float
    kind: str  # "hit" | "bounce" | "wall" | "net" | "out" | "end"
    xyz: tuple[float, float, float]
    player: str | None = None  # hit: P1..P4
    team: str | None = None  # hit: equipo del que golpea; end: pareja GANADORA
    wall: str | None = None  # wall / out: back_near | back_far | left | right
    cause: str | None = None  # end: una de END_CAUSES

    def to_dict(self) -> dict[str, Any]:
        return {"t": float(self.t), "kind": self.kind, "xyz": [float(c) for c in self.xyz],
                "player": self.player, "team": self.team, "wall": self.wall, "cause": self.cause}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RallyEvent:
        x, y, z = (float(c) for c in d["xyz"])
        return cls(t=float(d["t"]), kind=d["kind"], xyz=(x, y, z), player=d.get("player"),
                   team=d.get("team"), wall=d.get("wall"), cause=d.get("cause"))


@dataclass
class Rally:
    """Un rally simulado con su verdad terreno. `frames` es None si no se pidieron detecciones."""

    seed: int
    fps: float
    cam: Camera
    t: np.ndarray  # (n,) = k / fps
    ball_xyz: np.ndarray  # (n, 3) verdad
    players_xy: dict[str, np.ndarray]  # P1..P4 → (n, 2), sin NaN
    events: list[RallyEvent]  # ordenados por t, incluida la cola tras "end"
    end_cause: str
    winner: str
    t_end: float
    frames: list[FrameDetections] | None = None

    def to_meta(self) -> dict[str, Any]:
        """Verdad en JSON puro (floats de Python; JSON los relee bit a bit). Sin `frames`."""
        c = self.cam
        cam_meta = {"K": np.asarray(c.K, float).tolist(), "R": np.asarray(c.R, float).tolist(),
                    "C": np.asarray(c.C, float).tolist(), "width": int(c.width), "height": int(c.height)}
        if c.k1 != 0.0:  # sólo si hay distorsión: las metas de hoy quedan idénticas
            cam_meta["k1"] = float(c.k1)
        return {
            "sim_version": SIM_VERSION, "seed": int(self.seed), "fps": float(self.fps),
            "end_cause": self.end_cause, "winner": self.winner, "t_end": float(self.t_end),
            "camera": cam_meta,
            "t": self.t.tolist(), "ball_xyz": self.ball_xyz.tolist(),
            "players_xy": {k: v.tolist() for k, v in self.players_xy.items()},
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> Rally:
        c = meta["camera"]
        cam = Camera(K=np.array(c["K"], float), R=np.array(c["R"], float), C=np.array(c["C"], float),
                     width=int(c["width"]), height=int(c["height"]), k1=float(c.get("k1", 0.0)))
        return cls(
            seed=int(meta["seed"]), fps=float(meta["fps"]), cam=cam,
            t=np.array(meta["t"], float), ball_xyz=np.array(meta["ball_xyz"], float).reshape(-1, 3),
            players_xy={k: np.array(v, float).reshape(-1, 2) for k, v in meta["players_xy"].items()},
            events=[RallyEvent.from_dict(e) for e in meta["events"]],
            end_cause=meta["end_cause"], winner=meta["winner"], t_end=float(meta["t_end"]), frames=None)


def _conv(e: TrueEvent, t0: float) -> RallyEvent:
    return RallyEvent(t0 + float(e.t), e.kind, tuple(float(c) for c in e.xyz), wall=e.wall)


def _shot_velocity(p_h: np.ndarray, xy, T: float) -> np.ndarray | None:
    """Velocidad que lleva la pelota de `p_h` a caer en `xy` (z=0) a los `T` s; None si pasa de 30 m/s."""
    v_xy = (np.asarray(xy, float) - p_h[:2]) / T
    if float(np.hypot(v_xy[0], v_xy[1])) > 30.0:
        return None
    return np.array([v_xy[0], v_xy[1], (G * T * T / 2 - p_h[2]) / T])


def _net_cross(p_h: np.ndarray, v: np.ndarray, sg: float) -> tuple[float, float] | None:
    """(instante, altura) del cruce de y=10 en sentido de `sg`; None si no cruza."""
    if v[1] * sg <= 0:
        return None
    tc = (10.0 - p_h[1]) / v[1]
    if tc <= 0:
        return None
    return tc, float(p_h[2] + v[2] * tc - 0.5 * G * tc * tc)


def _tail_crosses_net(pos: np.ndarray) -> bool:
    """¿Cruza la trayectoria y = 10 con x en [0, 10] por debajo de la red? (`simulate_ball` no modela la red)."""
    d = pos[:, 1] - 10.0
    for i in np.nonzero(d[:-1] * d[1:] < 0)[0]:
        a = d[i] / (d[i] - d[i + 1])
        x = pos[i, 0] + a * (pos[i + 1, 0] - pos[i, 0])
        z = pos[i, 2] + a * (pos[i + 1, 2] - pos[i, 2])
        if 0.0 <= x <= 10.0 and z < NET_HEIGHT:
            return True
    return False


def _wall_along(wall: str, xyz) -> float:
    return xyz[1] if wall in ("left", "right") else xyz[0]


def _hit_windows(ts, pos, ev, sg):
    """Fotogramas (índices relativos) donde el receptor puede golpear: (normales, voleas).

    Normal: tras el 1.er bote y antes del 2.º, ≥ 0,2 s después del último bote/pared, pelota en la
    mitad del receptor (|y−10| ≥ 0,5; x ∈ [0,3; 9,7]; z ∈ [0,3; 2,0]). Volea: antes del bote con
    |y−10| ∈ [1; 4] y z ∈ [0,5; 2,2]. En ambas: sin haber vuelto a cruzar y=10 y sin choque con pared
    por encima de su altura antes. Vacías si lo primero que pasa no es un bote.
    """
    empty = np.array([], int)
    if not ev or ev[0].kind != "bounce":
        return empty, empty
    s = (pos[:, 1] - 10.0) * sg
    pos_side = np.nonzero(s > 0)[0]
    if len(pos_side) == 0:
        return empty, empty
    kc = int(pos_side[0])
    back = np.nonzero(s[kc:] <= 0)[0]
    stop = kc + int(back[0]) if len(back) else len(ts)
    idx = np.arange(kc + 1, stop)
    if len(idx) == 0:
        return empty, empty
    bounces = [e for e in ev if e.kind == "bounce"]
    tb1 = bounces[0].t
    tb2 = bounces[1].t if len(bounces) > 1 else np.inf
    t_bad = np.inf
    for e in ev:
        if e.kind == "wall" and e.xyz[2] > wall_height(e.wall, _wall_along(e.wall, e.xyz)):
            t_bad = min(t_bad, e.t)
    tk = ts[idx]
    et = np.array([e.t for e in ev])
    cnt = np.searchsorted(et, tk, side="right")
    last = np.where(cnt > 0, et[np.maximum(cnt - 1, 0)], -np.inf)
    x, z, sk = pos[idx, 0], pos[idx, 2], s[idx]
    ok_t = tk < min(tb2, t_bad)
    reg = ok_t & (tk > tb1) & (tk - last >= 0.2) & (sk >= 0.5) & (x >= 0.3) & (x <= 9.7) & (z >= 0.3) & (z <= 2.0)
    vol = ok_t & (tk < tb1) & (sk >= 1.0) & (sk <= 4.0) & (z >= 0.5) & (z <= 2.2) & (x >= 0.3) & (x <= 9.7)
    return idx[reg], idx[vol]


def _formation(rng: np.random.Generator, team: str) -> np.ndarray:
    """Formación (2,2) de una pareja: los dos a la red (|y−10|=3) o al fondo (|y−10|=8)."""
    depth = 3.0 if rng.integers(2) == 0 else 8.0
    y = 10.0 - _sgn(team) * depth
    xs = rng.permutation([2.5, 7.5])
    return np.array([[xs[0], y], [xs[1], y]])


def _move(p0: np.ndarray, targets: np.ndarray, n: int, step: float) -> np.ndarray:
    """(n,4,2): cada jugador avanza en línea recta hacia su objetivo `step` m por fotograma como máximo."""
    d = targets - p0
    dist = np.hypot(d[:, 0], d[:, 1])
    u = d / np.maximum(dist, 1e-12)[:, None]
    s = np.minimum(np.arange(1, n + 1)[:, None] * step, dist[None, :])
    out = p0[None] + u[None] * s[:, :, None]
    return np.where((s >= dist[None, :])[:, :, None], targets[None], out)


def _regular_shot(rng, fps, p_h, hteam, pos_now):
    """Siguiente golpe regular: (j, índice del receptor, objetivo, ts, pos, ev, v) o None si no hay forma."""
    sg = _sgn(hteam)
    rteam = _other(hteam)
    rows = _ROWS[rteam]
    x0, x1, y0, y1 = _BOX[rteam]
    for _ in range(_MAX_TRIES):
        b = (rng.uniform(0.5, 9.5), 10.0 + sg * rng.uniform(1.0, 9.5))
        T = rng.uniform(0.4, 1.6)
        v = _shot_velocity(p_h, b, T)
        if v is None:
            continue
        cross = _net_cross(p_h, v, sg)
        if cross is None or cross[1] < NET_HEIGHT + 0.10:
            continue
        ts, pos, ev = simulate_ball(p_h, v, 4.0, fps)
        reg, vol = _hit_windows(ts, pos, ev, sg)
        use_vol = rng.random() < 0.25 and len(vol) > 0
        cand = vol if use_vol else reg
        if len(cand) == 0:
            continue
        bx, by = pos[cand, 0], pos[cand, 1]
        tx = np.clip(bx + np.where(bx < 5.0, 0.4, -0.4), x0, x1)
        ty = np.clip(by, y0, y1)
        pr = pos_now[list(rows)]
        dist = np.hypot(tx[None, :] - pr[:, 0:1], ty[None, :] - pr[:, 1:2])
        slack = V_RUN * cand[None, :] / fps - dist
        best = slack.max(axis=0)
        ok = np.nonzero(best >= 0)[0]
        if len(ok) == 0:
            continue
        i = int(ok[int(rng.integers(len(ok)))])
        who = rows[int(np.argmax(slack[:, i]))]
        return int(cand[i]), who, np.array([tx[i], ty[i]]), ts, pos, ev
    return None


def _virtual_target(rng, sg):
    x = rng.uniform(-3.0, 13.0)
    y = 10.0 + sg * rng.uniform(0.5, 14.0)
    if 0.0 <= x <= 10.0 and 0.0 <= y <= 20.0:
        return None
    return x, y


def _final_double(rng, fps, p_h, sg):
    b = (rng.uniform(0.5, 9.5), 10.0 + sg * rng.uniform(1.0, 9.5))
    T = rng.uniform(0.4, 1.6)
    v = _shot_velocity(p_h, b, T)
    if v is None:
        return None
    cross = _net_cross(p_h, v, sg)
    if cross is None or cross[1] < NET_HEIGHT + 0.10:
        return None
    _ts, pos, ev = simulate_ball(p_h, v, 5.0, fps)
    bounces = [e for e in ev if e.kind == "bounce"]
    if len(bounces) < 2 or ev[0].kind != "bounce":
        return None
    t2 = bounces[1].t
    if t2 > 3.0 or (bounces[1].xyz[1] - 10.0) * sg <= 0:
        return None
    for e in ev:
        if e.kind == "wall" and e.t < t2 and e.xyz[2] > wall_height(e.wall, _wall_along(e.wall, e.xyz)):
            return None
    kmax = int(np.floor(t2 * fps))
    s = (pos[: kmax + 1, 1] - 10.0) * sg
    side = np.nonzero(s > 0)[0]
    if len(side) == 0 or not (s[side[0]:] > 0).all():
        return None
    n_rel = int(np.floor((t2 + _TAIL) * fps + 1e-9)) + 1
    if _tail_crosses_net(pos[:n_rel]):
        return None
    t_last = (n_rel - 1) / fps
    pre = [e for e in ev if e.t <= t2]
    tail = [e for e in ev if t2 < e.t <= t_last]
    return {"ball": pos[:n_rel], "pre": pre, "tail": tail, "t_end": t2, "end_xyz": bounces[1].xyz,
            "winner_is_hitter": True}


def _final_net(rng, fps, p_h, sg):
    b = (rng.uniform(0.5, 9.5), 10.0 + sg * rng.uniform(1.0, 9.5))
    T = rng.uniform(0.4, 1.6)
    v = _shot_velocity(p_h, b, T)
    if v is None:
        return None
    cross = _net_cross(p_h, v, sg)
    if cross is None or not (0.30 <= cross[1] <= 0.80):
        return None
    t_net, z_net = cross
    n_rel = int(np.floor((t_net + _TAIL) * fps + 1e-9)) + 1
    ts = np.arange(n_rel) / fps
    ks = int(np.searchsorted(ts, t_net, side="left"))
    if ks < 1 or t_net < _MIN_NET_GAP:
        return None
    pre = p_h[None, :] + v[None, :] * ts[:ks, None]
    pre[:, 2] -= 0.5 * G * ts[:ks] ** 2
    x_n = float(p_h[0] + v[0] * t_net)
    vz_n = float(v[2] - G * t_net)
    a = ks / fps - t_net
    z1 = z_net + vz_n * a - 0.5 * G * a * a
    if z1 <= 0.01:
        return None
    p1 = np.array([x_n, 10.0 - sg * 0.05, z1])
    _ts2, pos2, ev2 = simulate_ball(p1, np.array([0.0, 0.0, vz_n - G * a]), (n_rel - ks) / fps, fps)
    t_last = (n_rel - 1) / fps
    tail = [e for e in (TrueEvent(ks / fps + e.t, e.kind, e.xyz, e.wall) for e in ev2) if e.t <= t_last]
    end_xyz = (x_n, 10.0, float(z_net))
    net_ev = TrueEvent(t_net, "net", end_xyz)
    return {"ball": np.vstack([pre, pos2]), "pre": [net_ev], "tail": tail, "t_end": t_net,
            "end_xyz": end_xyz, "winner_is_hitter": False}


def _final_virtual(rng, fps, p_h, sg, cause):
    tgt = _virtual_target(rng, sg)
    if tgt is None:
        return None
    T = rng.uniform(0.4, 1.6)
    v = _shot_velocity(p_h, tgt, T)
    if v is None:
        return None
    cross = _net_cross(p_h, v, sg)
    if cross is None or cross[1] < NET_HEIGHT + 0.10:
        return None
    tw, wall = np.inf, None
    if v[1] * sg > 0:
        tw, wall = (((20.0 if sg > 0 else 0.0) - p_h[1]) / v[1]), ("back_far" if sg > 0 else "back_near")
    if v[0] != 0:
        tx_ = ((10.0 if v[0] > 0 else 0.0) - p_h[0]) / v[0]
        if 0 < tx_ < tw:
            tw, wall = tx_, ("right" if v[0] > 0 else "left")
    if wall is None or not (0 < tw < T):
        return None
    pw = p_h + v * tw
    zw = float(p_h[2] + v[2] * tw - 0.5 * G * tw * tw)
    if (pw[1] - 10.0) * sg <= 0:
        return None
    wh = wall_height(wall, _wall_along(wall, pw))
    n_rel = int(np.floor((tw + _TAIL) * fps + 1e-9)) + 1
    t_last = (n_rel - 1) / fps
    end_xyz = (float(pw[0]), float(pw[1]), zw)
    if cause == "out":
        if zw <= wh + 0.10:
            return None
        tt = np.minimum(np.arange(n_rel) / fps, T)
        ball = p_h[None, :] + v[None, :] * tt[:, None]
        ball[:, 2] = np.maximum(p_h[2] + v[2] * tt - 0.5 * G * tt * tt, 0.0)
        return {"ball": ball, "pre": [TrueEvent(tw, "out", end_xyz, wall)], "tail": [], "t_end": tw,
                "end_xyz": end_xyz, "winner_is_hitter": False}
    if not (0.10 <= zw <= wh - 0.10):
        return None
    _ts, pos, ev = simulate_ball(p_h, v, 5.0, fps)
    if not ev or ev[0].kind != "wall" or ev[0].wall != wall or abs(ev[0].t - tw) > 1e-6:
        return None
    if _tail_crosses_net(pos[:n_rel]):
        return None
    tail = [e for e in ev[1:] if e.t <= t_last]
    return {"ball": pos[:n_rel], "pre": [ev[0]], "tail": tail, "t_end": float(ev[0].t),
            "end_xyz": ev[0].xyz, "winner_is_hitter": False}


def _final_shot(rng, fps, cause, p_h, hteam):
    """Golpe final según la causa: muestreo por rechazo; None si no hay forma en `_MAX_TRIES` intentos."""
    sg = _sgn(hteam)
    for _ in range(_MAX_TRIES):
        if cause == "double_bounce":
            r = _final_double(rng, fps, p_h, sg)
        elif cause == "net":
            r = _final_net(rng, fps, p_h, sg)
        else:
            r = _final_virtual(rng, fps, p_h, sg, cause)
        if r is not None:
            return r
    return None


def _initial_positions(rng, team):
    side = -_sgn(team)  # hacia el lado de la pareja que saca respecto a la red (T1: y<10)
    P = np.zeros((4, 2))
    rows = _ROWS[team]
    server = rows[int(rng.integers(2))]
    partner = rows[0] if server == rows[1] else rows[1]
    P[server] = (rng.uniform(1.0, 9.0), 10.0 + side * rng.uniform(8.0, 9.0))
    xs = rng.permutation([2.5, 7.5])
    P[partner] = (xs[0], 10.0 + side * 3.0)
    xr = rng.permutation([2.5, 7.5])
    for r, x in zip(_ROWS[_other(team)], xr):
        P[r] = (x, 10.0 - side * 8.0)
    return P, server


def _build(rng, fps, cause):
    """Un intento de rally; None si algún golpe no se pudo muestrear o la duración se sale de [2, 30] s."""
    n_hits = int(rng.integers(2, 13))
    hteam = "T1" if rng.random() < 0.5 else "T2"
    P0, hitter = _initial_positions(rng, hteam)
    step = V_RUN / fps
    p_h = np.array([P0[hitter, 0], P0[hitter, 1], rng.uniform(0.8, 1.2)])
    events = [RallyEvent(0.0, "hit", tuple(float(c) for c in p_h), player=_PLAYERS[hitter], team=hteam)]
    ball_chunks: list[np.ndarray] = []
    pl_chunks = [P0[None]]
    pos_now = P0
    k0 = 0
    for _ in range(1, n_hits):
        shot = _regular_shot(rng, fps, p_h, hteam, pos_now)
        if shot is None:
            return None
        j, who, tgt, ts, pos, ev = shot
        rteam = _other(hteam)
        ball_chunks.append(pos[:j])
        events += [_conv(e, k0 / fps) for e in ev if e.t < ts[j]]
        targets = np.zeros((4, 2))
        targets[list(_ROWS[hteam])] = _formation(rng, hteam)
        targets[list(_ROWS[rteam])] = _formation(rng, rteam)
        targets[who] = tgt
        chunk = _move(pos_now, targets, j, step)
        pl_chunks.append(chunk)
        pos_now = chunk[-1]
        k0 += j
        p_h = pos[j].copy()
        hitter, hteam = who, rteam
        events.append(RallyEvent(k0 / fps, "hit", tuple(float(c) for c in p_h), player=_PLAYERS[hitter],
                                 team=hteam))
    fin = _final_shot(rng, fps, cause, p_h, hteam)
    if fin is None:
        return None
    t0 = k0 / fps
    t_end = t0 + fin["t_end"]
    if not (2.0 <= t_end <= 30.0):
        return None
    winner = hteam if fin["winner_is_hitter"] else _other(hteam)
    events += [_conv(e, t0) for e in fin["pre"]]
    events.append(RallyEvent(t_end, "end", tuple(float(c) for c in fin["end_xyz"]), team=winner, cause=cause))
    events += [_conv(e, t0) for e in fin["tail"]]
    n_fin = len(fin["ball"])
    targets = np.zeros((4, 2))
    for team in ("T1", "T2"):
        targets[list(_ROWS[team])] = _formation(rng, team)
    pl_chunks.append(_move(pos_now, targets, n_fin - 1, step))
    ball = np.vstack([*ball_chunks, fin["ball"]])
    pl = np.concatenate(pl_chunks)
    return ball, pl, events, winner, t_end


def _rally_frames(cam, seed, t, players_xy, ball_xyz, noise_px, drop, keypoints, arms=None):
    """Detecciones simuladas con el flujo [seed, 1]; `ball = None` si sale de la imagen o queda detrás."""
    frames = make_frames(cam, t, players_xy, ball_xyz, rng=np.random.default_rng([seed, 1]),
                         ball_noise_px=noise_px, ball_drop_rate=drop, keypoints=keypoints, arms=arms)
    behind = ((ball_xyz - cam.C) @ cam.R.T)[:, 2] <= 0
    for fd, bh in zip(frames, behind):
        b = fd.ball
        if b is not None and (bh or not (0 <= b.u < cam.width and 0 <= b.v < cam.height)):
            fd.ball = None
    return frames


def simulate_rally(seed: int, fps: float = 30.0, cam: Camera | None = None, noise_px: float = 1.0,
                   drop: float = 0.0, detections: bool = True, keypoints: bool = False,
                   arms: dict[str, Sequence[ArmPose | None]] | None = None) -> Rally:
    """Un rally completo por semilla: 4 jugadores, pelota con golpes alternos, botes, paredes y fin de punto.

    La verdad (plan, física, jugadores) sale de `default_rng([seed, 0])` y no depende de `noise_px`,
    `drop` ni `detections`; las detecciones, de `default_rng([seed, 1])`. La causa de fin se sortea
    una vez; el número de golpes y el saque se vuelven a sortear en cada reinicio (hasta 20) si un
    golpe no se puede muestrear o la duración no cae en [2, 30] s; si aun así falla, `RuntimeError`.
    El saque se simplifica: es el primer golpe en t = 0 (sin cuadro de saque ni bote previo).

    Limitaciones: los compañeros de una pareja se sortean la formación (x ∈ {2,5; 7,5}) en cada golpe, así
    que se cruzan y se solapan (incluso a 0 m) y cambian de 0 a 7,5 m/s en un fotograma; NO sirve para
    evaluar la identidad P1-P4 del tracking de jugadores. Tampoco hay globos/remates dirigidos, efecto,
    rozamiento ni oclusión de la red. La pelota tampoco queda tapada por el jugador al golpear. Los golpes
    caen siempre en un fotograma exacto (t = k/fps) mientras botes y paredes caen entre fotogramas: eso
    favorece el recall y el error temporal de golpes frente a botes/paredes al evaluar un detector.
    """
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps debe ser > 0, no {fps!r}")
    if arms is not None and not (keypoints and detections):
        raise ValueError("arms exige keypoints=True y detections=True")
    cam = cam or Camera.default()
    rng = np.random.default_rng([int(seed), 0])
    cause = END_CAUSES[int(rng.integers(len(END_CAUSES)))]
    built = None
    for _ in range(_MAX_RESTARTS):
        built = _build(rng, fps, cause)
        if built is not None:
            break
    if built is None:
        raise RuntimeError(f"simulate_rally: no se pudo generar el rally de la semilla {seed} "
                           f"({cause}) en {_MAX_RESTARTS} reinicios")
    ball, pl, events, winner, t_end = built
    t = np.arange(len(ball)) / fps
    players_xy = {name: np.ascontiguousarray(pl[:, i, :]) for i, name in enumerate(_PLAYERS)}
    frames = (_rally_frames(cam, int(seed), t, players_xy, ball, noise_px, drop, keypoints, arms)
              if detections else None)
    return Rally(seed=int(seed), fps=float(fps), cam=cam, t=t, ball_xyz=ball, players_xy=players_xy,
                 events=events, end_cause=cause, winner=winner, t_end=float(t_end), frames=frames)


# ---------------------------------------------------------------------------------------------
# Saques (T-263): un saque por semilla con la posición verdadera del primer bote respecto al cuadro de saque.
#
# `simulate_rally` no genera saques al cuadro (su primer golpe es en t = 0 sin bote previo), así que el saque
# tiene su propio generador. No toca ninguna función de rally ni `_rally_frames` ni `SIM_VERSION`. Flujos de
# RNG propios: verdad `[seed, 2]` y detecciones `[seed, 3]` (los de rally son `[seed, 0]` y `[seed, 1]`).
# El orden de consumo de la RNG de verdad es parte del escenario:
#   1) mitad del sacador (integers(2): 0 cercana, 1 lejana); 2) lado (integers(2): 0 left, 1 right);
#   3) profundidad d ~ U(0,5; 2,6) m desde su fondo; 4) x del sacador (U(1; 4,5) o U(5,5; 9));
#   5) categoría del bote, UNA sola vez (random()); luego, por objetivo (hasta 200): los sorteos del objetivo
#   de la categoría (`_serve_target`) y, por intento de golpe (hasta 50): h ~ U(1,3; 1,7), índice del
#   fotograma de golpe (integers) y rapidez horizontal media s ~ U(8; 22).
# ---------------------------------------------------------------------------------------------

SERVE_KINDS = ("net", "near_line", "clear_out", "clear_in")
_SERVE_KIND_CUM = (0.05, 0.50, 0.75, 1.0)  # 5 % net, 45 % near_line, 25 % clear_out, 25 % clear_in
_SERVE_DROP_S = 2.0  # s de simulación de la suelta (bote previo y subida)
_SERVE_HIT_Z = (0.50, 0.95)  # m: altura del golpe (≤ cintura, reglamento FIP)
_SERVE_NET_CLEAR = 0.05  # m de margen sobre `NET_HEIGHT` en el paso de red
_SERVE_TRIES = 50  # golpes por objetivo
_SERVE_TARGETS = 200  # objetivos por saque
_SERVE_TAIL_S = 0.5  # s de pelota tras el bote (sin resto del receptor)


@dataclass
class Serve:
    """Un saque simulado con su verdad terreno. `frames` es None si no se pidieron detecciones.

    Verdad: `server_xy` (sacador, m), `box` (cuadro diagonal del receptor), el bote previo del sacador, el golpe
    (`t_hit`, `hit_xyz`) y el primer bote tras el golpe (`t_bounce`, `bounce_xy`). `call` es «in» / «out» respecto
    a las líneas geométricas de `court.py` (ancho 0; el ancho real de 5 cm, que cuenta como dentro, queda fuera:
    sesgo hacia «out» de hasta 5 cm) o «net» (el saque bota en la mitad del sacador sin pasar la red). `line` y
    `signed_distance_m` son la línea decisiva (`service` / `center`, empate → `service`) y su distancia firmada
    (positiva dentro); None en `net`. Con `drag_k` la `kind` es nominal (sólo para el escenario de estrés).
    """

    seed: int
    fps: float
    cam: Camera
    t: np.ndarray
    ball_xyz: np.ndarray
    server_half: str  # "near" | "far"
    server_side: str  # "left" (x < 5) | "right"
    server_xy: tuple[float, float]
    box: ServiceBox
    kind: str  # SERVE_KINDS
    t_drop_bounce: float
    drop_bounce_xy: tuple[float, float]
    t_hit: float
    hit_xyz: tuple[float, float, float]
    t_bounce: float
    bounce_xy: tuple[float, float]
    call: str  # "in" | "out" | "net"
    line: str | None
    signed_distance_m: float | None
    frames: list[FrameDetections] | None = None


def _serve_target(rng, kind: str, box: ServiceBox, server_half: str) -> tuple[float, float]:
    """Bote objetivo (x, y) de la categoría `kind`. `server_half` sólo se usa en `net`."""
    far = box.half == "far"
    inward_x = 1.0 if box.x0 == COURT_WIDTH / 2 else -1.0  # sentido de x hacia dentro desde la central
    # y permitida para un bote junto a la central: entre red + 1,5 m y línea de saque − 0,3 m
    y_lo, y_hi = (NET_Y + 1.5, box.y1 - 0.3) if far else (box.y0 + 0.3, NET_Y - 1.5)

    def on_service(u: float) -> tuple[float, float]:  # u > 0: dentro
        return float(rng.uniform(box.x0 + 0.3, box.x1 - 0.3)), (box.y1 - u if far else box.y0 + u)

    def on_center(u: float) -> tuple[float, float]:
        return COURT_WIDTH / 2 + inward_x * u, float(rng.uniform(y_lo, y_hi))

    if kind == "net":
        sg = 1.0 if server_half == "near" else -1.0
        return float(rng.uniform(0.5, 9.5)), NET_Y - sg * float(rng.uniform(0.5, 3.0))
    if kind == "near_line":
        on_serv = rng.integers(2) == 0
        u = float(rng.uniform(-0.20, 0.20))
        return on_service(u) if on_serv else on_center(u)
    if kind == "clear_out":
        on_serv = rng.integers(2) == 0
        u = -float(rng.uniform(0.2, 2.0))
        return on_service(u) if on_serv else on_center(u)
    # clear_in: dentro a ≥ 0,2 m de las dos líneas y ≥ 1,5 m de la red
    y_in = (NET_Y + 1.5, box.y1 - 0.2) if far else (box.y0 + 0.2, NET_Y - 1.5)
    return float(rng.uniform(box.x0 + 0.2, box.x1 - 0.2)), float(rng.uniform(*y_in))


def _serve_frames(cam, seed, t, ball_xyz, noise_px, drop):
    """Detecciones simuladas del saque con el flujo [seed, 3]; `ball = None` si sale de la imagen o queda detrás."""
    frames = make_frames(cam, t, None, ball_xyz, rng=np.random.default_rng([seed, 3]),
                         ball_noise_px=noise_px, ball_drop_rate=drop)
    behind = ((ball_xyz - cam.C) @ cam.R.T)[:, 2] <= 0
    for fd, bh in zip(frames, behind):
        b = fd.ball
        if b is not None and (bh or not (0 <= b.u < cam.width and 0 <= b.v < cam.height)):
            fd.ball = None
    return frames


def simulate_serve(seed: int, fps: float = 30.0, cam: Camera | None = None, noise_px: float = 1.0,
                   drop: float = 0.0, detections: bool = True, drag_k: float | None = None) -> Serve:
    """Un saque por semilla: el sacador suelta la pelota detrás de su línea de saque, bota en su campo, la golpea a
    la altura de la cintura y el primer bote cae en el campo rival (cuadro diagonal o fuera de él) o, en el 5 % de
    «net», en el suyo sin pasar la red.

    La verdad sale de `default_rng([seed, 2])` y no depende de `noise_px`, `drop` ni `detections`; las
    detecciones, de `default_rng([seed, 3])`. Categoría del bote (una sola vez): `net` 5 %, `near_line` 45 %
    (a ≤ 0,20 m de la línea de saque o de la central), `clear_out` 25 %, `clear_in` 25 %. Sin arrastre el primer
    contacto tras el golpe es el bote objetivo a 1e-9; con `drag_k` la verdad es el bote real de `simulate_ball`.
    No se modela la red (un saque que la toca) ni el resto del receptor; el golpe cae en un fotograma exacto.
    Si no se logra un objetivo en 200 intentos de 50 golpes, `RuntimeError`.
    """
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps debe ser > 0, no {fps!r}")
    cam = cam or Camera.default()
    rng = np.random.default_rng([int(seed), 2])
    near = rng.integers(2) == 0
    server_half = "near" if near else "far"
    left = rng.integers(2) == 0
    sg = 1.0 if near else -1.0  # +1: el receptor está en y > 10
    d = float(rng.uniform(0.5, 2.6))
    x_s = float(rng.uniform(1.0, 4.5) if left else rng.uniform(5.5, 9.0))
    y_s = d if near else COURT_LENGTH - d
    server_xy = (x_s, y_s)
    box = ServiceBox.for_server(server_xy)
    u_kind = float(rng.random())
    kind = SERVE_KINDS[next(i for i, c in enumerate(_SERVE_KIND_CUM) if u_kind < c)]
    drop_xy = (x_s + 0.3, y_s + sg * 0.3)

    built = None
    for _ in range(_SERVE_TARGETS):
        b = _serve_target(rng, kind, box, server_half)
        for _ in range(_SERVE_TRIES):
            h = float(rng.uniform(1.3, 1.7))
            ts0, pos0, ev0 = simulate_ball((*drop_xy, h), (0.0, 0.0, 0.0), _SERVE_DROP_S, fps, drag_k=drag_k)
            bounces0 = [e for e in ev0 if e.kind == "bounce"]
            if not bounces0:
                continue
            cand = np.nonzero((ts0 > bounces0[0].t) & (pos0[:, 2] >= _SERVE_HIT_Z[0])
                              & (pos0[:, 2] <= _SERVE_HIT_Z[1]))[0]
            if not len(cand):
                continue
            k = int(cand[int(rng.integers(len(cand)))])
            s = float(rng.uniform(8.0, 22.0))
            p_h = pos0[k]
            D = float(np.hypot(b[0] - p_h[0], b[1] - p_h[1]))
            v = _shot_velocity(p_h, b, D / s)
            if v is None:
                continue
            if kind != "net":
                nc = _net_cross(p_h, v, sg)
                if nc is None or nc[1] < NET_HEIGHT + _SERVE_NET_CLEAR:
                    continue
            built = (ts0, pos0, bounces0[0], k, p_h, v, D / s)
            break
        if built is not None:
            break
    if built is None:
        raise RuntimeError(f"simulate_serve: no se pudo generar el saque de la semilla {seed} ({kind})")
    _, pos0, bounce0, k, p_h, v, T = built
    _, pos1, ev1 = simulate_ball(p_h, v, T + _SERVE_TAIL_S, fps, drag_k=drag_k)
    if kind == "net":  # la red no se modela: se corta en el primer fotograma que cruza y = 10
        crossed = np.nonzero((pos1[:, 1] - NET_Y) * sg > 0)[0]
        if len(crossed):
            pos1 = pos1[: crossed[0] + 1]
    ball = np.vstack([pos0[:k], pos1])
    t = np.arange(len(ball)) / fps
    first = next(e for e in ev1 if e.kind == "bounce")
    t_hit = k / fps
    bxy = (float(first.xyz[0]), float(first.xyz[1]))
    if side_of(bxy[1]) == server_half:  # bota en su propia mitad: no pasa la red
        call, line, sd = "net", None, None
    else:
        ds, dc = box.distances(bxy)
        line, sd = ("service", ds) if ds <= dc else ("center", dc)
        call = "in" if ds >= 0 and dc >= 0 else "out"
    frames = _serve_frames(cam, int(seed), t, ball, noise_px, drop) if detections else None
    return Serve(seed=int(seed), fps=float(fps), cam=cam, t=t, ball_xyz=ball, server_half=server_half,
                 server_side="left" if left else "right", server_xy=server_xy, box=box, kind=kind,
                 t_drop_bounce=float(bounce0.t), drop_bounce_xy=(float(bounce0.xyz[0]), float(bounce0.xyz[1])),
                 t_hit=float(t_hit), hit_xyz=tuple(float(c) for c in p_h), t_bounce=float(t_hit + first.t),
                 bounce_xy=bxy, call=call, line=line, signed_distance_m=None if sd is None else float(sd),
                 frames=frames)
