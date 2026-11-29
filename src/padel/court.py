"""Geometría de la pista de pádel y calibración cámara→pista (homografía del suelo).

Pista reglamentaria: 20 m x 10 m, red en el centro, líneas de saque a 6,95 m de la red.
Con una sola cámara fija, la homografía sólo es exacta para puntos en el SUELO
(pies de los jugadores, botes de la pelota). Una pelota en el aire NO se puede
proyectar directamente: ver tracking/ball.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COURT_WIDTH = 10.0
COURT_LENGTH = 20.0
NET_Y = 10.0
SERVICE_LINE_DIST = 6.95  # desde la red
SERVICE_Y_NEAR = NET_Y - SERVICE_LINE_DIST  # 3.05
SERVICE_Y_FAR = NET_Y + SERVICE_LINE_DIST  # 16.95

# Puntos de referencia con nombre, útiles para calibrar clicando en la imagen.
REFERENCE_POINTS: dict[str, tuple[float, float]] = {
    "near_left": (0.0, 0.0),
    "near_right": (COURT_WIDTH, 0.0),
    "far_left": (0.0, COURT_LENGTH),
    "far_right": (COURT_WIDTH, COURT_LENGTH),
    "net_left": (0.0, NET_Y),
    "net_right": (COURT_WIDTH, NET_Y),
    "service_near_left": (0.0, SERVICE_Y_NEAR),
    "service_near_center": (COURT_WIDTH / 2, SERVICE_Y_NEAR),
    "service_near_right": (COURT_WIDTH, SERVICE_Y_NEAR),
    "service_far_left": (0.0, SERVICE_Y_FAR),
    "service_far_center": (COURT_WIDTH / 2, SERVICE_Y_FAR),
    "service_far_right": (COURT_WIDTH, SERVICE_Y_FAR),
}

# Zonas por distancia a la red (en cada mitad).
NET_ZONE_MAX = 4.0  # 0–4 m de la red: zona de volea / ataque
TRANSITION_MAX = 7.0  # 4–7 m: transición; >7 m: fondo / defensa
ZONES = ("net", "transition", "defense")


def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = pts.mean(axis=0)
    scale = np.sqrt(2) / max(np.mean(np.linalg.norm(pts - mean, axis=1)), 1e-12)
    T = np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph[:, :2], T


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homografía H (3x3) con dst ~ H @ src por DLT normalizado. Necesita >= 4 puntos."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if len(src) < 4 or src.shape != dst.shape:
        raise ValueError("Se necesitan al menos 4 pares de puntos con la misma forma")
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, sv, vt = np.linalg.svd(np.asarray(rows))
    # Configuración degenerada (p. ej. 3 de 4 puntos colineales): el núcleo del DLT tiene
    # dimensión > 1 y la solución no es única → el penúltimo valor singular es ~0.
    if sv[-2] / sv[0] < 1e-8:
        raise ValueError("Puntos degenerados: no puede haber 3 colineales entre 4")
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


@dataclass
class CourtCalibration:
    """Relación imagen↔pista para una cámara fija concreta."""

    H_img2court: np.ndarray
    reprojection_error_m: float = 0.0
    image_size: tuple[int, int] | None = None  # (ancho, alto) en píxeles; necesario para `camera`

    @property
    def H_court2img(self) -> np.ndarray:
        return np.linalg.inv(self.H_img2court)

    @property
    def camera(self):
        """Cámara completa recuperada de la homografía (requiere `image_size`). Ver padel.camera."""
        if self.image_size is None:
            raise ValueError("La calibración no tiene image_size: no se puede recuperar la cámara")
        from padel.camera import CameraModel

        return CameraModel.from_homography(self.H_court2img, self.image_size)

    @classmethod
    def from_points(
        cls,
        image_points: dict[str, tuple[float, float]],
        image_size: tuple[int, int] | None = None,
    ) -> CourtCalibration:
        names = [n for n in image_points if n in REFERENCE_POINTS]
        unknown = set(image_points) - set(REFERENCE_POINTS)
        if unknown:
            raise ValueError(f"Puntos de referencia desconocidos: {sorted(unknown)}")
        img = np.array([image_points[n] for n in names], dtype=float)
        court = np.array([REFERENCE_POINTS[n] for n in names], dtype=float)
        H = fit_homography(img, court)
        # error MÁXIMO en metros sobre los puntos usados (con 4 puntos siempre es ~0:
        # sólo informa cuando hay puntos redundantes)
        err = float(np.max(np.linalg.norm(apply_homography(H, img) - court, axis=1)))
        return cls(
            H_img2court=H,
            reprojection_error_m=err,
            image_size=tuple(image_size) if image_size else None,
        )

    @classmethod
    def load(cls, path: str | Path) -> CourtCalibration:
        data = json.loads(Path(path).read_text())
        size = tuple(data["image_size"]) if data.get("image_size") else None
        if "H_img2court" in data:
            return cls(np.array(data["H_img2court"]), data.get("reprojection_error_m", 0.0), size)
        return cls.from_points({k: tuple(v) for k, v in data["image_points"].items()}, size)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "H_img2court": self.H_img2court.tolist(),
                    "reprojection_error_m": self.reprojection_error_m,
                    "image_size": list(self.image_size) if self.image_size else None,
                },
                indent=2,
            )
        )

    def to_court(self, uv) -> np.ndarray:
        return apply_homography(self.H_img2court, uv)

    def to_image(self, xy) -> np.ndarray:
        return apply_homography(self.H_court2img, xy)


def in_court(xy, margin: float = 0.0) -> bool:
    x, y = float(xy[0]), float(xy[1])
    return -margin <= x <= COURT_WIDTH + margin and -margin <= y <= COURT_LENGTH + margin


def _check_finite(y: float) -> None:
    if not np.isfinite(y):
        raise ValueError("Coordenada no finita (NaN/inf): filtra las posiciones sin observar")


def side_of(y: float) -> str:
    """Mitad de la pista: 'near' (cercana a la cámara, y<10) o 'far' (y>=10)."""
    _check_finite(y)
    return "near" if y < NET_Y else "far"


def zone_of(y: float) -> str:
    """Zona por distancia a la red: 'net' (<=4 m), 'transition' (<=7 m) o 'defense'."""
    _check_finite(y)
    d = abs(y - NET_Y)
    if d <= NET_ZONE_MAX:
        return "net"
    if d <= TRANSITION_MAX:
        return "transition"
    return "defense"


def wall_distance(xy) -> tuple[str, float]:
    """Pared más cercana ('left','right','back_near','back_far') y distancia en metros.

    Distancia negativa = fuera de la pista. En empate (esquinas) gana el primer nombre en
    el orden left, right, back_near, back_far.
    """
    x, y = float(xy[0]), float(xy[1])
    _check_finite(x)
    _check_finite(y)
    cands = {
        "left": x,
        "right": COURT_WIDTH - x,
        "back_near": y,
        "back_far": COURT_LENGTH - y,
    }
    name = min(cands, key=cands.get)
    return name, cands[name]
