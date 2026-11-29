"""Modelo de cámara recuperado de la homografía del suelo y punto de apoyo de los jugadores (T-006).

Con una sola cámara fija y la homografía suelo→imagen se puede recuperar la cámara completa
(focal, orientación y posición) si se asume píxel cuadrado, sin sesgo y punto principal en el
centro de la imagen. Eso permite:

* retroproyectar un píxel a cualquier plano horizontal z = h (no sólo al suelo);
* conocer el punto de fuga de las verticales (eje del cuerpo de un jugador);
* conocer la posición de la cámara sobre el suelo.

Por qué importa: la base-centro del bbox NO es el pie. Fuera del eje de la cámara el cuerpo se
ve inclinado, y el borde inferior del bbox corresponde al punto del pie más cercano a la cámara.
Ver T-006 en docs/ROADMAP.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Valores por defecto (metros). Ajustables por quien llama; documentados en T-006.
ANKLE_HEIGHT = 0.08  # altura media del tobillo (keypoints COCO 15/16) sobre el suelo
BODY_RADIUS = 0.20  # semiancho del apoyo: distancia del borde visible del pie al centro
L_ANKLE, R_ANKLE = 15, 16
MIN_KP_CONF = 0.5


@dataclass
class CameraModel:
    K: np.ndarray  # intrínsecos 3x3
    R: np.ndarray  # rotación mundo→cámara (filas: ejes de cámara en coordenadas de pista)
    C: np.ndarray  # centro óptico en coordenadas de pista (x, y, z)

    # ------------------------------------------------------------------ construcción
    @classmethod
    def from_homography(cls, H_court2img: np.ndarray, image_size: tuple[int, int]) -> CameraModel:
        """Recupera K, R y C de la homografía suelo→imagen.

        Supuestos: píxel cuadrado, sin sesgo y punto principal en el centro de `image_size`.
        La focal se estima por mínimos cuadrados con las dos restricciones de la homografía
        (r1 ⟂ r2 y |r1| = |r2|). Usar sólo r1 ⟂ r2 es degenerado cuando la cámara está
        centrada y sin giro respecto a la pista.
        """
        w, h = image_size
        cx, cy = w / 2.0, h / 2.0
        T = np.array([[1.0, 0, -cx], [0, 1.0, -cy], [0, 0, 1.0]])
        Hp = T @ np.asarray(H_court2img, float)
        Hp = Hp / np.linalg.norm(Hp)
        h1, h2 = Hp[:, 0], Hp[:, 1]
        a = np.array(
            [h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2]
        )
        b = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
        denom = float(a @ a)
        inv_f2 = -(a @ b) / denom if denom > 1e-18 else float("nan")
        if not np.isfinite(inv_f2) or inv_f2 <= 0:
            raise ValueError(
                "No se puede estimar la focal: homografía degenerada o imagen mal indicada"
            )
        f = 1.0 / np.sqrt(inv_f2)
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        Ki = np.linalg.inv(K)
        r1, r2, t = Ki @ H_court2img[:, 0], Ki @ H_court2img[:, 1], Ki @ H_court2img[:, 2]
        scale = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
        # La homografía tiene ambigüedad de signo. La solución física es la que deja la cámara
        # POR ENCIMA del suelo (C_z > 0). No se usa "el origen delante de la cámara": falla si la
        # cámara está sobre la pista y la esquina (0, 0) queda detrás.
        best = None
        for s in (scale, -scale):
            a1, a2, tt = r1 * s, r2 * s, t * s
            M = np.column_stack([a1, a2, np.cross(a1, a2)])
            U, _, Vt = np.linalg.svd(M)
            R = U @ Vt  # mundo→cámara, ortonormalizada
            C = -R.T @ tt
            if best is None or C[2] > best[1][2]:
                best = (R, C)
        R, C = best
        if C[2] <= 0:
            raise ValueError("Cámara reconstruida por debajo del suelo: calibración inválida")
        return cls(K=K, R=R, C=C)

    # ------------------------------------------------------------------ geometría
    def project(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        pc = (X - self.C) @ self.R.T
        uv = pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def ray_to_plane(self, uv, z: float = 0.0) -> np.ndarray:
        """Punto (x, y) donde el rayo del píxel `uv` corta el plano horizontal de altura `z`."""
        d = self.R.T @ np.linalg.solve(self.K, np.array([uv[0], uv[1], 1.0]))
        if abs(d[2]) < 1e-12:
            raise ValueError("Rayo paralelo al plano")
        lam = (z - self.C[2]) / d[2]
        return (self.C + lam * d)[:2]

    @property
    def vertical_vp(self) -> np.ndarray:
        """Punto de fuga de las verticales, en coordenadas homogéneas de imagen."""
        return self.K @ self.R @ np.array([0.0, 0.0, 1.0])

    @property
    def ground_position(self) -> np.ndarray:
        return self.C[:2].copy()

    # ------------------------------------------------------------------ punto de apoyo
    def foot_to_court(
        self,
        bbox,
        keypoints=None,
        ankle_height: float = ANKLE_HEIGHT,
        body_radius: float = BODY_RADIUS,
    ) -> np.ndarray:
        """Posición del jugador en la pista (x, y) a partir de su bbox y, si hay, sus keypoints.

        1. Con tobillos fiables: retroproyecta cada tobillo al plano z = ankle_height y promedia.
        2. Sin ellos: el eje del cuerpo es la recta que une el punto de fuga vertical con el
           centro del bbox; su corte con el borde inferior del bbox es el punto del apoyo más
           cercano a la cámara. El centro es el corte de la recta cámara→ese punto con la
           tangente al apoyo desplazada `body_radius`.

        Supuestos (por defecto): tobillo a 0,08 m, radio de apoyo 0,20 m, punto principal en el
        centro de la imagen. Sensibilidad medida en tests/test_camera.py; calibrarlos con datos
        reales es T-007/T-008.
        """
        if keypoints is not None and len(keypoints) > R_ANKLE:
            ankles = [
                keypoints[i][:2]
                for i in (L_ANKLE, R_ANKLE)
                if len(keypoints[i]) >= 3 and keypoints[i][2] >= MIN_KP_CONF  # sin conf → 0
            ]
            if ankles:
                pts = [self.ray_to_plane(uv, ankle_height) for uv in ankles]
                return np.mean(pts, axis=0)
        x1, y1, x2, y2 = bbox
        center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, 1.0])
        axis = np.cross(self.vertical_vp, center)
        bottom = np.cross(axis, np.array([0.0, 1.0, -y2]))
        if abs(bottom[2]) < 1e-12:  # eje horizontal (imposible con una cámara elevada)
            u = center[0]
        else:
            u = bottom[0] / bottom[2]
        near = self.ray_to_plane((u, y2), 0.0)
        # El centro del apoyo cumple dos condiciones en el suelo:
        #  (1) está en la recta que une la cámara (proyectada) con `near`: es la traza en el suelo
        #      del plano vertical que contiene a la cámara y al eje del cuerpo;
        #  (2) está a `body_radius` de la recta tangente que corresponde al borde inferior del
        #      bbox (v = y2), del lado contrario a la cámara.
        a = self.ray_to_plane((u - 50.0, y2), 0.0)
        b = self.ray_to_plane((u + 50.0, y2), 0.0)
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-tangent[1], tangent[0]])
        ray = near - self.ground_position
        if normal @ ray < 0:
            normal = -normal
        ray = ray / np.linalg.norm(ray)
        cos = float(normal @ ray)
        # Con el rayo casi paralelo a la tangente el desplazamiento body_radius/cos se dispara:
        # se acota a 2·body_radius (geometría degenerada, p.ej. jugador justo bajo la cámara).
        step = body_radius / cos if cos > 0.5 else 2.0 * body_radius
        return near + step * ray
