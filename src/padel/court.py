"""Geometría de la pista de pádel y calibración cámara→pista (homografía del suelo).

Pista reglamentaria: 20 m x 10 m, red en el centro, líneas de saque a 6,95 m de la red.
Con una sola cámara fija, la homografía sólo es exacta para puntos en el SUELO
(pies de los jugadores, botes de la pelota). Una pelota en el aire NO se puede
proyectar directamente: ver tracking/ball.py.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

G = 9.81  # m/s², gravedad


def ball_drag_k(cd: float = 0.55, mass: float = 0.057, diameter: float = 0.065, rho: float = 1.2) -> float:
    """Coeficiente k (m⁻¹) del arrastre cuadrático del aire: a = −k·|v|·v, con k = ρ·Cd·A / (2m).

    Valores por defecto de una pelota de pádel (Cd 0,55, 57 g, 6,5 cm) en aire a 1,2 kg/m³: k ≈ 0,0192 m⁻¹
    (decelera 1,9 / 7,7 / 17,3 m/s² a 10 / 20 / 30 m/s). Constante conocida compartida por el simulador y por el
    modelo de arcos opcional de `ball_events` (T-027, ADR-028), como la gravedad."""
    return rho * cd * math.pi * (diameter / 2.0) ** 2 / (2.0 * mass)


BALL_DRAG_K = ball_drag_k()  # m⁻¹
# T-039: el mocap Xsens de PadelVic (1 jugador, 28 tomas, 72,0 min; mediana con IC95 por bloques de 30 s, 144 bloques)
# da el CENTRO ARTICULAR del tobillo a 0,1456 m del suelo en todos los fotogramas (IC95 0,1442–0,1469) y a 0,1254 m en
# apoyo con el suelo principal (p1 del mínimo del pie); con un suelo alternativo (pie plano, fotogramas casi quietos)
# da 0,1229 m (IC95 0,1215–0,1241) y 0,1031 m en apoyo: los IC95 son disjuntos y NO recogen el sesgo del suelo (~0,023 m)
# ni la variación entre sujetos (un solo jugador). No es el keypoint COCO 15/16 del detector (maléolo), así que la
# constante NO cambia aquí (decide una tarea aparte: docs/progress/T-039.md). Derivado de PadelVic, «research only»
# (docs/research/LICENSE_AUDIT.md): antes del SaaS, consultar a PadelVic o recalibrar con datos propios
# (LicenseRef-padel-own).
ANKLE_HEIGHT = 0.08  # m: altura típica del tobillo (keypoints COCO 15/16) sobre el suelo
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

# Puntos de altura conocida, opcionales, para ajustar el punto principal y la focal (T-047, ADR-040): (x, y, z) en m.
# Este orden es también el del sorteo de clics de los escenarios. Las alturas y la posición de los escalones son las
# del simulador (`sim.wall_height`) y los 0,92 m de los postes son un supuesto: NO están verificadas contra el
# reglamento, que aquí no se cita como fuente. Son nominales: en una pista real hay que comprobarlas.
HEIGHT_POINTS: dict[str, tuple[float, float, float]] = {
    "back_near_left_top": (0.0, 0.0, 4.0),
    "back_near_right_top": (COURT_WIDTH, 0.0, 4.0),
    "back_far_left_top": (0.0, COURT_LENGTH, 4.0),
    "back_far_right_top": (COURT_WIDTH, COURT_LENGTH, 4.0),
    "step_near_left_low": (0.0, 2.0, 3.0),
    "step_near_left_high": (0.0, 2.0, 4.0),
    "step_near_right_low": (COURT_WIDTH, 2.0, 3.0),
    "step_near_right_high": (COURT_WIDTH, 2.0, 4.0),
    "step_far_left_low": (0.0, 18.0, 3.0),
    "step_far_left_high": (0.0, 18.0, 4.0),
    "step_far_right_low": (COURT_WIDTH, 18.0, 3.0),
    "step_far_right_high": (COURT_WIDTH, 18.0, 4.0),
    "net_post_left_top": (0.0, NET_Y, 0.92),
    "net_post_right_top": (COURT_WIDTH, NET_Y, 0.92),
}

# Líneas pintadas de la pista (segmentos en coordenadas de pista, m): perímetro, red, líneas de saque y
# línea central de saque. Sirven para dibujar la imagen de control de la calibración.
COURT_LINES: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    ((0.0, 0.0), (COURT_WIDTH, 0.0)),  # fondo cercano
    ((COURT_WIDTH, 0.0), (COURT_WIDTH, COURT_LENGTH)),  # lateral derecho
    ((COURT_WIDTH, COURT_LENGTH), (0.0, COURT_LENGTH)),  # fondo lejano
    ((0.0, COURT_LENGTH), (0.0, 0.0)),  # lateral izquierdo
    ((0.0, NET_Y), (COURT_WIDTH, NET_Y)),  # red
    ((0.0, SERVICE_Y_NEAR), (COURT_WIDTH, SERVICE_Y_NEAR)),  # saque cercana
    ((0.0, SERVICE_Y_FAR), (COURT_WIDTH, SERVICE_Y_FAR)),  # saque lejana
    ((COURT_WIDTH / 2, SERVICE_Y_NEAR), (COURT_WIDTH / 2, SERVICE_Y_FAR)),  # línea central de saque
)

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


DEGENERATE_RATIO = 1e-6  # valores singulares del sistema DLT por debajo de esto (relativo) = nulos
WARN_GROUND_ERROR_M = 0.10  # aviso si 1 px de error en los clics da más que esto en el suelo
WARN_REPROJECTION_M = 0.15  # aviso si los propios clics no encajan (clic repetido o cruzado)


def has_general_position_subset(court_pts: np.ndarray, tol: float = 1e-9) -> bool:
    """¿Hay 4 puntos sin 3 alineados? (condición para que la homografía quede determinada).
    Se comprueba sobre las coordenadas EXACTAS de pista, así que el ruido de los clics no la engaña."""
    pts = np.asarray(court_pts, float)

    def collinear(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < tol

    for quad in combinations(range(len(pts)), 4):
        if not any(collinear(*pts[list(tri)]) for tri in combinations(quad, 3)):
            return True
    return False


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homografía H (3x3) con dst ~ H @ src por DLT normalizado. Necesita ≥ 4 puntos en
    posición general (no 3 alineados en cualquier subconjunto de 4): si no, hay infinitas
    soluciones (el núcleo del sistema DLT tiene dimensión > 1) y se lanza ValueError."""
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
    # H tiene 8 grados de libertad: el sistema debe tener rango 8 (con 4 puntos sólo hay 8 filas
    # y el valor singular nulo es implícito: no basta con mirar el penúltimo)
    if int((sv > DEGENERATE_RATIO * sv[0]).sum()) < 8:
        raise ValueError(
            "Puntos de calibración degenerados: hay demasiados colineales (p. ej. todos en la misma "
            "línea de la pista) y la homografía no queda determinada. Usa al menos 4 puntos sin 3 "
            "alineados, idealmente las 4 esquinas.")
    Hn = vt[-1].reshape(3, 3)
    hs = np.linalg.svd(Hn, compute_uv=False)
    if hs[2] / hs[0] < DEGENERATE_RATIO:
        # casi degenerado con datos reales (p. ej. 3 de 4 puntos casi alineados por un clic
        # impreciso): el sistema tiene rango 8 por el ruido pero la H resultante es singular y
        # proyecta toda la imagen sobre una recta
        raise ValueError(
            "Puntos de calibración degenerados: la homografía resultante es singular (puntos casi "
            "alineados en la imagen). Revisa los clics y usa al menos 4 puntos sin 3 alineados.")
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


def ground_error_per_px(img: np.ndarray, court: np.ndarray, H: np.ndarray, n: int = 50, seed: int = 0) -> float:
    """Sensibilidad de la calibración: error medio en el suelo (m) sobre toda la pista al
    reajustar la homografía con 1 px de ruido gaussiano en los clics (Monte Carlo determinista).
    Con los 12 puntos de referencia ~2,5 cm; con las 4 esquinas ~5 cm; con puntos sólo de la
    mitad cercana: 4,35 cm con los 7 puntos cercanos y ~12 cm con los 4 de las dos líneas
    más cercanas (extrapolan mal al fondo)."""
    grid = np.array([(x, y) for x in np.linspace(0, COURT_WIDTH, 11) for y in np.linspace(0, COURT_LENGTH, 21)])
    grid_img = apply_homography(np.linalg.inv(H), grid)
    if not np.isfinite(grid_img).all():
        return float("inf")
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        try:
            Hn = fit_homography(img + rng.normal(0.0, 1.0, img.shape), court)
        except ValueError:
            return float("inf")
        errs.append(np.linalg.norm(apply_homography(Hn, grid_img) - grid, axis=1).mean())
    out = float(np.mean(errs))
    return out if np.isfinite(out) else float("inf")


def _lens_frame(uv, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Puntos (N, 2), centro de la imagen y escala `s = hypot(W, H)/2` del modelo radial."""
    w, h = image_size
    c = np.array([w / 2.0, h / 2.0])
    s = math.hypot(w, h) / 2.0
    return np.atleast_2d(np.asarray(uv, dtype=float)), c, s


def undistort_points(uv, k1: float, image_size: tuple[int, int]) -> np.ndarray:
    """Píxel real → píxel sin distorsión (modelo radial de un coeficiente, ADR-031).

    Centro `c = (W/2, H/2)`, escala `s = hypot(W, H)/2` y `d = (p − c)/s`; `p_u = c + s·d/(1 + k1·|d|²)`.
    Sólo es válido en la rama monótona (`1 + k1·r_d² > 0` y `1 − k1·r_d² > 0`): fuera devuelve `NaN`, nunca
    extrapola. Con `k1 == 0.0` devuelve la entrada sin aritmética (bit a bit)."""
    if k1 == 0.0:
        return np.atleast_2d(np.asarray(uv, dtype=float))
    p, c, s = _lens_frame(uv, image_size)
    d = (p - c) / s
    r2 = (d ** 2).sum(axis=1, keepdims=True)
    den = 1.0 + k1 * r2
    ok = (den > 0.0) & (1.0 - k1 * r2 > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = c + s * d / den
    return np.where(ok, out, np.nan)


def distort_points(uv, k1: float, image_size: tuple[int, int]) -> np.ndarray:
    """Píxel sin distorsión → píxel real: inversa cerrada de `undistort_points` (ADR-031).

    Raíz estable de `k1·r_u·r_d² − r_d + r_u = 0`: `r_d = 2·r_u / (1 + √(1 − 4·k1·r_u²))`. Con discriminante
    negativo (sólo `k1 > 0`) devuelve `NaN`. Con `k1 == 0.0` devuelve la entrada sin aritmética (bit a bit)."""
    if k1 == 0.0:
        return np.atleast_2d(np.asarray(uv, dtype=float))
    p, c, s = _lens_frame(uv, image_size)
    d = (p - c) / s
    r2 = (d ** 2).sum(axis=1, keepdims=True)
    disc = 1.0 - 4.0 * k1 * r2
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(disc)
        ratio = 2.0 / (1.0 + root)  # r_d / r_u (con r_u = 0 vale 1, sin dividir)
        out = c + s * d * ratio
    return np.where(disc >= 0.0, out, np.nan)


def _bbox_envelope(bbox, k1: float, image_size: tuple[int, int], fn) -> tuple[float, float, float, float]:
    """Envolvente exacta de la imagen de una caja alineada con los ejes por `fn` (`undistort_points` o
    `distort_points`): las 4 esquinas y, en cada lado, el punto más cercano al centro de la imagen (el modelo es
    radial y monótono en la rama válida, así que cada extremo está ahí). `NaN` en cualquiera → `(nan,)*4`."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    w, h = image_size
    cx, cy = w / 2.0, h / 2.0
    ncx = min(max(cx, x1), x2)
    ncy = min(max(cy, y1), y2)
    cand = np.array([(x1, y1), (x2, y1), (x1, y2), (x2, y2),
                     (x1, ncy), (x2, ncy), (ncx, y1), (ncx, y2)], dtype=float)
    out = fn(cand, k1, image_size)
    if np.isnan(out).any():
        return (math.nan,) * 4
    return (float(out[:, 0].min()), float(out[:, 1].min()), float(out[:, 0].max()), float(out[:, 1].max()))


def undistort_bbox(bbox, k1: float, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Caja envolvente exacta, sin distorsión, de una caja `(x1, y1, x2, y2)` en píxeles reales (T-270, ADR-033).
    Con `k1 == 0.0` devuelve la entrada sin aritmética; con algún candidato fuera del dominio, `(nan,)*4`."""
    if k1 == 0.0:
        return tuple(float(v) for v in bbox)
    return _bbox_envelope(bbox, k1, image_size, undistort_points)


def distort_bbox(bbox, k1: float, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Caja envolvente exacta, en píxeles reales, de una caja `(x1, y1, x2, y2)` sin distorsión (T-270)."""
    if k1 == 0.0:
        return tuple(float(v) for v in bbox)
    return _bbox_envelope(bbox, k1, image_size, distort_points)


LENS_INPUT_MSG = ("calibración con distorsión (k1≠0): pasa las detecciones por padel.tracking.lens_input.prepare y "
                  "usa la calibración que devuelve")


@dataclass(frozen=True)
class LensView:
    """Lente de la que viene una vista sin distorsión (T-270, ADR-033): `k1` original y `frame` («marco»),
    la envolvente del fotograma real sin distorsión `(x1, y1, x2, y2)`. Sólo sirve para saber dónde está el borde."""

    k1: float
    frame: tuple[float, float, float, float]


@dataclass
class PinholeCamera:
    """Cámara completa (intrínsecos y pose) en coordenadas de pista, derivada de la calibración.

    Se usa DENTRO de los modelos: hipótesis balísticas de la pelota (T-003) y punto de apoyo de
    los jugadores (punto de fuga de las verticales y centro óptico, T-007). Nunca se publican
    alturas ni velocidades 3D de la pelota a partir de ella (ver ADR-005). Sin puntos de altura
    supone el punto principal en el centro de la imagen; con ellos (T-047, ADR-040) lo ajusta
    junto con la focal y la pose. Donde importa, se usa la homografía (exacta en el suelo) y de
    la cámara sólo lo menos sensible a ese supuesto.
    """

    K: np.ndarray
    R: np.ndarray  # filas: ejes de la cámara en coordenadas de pista
    t: np.ndarray
    C: np.ndarray  # centro óptico (x, y, z) en metros

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.c_[self.R, self.t]

    def project(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        uvw = np.c_[X, np.ones(len(X))] @ self.P.T
        return uvw[:, :2] / uvw[:, 2:3]

    def backproject_to_height(self, uv, z: float) -> np.ndarray:
        """Punto(s) (x, y) donde el rayo de cada píxel corta el plano horizontal de altura z."""
        uv = np.atleast_2d(np.asarray(uv, float))
        rays = np.linalg.solve(self.K, np.c_[uv, np.ones(len(uv))].T).T @ self.R  # en pista
        s = (z - self.C[2]) / rays[:, 2]
        return (self.C + s[:, None] * rays)[:, :2]

    def vertical_vanishing_point(self) -> np.ndarray:
        """Punto de fuga de las verticales en coordenadas homogéneas de imagen."""
        return self.P[:, 2].copy()


def camera_from_homography(H_court2img: np.ndarray, principal_point: tuple[float, float]) -> PinholeCamera:
    """Recupera K (píxeles cuadrados, sin sesgo, punto principal conocido), R y t a partir de
    la homografía suelo→imagen (descomposición tipo Zhang con un único plano).

    La focal sale de que las dos primeras columnas de K⁻¹H son ortogonales y de igual norma.
    Con una cámara centrada en el eje de la pista la ortogonalidad degenera (el eje x es
    paralelo a la imagen), pero la igualdad de normas basta; se resuelven ambas por mínimos
    cuadrados en 1/f².

    Con una cámara cenital (eje óptico perpendicular al suelo) no hay perspectiva en el plano:
    A y b quedan a nivel del redondeo y el signo de 1/f² sería aleatorio (dependía de la
    plataforma). Se rechaza con un umbral relativo a la escala de la homografía.
    """
    cx, cy = principal_point
    T = np.array([[1.0, 0, -cx], [0, 1.0, -cy], [0, 0, 1.0]])
    h1, h2, _ = (T @ H_court2img).T
    A = np.array([h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
    b = np.array([-h1[2] * h2[2], -(h1[2] ** 2 - h2[2] ** 2)])
    scale = h1[:2] @ h1[:2] + h2[:2] @ h2[:2]
    degenerate = np.linalg.norm(A) <= 1e-9 * scale
    inv_f2 = -1.0 if degenerate else float(A @ b / (A @ A))
    if not inv_f2 > 0:
        raise ValueError("No se puede recuperar la focal de esta homografía (¿calibración degenerada?)")
    f = 1.0 / np.sqrt(inv_f2)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.solve(K, H_court2img)
    M = M / np.linalg.norm(M[:, 0])
    if M[2, 2] < 0:  # el origen de la pista debe quedar delante de la cámara
        M = -M
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt  # rotación más cercana
    C = -R.T @ t
    if C[2] <= 0:
        # la z positiva debe apuntar hacia arriba (la cámara está por encima del suelo)
        R = R @ np.diag([1.0, 1.0, -1.0]) if np.linalg.det(R @ np.diag([1.0, 1.0, -1.0])) > 0 else R
        C = -R.T @ t
    if C[2] <= 0:
        raise ValueError("Cámara recuperada por debajo del suelo: calibración incoherente")
    return PinholeCamera(K=K, R=R, t=t, C=C)


FIT_MIN_SV_RATIO = 1e-6  # σ_min/σ_max del jacobiano normalizado: por debajo, el ajuste de cámara no tiene rango
FIT_MAX_RMS_PX = 2.5  # rms de reproyección de todos los clics
FIT_MAX_PP_SIGMA_PX = 5.0  # incertidumbre (eje mayor) del punto principal; 2σ ≤ 10 px
FIT_MAX_PP_SHIFT_PX = 6.0  # lo que puede moverse el punto principal al quitar un clic cualquiera


@dataclass(frozen=True)
class CameraFit:
    """Diagnóstico del ajuste de cámara con puntos de altura (T-047): no se persiste. `reason` es `""` si se acepta
    o el de la primera comprobación que falla (`init`, `rank`, `pose`, `rms`, `weak`, `fragile`); `rms_px` y
    `pp_sigma_px` son `nan` si no se llegan a calcular. `pp_loo_sigma_px` y `pp_shift_px` son los máximos, al quitar
    cada clic, de la incertidumbre del punto principal y de lo que se mueve (`nan` si no se calculan, `inf` si al
    quitar algún clic falta rango)."""

    ok: bool
    reason: str
    n_height: int
    rms_px: float = math.nan
    pp_sigma_px: float = math.nan
    pp_loo_sigma_px: float = math.nan
    pp_shift_px: float = math.nan


def _has_rank(Jn: np.ndarray) -> bool:
    """¿El jacobiano (columnas normalizadas) determina todos los parámetros?"""
    sv = np.linalg.svd(Jn, compute_uv=False)
    return len(sv) == Jn.shape[1] and bool(sv[-1] / sv[0] > FIT_MIN_SV_RATIO)


def _pp_sigma(Jn: np.ndarray, norms: np.ndarray) -> float:
    """Eje mayor de la incertidumbre del punto principal (px) con 1 px de ruido en los clics. `Jn` es el jacobiano
    con las columnas divididas por `norms`. `inv`, nunca pseudoinversa: sólo vale tras comprobar el rango."""
    cov = np.linalg.inv(Jn.T @ Jn) / np.outer(norms, norms)
    return math.sqrt(max(float(np.linalg.eigvalsh(cov[1:3, 1:3])[-1]), 0.0))


def _leave_one_out(Jn: np.ndarray, norms: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """Máximos, al quitar cada clic (sus dos filas), de la incertidumbre del punto principal y de lo que se mueve
    (px), con un paso lineal desde la solución, sin volver a llamar al solver. `(inf, inf)` si sin algún clic falta
    rango."""
    sigma = shift = 0.0
    for i in range(len(r) // 2):
        keep = np.ones(len(r), dtype=bool)
        keep[2 * i:2 * i + 2] = False
        A = Jn[keep]
        if not _has_rank(A):
            return math.inf, math.inf
        step = -np.linalg.solve(A.T @ A, A.T @ r[keep]) / norms
        sigma = max(sigma, _pp_sigma(A, norms))
        shift = max(shift, float(np.linalg.norm(step[1:3])))
    return sigma, shift


def _pinhole(f: float, cx: float, cy: float, R, C) -> PinholeCamera:
    """Construye la cámara ajustada, igual al ajustar que al cargar: así la ida y vuelta por JSON es exacta."""
    R = np.array(R, dtype=float)
    C = np.array(C, dtype=float)
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    return PinholeCamera(K=K, R=R, t=-R @ C, C=C)


def _fit_camera(H_court2img: np.ndarray, court_xyz: np.ndarray, image_uv: np.ndarray,
                image_size: tuple[int, int]) -> tuple[PinholeCamera | None, CameraFit]:
    """Ajusta a la vez focal, punto principal y pose (9 parámetros) con todos los clics, los del suelo y los de
    altura, por mínimos cuadrados en píxeles (T-047, ADR-040). Devuelve la cámara sólo si pasa la regla de
    aceptación, en este orden: `init`, `rank`, `pose`, `rms`, `weak`, `fragile`."""
    from scipy.optimize import least_squares  # perezoso: court.py lo importa todo el análisis
    from scipy.spatial.transform import Rotation

    X = np.asarray(court_xyz, dtype=float)
    uv = np.asarray(image_uv, dtype=float)
    n_height = int(np.count_nonzero(X[:, 2]))

    def reject(reason: str, **diag) -> tuple[None, CameraFit]:
        return None, CameraFit(False, reason, n_height, **diag)

    w, h = image_size
    try:
        cam0 = camera_from_homography(H_court2img, (w / 2.0, h / 2.0))
    except (ValueError, np.linalg.LinAlgError):
        return reject("init")

    def unpack(p):
        return p[0], p[1], p[2], Rotation.from_rotvec(p[3:6]).as_matrix() @ cam0.R, p[6:9]

    def residuals(p):
        f, cx, cy, R, C = unpack(p)
        pc = (X - C) @ R.T
        return (f * pc[:, :2] / pc[:, 2:3] + (cx, cy) - uv).ravel()

    p0 = np.r_[cam0.K[0, 0], w / 2.0, h / 2.0, np.zeros(3), cam0.C]
    try:
        with np.errstate(all="ignore"):
            res = least_squares(residuals, p0, x_scale="jac")
    except (ValueError, np.linalg.LinAlgError):
        return reject("init")
    J = res.jac
    norms = np.linalg.norm(J, axis=0)
    if not (np.isfinite(res.x).all() and np.isfinite(J).all() and (norms > 0).all()):
        return reject("rank")
    Jn = J / norms
    if not _has_rank(Jn):
        return reject("rank")
    f, cx, cy, R, C = unpack(res.x)
    if not (f > 0 and C[2] > 0 and (((X - C) @ R[2]) > 0).all()):
        return reject("pose")
    r = residuals(res.x)
    rms = math.sqrt(float((r ** 2).sum()) / (2 * len(X) - len(p0)))
    if not rms <= FIT_MAX_RMS_PX:
        return reject("rms", rms_px=rms)
    sigma = _pp_sigma(Jn, norms)
    if not sigma * max(1.0, rms) <= FIT_MAX_PP_SIGMA_PX:
        return reject("weak", rms_px=rms, pp_sigma_px=sigma)
    # sin redundancia el ajuste absorbe un clic malo y rms y σ salen bajos: hay que probar quitando cada clic
    loo_sigma, shift = _leave_one_out(Jn, norms, r)
    diag = {"rms_px": rms, "pp_sigma_px": sigma, "pp_loo_sigma_px": loo_sigma, "pp_shift_px": shift}
    if not (loo_sigma * max(1.0, rms) <= FIT_MAX_PP_SIGMA_PX and shift <= FIT_MAX_PP_SHIFT_PX):
        return reject("fragile", **diag)
    return _pinhole(float(f), float(cx), float(cy), R, C), CameraFit(True, "", n_height, **diag)


_CAMERA_FIT_REASONS = {
    "init": "no se puede partir de la homografía de los clics del suelo",
    "rank": "los puntos no determinan el punto principal y la focal",
    "pose": "la cámara ajustada no es coherente (focal, altura o puntos detrás de ella)",
    "rms": f"los clics no encajan con una cámara (rms > {FIT_MAX_RMS_PX:g} px; ¿algún punto mal anotado?)",
    "weak": f"los puntos dejan el punto principal poco determinado (incertidumbre > {FIT_MAX_PP_SIGMA_PX:g} px)",
    "fragile": "el resultado depende demasiado de un solo clic; revisa los clics o marca más puntos de altura "
               "repartidos",
}


ROTATION_TOL = 1e-6  # tolerancia de ortonormalidad y det = +1 de la `R` cargada de un calib.json


def _load_camera(data) -> PinholeCamera:
    """Cámara ajustada del `calib.json` (`camera`). Cualquier defecto es `ValueError`: nunca se vuelve en silencio
    a la cámara con el punto principal en el centro."""

    def bad(why: str) -> ValueError:
        return ValueError(f"`camera` del calib.json no válida: {why}")

    def number(v) -> bool:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        try:
            return math.isfinite(v)
        except OverflowError:  # un entero que no cabe en un float
            return False

    def vector(v) -> bool:
        return isinstance(v, list) and len(v) == 3 and all(number(c) for c in v)

    if not isinstance(data, dict):
        raise bad(f"debe ser un objeto, no {data!r}")
    for key in ("f", "cx", "cy"):
        if not number(data.get(key)):
            raise bad(f"`{key}` debe ser un número finito (recibido {data.get(key)!r})")
    if not data["f"] > 0:
        raise bad(f"`f` debe ser > 0 (recibido {data['f']!r})")
    R, C = data.get("R"), data.get("C")
    if not (isinstance(R, list) and len(R) == 3 and all(vector(row) for row in R)):
        raise bad("`R` debe ser una matriz 3×3 de números finitos")
    Ra = np.array(R, dtype=float)
    with np.errstate(all="ignore"):
        ortho_err = np.abs(Ra @ Ra.T - np.eye(3)).max()
        det_err = abs(np.linalg.det(Ra) - 1.0)
    if not (ortho_err <= ROTATION_TOL and det_err <= ROTATION_TOL):  # así un error NaN también se rechaza
        raise bad("`R` no es una rotación (ortonormal con det = +1)")
    if not vector(C) or not C[2] > 0:
        raise bad("`C` debe ser [x, y, z] finito con z > 0")
    return _pinhole(float(data["f"]), float(data["cx"]), float(data["cy"]), Ra, C)


K1_BOUND = 0.9  # cota del ajuste escalar de k1 (el modelo exige |k1| < 1)
MIN_POINTS_DISTORTION = 6  # con 4 el coste es idénticamente 0; con 5 la validación deja pliegues de 4
WARN_MAX_R_D = 0.5  # aviso si el clic más alejado del centro queda por debajo de este radio normalizado


def _radial_cost(img: np.ndarray, court: np.ndarray, k: float, image_size: tuple[int, int]) -> float:
    """Error medio de reproyección (px) de los clics con distorsión `k`: homografía sobre los puntos sin
    distorsión, vuelta a la imagen real. `inf` si el ajuste falla o no es finito."""
    try:
        with np.errstate(all="ignore"):
            H = fit_homography(undistort_points(img, k, image_size), court)
            back = distort_points(apply_homography(np.linalg.inv(H), court), k, image_size)
            e = float(np.linalg.norm(back - img, axis=1).mean())
    except (ValueError, np.linalg.LinAlgError):
        return float("inf")
    return e if np.isfinite(e) else float("inf")


def _fit_k1(img: np.ndarray, court: np.ndarray, image_size: tuple[int, int]) -> float:
    """`k` que minimiza el error de reproyección en píxeles (ajuste escalar acotado, ~1 ms)."""
    from scipy.optimize import minimize_scalar  # perezoso: court.py lo importa todo el análisis

    res = minimize_scalar(lambda k: _radial_cost(img, court, float(k), image_size),
                          bounds=(-K1_BOUND, K1_BOUND), method="bounded", options={"xatol": 1e-4})
    return float(res.x)


def ground_error_per_px_radial(img: np.ndarray, court: np.ndarray, H: np.ndarray, k1: float,
                               image_size: tuple[int, int], n: int = 50, seed: int = 0) -> float:
    """Como `ground_error_per_px` pero con distorsión: en cada tirada con 1 px de ruido en los clics se
    reajustan `k1` y `H`, y la rejilla de pista (llevada a la imagen real con el `k1`/`H` dados) se devuelve a
    la pista con el ajuste ruidoso. `inf` si algo no es finito."""
    grid = np.array([(x, y) for x in np.linspace(0, COURT_WIDTH, 11) for y in np.linspace(0, COURT_LENGTH, 21)])
    with np.errstate(all="ignore"):
        grid_img = distort_points(apply_homography(np.linalg.inv(H), grid), k1, image_size)
    if not np.isfinite(grid_img).all():
        return float("inf")
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        noisy = img + rng.normal(0.0, 1.0, img.shape)
        try:
            kn = _fit_k1(noisy, court, image_size)
            with np.errstate(all="ignore"):
                Hn = fit_homography(undistort_points(noisy, kn, image_size), court)
                back = apply_homography(Hn, undistort_points(grid_img, kn, image_size))
        except (ValueError, np.linalg.LinAlgError):
            return float("inf")
        errs.append(np.linalg.norm(back - grid, axis=1).mean())
    out = float(np.mean(errs))
    return out if np.isfinite(out) else float("inf")


def _loo_radial(img: np.ndarray, court: np.ndarray, image_size: tuple[int, int]) -> tuple[float, float, int]:
    """Validación dejando un clic fuera: error medio (px) del clic omitido con corrección (ajustando `k` y `H`
    con los demás) y con la homografía sola, y nº de pliegues válidos. Un pliegue donde alguno de los dos
    ajustes falla se excluye de las dos medias."""
    with_k, plain = [], []
    for i in range(len(img)):
        keep = np.arange(len(img)) != i
        try:
            ki = _fit_k1(img[keep], court[keep], image_size)
            with np.errstate(all="ignore"):
                Hk = fit_homography(undistort_points(img[keep], ki, image_size), court[keep])
                pk = distort_points(apply_homography(np.linalg.inv(Hk), court[i:i + 1]), ki, image_size)[0]
                Hp = fit_homography(img[keep], court[keep])
                pp = apply_homography(np.linalg.inv(Hp), court[i:i + 1])[0]
        except (ValueError, np.linalg.LinAlgError):
            continue
        ek, ep = float(np.linalg.norm(pk - img[i])), float(np.linalg.norm(pp - img[i]))
        if np.isfinite(ek) and np.isfinite(ep):
            with_k.append(ek)
            plain.append(ep)
    if not with_k:
        return float("nan"), float("nan"), 0
    return float(np.mean(with_k)), float(np.mean(plain)), len(with_k)


@dataclass(frozen=True)
class RadialFit:
    """Diagnóstico del ajuste de `k1` (T-269): no se persiste. Errores de reproyección en píxeles (`*_px`) o
    metros (`*_m`); `loo_*` es la validación dejando un clic fuera sobre `n_folds` pliegues válidos."""

    k1: float  # el elegido (0.0 si la validación no mejora)
    k1_fit: float  # el que minimiza el error de reproyección con todos los clics
    reproj_px: float  # error en px del modelo elegido
    reproj_px_plain: float  # error en px de la homografía sola
    reproj_m_plain: float  # error en metros de la homografía sola
    loo_px: float  # validación dejando uno fuera con `k_fit` (nan sin pliegues)
    loo_px_plain: float  # lo mismo con la homografía sola
    n_folds: int
    max_r_d: float  # radio normalizado del clic más alejado del centro (1 = esquina de la imagen)


@dataclass
class CourtCalibration:
    """Relación imagen↔pista para una cámara fija concreta.

    Con `k1 ≠ 0` (T-269, ADR-031) `to_court`/`to_image` quitan/ponen la distorsión radial de la lente y
    `H_img2court`/`H_court2img`/`camera()` viven en el espacio SIN distorsión: no se aplican a píxeles reales."""

    H_img2court: np.ndarray
    reprojection_error_m: float = 0.0
    image_size: tuple[int, int] | None = None  # (ancho, alto) en píxeles; necesario para camera()
    # error medio en el suelo (m, sobre toda la pista) si los clics tuvieran 1 px de error
    ground_error_1px_m: float | None = None
    k1: float = 0.0  # coeficiente radial adimensional (centro y escala de `undistort_points`); 0 = sin lente
    radial_fit: RadialFit | None = field(default=None, compare=False, repr=False)  # diagnóstico, no se persiste
    # vista sin distorsión (T-270): `k1 == 0` sobre píxeles sin distorsión, con la lente original; no se persiste
    lens: LensView | None = field(default=None, compare=False, repr=False)
    # cámara ajustada con puntos de altura (T-047), se persiste; `None` = punto principal en el centro
    pinhole: PinholeCamera | None = None
    camera_fit: CameraFit | None = field(default=None, compare=False, repr=False)  # diagnóstico, no se persiste

    def __post_init__(self) -> None:
        k = float(self.k1)
        if not math.isfinite(k) or abs(k) >= 1.0:
            raise ValueError(f"k1 debe ser finito con |k1| < 1 (recibido {self.k1!r})")
        if k != 0.0 and self.image_size is None:
            raise ValueError("k1 ≠ 0 necesita image_size (centro y escala de la distorsión)")
        if self.lens is not None and (k != 0.0 or self.image_size is None or self.lens.k1 == 0.0):
            raise ValueError("lens exige k1 == 0, image_size y lens.k1 ≠ 0 (es una vista sin distorsión)")
        if self.pinhole is not None:  # así `undistorted()` no puede perder una cámara en silencio
            if k != 0.0:
                raise ValueError("la cámara ajustada con puntos de altura no se combina con k1 ≠ 0")
            if self.lens is not None:
                raise ValueError("la cámara ajustada con puntos de altura no se combina con una vista sin distorsión")
            if self.image_size is None:
                raise ValueError("la cámara ajustada con puntos de altura necesita image_size")
        self.k1 = k

    def undistorted(self) -> CourtCalibration:
        """Vista de la calibración sobre píxeles sin distorsión (T-270, ADR-033): `k1 = 0` y `lens` con la lente y
        el marco del fotograma. Con `k1 == 0` devuelve `self`. Su `camera()` es la misma que la de la original."""
        if self.k1 == 0.0:
            return self
        w, h = self.image_size
        frame = undistort_bbox((0.0, 0.0, float(w), float(h)), self.k1, self.image_size)
        return CourtCalibration(
            self.H_img2court.copy(), self.reprojection_error_m, self.image_size, self.ground_error_1px_m,
            k1=0.0, lens=LensView(self.k1, frame))

    @property
    def H_court2img(self) -> np.ndarray:
        """Pista → imagen SIN distorsión (con `k1 ≠ 0`; `to_image` añade la distorsión)."""
        return np.linalg.inv(self.H_img2court)

    @classmethod
    def from_points(
        cls, image_points: dict[str, tuple[float, float]], image_size: tuple[int, int] | None = None,
        distortion: bool = False, height_points: dict[str, tuple[float, float]] | None = None,
    ) -> CourtCalibration:
        """Calibra con clics sobre puntos de referencia. Con `distortion=True` (T-269, ADR-031) ajusta además
        `k1` (≥ 6 puntos e `image_size`) y lo conserva sólo si la validación dejando uno fuera mejora; si no,
        `k1 = 0` y el resultado es el mismo que con `distortion=False`. `radial_fit` guarda el diagnóstico.

        `height_points` (T-047, ADR-040): clics opcionales de `HEIGHT_POINTS`. Con ellos se ajustan focal, punto
        principal y pose de la cámara (`pinhole`, lo que devuelve `camera()`); la homografía del suelo no cambia.
        Si la regla de aceptación falla se avisa con el motivo y la cámara es la de siempre (`camera_fit`). Exigen
        `image_size` y no se combinan con `distortion=True`. `None` o `{}`: todo igual que sin ellos."""
        if height_points:
            unknown_h = set(height_points) - set(HEIGHT_POINTS)
            if unknown_h:
                raise ValueError(f"Puntos con altura desconocidos: {sorted(unknown_h)}")
            if distortion:
                raise ValueError("Los puntos con altura no se combinan con la distorsión de la lente (k1 ≠ 0): "
                                 "calibra sin --distortion o sin puntos con altura")
            if image_size is None:
                raise ValueError("Los puntos con altura necesitan image_size (centro de partida del ajuste)")
        names = [n for n in image_points if n in REFERENCE_POINTS]
        unknown = set(image_points) - set(REFERENCE_POINTS)
        if unknown:
            raise ValueError(f"Puntos de referencia desconocidos: {sorted(unknown)}")
        img = np.array([image_points[n] for n in names], dtype=float)
        court = np.array([REFERENCE_POINTS[n] for n in names], dtype=float)
        if len(court) >= 4 and not has_general_position_subset(court):
            raise ValueError(
                f"Puntos de calibración degenerados: {sorted(names)} no incluyen 4 puntos sin 3 alineados "
                "en la pista (p. ej. todos en la misma línea). Usa al menos las 4 esquinas.")
        radial = None
        if distortion:
            if image_size is None:
                raise ValueError("distortion=True necesita image_size (centro y escala de la distorsión)")
            if len(court) < MIN_POINTS_DISTORTION:
                raise ValueError(
                    f"Ajustar la distorsión necesita al menos {MIN_POINTS_DISTORTION} puntos (hay {len(court)}): "
                    "con menos, la homografía absorbe cualquier k1 y no se puede validar.")
            radial = cls._select_radial(img, court, image_size)
            if radial.k1 != 0.0:
                return cls._from_radial(img, court, image_size, radial)
        H = fit_homography(img, court)
        err = float(np.mean(np.linalg.norm(apply_homography(H, img) - court, axis=1)))
        sens = ground_error_per_px(img, court, H)
        if not np.isfinite(sens):
            raise ValueError("Puntos de calibración degenerados: la homografía no es estable ante 1 px de ruido.")
        if err > WARN_REPROJECTION_M:
            warnings.warn(
                f"Los clics de calibración no encajan entre sí: error de reproyección medio {err * 100:.0f} cm "
                f"(> {WARN_REPROJECTION_M * 100:.0f} cm). ¿Algún punto repetido o con el nombre cambiado?",
                stacklevel=2)
        if sens > WARN_GROUND_ERROR_M:
            warnings.warn(
                f"Calibración poco fiable: 1 px de error en los clics da {sens * 100:.0f} cm de error medio "
                f"en el suelo (> {WARN_GROUND_ERROR_M * 100:.0f} cm). Usa puntos repartidos por toda la "
                f"pista (las 4 esquinas y los de la red/saque).", stacklevel=2)
        pinhole = camera_fit = None
        if height_points:
            hnames = [n for n in HEIGHT_POINTS if n in height_points]
            xyz = np.vstack([np.c_[court, np.zeros(len(court))], [HEIGHT_POINTS[n] for n in hnames]])
            uv = np.vstack([img, [height_points[n] for n in hnames]]).astype(float)
            if not np.isfinite(uv).all():
                raise ValueError("Los puntos con altura necesitan píxeles (u, v) finitos")
            pinhole, camera_fit = _fit_camera(np.linalg.inv(H), xyz, uv, image_size)
            if pinhole is None:
                warnings.warn(
                    f"No se usan los puntos con altura ({camera_fit.reason}: "
                    f"{_CAMERA_FIT_REASONS[camera_fit.reason]}): se supone el punto principal en el centro de la "
                    "imagen y, si el real está desplazado, los botes y las paredes seguirán mal.", stacklevel=2)
        return cls(H_img2court=H, reprojection_error_m=err, image_size=image_size, ground_error_1px_m=sens,
                   radial_fit=radial, pinhole=pinhole, camera_fit=camera_fit)

    @staticmethod
    def _select_radial(img: np.ndarray, court: np.ndarray, image_size: tuple[int, int]) -> RadialFit:
        """Ajusta `k` y decide por validación dejando uno fuera si se queda (estrictamente mejor) o vale 0."""
        H0 = fit_homography(img, court)
        with np.errstate(all="ignore"):
            plain_px = float(np.linalg.norm(apply_homography(np.linalg.inv(H0), court) - img, axis=1).mean())
        plain_m = float(np.mean(np.linalg.norm(apply_homography(H0, img) - court, axis=1)))
        k_fit = _fit_k1(img, court, image_size)
        fit_px = _radial_cost(img, court, k_fit, image_size)
        if not np.isfinite(fit_px):
            raise ValueError("No se pudo ajustar la distorsión: la homografía falla con cualquier k1")
        loo_k, loo_p, folds = _loo_radial(img, court, image_size)
        keep = folds > 0 and loo_k < loo_p
        w, h = image_size
        max_r_d = float((np.linalg.norm(img - np.array([w / 2.0, h / 2.0]), axis=1) / (math.hypot(w, h) / 2.0)).max())
        if abs(k_fit) > K1_BOUND - 0.001:
            warnings.warn("k1 en la cota del ajuste: ¿distorsión mayor que el modelo o clics erróneos?",
                          stacklevel=4)
        if max_r_d < WARN_MAX_R_D:
            warnings.warn(
                f"Los clics no llegan cerca del borde de la imagen (el más alejado está a r={max_r_d:.2f} del "
                f"centro, 1 = esquina): k1 poco determinado.", stacklevel=4)
        if not keep:
            what = (f"{loo_k:.2f} px frente a {loo_p:.2f} px" if folds > 0 else "sin pliegues válidos")
            warnings.warn(f"La corrección de distorsión no mejora la validación ({what}): se guarda k1 = 0",
                          stacklevel=4)
        return RadialFit(k1=k_fit if keep else 0.0, k1_fit=k_fit, reproj_px=fit_px if keep else plain_px,
                         reproj_px_plain=plain_px, reproj_m_plain=plain_m, loo_px=loo_k, loo_px_plain=loo_p,
                         n_folds=folds, max_r_d=max_r_d)

    @classmethod
    def _from_radial(cls, img: np.ndarray, court: np.ndarray, image_size: tuple[int, int],
                     radial: RadialFit) -> CourtCalibration:
        k1 = radial.k1
        H = fit_homography(undistort_points(img, k1, image_size), court)
        err = float(np.mean(np.linalg.norm(apply_homography(H, undistort_points(img, k1, image_size)) - court,
                                           axis=1)))
        sens = ground_error_per_px_radial(img, court, H, k1, image_size)
        if not np.isfinite(sens):
            raise ValueError("Puntos de calibración degenerados: la calibración con distorsión no es estable "
                             "ante 1 px de ruido.")
        if err > WARN_REPROJECTION_M:
            warnings.warn(
                f"Los clics de calibración no encajan entre sí: error de reproyección medio {err * 100:.0f} cm "
                f"(> {WARN_REPROJECTION_M * 100:.0f} cm). ¿Algún punto repetido o con el nombre cambiado?",
                stacklevel=3)
        if sens > WARN_GROUND_ERROR_M:
            warnings.warn(
                f"Calibración poco fiable: 1 px de error en los clics da {sens * 100:.0f} cm de error medio "
                f"en el suelo (> {WARN_GROUND_ERROR_M * 100:.0f} cm). Usa puntos repartidos por toda la "
                f"pista (las 4 esquinas y los de la red/saque).", stacklevel=3)
        return cls(H_img2court=H, reprojection_error_m=err, image_size=image_size, ground_error_1px_m=sens,
                   k1=k1, radial_fit=radial)

    @classmethod
    def load(cls, path: str | Path) -> CourtCalibration:
        data = json.loads(Path(path).read_text())
        size = tuple(data["image_size"]) if data.get("image_size") else None
        k1 = data.get("k1", 0.0)
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1):
            raise ValueError(f"k1 del calib.json debe ser un número finito (recibido {k1!r})")
        if "H_img2court" in data:
            pinhole = _load_camera(data["camera"]) if "camera" in data else None
            return cls(np.array(data["H_img2court"]), data.get("reprojection_error_m", 0.0), size,
                       data.get("ground_error_1px_m"), k1=float(k1), pinhole=pinhole)
        if "camera" in data:
            raise ValueError("calib.json con image_points y `camera`: la cámara ajustada sólo acompaña a "
                             "`H_img2court`; usa `padel calib fit`")
        if k1 != 0.0:
            raise ValueError("calib.json con image_points y k1 ≠ 0: la distorsión no se ajusta al cargar; "
                             "usa `padel calib fit --distortion`")
        return cls.from_points({k: tuple(v) for k, v in data["image_points"].items()}, size)

    def save(self, path: str | Path) -> None:
        if self.lens is not None:
            raise ValueError("una vista sin distorsión no se guarda: guarda la calibración original")
        data = {
            "H_img2court": self.H_img2court.tolist(),
            "reprojection_error_m": self.reprojection_error_m,
            "image_size": list(self.image_size) if self.image_size else None,
            "ground_error_1px_m": self.ground_error_1px_m,
            "k1": float(self.k1),
        }
        cam = self.pinhole
        if cam is not None:  # sin ella, el fichero es byte a byte el de antes de T-047
            data["camera"] = {"f": float(cam.K[0, 0]), "cx": float(cam.K[0, 2]), "cy": float(cam.K[1, 2]),
                              "R": cam.R.tolist(), "C": cam.C.tolist()}
        Path(path).write_text(json.dumps(data, indent=2))

    def to_court(self, uv) -> np.ndarray:
        """Píxel real → pista (m). Con `k1 ≠ 0` quita la distorsión antes de la homografía (`NaN` fuera de la
        rama monótona del modelo)."""
        if self.k1 == 0.0:
            return apply_homography(self.H_img2court, uv)
        return apply_homography(self.H_img2court, undistort_points(uv, self.k1, self.image_size))

    def to_image(self, xy) -> np.ndarray:
        """Pista (m) → píxel real; con `k1 ≠ 0` pone la distorsión después de la homografía."""
        if self.k1 == 0.0:
            return apply_homography(self.H_court2img, xy)
        return distort_points(apply_homography(self.H_court2img, xy), self.k1, self.image_size)

    def camera(self) -> PinholeCamera:
        """Cámara completa: la ajustada con los puntos de altura (`pinhole`, T-047) si la hay; si no, la que sale
        de la homografía suponiendo el punto principal en el centro de la imagen. Con `k1 ≠ 0` es la cámara del
        espacio SIN distorsión: sus rayos no valen para píxeles reales (quítales la distorsión antes)."""
        if self.pinhole is not None:
            return self.pinhole
        if self.image_size is None:
            raise ValueError("La calibración no tiene image_size: no se puede recuperar la cámara")
        w, h = self.image_size
        return camera_from_homography(self.H_court2img, (w / 2.0, h / 2.0))


def in_court(xy, margin: float = 0.0) -> bool:
    x, y = float(xy[0]), float(xy[1])
    return -margin <= x <= COURT_WIDTH + margin and -margin <= y <= COURT_LENGTH + margin


def side_of(y: float) -> str:
    """Mitad de la pista: 'near' (cercana a la cámara, y<10) o 'far'."""
    return "near" if y < NET_Y else "far"


def zone_of(y: float) -> str:
    d = abs(y - NET_Y)
    if d <= NET_ZONE_MAX:
        return "net"
    if d <= TRANSITION_MAX:
        return "transition"
    return "defense"


@dataclass(frozen=True)
class ServiceBox:
    """Cuadro de saque del receptor (T-263): rectángulo `x ∈ [x0, x1]`, `y ∈ [y0, y1]` en metros.

    Es el diagonal al sacador: mitad contraria a la suya y lado de x contrario (sacador con `x < 5` →
    cuadro `x ∈ [5, 10]`). Sus bordes con llamada son la línea de saque (`SERVICE_Y_NEAR`/`SERVICE_Y_FAR`) y la
    central (x = 5); la red (y = 10) y la pared lateral no tienen llamada. Líneas de ancho 0: la línea es
    dentro (distancia 0). `half` es la mitad del RECEPTOR ('near' o 'far').

    Si el sacador está a menos del error del tracker de la central, el cuadro puede salir el contrario:
    pasa el cuadro explícito en ese caso.
    """

    half: str
    x0: float
    x1: float
    y0: float
    y1: float

    @classmethod
    def for_server(cls, server_xy) -> ServiceBox:
        """Cuadro diagonal al sacador en `server_xy` (m): `x < 5` → cuadro de x > 5, y viceversa."""
        x, y = float(server_xy[0]), float(server_xy[1])
        half = "far" if side_of(y) == "near" else "near"
        x0, x1 = (COURT_WIDTH / 2, COURT_WIDTH) if x < COURT_WIDTH / 2 else (0.0, COURT_WIDTH / 2)
        y0, y1 = (NET_Y, SERVICE_Y_FAR) if half == "far" else (SERVICE_Y_NEAR, NET_Y)
        return cls(half=half, x0=x0, x1=x1, y0=y0, y1=y1)

    def distances(self, xy) -> tuple[float, float]:
        """`(d_service, d_center)` en m, positivas dentro: |Δy| a la línea de saque y |Δx| a la central."""
        x, y = float(xy[0]), float(xy[1])
        d_service = (self.y1 - y) if self.half == "far" else (y - self.y0)
        d_center = (x - self.x0) if self.x0 == COURT_WIDTH / 2 else (self.x1 - x)
        return d_service, d_center

    def contains(self, xy) -> bool:
        """¿Está el punto en el cuadro (bordes incluidos)? Exige también la mitad del receptor."""
        x, y = float(xy[0]), float(xy[1])
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


def wall_distance(xy) -> tuple[str, float]:
    """Pared más cercana ('left','right','back_near','back_far') y distancia en metros."""
    x, y = float(xy[0]), float(xy[1])
    cands = {
        "left": x,
        "right": COURT_WIDTH - x,
        "back_near": y,
        "back_far": COURT_LENGTH - y,
    }
    name = min(cands, key=cands.get)
    return name, cands[name]
