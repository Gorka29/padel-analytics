"""T-266: mejora medida de una segunda cámara en el fondo opuesto, simulada con `padel.sim` (fuera del gate).

Estudio de investigación: NO cambia el pipeline, `src/` ni `detections.jsonl`. La segunda cámara es un giro de 180°
de la primera alrededor de la vertical por el centro de la pista (`opposite`). Mide, con los rallies de las semillas
0–9 (`simulate_rally`, 30 fps): (a) error del punto de apoyo de los jugadores de la mitad lejana con una y con dos
cámaras; (b) fracción de fotogramas con algún jugador ocluido; (c) error de la posición 3D de la pelota en el aire por
triangulación con ruido de 1 y 2 px y desfase entre cámaras de 0, 5 y 20 ms; y tres extras (E1–E3).
Diseño: `docs/designs/T-266.md`. Informe: `docs/research/T266_SECOND_CAMERA.md`.

Uso: `.venv/bin/python scripts/research/t266_two_cameras.py` (la tabla va a stdout, sin hora ni rutas, idéntica en
cada ejecución; el tiempo total, a stderr). Sólo `numpy` y `padel`.
"""

from __future__ import annotations

import warnings

import numpy as np

from padel.court import CourtCalibration, G
from padel.sim import Camera

FPS = 30.0
SEEDS = tuple(range(10))
PLAYERS = ("P1", "P2", "P3", "P4")
S_ROT = np.diag([-1.0, -1.0, 1.0])  # giro de 180° alrededor de la vertical
B_ROT = np.array([10.0, 20.0, 0.0])  # X' = S·X + b: el centro de la pista (5; 10) queda fijo
USEFUL_P95_M = 0.20  # regla de lectura (fijada antes de medir): útil si p95 ≤ 20 cm; inútil si mediana > 20 cm


# ------------------------------------------------------------------ cámaras


def configs() -> dict[str, Camera]:
    """Las cámaras «realistas» de T-038 (la cámara 2 de cada una es `opposite`)."""
    d = Camera.default()
    return {"default": d, "corner": Camera.corner(), "roll+5": d.rotated(roll_deg=5.0),
            "roll-5": d.rotated(roll_deg=-5.0)}


def opposite(cam: Camera) -> Camera:
    """Cámara del fondo opuesto: giro de 180° alrededor de la vertical por (5; 10); misma K, tamaño y altura.

    `C' = S·C + b`, `R' = R·S`, de modo que `cam'.project(S·X + b) == cam.project(X)` y `det R' = +1`
    (un reflejo en y = 10 daría det −1: una cámara imposible)."""
    return Camera(K=cam.K.copy(), R=cam.R @ S_ROT, C=S_ROT @ cam.C + B_ROT, width=cam.width, height=cam.height)


def setup(cam: Camera, rng: np.random.Generator | None = None, click_sigma: float = 0.0):
    """(calibración, cámara recuperada) como en T-038; con `click_sigma` los clics llevan ruido gaussiano (E2)."""
    pts = cam.reference_image_points()
    if click_sigma > 0 and rng is not None:
        pts = {n: (u + click_sigma * rng.normal(), v + click_sigma * rng.normal()) for n, (u, v) in pts.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calib = CourtCalibration.from_points(pts, image_size=(cam.width, cam.height))
    return calib, calib.camera()


# ------------------------------------------------------------------ pelota (c)


def flight_frames(rally) -> tuple[np.ndarray, dict[str, int]]:
    """Fotogramas k en vuelo libre: sin evento (de cualquier tipo) con t ∈ [t_{k−1}, t_{k+1}], z > 0 en k−1, k, k+1
    y residuo de la parábola ‖X_{k+1} − 2X_k + X_{k−1} + (g/fps²)ẑ‖∞ ≤ 1e-9 m. Devuelve también los excluidos por
    cada motivo (en ese orden de prueba)."""
    t, X, fps = rally.t, rally.ball_xyz, rally.fps
    ev_t = np.array([e.t for e in rally.events], float)
    res = X[2:] - 2 * X[1:-1] + X[:-2]
    res[:, 2] += G / fps ** 2
    resid = np.abs(res).max(axis=1)
    keep: list[int] = []
    counts = {"evento": 0, "z<=0": 0, "residuo": 0}
    for k in range(1, len(t) - 1):
        if np.any((ev_t >= t[k - 1] - 1e-9) & (ev_t <= t[k + 1] + 1e-9)):
            counts["evento"] += 1
        elif not np.all(X[k - 1:k + 2, 2] > 0):
            counts["z<=0"] += 1
        elif resid[k - 1] > 1e-9:
            counts["residuo"] += 1
        else:
            keep.append(k)
    return np.array(keep, int), counts


def velocity_at(X: np.ndarray, ks: np.ndarray, fps: float) -> np.ndarray:
    """Velocidad en t_k por diferencia central; exacta para la parábola sin arrastre de `simulate_ball`."""
    return (X[ks + 1] - X[ks - 1]) * fps / 2.0


def ball_at(X: np.ndarray, ks: np.ndarray, delta, fps: float) -> np.ndarray:
    """Posición de la pelota en t_k + Δ: `X_k + v_k·Δ − ½gΔ²ẑ`, exacta para |Δ| ≤ 1/fps en fotogramas en vuelo."""
    d = np.broadcast_to(np.asarray(delta, float), np.shape(ks))[:, None]
    p = X[ks] + velocity_at(X, ks, fps) * d
    p[:, 2] -= 0.5 * G * d[:, 0] ** 2
    return p


def visible(cam: Camera, pts: np.ndarray) -> np.ndarray:
    """Pelota delante de la cámara y dentro de la imagen (criterio de `_rally_frames`)."""
    pts = np.atleast_2d(pts)
    front = ((pts - cam.C) @ cam.R.T)[:, 2] > 0
    uv = cam.project(pts)
    return front & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)


def triangulate(P1: np.ndarray, P2: np.ndarray, uv1: np.ndarray, uv2: np.ndarray,
                size: tuple[int, int]) -> np.ndarray:
    """DLT de dos vistas (N puntos) con los píxeles condicionados al estilo de Hartley (centro de la imagen y
    escala fija `max(w, h)/2`: con un solo punto por vista no hay centroide que usar)."""
    w, h = size
    s = max(w, h) / 2.0
    T = np.array([[1 / s, 0, -w / 2 / s], [0, 1 / s, -h / 2 / s], [0, 0, 1.0]])
    rows = []
    for P, uv in ((P1, uv1), (P2, uv2)):
        Pn = T @ P
        uvn = (np.c_[uv, np.ones(len(uv))] @ T.T)[:, :2]
        rows.append(uvn[:, 0:1, None] * Pn[2] - Pn[0])
        rows.append(uvn[:, 1:2, None] * Pn[2] - Pn[1])
    A = np.concatenate(rows, axis=1)  # (N, 4, 4)
    X = np.linalg.svd(A)[2][:, -1, :]
    return X[:, :3] / X[:, 3:4]


def ball_errors(X: np.ndarray, ks: np.ndarray, fps: float, cams, Ps, noise: np.ndarray, sigma: float, delta,
                interp: bool = False):
    """Error 3D (N×3, m) de triangular la pelota de los fotogramas `ks` con la vista 2 retrasada Δ.

    `noise` (N, ≥2, 2): ruido normal unitario de la vista 1, de la vista 2 en t_k + Δ y (E3) de la vista 2 en
    t_{k−1} + Δ. Con `interp` (E3) la vista 2 se lleva a t_k interpolando linealmente entre las dos observaciones
    (pesos Δ·fps y 1 − Δ·fps). Devuelve (error de los visibles, máscara de visibles)."""
    cam1, cam2 = cams
    Xk = X[ks]
    d = np.broadcast_to(np.asarray(delta, float), ks.shape)
    p2 = ball_at(X, ks, d, fps)
    ok = visible(cam1, Xk) & visible(cam2, p2)
    uv1 = cam1.project(Xk) + sigma * noise[:, 0]
    obs = cam2.project(p2) + sigma * noise[:, 1]
    if interp:
        pa = ball_at(X, ks, d - 1.0 / fps, fps)
        ok &= visible(cam2, pa)
        w = (d * fps)[:, None]
        obs = w * (cam2.project(pa) + sigma * noise[:, 2]) + (1 - w) * obs
    Xh = triangulate(Ps[0], Ps[1], uv1[ok], obs[ok], (cam1.width, cam1.height))
    return Xh - Xk[ok], ok
