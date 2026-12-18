"""Renderizador mínimo de pelota para los tests de B-03 (T-140). Sólo tests, sólo numpy.

Dibuja en gris (float32, 0..1) un disco antialiasado de ~10 px a 1080p (radio proporcional al alto) con estela opcional,
sobre un fondo con ruido, con distractores: pelota de pista vecina, reflejo atenuado y mancha grande móvil tipo jugador.
La convención de píxel es la del código: el centro del píxel (fila i, columna j) está en (u, v) = (j, i).
"""

from __future__ import annotations

import numpy as np

from padel.sim import Camera


def scaled_camera(width: int, height: int) -> Camera:
    """`Camera.default()` con `K` escalada a `width × height` (1920×1080 = «1080p»; 3626×1960 = «PV»)."""
    c = Camera.default()
    K = c.K.copy()
    K[0] *= width / c.width
    K[1] *= height / c.height
    return Camera(K=K, R=c.R, C=c.C, width=width, height=height)


def _disc(img: np.ndarray, uv, radius: float, intensity: float) -> None:
    u, v = float(uv[0]), float(uv[1])
    h, w = img.shape
    r = int(np.ceil(radius)) + 2
    j0, j1 = max(0, int(u) - r), min(w, int(u) + r + 1)
    i0, i1 = max(0, int(v) - r), min(h, int(v) + r + 1)
    if j0 >= j1 or i0 >= i1:
        return
    ys, xs = np.mgrid[i0:i1, j0:j1]
    cover = np.clip(radius + 0.5 - np.hypot(xs - u, ys - v), 0.0, 1.0) * intensity
    img[i0:i1, j0:j1] = np.maximum(img[i0:i1, j0:j1], cover.astype(np.float32))


def _blob(img: np.ndarray, uv, sx: float, sy: float, amp: float) -> None:
    h, w = img.shape
    u, v = float(uv[0]), float(uv[1])
    j0, j1 = max(0, int(u - 4 * sx)), min(w, int(u + 4 * sx) + 1)
    i0, i1 = max(0, int(v - 4 * sy)), min(h, int(v + 4 * sy) + 1)
    if j0 >= j1 or i0 >= i1:
        return
    ys, xs = np.mgrid[i0:i1, j0:j1]
    g = amp * np.exp(-(((xs - u) / sx) ** 2 + ((ys - v) / sy) ** 2) / 2)
    img[i0:i1, j0:j1] += g.astype(np.float32)


def render_frame(
    width: int,
    height: int,
    ball_uv=None,
    *,
    radius_1080: float = 5.0,
    trail_from=None,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
    background: float = 0.30,
    blobs=(),
    other_balls=(),
    reflection_uv=None,
    window=None,
) -> np.ndarray:
    """Fotograma gris `(height, width)` float32 (o sólo el recorte `window = (x0, y0, x1, y1)` de él).

    `ball_uv`: centro de la pelota (o `None`); `trail_from`: posición anterior, dibuja una estela de 6 discos que se
    atenúan; `blobs`: manchas gaussianas `(u, v, sx, sy, amplitud)` (jugador); `other_balls`: pelotas de pista vecina
    (mismo brillo); `reflection_uv`: reflejo atenuado (0,45). Con `window` sólo se dibuja y se ruidifica el recorte
    (más barato; las coordenadas siguen siendo las de la imagen entera).
    """
    x0, y0, x1, y1 = window if window is not None else (0, 0, width, height)
    img = np.full((y1 - y0, x1 - x0), background, np.float32)
    if noise > 0:
        rng = rng or np.random.default_rng(0)
        img += (rng.standard_normal(img.shape, dtype=np.float32) * np.float32(noise))

    def sh(uv):
        return (float(uv[0]) - x0, float(uv[1]) - y0)

    for b in blobs:
        _blob(img, sh(b), b[2], b[3], b[4])
    radius = radius_1080 * height / 1080.0
    for uv in other_balls:
        _disc(img, sh(uv), radius, 1.0)
    if reflection_uv is not None:
        _disc(img, sh(reflection_uv), radius, 0.45)
    if ball_uv is not None:
        if trail_from is not None:
            a, b = np.asarray(trail_from, float), np.asarray(ball_uv, float)
            for k in range(1, 7):
                _disc(img, sh(b + (a - b) * k / 7), radius, 1.0 - k / 8)  # de la pelota hacia la posición anterior
        _disc(img, sh(ball_uv), radius, 1.0)
    return np.clip(img, 0.0, 1.0)


def ball_uv_series(cam: Camera, ball_xyz: np.ndarray, border: float = 0.0) -> list[tuple[float, float] | None]:
    """Proyección de la pelota por fotograma; `None` si cae fuera de la imagen (a `border` px del borde)."""
    uv = cam.project(ball_xyz)
    behind = ((ball_xyz - cam.C) @ cam.R.T)[:, 2] <= 0
    out: list[tuple[float, float] | None] = []
    for (u, v), bh in zip(uv, behind, strict=True):
        ok = not bh and border <= u < cam.width - border and border <= v < cam.height - border
        out.append((float(u), float(v)) if ok else None)
    return out
