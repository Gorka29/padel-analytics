"""Render sintético de las líneas de la pista sobre la cámara de `padel.sim` (T-111).

Da imágenes en gris con verdad exacta para probar el refinado de la calibración por las líneas
(`padel.court_lines`) y el aviso de cámara movida. Sólo lo usan tests y scripts de evaluación.

Convención de píxel: el centro del píxel de la fila `i`, columna `j` está en `(u, v) = (j, i)` y
cubre `[j-½, j+½] × [i-½, i+½]`.

Modelo de la línea: tira rectangular de 5 cm en el suelo (los extremos se alargan media anchura para
cerrar las esquinas). En la imagen la limitan 4 rectas; la intensidad es `Π_k Φ(s_k / psf)`, con `s_k`
la distancia con signo (px, positiva dentro) a cada recta y `Φ` la normal estándar: el desenfoque óptico
va ANTES de integrar el píxel (4×4 submuestras). Un render nítido (desenfoque después de integrar) deja
sin posición subpíxel observable una línea de 0,4 px y sesga el centroide ~0,3 px (≈ 4 cm en el fondo
lejano).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.special import ndtr

from padel.court import COURT_LINES
from padel.sim import NET_HEIGHT, Camera, player_bbox

LINE_HALF_WIDTH_M = 0.025  # media anchura de la línea (5 cm de ancho)
PSF_SIGMA_PX = 0.7  # desenfoque óptico gaussiano (σ, px)
SUPERSAMPLE = 4
NET_TAPE_M = 0.05  # cinta blanca superior de la red
NET_GRAY = 50.0
NET_TAPE_GRAY = 230.0
GLASS_REFLECTION = 0.30  # contraste relativo del reflejo del cristal del fondo
NEIGHBOR_OFFSET_M = 11.5  # pista vecina desplazada en x

Segment = tuple[tuple[float, float], tuple[float, float]]

_FLOOR_NAMES = ("back_near", "side_right", "back_far", "side_left", "net", "service_near",
                "service_far", "center")


def floor_lines() -> dict[str, Segment]:
    """Líneas pintadas en el suelo (las de `COURT_LINES` sin la red, que no está pintada)."""
    return {n: seg for n, seg in zip(_FLOOR_NAMES, COURT_LINES, strict=True) if n != "net"}


def mirrored_lines(y_glass: float = 20.0) -> dict[str, Segment]:
    """Las líneas reflejadas en el cristal del fondo lejano (`y → 2·y_glass − y`)."""
    return {n: ((a[0], 2 * y_glass - a[1]), (b[0], 2 * y_glass - b[1]))
            for n, (a, b) in floor_lines().items()}


def shifted_lines(dx: float = NEIGHBOR_OFFSET_M) -> dict[str, Segment]:
    """Las líneas de una pista vecina desplazada `dx` m en `x`."""
    return {n: ((a[0] + dx, a[1]), (b[0] + dx, b[1])) for n, (a, b) in floor_lines().items()}


def _strip_edges(cam: Camera, seg: Segment, half_width: float):
    """Las 4 rectas imagen (4, 3) de la tira, normalizadas y positivas dentro; y sus 4 vértices."""
    a, b = np.array(seg[0], float), np.array(seg[1], float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    h = half_width
    ground = np.array([a - d * h - n * h, b + d * h - n * h, b + d * h + n * h, a - d * h + n * h])
    xyz = np.c_[ground, np.zeros(4)]
    depth = (xyz - cam.C) @ cam.R.T[:, 2]
    if np.any(depth <= 1e-6):
        return None, None  # parte de la línea queda detrás de la cámara
    uv = cam.project(xyz)
    centroid = np.r_[uv.mean(axis=0), 1.0]
    edges = np.empty((4, 3))
    for k in range(4):
        l = np.cross(np.r_[uv[k], 1.0], np.r_[uv[(k + 1) % 4], 1.0])
        l = l / np.hypot(l[0], l[1])
        edges[k] = l if l @ centroid >= 0 else -l
    return edges, uv


def _signed(edges: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return edges[:, 0, None] * u[None] + edges[:, 1, None] * v[None] + edges[:, 2, None]


def floor_line_coverage(
    cam: Camera,
    lines: Mapping[str, Segment] | None = None,
    *,
    half_width_m: float = LINE_HALF_WIDTH_M,
    psf_px: float = PSF_SIGMA_PX,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Cobertura (alto, ancho) float32 en [0, 1] de las líneas del suelo vistas por `cam`.

    `psf_px = 0` da la tira nítida (sólo para probar el render). Sólo se evalúan los píxeles de la banda
    `min_k s_k > -(4·psf + 1,5)` de alguna línea.
    """
    lines = floor_lines() if lines is None else lines
    H, W = cam.height, cam.width
    cov = np.zeros((H, W), np.float32)
    margin = 4.0 * psf_px + 1.5
    off = (np.arange(supersample) + 0.5) / supersample - 0.5
    ou, ov = np.meshgrid(off, off)
    ou, ov = ou.ravel(), ov.ravel()
    for seg in lines.values():
        edges, uv = _strip_edges(cam, seg, half_width_m)
        if edges is None:
            continue
        j0 = max(int(np.floor(uv[:, 0].min() - margin - 1)), 0)
        j1 = min(int(np.ceil(uv[:, 0].max() + margin + 1)), W - 1)
        i0 = max(int(np.floor(uv[:, 1].min() - margin - 1)), 0)
        i1 = min(int(np.ceil(uv[:, 1].max() + margin + 1)), H - 1)
        if j1 < j0 or i1 < i0:
            continue
        ii, jj = np.mgrid[i0:i1 + 1, j0:j1 + 1]
        s = _signed(edges, jj.ravel().astype(float), ii.ravel().astype(float))
        sel = s.min(axis=0) > -margin
        if not sel.any():
            continue
        pi, pj = ii.ravel()[sel], jj.ravel()[sel]
        u = pj[:, None] + ou[None]
        v = pi[:, None] + ov[None]
        sub = _signed(edges, u.ravel(), v.ravel())  # (4, n*16)
        val = ndtr(sub / psf_px).prod(axis=0) if psf_px > 0 else (sub > 0).all(axis=0).astype(float)
        val = val.reshape(len(pi), -1).mean(axis=1).astype(np.float32)
        cov[pi, pj] = np.maximum(cov[pi, pj], val)
    return cov


def _fill_convex(img: np.ndarray, uv: np.ndarray, value: float) -> None:
    """Rellena con `value` los píxeles cuyo centro cae dentro del polígono convexo `uv` (4, 2)."""
    H, W = img.shape
    j0, j1 = max(int(np.ceil(uv[:, 0].min())), 0), min(int(np.floor(uv[:, 0].max())), W - 1)
    i0, i1 = max(int(np.ceil(uv[:, 1].min())), 0), min(int(np.floor(uv[:, 1].max())), H - 1)
    if j1 < j0 or i1 < i0:
        return
    ii, jj = np.mgrid[i0:i1 + 1, j0:j1 + 1]
    area = 0.0
    for k in range(len(uv)):
        p, q = uv[k], uv[(k + 1) % len(uv)]
        area += p[0] * q[1] - q[0] * p[1]
    sign = 1.0 if area > 0 else -1.0
    inside = np.ones(ii.shape, bool)
    for k in range(len(uv)):
        p, q = uv[k], uv[(k + 1) % len(uv)]
        e = (q[0] - p[0]) * (ii - p[1]) - (q[1] - p[1]) * (jj - p[0])
        inside &= sign * e >= 0
    img[i0:i1 + 1, j0:j1 + 1][inside] = value


def court_frame(
    coverage: np.ndarray,
    rng: np.random.Generator,
    cam: Camera,
    *,
    background: float = 90.0,
    contrast: float = 130.0,
    noise_sigma: float = 8.0,
    players: bool = True,
    net: bool = True,
    decoys: Sequence[tuple[np.ndarray, float]] | None = None,
) -> np.ndarray:
    """Fotograma en gris (alto, ancho) float32: fondo con sombreado suave + líneas + oclusores + ruido.

    - `decoys`: coberturas precalculadas con su peso (fracción del contraste), p. ej. el reflejo del
      cristal (`mirrored_lines`, 0,30) o una pista vecina (`shifted_lines`, 1,0).
    - Jugadores: 4 cajas de `player_bbox` rellenas de un gris uniforme `U(30, 240)` (incluye ropa
      blanca): uno sobre la línea de saque cercana, otro sobre la lejana, los otros dos al azar.
    - Red: cuadrilátero gris 50 entre el suelo y `NET_HEIGHT` en `y = 10`, con la cinta superior blanca.
    - Ruido gaussiano i.i.d. de desviación `noise_sigma` (niveles de gris).
    """
    H, W = coverage.shape
    cov = coverage
    for extra, weight in decoys or ():
        cov = np.maximum(cov, np.float32(weight) * extra)
    shade = (background + 20.0 * (np.arange(W) / W - 0.5)).astype(np.float32)
    img = np.broadcast_to(shade, (H, W)).copy()
    img += np.float32(contrast) * cov
    if net:
        xs = (0.0, 10.0)
        body = np.array([[xs[0], 10.0, 0.0], [xs[1], 10.0, 0.0],
                         [xs[1], 10.0, NET_HEIGHT], [xs[0], 10.0, NET_HEIGHT]])
        tape = body.copy()
        tape[:2, 2] = NET_HEIGHT - NET_TAPE_M
        tape[2:, 2] = NET_HEIGHT
        _fill_convex(img, cam.project(body), NET_GRAY)
        _fill_convex(img, cam.project(tape), NET_TAPE_GRAY)
    if players:
        ys = (3.05 + rng.uniform(-0.2, 0.2), 16.95 + rng.uniform(-0.2, 0.2),
              rng.uniform(0.5, 9.5), rng.uniform(10.5, 19.5))
        xs_p = rng.uniform(0.5, 9.5, 4)
        grays = rng.uniform(30.0, 240.0, 4)
        for x, y, g in zip(xs_p, ys, grays, strict=True):
            x1, y1, x2, y2 = player_bbox(cam, (float(x), float(y)))
            j0, j1 = int(np.ceil(x1)), int(np.floor(x2))
            i0, i1 = int(np.ceil(y1)), int(np.floor(y2))
            if j1 >= j0 and i1 >= i0:
                img[i0:i1 + 1, j0:j1 + 1] = np.float32(g)
    if noise_sigma > 0:
        img += rng.standard_normal(img.shape, dtype=np.float32) * np.float32(noise_sigma)
    return img
