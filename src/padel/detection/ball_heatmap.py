"""Geometría y decodificación de los mapas de calor de pelota (B-03, T-140). Sólo numpy y scipy: se prueba en el gate.

Convención de píxel única: el centro del píxel (fila `i`, columna `j`) está en `(u, v) = (j, i)` en el espacio original y
en el de entrada. Con el reescalado por área del `Letterbox` (una caja por píxel de salida, con solape fraccionario, como
`INTER_AREA` de OpenCV, que usa la caché) la correspondencia es `x_in = s·(u + ½) − ½ + o` y su inversa exacta.

La entrada es un letterbox: escala uniforme (en cada eje, la del contenido ya redondeado a píxeles enteros) y relleno
centrado. `decode` convierte un mapa de calor en hasta `MAX_CANDIDATES` candidatos `(u, v, score)` en píxeles originales.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

CAND_THRESHOLD = 0.1
MAX_CANDIDATES = 5
SIGMA_ORIGINAL_PX = 7.5  # σ de la diana en píxeles de 1080p (2 px a 288×512; 4 px a 576×1024)


@dataclass(frozen=True)
class Letterbox:
    """Imagen `src_w × src_h` dentro de una entrada `dst_w × dst_h` (escala uniforme + relleno centrado)."""

    src_w: int
    src_h: int
    dst_w: int
    dst_h: int

    def __post_init__(self):
        if min(self.src_w, self.src_h, self.dst_w, self.dst_h) <= 0:
            raise ValueError("tamaños deben ser > 0")

    @property
    def scale(self) -> float:
        return min(self.dst_w / self.src_w, self.dst_h / self.src_h)

    @property
    def content(self) -> tuple[int, int]:
        """Tamaño `(ancho, alto)` del contenido reescalado, en píxeles enteros."""
        s = self.scale
        return (max(1, min(self.dst_w, round(self.src_w * s))), max(1, min(self.dst_h, round(self.src_h * s))))

    @property
    def offset(self) -> tuple[int, int]:
        cw, ch = self.content
        return ((self.dst_w - cw) // 2, (self.dst_h - ch) // 2)

    @property
    def scales(self) -> tuple[float, float]:
        """Escala efectiva por eje (la del reescalado a enteros): igual a `scale` salvo el redondeo."""
        cw, ch = self.content
        return (cw / self.src_w, ch / self.src_h)

    def to_input(self, pts) -> np.ndarray:
        p = np.asarray(pts, float)
        (sx, sy), (ox, oy) = self.scales, self.offset
        return np.stack([sx * (p[..., 0] + 0.5) - 0.5 + ox, sy * (p[..., 1] + 0.5) - 0.5 + oy], axis=-1)

    def to_original(self, pts) -> np.ndarray:
        p = np.asarray(pts, float)
        (sx, sy), (ox, oy) = self.scales, self.offset
        return np.stack([(p[..., 0] + 0.5 - ox) / sx - 0.5, (p[..., 1] + 0.5 - oy) / sy - 0.5], axis=-1)

    def apply(self, img: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Reescala `img` `(src_h, src_w[, c])` por área y la coloca en el lienzo `dst_h × dst_w` rellenado con `fill`."""
        if img.shape[0] != self.src_h or img.shape[1] != self.src_w:
            raise ValueError(f"imagen {img.shape[:2]} ≠ ({self.src_h}, {self.src_w})")
        cw, ch = self.content
        small = resize_area(img, cw, ch)
        out = np.full((self.dst_h, self.dst_w, *img.shape[2:]), fill, dtype=small.dtype)
        ox, oy = self.offset
        out[oy : oy + ch, ox : ox + cw] = small
        return out


def _area_weights(n_src: int, n_dst: int) -> np.ndarray:
    """Matriz `(n_dst, n_src)` de pesos de área: cada píxel de salida promedia el tramo `[j·r, (j+1)·r)` de la fuente."""
    r = n_src / n_dst
    edges = np.arange(n_dst + 1) * r
    lo, hi = edges[:-1, None], edges[1:, None]
    k = np.arange(n_src)[None, :]
    w = np.clip(np.minimum(hi, k + 1) - np.maximum(lo, k), 0.0, None)
    return w / r


def resize_area(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Reescalado por área (promedio ponderado por solape), equivalente a `cv2.INTER_AREA` en la reducción."""
    a = np.asarray(img, np.float32)
    wy = _area_weights(a.shape[0], h).astype(np.float32)
    wx = _area_weights(a.shape[1], w).astype(np.float32)
    tmp = np.tensordot(wy, a, axes=([1], [0]))  # (h, W, ...)
    return np.moveaxis(np.tensordot(wx, tmp, axes=([1], [1])), 0, 1)  # (h, w, ...)


def gaussian_target(shape: tuple[int, int], centre, sigma: float) -> np.ndarray:
    """Diana gaussiana `(h, w)` float32 con pico 1 en `centre = (x, y)` de la entrada; 0 a más de 4σ (menos de 3e-4)."""
    h, w = shape
    cx, cy = float(centre[0]), float(centre[1])
    out = np.zeros((h, w), np.float32)
    r = int(np.ceil(4.0 * sigma))
    j0, j1 = max(0, int(np.floor(cx)) - r), min(w, int(np.floor(cx)) + r + 2)
    i0, i1 = max(0, int(np.floor(cy)) - r), min(h, int(np.floor(cy)) + r + 2)
    if j0 >= j1 or i0 >= i1:
        return out
    ys, xs = np.mgrid[i0:i1, j0:j1]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    g = np.exp(-d2 / (2.0 * sigma**2))
    g[d2 > (4.0 * sigma) ** 2] = 0.0
    out[i0:i1, j0:j1] = g
    return out


def decode(
    heat: np.ndarray, box: Letterbox, threshold: float = CAND_THRESHOLD, max_candidates: int = MAX_CANDIDATES
) -> list[tuple[float, float, float]]:
    """Candidatos `(u, v, score)` en píxeles originales, de mayor a menor `score` (máximo de su componente).

    Componentes conexas (conectividad 8) por encima de `threshold`; centro ponderado por el mapa de calor. Mapa vacío o
    sin nada sobre el umbral → `[]`.
    """
    heat = np.asarray(heat, np.float32)
    if heat.ndim != 2:
        raise ValueError("el mapa de calor debe ser (H, W)")
    mask = heat >= threshold
    if not mask.any():
        return []
    labels, _n = ndimage.label(mask, structure=np.ones((3, 3), int))
    found = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        w = np.where(labels[sl] == k, heat[sl].astype(np.float64), 0.0)
        ys, xs = np.mgrid[sl[0], sl[1]]
        s = w.sum()
        found.append(((w * xs).sum() / s, (w * ys).sum() / s, float(w.max())))
    found.sort(key=lambda c: -c[2])  # estable: a igual `score`, el primero en el orden de lectura
    found = found[:max_candidates]
    orig = box.to_original(np.array([[c[0], c[1]] for c in found]))
    return [(float(orig[k, 0]), float(orig[k, 1]), found[k][2]) for k in range(len(found))]
