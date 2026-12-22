"""Datos de B-03 del lado del vídeo (T-140): medidas de `check-gt`, cortes de plano y (con OpenCV perezoso) lectura.

Las medidas son numpy puro y toman fotogramas como arrays (parches en gris), así que se prueban en el gate sin OpenCV;
el veredicto lo toma `padel.bench.b03.gt_check_verdict`. La lectura de vídeo con OpenCV (`check_data`, caché) importa
`cv2` dentro de cada función.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

OFFSETS = (-15, -5, -2, -1, 0, 1, 2, 5, 15)  # desfases (fotogramas) de `check-gt`
N_SEGMENTS = 10
PER_SEGMENT = 30
MIN_MOVE_PX = 12.0
EDGE_MARGIN = 20
SEARCH_RADIUS = 48
BOX_PAD = 3
CUT_FACTOR = 5.0  # veces la mediana de la diferencia entre fotogramas
CUT_MIN_LEVELS = 20.0  # niveles de gris (0-255)

Point = tuple[float, float]


def select_sample(
    points: Mapping[int, Point],
    n_frames: int,
    *,
    n_segments: int = N_SEGMENTS,
    per_segment: int = PER_SEGMENT,
    seed: int = 0,
    min_move: float = MIN_MOVE_PX,
    margin: int = EDGE_MARGIN,
) -> list[tuple[int, int]]:
    """Muestra `(tramo, t)`: pelota en `t−2`, `t` y `t+2` desplazada ≥ `min_move` px entre `t` y cada vecino.

    `n_segments` tramos iguales del clip, hasta `per_segment` fotogramas por tramo con semilla `seed` (menos si el
    tramo no tiene candidatos; el recuento queda en el resultado de la medida). Lejos `margin` fotogramas de los bordes.
    """
    cands: list[list[int]] = [[] for _ in range(n_segments)]
    for t in range(margin, n_frames - margin):
        if t in points and t - 2 in points and t + 2 in points:
            p = np.asarray(points[t])
            if min(np.hypot(*(p - np.asarray(points[t + k]))) for k in (-2, 2)) >= min_move:
                cands[min(n_segments - 1, t * n_segments // n_frames)].append(t)
    out: list[tuple[int, int]] = []
    for seg, ts in enumerate(cands):
        rng = np.random.default_rng([seed, seg])
        pick = ts if len(ts) <= per_segment else sorted(rng.choice(ts, size=per_segment, replace=False).tolist())
        out += [(seg, int(t)) for t in pick]
    return out


def double_difference(prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """`M = min(|cur − prev|, |cur − nxt|)` suavizado 3×3: deja lo que está en el fotograma central y no en sus vecinos."""
    c = cur.astype(np.float32)
    m = np.minimum(np.abs(c - prev.astype(np.float32)), np.abs(c - nxt.astype(np.float32)))
    return ndimage.uniform_filter(m, size=3, mode="nearest")


def patch_window(cx: float, cy: float, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Recorte `(x0, y0, x1, y1)` (fin excluido) que lee la medida alrededor del centro de la etiqueta."""
    W, H = image_size
    r = SEARCH_RADIUS + 1
    return (max(0, round(cx) - r), max(0, round(cy) - r), min(W, round(cx) + r + 1), min(H, round(cy) + r + 1))


def required_patches(
    boxes: Mapping[int, tuple[float, float, float, float]], sample: Sequence[tuple[int, int]],
    image_size: tuple[int, int], offsets: Sequence[int] = OFFSETS,
) -> dict[int, set[tuple[int, int, int, int]]]:
    """Fotogramas de vídeo que necesita la medida y los recortes de cada uno: una sola pasada secuencial los reúne."""
    need: dict[int, set[tuple[int, int, int, int]]] = {}
    for _, t in sample:
        win = patch_window(boxes[t][0], boxes[t][1], image_size)
        for d in offsets:
            for k in (-2, 0, 2):
                need.setdefault(t + d + k, set()).add(win)
    return need


def gt_motion_probe(
    get_patch: Callable[[int, int, int, int, int], np.ndarray | None],
    boxes: Mapping[int, tuple[float, float, float, float]],
    sample: Sequence[tuple[int, int]],
    image_size: tuple[int, int],
    offsets: Sequence[int] = OFFSETS,
) -> dict[str, Any]:
    """Medidas de «las cajas caen sobre la pelota» con control de desfase, sin modelo.

    `get_patch(i, x0, y0, x1, y1)` devuelve el recorte en gris `[y0:y1, x0:x1]` del fotograma de vídeo `i` (o `None` si
    el fotograma no existe). `boxes[t] = (cx, cy, w, h)` es la caja de la etiqueta `t`. Para cada desfase `d` la caja de
    `t` se aplica al fotograma `t + d`: se busca el pico de `M` en ±48 px del centro y se mide si cae en la caja
    ampliada 3 px (`hit`) y a qué distancia del centro (`med` es la mediana). Devuelve globales y por tramo.
    """
    rows: dict[int, list[tuple[int, float, bool]]] = {d: [] for d in offsets}  # d → (tramo, distancia, hit)
    skipped = {d: 0 for d in offsets}
    for seg, t in sample:
        cx, cy, bw, bh = boxes[t]
        x0, y0, x1, y1 = patch_window(cx, cy, image_size)
        for d in offsets:
            ps = [get_patch(t + d + k, x0, y0, x1, y1) for k in (-2, 0, 2)]
            if any(p is None for p in ps):
                skipped[d] += 1
                continue
            m = double_difference(*ps)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            inside = np.hypot(xs - cx, ys - cy) <= SEARCH_RADIUS
            m = np.where(inside, m, -1.0)
            iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
            px, py = x0 + ix, y0 + iy
            hit = abs(px - cx) <= bw / 2 + BOX_PAD and abs(py - cy) <= bh / 2 + BOX_PAD
            rows[d].append((seg, float(np.hypot(px - cx, py - cy)), bool(hit)))

    def summarize(sel) -> dict[str, Any]:
        n = len(sel)
        return {
            "n": n,
            "hit": float(np.mean([h for _, _, h in sel])) if n else None,
            "med": float(np.median([dist for _, dist, _ in sel])) if n else None,
        }

    segs = sorted({s for s, _ in sample})
    return {
        "offsets": list(offsets),
        "n_sample": len(sample),
        "skipped": {str(d): skipped[d] for d in offsets},
        "global": {str(d): summarize(rows[d]) for d in offsets},
        "per_segment": {str(s): {str(d): summarize([x for x in rows[d] if x[0] == s]) for d in offsets} for s in segs},
    }


# --- cortes de plano -----------------------------------------------------------------------------------------------
def frame_diffs(small: np.ndarray) -> np.ndarray:
    """Diferencia media absoluta entre fotogramas consecutivos de `small` `(n, 36, 64)` en niveles 0-255; `d[i]` es la
    diferencia entre `i−1` e `i` (`d[0] = 0`)."""
    s = np.asarray(small, np.float32)
    d = np.zeros(len(s))
    if len(s) > 1:
        d[1:] = np.abs(s[1:] - s[:-1]).reshape(len(s) - 1, -1).mean(axis=1)
    return d


def cuts_from_diffs(diffs: np.ndarray) -> list[int]:
    """Fotogramas `c` que abren un plano nuevo: `diffs[c]` supera 5× la mediana del clip **y** 20 niveles."""
    d = np.asarray(diffs, float)
    if d.size < 2:
        return []
    thr = max(CUT_FACTOR * float(np.median(d[1:])), CUT_MIN_LEVELS)
    return [int(i) for i in range(1, len(d)) if d[i] > thr]


# --- vídeo (OpenCV perezoso: el decodificador con el que los autores extrajeron sus fotogramas) -------------------
def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _open(path: str | Path):
    import cv2  # perezoso: sólo en el PC (extra `gpu`)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"no se puede abrir el vídeo {Path(path).name}")
    return cv2, cap


def _gray_frames(path: str | Path):
    """Fotogramas en gris por decodificación secuencial (índice, imagen)."""
    cv2, cap = _open(path)
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield i, (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame)
            i += 1
    finally:
        cap.release()


def check_data(video: str | Path, expect: Mapping[str, Any]) -> dict[str, Any]:
    """Comprobaciones de `check-data` sobre un vídeo: SHA-256, 1920×1080, fps y **recuento por decodificación completa**.

    `expect`: `sha256`, `width`, `height`, `fps`, `frames`. `errors` lista cada discrepancia; sin remuestrear.
    """
    cv2, cap = _open(video)
    try:
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        }
    finally:
        cap.release()
    n = sum(1 for _ in _gray_frames(video))
    sha = file_sha256(video)
    errors: list[str] = []
    if sha != expect["sha256"]:
        errors.append(f"SHA-256 {sha[:12]} ≠ {expect['sha256'][:12]} del inventario")
    if (info["width"], info["height"]) != (expect["width"], expect["height"]):
        errors.append(f"tamaño {info['width']}×{info['height']} ≠ {expect['width']}×{expect['height']}")
    if abs(info["fps"] - expect["fps"]) > 0.01:
        errors.append(f"fps {info['fps']} ≠ {expect['fps']}")
    if n != expect["frames"]:
        errors.append(f"fotogramas decodificados {n} ≠ {expect['frames']}")
    return {"name": Path(video).name, "sha256": sha, **info, "decoded_frames": n, "errors": errors}


def collect_patches(
    video: str | Path, need: Mapping[int, set[tuple[int, int, int, int]]]
) -> dict[tuple[int, int, int, int, int], np.ndarray]:
    """Una pasada secuencial: `{(fotograma, x0, y0, x1, y1): recorte en gris}` de lo que pide `required_patches`."""
    out: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    last = max(need) if need else -1
    for i, g in _gray_frames(video):
        if i > last:
            break
        for x0, y0, x1, y1 in need.get(i, ()):
            out[(i, x0, y0, x1, y1)] = g[y0:y1, x0:x1].astype(np.float32).copy()
    return out


def patch_getter(store: Mapping[tuple[int, int, int, int, int], np.ndarray]):
    """`get_patch` de `gt_motion_probe` sobre lo reunido por `collect_patches` (`None` si el fotograma no existe)."""

    def get_patch(i: int, x0: int, y0: int, x1: int, y1: int):
        return store.get((i, x0, y0, x1, y1))

    return get_patch
