"""Lectura de las etiquetas de jugadores de PadelTracker100 (PT100) y su convención de pista (T-132, T-234).

Sólo biblioteca estándar y numpy. Para cada clip hay dos JSON de `labels.zip`:

- `*_homography.json`: por imagen (cada `image_id` aparece dos veces, idéntico) la homografía `H` (imagen → `location_m`),
  el `extent` (zona cubierta, en las unidades de `location_m`) y `location_m`: `{id de anotación de pose: [x, y]}`.
- `*_pose.json` (COCO): una anotación `person` por jugador y fotograma (caja y 17 keypoints) sin identidad de jugador:
  el `id` es único por anotación, no por persona (T-234, PO del sprint 18).

Convención (T-234, `audit_t234` de `research/inventory/datasets.json`): nuestra pista es `p_ours = A·p_pt + b` con
`A = diag(1, −1)` y `b = (b_x, b_y)`; con `b_x = 0` y `b_y = 20`, `to_ours(p, 20) = (x, 20 − y)`. El origen en `y` es
incierto (T-234 estimó `b_y` = 19,035 en F y 19,45 en M); se usa 20 como fila principal y el estimado como control.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from padel.court import CourtCalibration

# 45 934 fotogramas / 1 531,1333 s de la duración del clip en el notebook del dataset (T-234): 30 fps.
FPS = 30.0
EXPECTED_IMAGE_SIZE = (1920, 1080)
N_KEYPOINTS = 17
A_PT_TO_OURS = np.diag([1.0, -1.0])  # p_ours = A·p_pt + b (T-234)
B_X = 0.0
B_Y_CANONICAL = 20.0


@dataclass(frozen=True)
class Player:
    ann_id: int
    loc: np.ndarray  # (2,) `location_m`, convención PT100
    bbox: np.ndarray  # (4,) x1, y1, x2, y2 en px
    kps: np.ndarray  # (17, 3) u, v, visibilidad


@dataclass
class Pt100Clip:
    name: str
    frames: dict[int, list[Player]]  # índice de fotograma → jugadores (por `ann_id`)
    lo: int  # primer y último índice de fotograma de las imágenes de la pose (ambos incluidos)
    hi: int
    H_pt: np.ndarray  # (3, 3) imagen → `location_m`
    extent: tuple[float, float, float, float]  # x0, x1, y0, y1 en las unidades de `location_m`
    image_size: tuple[int, int]
    counts: dict[str, Any]
    k1: float = 0.0  # distorsión radial de la lente (T-270); PT100 no tiene (`load_clip` no lo lee), los tests sí

    def players_in(self, f: int) -> list[Player]:
        return self.frames.get(f, [])


def frame_index(file_name: str, fallback: int) -> int:
    m = re.findall(r"\d+", file_name or "")
    return int(m[-1]) if m else fallback


def to_ours(p, b_y: float = B_Y_CANONICAL, b_x: float = B_X) -> np.ndarray:
    """PT100 → nuestra convención (`A = diag(1, −1)`, `b = (b_x, b_y)`) para puntos (…, 2)."""
    p = np.asarray(p, float)
    return p @ A_PT_TO_OURS.T + np.array([b_x, b_y])


def to_pt(p, b_y: float = B_Y_CANONICAL, b_x: float = B_X) -> np.ndarray:
    """Inversa de `to_ours`."""
    p = np.asarray(p, float)
    return (p - np.array([b_x, b_y])) @ np.linalg.inv(A_PT_TO_OURS).T


def calibration(clip: Pt100Clip, b_y: float = B_Y_CANONICAL) -> CourtCalibration:
    """Calibración nuestra (imagen → pista) del clip: `T_b · H_pt`."""
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = A_PT_TO_OURS, (B_X, b_y)
    return CourtCalibration(H_img2court=T @ clip.H_pt, image_size=clip.image_size, k1=clip.k1)


def inside_extent(clip: Pt100Clip, loc_pt) -> np.ndarray:
    """Máscara (…,) de posiciones PT100 dentro de `extent` (no depende de `b_y`); no finito → fuera."""
    p = np.asarray(loc_pt, float).reshape(-1, 2)
    x0, x1, y0, y1 = clip.extent
    with np.errstate(invalid="ignore"):
        return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)


def _read(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_clip(hom_path: str | Path, pose_path: str | Path, name: str = "") -> Pt100Clip:
    hom = _read(hom_path)["homography"]
    by_image: dict[int, dict] = {}
    dup = 0
    for e in hom:
        iid = int(e["image_id"])
        if iid in by_image:
            dup += 1
            continue
        by_image[iid] = e
    hs = {np.asarray(e["H"], float).tobytes() for e in by_image.values()}
    if len(hs) != 1:
        raise ValueError(f"{name or hom_path}: se esperaba una única H por clip (T-234), hay {len(hs)}")
    H = np.asarray(next(iter(by_image.values()))["H"], float)
    exts = {tuple(float(v) for v in e["extent"]) for e in by_image.values()}
    if len(exts) != 1:
        raise ValueError(f"{name or hom_path}: `extent` no constante ({len(exts)} distintos)")
    extent = next(iter(exts))
    pose = _read(pose_path)
    images = {int(im["id"]): im for im in pose["images"]}
    sizes = {(int(im["width"]), int(im["height"])) for im in images.values()}
    if len(sizes) != 1:
        raise ValueError(f"{name or pose_path}: image_size no constante {sorted(sizes)}")
    idx_of = {iid: frame_index(im.get("file_name", ""), iid) for iid, im in images.items()}
    lo, hi = min(idx_of.values()), max(idx_of.values())
    # Unión por `id` de anotación (las claves de `location_m`), NO por `image_id`: en los datos reales cada entrada de
    # homografía con `image_id = k` lleva las anotaciones de la imagen de pose `k − 1` (offset −1 en las 45 933
    # entradas de F, T-132). El fotograma de un jugador es el de su imagen de pose; la posición, la de su clave.
    loc_of: dict[int, tuple[np.ndarray, int]] = {}
    for iid, e in by_image.items():
        for key, v in e["location_m"].items():
            loc_of[int(key)] = (np.array([float(v[0]), float(v[1])]), iid)
    frames: dict[int, list[Player]] = {}
    pose_without_loc = 0
    offsets: dict[int, set[int]] = {}
    used: set[int] = set()
    for a in pose["annotations"]:
        got = loc_of.get(int(a["id"]))
        if got is None:
            pose_without_loc += 1
            continue
        loc, hom_iid = got
        offsets.setdefault(hom_iid, set()).add(int(a["image_id"]) - hom_iid)
        used.add(int(a["id"]))
        x, y, w, h = (float(v) for v in a["bbox"])
        kps = np.asarray(a["keypoints"], float).reshape(N_KEYPOINTS, 3)
        frames.setdefault(idx_of[int(a["image_id"])], []).append(
            Player(int(a["id"]), loc, np.array([x, y, x + w, y + h]), kps))
    for pl in frames.values():
        pl.sort(key=lambda p: p.ann_id)
    hist: dict[str, int] = {}
    for offs in offsets.values():
        k = str(next(iter(offs))) if len(offs) == 1 else "varios"
        hist[k] = hist.get(k, 0) + 1
    counts = {"images_pose": len(images), "hom_images": len(by_image), "hom_entries": len(hom),
              "hom_duplicate_entries": dup, "loc_keys_without_pose": len(set(loc_of) - used),
              "pose_without_loc": pose_without_loc, "hom_to_pose_image_id_offset": dict(sorted(hist.items()))}
    return Pt100Clip(name or Path(pose_path).stem, frames, lo, hi, H, extent, sizes.pop(), counts)
