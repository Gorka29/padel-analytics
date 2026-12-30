"""Imágenes sintéticas en color para T-307: pista azul y cuatro personas vestidas, vistas por la cámara de `padel.sim`.

La luz es una ganancia por mitad de pista, un tinte cálido opcional en una de ellas y un gradiente opcional de un
lateral a otro. Cada persona se pinta con la luz del punto en que está; el suelo, con la de cada píxel.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from player_scenarios import add_descriptors, desc_latents, mix_frames, origin_frames

from padel.court import NET_Y, CourtCalibration
from padel.sim import Camera, player_bbox
from padel.tracking.clothing import _doubtful, _segments
from padel.tracking.players import PlayerTracker
from padel.types import PLAYER_IDS, FrameDetections, PlayerDetection

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
FLOOR = (45, 95, 160)
SKIN = (195, 145, 115)
SHOES = (60, 60, 60)
PANTS = (35, 35, 45)  # los cuatro igual: el caso más difícil
WHITE = (195, 195, 195)
SHIRTS = {"P1": WHITE, "P2": WHITE, "P3": (40, 70, 175), "P4": (185, 45, 45)}
NOISE_SIGMA = 6.0
BOX_NOISE_PX = 1.5
WARM = (1.15, 1.0, 0.82)
# (desde, hasta, color) en fracción del alto de la caja; la ropa queda entre 0,20 y 0,80 del ancho
_BODY = ((0.00, 0.15, "skin"), (0.15, 0.50, "shirt"), (0.50, 0.80, "pants"), (0.80, 0.95, "skin"),
         (0.95, 1.00, "shoes"))


@dataclass(frozen=True)
class Light:
    near: float = 1.0
    far: float = 1.0
    warm: str | None = None  # "near" | "far"
    lateral: float = 0.0  # ±fracción de x = 0 a x = 10

    def at(self, x: float, y: float) -> np.ndarray:
        half = "near" if y < NET_Y else "far"
        gain = (self.near if half == "near" else self.far) * (1.0 + self.lateral * (np.clip(x, 0, 10) - 5.0) / 5.0)
        return gain * np.array(WARM if self.warm == half else (1.0, 1.0, 1.0))


@functools.cache
def _ground() -> np.ndarray:
    """(H, W, 2) punto de la pista que ve cada píxel."""
    u, v = np.meshgrid(np.arange(CAM.width, dtype=float), np.arange(CAM.height, dtype=float))
    return CALIB.to_court(np.c_[u.ravel(), v.ravel()]).reshape(CAM.height, CAM.width, 2)


@functools.cache
def _floor(light: Light) -> np.ndarray:
    xy = _ground()
    x = np.clip(np.nan_to_num(xy[..., 0]), 0.0, 10.0)
    near = xy[..., 1] < NET_Y
    gain = np.where(near, light.near, light.far) * (1.0 + light.lateral * (x - 5.0) / 5.0)
    img = gain[..., None] * np.array(FLOOR, float)
    if light.warm is not None:
        img[near == (light.warm == "near")] *= WARM
    return np.clip(img, 0, 255).astype(np.int16)


@functools.cache
def _noise_bank() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(307)
    return tuple(np.rint(rng.normal(0.0, NOISE_SIGMA, (CAM.height, CAM.width, 3))).astype(np.int16)
                 for _ in range(12))


def _fill(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, color) -> None:
    h, w = img.shape[:2]
    a, b = max(int(np.ceil(x1)), 0), min(int(np.floor(x2)) + 1, w)
    c, d = max(int(np.ceil(y1)), 0), min(int(np.floor(y2)) + 1, h)
    if a < b and c < d:
        img[c:d, a:b] = np.clip(color, 0, 255).astype(np.int16)


def render(people: list[tuple[str, tuple[float, float]]], light: Light, k: int = 0) -> np.ndarray:
    """Fotograma RGB uint8 con `people` = [(pid, (x, y))]; los más lejanos se pintan antes. `k` elige el ruido."""
    img = _floor(light).copy()
    for pid, xy in sorted(people, key=lambda p: -p[1][1]):
        x1, y1, x2, y2 = player_bbox(CAM, xy, clip=False)
        w, h = x2 - x1, y2 - y1
        gain = light.at(*xy)
        colors = {"skin": SKIN, "shirt": SHIRTS[pid], "pants": PANTS, "shoes": SHOES}
        for top, bottom, part in _BODY:
            _fill(img, x1 + 0.2 * w, y1 + top * h, x1 + 0.8 * w, y1 + bottom * h, gain * np.array(colors[part], float))
    bank = _noise_bank()
    return np.clip(img + bank[k % len(bank)], 0, 255).astype(np.uint8)


def noisy_box(xy, rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Caja de detector: la proyectada más `BOX_NOISE_PX` de error por borde."""
    return tuple(float(v) for v in np.asarray(player_bbox(CAM, xy)) + rng.normal(0.0, BOX_NOISE_PX, 4))


def isolated_crops(half: str, light: Light, n: int, seed: int = 0):
    """`n` imágenes con las cuatro personas separadas en la mitad `half`: genera `(imagen, cajas)` en orden P1–P4."""
    rng = np.random.default_rng((seed, half == "far"))
    lo, hi = (2.5, 9.0) if half == "near" else (11.0, 19.0)
    for k in range(n):
        xs = rng.permutation([1.5, 3.8, 6.2, 8.5]) + rng.uniform(-0.25, 0.25, 4)
        spots = [(float(x), float(rng.uniform(lo, hi))) for x in xs]
        image = render(list(zip(PLAYER_IDS, spots, strict=True)), light, k)
        yield image, [noisy_box(xy, rng) for xy in spots]


# ------------------------------------------------------------- descriptores simulados (T-244) y oráculos


def tracked(t, observed, seed: int, noise: float):
    """`(frames con origen y sin descriptor, salida de `main` con team_fix, correcciones)`."""
    frames = mix_frames(CAM, t, observed, seed, noise)
    tracker = PlayerTracker(CALIB, team_fix=True)
    for fd in frames:
        tracker.update(fd)
    return frames, tracker.result(), list(tracker.team_fixes)


def describe_frames(frames, truth, seed: int, mode: str, latents=None) -> list[FrameDetections]:
    """Copia de `frames` con descriptores simulados (los originales se comparten y no se tocan)."""
    out = [FrameDetections(fd.frame, fd.t, [PlayerDetection(d.bbox, d.conf, d.keypoints, track_id=d.track_id)
                                            for d in fd.players]) for fd in frames]
    kw = {"people_xy": [truth[p] for p in PLAYER_IDS]} if mode == "contaminado" else {}
    return add_descriptors(out, mode, seed, 4, latents=latents, **kw)


def shared_latents(kind: str) -> np.ndarray:
    """`p1p2`: P1 y P2 visten igual; `all`: los cuatro."""
    lat = desc_latents(4)
    if kind == "p1p2":
        lat[1] = lat[0]
    else:
        lat[:] = lat[0]
    return lat


def false_claims(track, frames, decisions) -> list[str]:
    """SC4: afirmaciones falsas de las decisiones en TODO lo que cubren: cada tramo limpio entre `cut_frame` y
    `end_frame`. Verdad = el origen de la detección: la pareja es falsa si un nombre está en alguien de la otra pareja;
    los compañeros, si está en otro."""
    origin = origin_frames(track, frames)
    number = [int(f) for f in track.frames]
    bad, closures = _doubtful(np.asarray(track.times, float), [track.positions[p] for p in PLAYER_IDS])
    segments = _segments(bad, closures)
    out = []
    for d in decisions:
        lo, hi = number.index(d.cut_frame), number.index(d.end_frame)
        for a, b in segments:
            a, b = max(a, lo), min(b, hi)
            for i, pid in enumerate(PLAYER_IDS):
                seg = origin[pid][a:b + 1]
                seg = seg[seg >= 0]
                team = "T1" if i < 2 else "T2"
                if d.pair and (seg // 2 != i // 2).any():
                    out.append(f"pareja {pid} en {number[a]}-{number[b]}: {int((seg // 2 != i // 2).sum())} fotogramas")
                if d.mates[team] and (seg != i).any():
                    out.append(f"compañero {pid} en {number[a]}-{number[b]}: {int((seg != i).sum())} fotogramas")
    return out


def scene_image(observed: dict[str, np.ndarray], k: int, light: Light) -> np.ndarray:
    """Fotograma `k` de un escenario: sólo se pintan los que se ven (tras la valla, no)."""
    people = [(p, (float(observed[p][k, 0]), float(observed[p][k, 1]))) for p in PLAYER_IDS
              if np.isfinite(observed[p][k]).all()]
    return render(people, light, k)
