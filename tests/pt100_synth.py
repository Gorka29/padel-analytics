"""Clip PT100 sintético (T-132): jugadores de `player_scenarios` proyectados con la «cámara TV» de T-234 y escritos
como `*_homography.json` + `*_pose.json` con el esquema real (H en la convención de PT100 con b_y = 20,
`location_m` = media de tobillos proyectada al suelo, claves = `id` de anotación; cada `image_id` dos veces)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padel.bench.pt100 import FPS, to_pt
from padel.court import REFERENCE_POINTS, apply_homography, fit_homography
from padel.sim import Camera, player_bbox, player_keypoints

FOCAL = 2200.0
IMAGE = (1920, 1080)


def tv_camera() -> Camera:
    C = np.array([5.0, -15.5, 7.6])
    f = np.array([5.0, 10.0, 0.0]) - C
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    K = np.array([[FOCAL, 0, 960.0], [0, FOCAL, 540.0], [0, 0, 1]])
    return Camera(K=K, R=np.vstack([right, down, f]), C=C, width=IMAGE[0], height=IMAGE[1])


def court_homography(cam: Camera) -> np.ndarray:
    """Imagen → pista (nuestra convención)."""
    ref = np.array(list(REFERENCE_POINTS.values()), float)
    return fit_homography(cam.project(np.c_[ref, np.zeros(len(ref))]), ref)


@dataclass
class Synth:
    hom: Path
    pose: Path
    cam: Camera
    H_ours: np.ndarray
    truth: dict[int, dict[int, int]]  # fotograma → {ann_id: índice de jugador 0..3, −1 = persona extra}
    n_frames: int


def write_clip(tmp: Path, players: dict[str, np.ndarray], *, kp_sigma_px: float = 0.0, seed: int = 0,
               extras: dict[int, list[tuple[float, float]]] | None = None, name: str = "Synth_1",
               extent=(0.0, 10.0, 0.0, 20.0), b_y: float = 20.0) -> Synth:
    """`players`: pid → (N, 2) posiciones en nuestra convención (NaN = el jugador no está en ese fotograma)."""
    cam = tv_camera()
    Hc = court_homography(cam)
    T_ours2pt = np.array([[1.0, 0, 0], [0, -1.0, b_y], [0, 0, 1.0]])
    H_pt = T_ours2pt @ Hc
    rng = np.random.default_rng(seed)
    keys = list(players)
    n = len(next(iter(players.values())))
    hom, images, anns, truth = [], [], [], {}
    ann_id = 0
    for k in range(n):
        people = [(i, players[p][k]) for i, p in enumerate(keys) if not np.isnan(players[p][k]).any()]
        people += [(-1, np.array(xy)) for xy in (extras or {}).get(k, [])]
        order = rng.permutation(len(people))
        loc, truth[k] = {}, {}
        for j in order:
            i, xy = people[j]
            ann_id += 1
            kps = np.array(player_keypoints(cam, xy), float)
            if kp_sigma_px:
                kps[:, :2] += rng.normal(0, kp_sigma_px, (17, 2))
            vis = np.where(kps[:, 2] > 0, 2.0, 0.0)
            x1, y1, x2, y2 = player_bbox(cam, xy)
            flat = np.c_[kps[:, :2], vis].ravel().tolist()
            anns.append({"id": ann_id, "image_id": k + 1, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "keypoints": flat, "num_keypoints": 17})
            ankle = kps[15:17, :2].mean(axis=0)
            loc[str(ann_id)] = to_pt(apply_homography(Hc, ankle)[0], b_y).tolist()
            truth[k][ann_id] = i
        images.append({"id": k + 1, "width": IMAGE[0], "height": IMAGE[1], "file_name": f"frame_{k:06d}.PNG"})
        if loc:
            # como en los datos reales: la entrada con image_id = k + 2 lleva las anotaciones de la imagen de pose k + 1
            e = {"location_m": loc, "H": H_pt.tolist(), "extent": list(extent), "image_id": k + 2,
                 "file_name": f"frame_{k + 1:06d}.PNG"}
            hom += [e, e]
    hp, pp = tmp / f"{name}_homography.json", tmp / f"{name}_pose.json"
    hp.write_text(json.dumps({"homography": hom}))
    pp.write_text(json.dumps({"images": images, "annotations": anns}))
    return Synth(hp, pp, cam, Hc, truth, n)


def memory_clip(positions: list[tuple[float, float]], n_frames: int, name: str = "Mem_1", b_y: float = 20.0):
    """Clip en memoria con jugadores ESTÁTICOS (los mismos objetos `Player` en cada fotograma): sirve para muestras
    grandes sin pasar por JSON. Devuelve (clip, identidad con la etiqueta = índice de la posición)."""
    from padel.bench.gt_identity import GTIdentity
    from padel.bench.pt100 import Player, Pt100Clip

    cam = tv_camera()
    Hc = court_homography(cam)
    H_pt = np.array([[1.0, 0, 0], [0, -1.0, b_y], [0, 0, 1.0]]) @ Hc
    players = []
    for i, xy in enumerate(positions):
        kps = np.array(player_keypoints(cam, xy), float)
        kps[:, 2] = np.where(kps[:, 2] > 0, 2.0, 0.0)
        loc = to_pt(apply_homography(Hc, kps[15:17, :2].mean(axis=0))[0], b_y)
        players.append(Player(i + 1, loc, np.array(player_bbox(cam, xy)), kps))
    clip = Pt100Clip(name, dict.fromkeys(range(n_frames), players), 0, n_frames - 1, H_pt,
                     (0.0, 10.0, 0.0, 20.0), IMAGE, {})
    lab = {p.ann_id: i for i, p in enumerate(players)}
    return clip, GTIdentity("truth", 0, dict.fromkeys(range(n_frames), lab), [])


def seconds(s: float) -> int:
    return round(s * FPS)
