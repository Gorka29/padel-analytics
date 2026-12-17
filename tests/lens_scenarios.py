"""Ayudantes de los tests de T-270 (análisis con lente): cámaras y calibraciones con y sin `k1`, pelota <-> detecciones.

`cam0`/`calib0` son la escena sin distorsión; `cam_k`/`calib_k` la misma escena con la lente `K1` (misma homografía
`H`: así los tests miden sólo el tratamiento de la lente). No toca ningún ayudante existente.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
from pt100_synth import IMAGE, court_homography, tv_camera

from padel.bench import gt_identity as gi
from padel.bench import pt100
from padel.bench.pt100 import to_pt
from padel.court import CourtCalibration, apply_homography
from padel.sim import Camera, player_bbox, player_keypoints
from padel.types import BallDetection, FrameDetections

K1 = -0.45
SIZE = (1280, 720)


def cameras(k1: float = K1) -> tuple[Camera, Camera]:
    cam0 = Camera.default()
    return cam0, dataclasses.replace(cam0, k1=k1)


def calibrations(k1: float = K1) -> tuple[CourtCalibration, CourtCalibration]:
    cam0 = Camera.default()
    calib0 = CourtCalibration.from_points(cam0.reference_image_points(), SIZE)
    return calib0, dataclasses.replace(calib0, k1=k1)


def look_cam(C, target, f=640.0, cx=640.0, cy=360.0) -> Camera:
    """Cámara que mira de `C` a `target` (copia de `_look_cam` de `test_ground_position.py`)."""
    C = np.array(C, float)
    fw = np.array(target, float) - C
    fw /= np.linalg.norm(fw)
    r = np.cross(fw, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return Camera(K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R=np.vstack([r, np.cross(fw, r), fw]), C=C)


def frames_with_ball(t, uv, players=None) -> list[FrameDetections]:
    """Un `FrameDetections` por muestra; `NaN` en `uv` = sin pelota. `players[k]` = personas del fotograma k."""
    out = []
    for k, (tk, p) in enumerate(zip(t, np.asarray(uv, float))):
        ball = None if np.isnan(p).any() else BallDetection(float(p[0]), float(p[1]), 0.9)
        out.append(FrameDetections(frame=k, t=float(tk), players=list(players[k]) if players else [], ball=ball))
    return out


def ball_arrays(frames) -> tuple[np.ndarray, np.ndarray]:
    """Vuelta a arrays `(t, uv)` con `None` -> NaN."""
    t = np.array([fd.t for fd in frames], float)
    uv = np.array([(fd.ball.u, fd.ball.v) if fd.ball is not None else (np.nan, np.nan) for fd in frames], float)
    return t, uv


def write_clip_lens(tmp: Path, players: dict[str, np.ndarray], k1: float, *, seed: int = 0, name: str = "Synth_1",
                    extent=(0.0, 10.0, 0.0, 20.0), b_y: float = 20.0):
    """Clip PT100 sintético con la cámara TV de `pt100_synth` y la lente `k1` (copia de la lógica de
    `pt100_synth.write_clip`): cajas y keypoints salen distorsionados (píxeles reales), la homografía `H_pt` es la de
    la cámara sin distorsión y `location_m` sale de los tobillos de la cámara SIN lente, así la verdad de pista es la
    misma que con `k1 = 0`. Devuelve `(clip con k1, identidad verdadera)`."""
    cam0 = tv_camera()
    cam = dataclasses.replace(cam0, k1=k1)
    Hc = court_homography(cam0)
    H_pt = np.array([[1.0, 0, 0], [0, -1.0, b_y], [0, 0, 1.0]]) @ Hc
    rng = np.random.default_rng(seed)
    keys = list(players)
    n = len(next(iter(players.values())))
    hom, images, anns, truth = [], [], [], {}
    ann_id = 0
    for k in range(n):
        people = [(i, players[p][k]) for i, p in enumerate(keys) if not np.isnan(players[p][k]).any()]
        order = rng.permutation(len(people))
        loc, truth[k] = {}, {}
        for j in order:
            i, xy = people[j]
            ann_id += 1
            kps = np.array(player_keypoints(cam, xy), float)
            vis = np.where(kps[:, 2] > 0, 2.0, 0.0)
            x1, y1, x2, y2 = player_bbox(cam, xy)
            flat = np.c_[kps[:, :2], vis].ravel().tolist()
            anns.append({"id": ann_id, "image_id": k + 1, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "keypoints": flat, "num_keypoints": 17})
            ankle = np.array(player_keypoints(cam0, xy), float)[15:17, :2].mean(axis=0)
            loc[str(ann_id)] = to_pt(apply_homography(Hc, ankle)[0], b_y).tolist()
            truth[k][ann_id] = i
        images.append({"id": k + 1, "width": IMAGE[0], "height": IMAGE[1], "file_name": f"frame_{k:06d}.PNG"})
        if loc:
            e = {"location_m": loc, "H": H_pt.tolist(), "extent": list(extent), "image_id": k + 2,
                 "file_name": f"frame_{k + 1:06d}.PNG"}
            hom += [e, e]
    hp, pp = tmp / f"{name}_homography.json", tmp / f"{name}_pose.json"
    hp.write_text(json.dumps({"homography": hom}))
    pp.write_text(json.dumps({"images": images, "annotations": anns}))
    clip = dataclasses.replace(pt100.load_clip(hp, pp, name), k1=k1)
    return clip, gi.GTIdentity("truth", 0, {k: dict(v) for k, v in truth.items()})
