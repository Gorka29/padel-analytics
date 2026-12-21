"""Escenarios del visor de benchmark (T-273): GT de `padel.sim`, degradación de pelota con semilla fija y COCO de PT100."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from padel.detections_io import DetectionsHeader
from padel.sim import Camera, simulate_rally
from padel.types import BallDetection, FrameDetections, PlayerDetection

FPS = 30.0
HIDDEN = (40, 50)  # «tapada por la red»: fotogramas sin pelota en la GT


def camera_1080() -> Camera:
    cam = Camera.default()
    return Camera(K=np.diag([1.5, 1.5, 1.0]) @ cam.K, R=cam.R, C=cam.C, width=1920, height=1080)


def sim_gt(seed: int, cam: Camera | None = None, start: int = 0) -> tuple[DetectionsHeader, list[FrameDetections]]:
    """GT de `padel.sim`: pelota con `conf` 1 (sin ella en `HIDDEN`), jugadores con su caja y `track_id` 1-4."""
    cam = cam or Camera.default()
    rally = simulate_rally(seed, cam=cam, noise_px=0.0, drop=0.0)
    out = []
    for i, f in enumerate(rally.frames):
        players = [PlayerDetection(p.bbox, 1.0, track_id=j + 1) for j, p in enumerate(f.players)]
        hidden = HIDDEN[0] <= i < HIDDEN[1]
        ball = None if f.ball is None or hidden else BallDetection(f.ball.u, f.ball.v, 1.0)
        out.append(FrameDetections(start + i, (start + i) / FPS, players, ball))
    return DetectionsHeader(FPS, (cam.width, cam.height)), out


def degrade_ball(frames: list[FrameDetections], image_height: int, seed: int = 273,
                 image_width: int | None = None, extra_forced: bool = False) -> list[FrameDetections]:
    """Predicción: pelota degradada con semilla fija (todas las clases a 4, 8 y 15 px); jugadores +3 px en x."""
    h = image_height
    w = image_width or round(h * 16 / 9)
    sc = h / 1080
    rng = np.random.default_rng([273, seed])
    out = []
    for f in frames:
        u = rng.random(3)
        ang = rng.uniform(0, 2 * math.pi)
        small = abs(rng.normal(0, 1.5))
        big = rng.uniform(4, 40)
        r = rng.random(2)
        ball = None
        if f.ball is not None:
            if u[0] < 0.10:
                ball = None
            else:
                rad = (big if u[1] < 0.25 else small) * sc
                ball = BallDetection(f.ball.u + rad * math.cos(ang), f.ball.v + rad * math.sin(ang), 0.9)
        elif u[2] < 0.30:
            ball = BallDetection(r[0] * w, r[1] * h, 0.9)
        out.append(ball)
    with_ball = [i for i, f in enumerate(frames) if f.ball is not None]
    without = [i for i, f in enumerate(frames) if f.ball is None]
    out[with_ball[0]] = None
    out[without[0]] = BallDetection(w / 4, h / 4, 0.9)
    for i, shift in zip(with_ball[1:4], (6, 12, 20), strict=True):
        b = frames[i].ball
        out[i] = BallDetection(b.u + shift * sc, b.v, 0.9)
    if extra_forced:  # fotograma 0 «no vista» y último «falso positivo» (SC10)
        out[0] = None if frames[0].ball is not None else out[0]
        out[-1] = BallDetection(w / 3, h / 3, 0.9) if frames[-1].ball is None else out[-1]
    res = []
    for f, b in zip(frames, out, strict=True):
        players = [PlayerDetection((p.bbox[0] + 3, p.bbox[1], p.bbox[2] + 3, p.bbox[3]), 0.9, track_id=p.track_id)
                   for p in f.players]
        res.append(FrameDetections(f.frame, f.t, players, b))
    return res


def write_pt100_ball(path: Path, seed: int = 1, start: int = 100) -> dict:
    """COCO de PT100 a 1920x1080 con cajas 10x10 centradas en la pelota de la GT de `padel.sim`.

    Devuelve la verdad del fixture: `frames` (la GT con fotogramas desde `start`), `centers`, y los fotogramas
    `duplicate` (dos cajas idénticas, sigue siendo punto), `ambiguous` (dos distintas) y `unlabeled` (sin imagen).
    """
    _, frames = sim_gt(seed, camera_1080(), start)
    with_ball = [f.frame for f in frames if f.ball is not None]
    duplicate, ambiguous, unlabeled = with_ball[10], with_ball[11], with_ball[12]
    images, annotations, centers = [], [], {}
    aid = 0
    for f in frames:
        if f.frame == unlabeled:
            continue
        iid = 5000 + f.frame
        images.append({"id": iid, "file_name": f"frame_{f.frame:06d}.jpg", "width": 1920, "height": 1080})
        if f.ball is None:
            continue
        boxes = [[f.ball.u - 5, f.ball.v - 5, 10, 10]]
        if f.frame == duplicate:
            boxes.append(list(boxes[0]))
        if f.frame == ambiguous:
            boxes.append([f.ball.u + 25, f.ball.v - 5, 10, 10])
        else:
            centers[f.frame] = (f.ball.u, f.ball.v)
        for b in boxes:
            aid += 1
            annotations.append({"id": aid, "image_id": iid, "category_id": 1, "bbox": b, "area": 100, "iscrowd": 0})
    coco = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "Ball"}]}
    Path(path).write_text(json.dumps(coco), encoding="utf-8")
    return {"frames": frames, "centers": centers, "duplicate": duplicate, "ambiguous": ambiguous,
            "unlabeled": unlabeled, "start": start}
