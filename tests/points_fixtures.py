"""Arnés de T-294: escena de `padel.sim` convertida a los formatos de pose, homografía y candidatos de la cadena."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from video_fixtures import gen_coded_video

from padel.bench.b03_result import dump_candidates
from padel.sim import Camera, player_bbox, player_keypoints, simulate_rally

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = json.loads((ROOT / "benchmarks" / "points" / "t294.json").read_text(encoding="utf-8"))
N_FRAMES = 60
THRESHOLD = BASE_CONFIG["detector"]["threshold"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, doc) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@dataclass
class Scene:
    config: dict
    path: Path  # config en disco
    work: Path
    players: dict[int, list[dict]]  # fotograma → verdad (bbox x1y1x2y2, keypoints (u, v, conf))
    ball: dict[int, tuple[float, float, float] | None]  # fotograma → (u, v, score) esperado

    def save(self) -> Path:
        return write_json(self.path, self.config)


def scene(tmp: Path, *, no_label: int = 7, no_window: int = 11, weak: int = 13, n_video: int = N_FRAMES,
          seed: int = 3) -> Scene:
    """Vídeo codificado de `n_video` fotogramas en `tmp/work`, pose, candidatos y config con sus SHA-256."""
    cam = Camera.default()
    rally = simulate_rally(seed, cam=cam, detections=False)
    assert len(rally.t) >= N_FRAMES
    work = tmp / "work"
    work.mkdir()
    video = work / "v.mp4"
    gen_coded_video(video, "30", n_video // 30, False)
    images, anns, players, cands, ball = [], [], {}, {}, {}
    ann_id = 0
    for f in range(N_FRAMES):
        if f == no_label:
            players[f] = []
        else:
            images.append({"id": f + 1, "width": 192, "height": 16, "file_name": f"frame_{f:06d}.PNG"})
            players[f] = []
            for i, pid in enumerate(rally.players_xy):
                xy = rally.players_xy[pid][f]
                x1, y1, x2, y2 = (round(float(v), 3) for v in player_bbox(cam, xy))
                kps = np.round(np.array(player_keypoints(cam, xy), float), 3)
                vis = np.where(kps[:, 2] > 0, 2.0, 0.0)
                vis[i] = 0.0  # un keypoint sin ver por jugador
                ann_id += 1
                w, h = round(x2 - x1, 3), round(y2 - y1, 3)
                anns.append({"id": ann_id, "image_id": f + 1, "category_id": 1, "bbox": [x1, y1, w, h],
                             "keypoints": np.c_[kps[:, :2], vis].ravel().tolist(), "num_keypoints": 17})
                players[f].append({"bbox": (x1, y1, x1 + w, y1 + h),
                                   "keypoints": np.c_[kps[:, :2], (vis > 0).astype(float)]})
        u, v = (round(float(x), 3) for x in cam.project(rally.ball_xyz[f])[0])
        if f == no_window:
            cands[f], ball[f] = None, None
        elif f == weak:
            cands[f], ball[f] = [(u, v, THRESHOLD - 0.01)], None
        else:
            score = THRESHOLD if f == 0 else 0.9
            cands[f] = [(u + 40.0, v - 25.0, THRESHOLD - 0.1 if f == 0 else 0.6), (u, v, score)]
            ball[f] = (u, v, score)
    pose = write_json(tmp / "pose.json", {"images": images, "annotations": anns})
    cpath = tmp / "cands.jsonl.gz"
    cpath.write_bytes(dump_candidates({}, cands))
    config = copy.deepcopy(BASE_CONFIG)
    config["video"] = {"file": "v.mp4", "sha256": sha(video), "frames": N_FRAMES, "fps": 30, "image_size": [192, 16]}
    config["pose"] = {"path": str(pose), "sha256": sha(pose)}
    config["detector"] |= {"candidates": str(cpath), "candidates_sha256": sha(cpath)}
    out = Scene(config, tmp / "config.json", work, players, ball)
    out.save()
    return out
