"""Arnés de T-294: escena de `padel.sim` convertida a los formatos de pose, homografía y candidatos de la cadena."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import points_calib_scene as cs
from video_fixtures import gen_coded_video

from padel.analyze import analyze_files
from padel.bench import points_real as real
from padel.bench.b03_result import dump_candidates
from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import Camera, player_bbox, player_keypoints, simulate_rally
from padel.types import BallDetection, FrameDetections, PlayerDetection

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


def candidates_header(config: dict) -> dict:
    return {"model": config["detector"]["model"], "weights_sha256": config["detector"]["weights_sha256"],
            "video_sha256": config["video"]["sha256"]}


def stub_alignment(monkeypatch) -> None:
    """Para los vídeos de 192×16 con el número de fotograma, donde no cabe ninguna caja: la alineación de pose se
    mide de verdad en `test_points_checks.py` (SC16)."""
    monkeypatch.setattr(real, "run_pose_align", lambda *a: {"thirds": [{"lag": 0}] * 3})


def write_chain(work: Path, config: dict) -> None:
    """Detecciones (con su informe de alineación), calibración (con el suyo) y `analyze_params.json` de una misma
    cadena sintética en `work`."""
    write_json(work / "align_report.json", {"ok": True})
    cam = Camera.default()
    rally = simulate_rally(3, cam=cam, detections=False)
    frames = []
    for f in range(N_FRAMES):
        players = [PlayerDetection(tuple(float(v) for v in player_bbox(cam, xy[f])), 1.0,
                                   [tuple(float(v) for v in k) for k in player_keypoints(cam, xy[f])])
                   for xy in rally.players_xy.values()]
        u, v = (float(x) for x in cam.project(rally.ball_xyz[f])[0])
        frames.append(FrameDetections(f, f / 30, players, BallDetection(u, v, 0.9)))
    header = DetectionsHeader(30.0, (1280, 720), real.expected_meta(config))
    write_detections(work / "detections.jsonl", header, frames)
    cs.true_calibration().save(work / "calib.json")
    doc = json.loads((work / "calib.json").read_text(encoding="utf-8"))
    write_json(work / "calib.json", {**doc, "source": "pt100"})
    write_json(work / "calib_report.json", {"decision": "pt100"})
    (work / "analysis").mkdir(exist_ok=True)
    params = analyze_files(work / "detections.jsonl", work / "calib.json").params_json
    (work / "analysis" / "analyze_params.json").write_text(params, encoding="utf-8")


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
    config = copy.deepcopy(BASE_CONFIG)
    config["video"] = {"file": "v.mp4", "sha256": sha(video), "frames": N_FRAMES, "fps": 30, "image_size": [192, 16]}
    config["pose"] = {"path": str(pose), "sha256": sha(pose)}
    cpath = tmp / "cands.jsonl.gz"
    cpath.write_bytes(dump_candidates(candidates_header(config), cands))
    config["detector"] |= {"candidates": str(cpath), "candidates_sha256": sha(cpath)}
    out = Scene(config, tmp / "config.json", work, players, ball)
    out.save()
    return out
