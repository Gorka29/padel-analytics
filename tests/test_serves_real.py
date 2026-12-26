"""T-300 (f): medida real del detector de saques, probada sólo con datos sintéticos en `tmp_path`."""

from __future__ import annotations

import json

import numpy as np
import pytest

from padel.bench import serves_real as sr
from padel.bench.b03_range import sha256_file
from padel.court import CourtCalibration
from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import simulate_rally


def _inputs(root):
    """Detecciones y calibración sintéticas y su `t300.json` sin perfil."""
    r = simulate_rally(3, 25.0, keypoints=True)
    work = root / "runs/T-294"
    work.mkdir(parents=True)
    write_detections(work / "detections.jsonl",
                     DetectionsHeader(fps=25.0, image_size=(r.cam.width, r.cam.height)), r.frames)
    CourtCalibration.from_points(r.cam.reference_image_points(),
                                 image_size=(r.cam.width, r.cam.height)).save(work / "calib.json")
    (work / "report.json").write_text("{}", encoding="utf-8")
    files = {"detections": "runs/T-294/detections.jsonl", "calib": "runs/T-294/calib.json",
             "report": "runs/T-294/report.json"}
    cfg = {"schema": "padel.serves_real/1",
           "inputs": {k: {"path": v, "sha256": sha256_file(root / v)} for k, v in files.items()},
           "cache": "runs/T-300/inputs.npz"}
    path = root / "t300.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path, r


def test_prepare_deja_pies_eventos_y_pelota_en_la_cache(tmp_path):
    cfg, r = _inputs(tmp_path)
    out = sr.prepare(cfg, tmp_path)
    data = sr.load_inputs(tmp_path / "runs/T-300/inputs.npz")
    n = len(r.t)
    assert data.feet.shape == (n, 4, 2) and data.t.shape == (n,) and data.ball_seen.shape == (n,)
    assert data.events and {e.kind for e in data.events} <= {"hit", "bounce", "wall", "other"}
    assert out["n_frames"] == n and out["n_events"] == len(data.events)
    assert out["cache_sha256"] == sha256_file(tmp_path / "runs/T-300/inputs.npz")
    truth = np.stack([r.players_xy[p][0] for p in ("P1", "P2", "P3", "P4")])
    dist = np.linalg.norm(data.feet[0][:, None] - truth[None], axis=2)
    assert dist.min(axis=0).max() < 0.1


def test_prepare_se_niega_con_otro_sha(tmp_path):
    cfg, _ = _inputs(tmp_path)
    (tmp_path / "runs/T-294/calib.json").write_text("{}", encoding="utf-8")
    with pytest.raises(sr.RealError, match="calib"):
        sr.prepare(cfg, tmp_path)
    assert not (tmp_path / "runs/T-300/inputs.npz").exists()
