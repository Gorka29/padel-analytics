"""Etapas CPU de los puntos en vídeo real (T-294, D2-D5) contra `padel.sim`: SC7, SC8 y SC9 (i)."""

from __future__ import annotations

import numpy as np
import points_fixtures as fx
import pytest
from video_fixtures import require_ffmpeg

from padel.bench import points_real as real
from padel.detections_io import read_detections


@pytest.fixture
def scene(tmp_path):
    require_ffmpeg()
    return fx.scene(tmp_path)


# ------------------------------------------------------------------------------------------ SC7: detecciones
def test_sc7_detections_equal_the_truth(scene):
    stats = real.run_detections(real.load_config(scene.path), scene.work)
    header, frames = read_detections(scene.work / "detections.jsonl")
    assert (header.fps, tuple(header.image_size)) == (30.0, (192, 16))
    assert header.meta["label"] == fx.BASE_CONFIG["label"] and "etiquetas" in header.meta["players"]
    assert [f.frame for f in frames] == list(range(fx.N_FRAMES))
    for fd in frames:
        assert fd.t == pytest.approx(fd.frame / 30, abs=1e-6)
        truth = scene.players[fd.frame]
        assert len(fd.players) == len(truth)
        for got, want in zip(fd.players, truth, strict=True):
            assert np.allclose(got.bbox, want["bbox"], atol=1e-6, rtol=0)
            assert np.allclose(got.keypoints, want["keypoints"], atol=1e-6, rtol=0)
            assert got.conf == 1.0 and got.track_id is None
        want = scene.ball[fd.frame]
        if want is None:
            assert fd.ball is None
        else:
            assert np.allclose((fd.ball.u, fd.ball.v, fd.ball.conf), want, atol=1e-6, rtol=0)
    assert [f.frame for f in frames if not f.players] == [7]
    assert [f.frame for f in frames if f.ball is None] == [11, 13]
    assert stats == {"records": 60, "players": 236, "frames_without_players": 1, "frames_with_ball": 58}


@pytest.mark.parametrize("what", ["video", "pose", "candidates"])
def test_sc7_wrong_sha_writes_nothing(scene, what):
    if what == "candidates":
        scene.config["detector"]["candidates_sha256"] = "0" * 64
    else:
        scene.config[what]["sha256"] = "0" * 64
    with pytest.raises(real.InputError, match="SHA-256"):
        real.run_detections(real.load_config(scene.save()), scene.work)
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


def test_sc7_video_with_another_frame_count_writes_nothing(tmp_path):
    require_ffmpeg()
    scene = fx.scene(tmp_path, n_video=90)  # el vídeo trae 90 y las predicciones son de 60
    with pytest.raises(real.InputError, match="90"):
        real.run_detections(real.load_config(scene.path), scene.work)
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


def test_sc7_candidates_that_do_not_cover_the_video(scene):
    scene.config["video"]["frames"] = 61
    with pytest.raises(real.InputError, match="cubren"):
        real.run_detections(real.load_config(scene.save()), scene.work)
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]
