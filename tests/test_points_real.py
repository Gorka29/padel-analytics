"""Etapas CPU de los puntos en vídeo real (T-294, D2-D5) contra `padel.sim`: SC7, SC8 y SC9 (i)."""

from __future__ import annotations

import numpy as np
import points_calib_scene as cs
import points_fixtures as fx
import pytest
from video_fixtures import decode_number, require_ffmpeg

from padel import cli
from padel.bench import points_real as real
from padel.bench.b03_result import dump_candidates, read_candidates
from padel.court import CourtCalibration
from padel.detections_io import read_detections


@pytest.fixture
def scene(tmp_path, monkeypatch):
    require_ffmpeg()
    fx.stub_alignment(monkeypatch)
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
    assert stats == {"records": 60, "players": 236, "frames_without_players": 1, "frames_with_ball": 58,
                     "pose_lags": [0, 0, 0]}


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


def test_sc7_decoded_frame_count_is_checked_too(tmp_path, monkeypatch):
    require_ffmpeg()
    fx.stub_alignment(monkeypatch)
    monkeypatch.setattr(real, "check_pts", lambda *a: None)  # ffprobe de acuerdo, ffmpeg no
    scene = fx.scene(tmp_path, n_video=90)
    with pytest.raises(real.InputError, match="90 fotogramas y las predicciones son de 60"):
        real.run_detections(real.load_config(scene.path), scene.work)
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


@pytest.mark.parametrize("key, value", [("model", "tracknetv2@288x512"), ("weights_sha256", "0" * 64),
                                        ("video_sha256", None)])
def test_predictions_header_must_match_the_config(scene, key, value):
    path = scene.config["detector"]["candidates"]
    header, cands, _ = read_candidates(path)
    header = {k: v for k, v in {**header, key: value}.items() if v is not None}
    fx.Path(path).write_bytes(dump_candidates(header, cands))
    scene.config["detector"]["candidates_sha256"] = fx.sha(fx.Path(path))
    with pytest.raises(real.InputError, match="cabecera de las predicciones"):
        real.run_detections(real.load_config(scene.save()), scene.work)
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


def test_sc7_candidates_that_do_not_cover_the_video(scene):
    scene.config["video"]["frames"] = 61
    with pytest.raises(real.InputError, match="cubren"):
        real.run_detections(real.load_config(scene.save()), scene.work)
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


# ------------------------------------------------------------------------- T-303 SC14 y SC15: detecciones sin pelota
def _without_detector(scene, records: int = 60, players: int = 236):
    del scene.config["detector"]
    scene.config["label"] = "jugadores de las etiquetas, no del detector; sin pelota"
    scene.config["expected"] = {"records": records, "players": players}
    return scene.save()


def test_t303_sc15_sin_detector_las_detecciones_llevan_solo_jugadores(scene):
    cfg = real.load_config(_without_detector(scene))
    stats = real.run_detections(cfg, scene.work)
    header, frames = read_detections(scene.work / "detections.jsonl")
    assert stats == {"records": 60, "players": 236, "frames_without_players": 1, "frames_with_ball": 0,
                     "pose_lags": [0, 0, 0]}
    assert header.meta["detector"] is None and header.meta["label"] == cfg["label"]
    assert header.meta["sha256"] == {"video": cfg["video"]["sha256"], "pose": cfg["pose"]["sha256"]}
    assert [f.frame for f in frames] == list(range(fx.N_FRAMES)) and all(f.ball is None for f in frames)
    for fd in frames:
        truth = scene.players[fd.frame]
        assert len(fd.players) == len(truth)
        for got, want in zip(fd.players, truth, strict=True):
            assert np.allclose(got.bbox, want["bbox"], atol=1e-6, rtol=0)
            assert np.allclose(got.keypoints, want["keypoints"], atol=1e-6, rtol=0)


@pytest.mark.parametrize(("records", "players"), [(60, 235), (59, 236)])
def test_t303_sc15_con_otro_recuento_es_codigo_2_y_no_queda_fichero(scene, records, players, capsys):
    path = _without_detector(scene, records, players)
    assert cli.main(["bench", "points", "detections", "--config", str(path), "--work", str(scene.work)]) == 2
    assert "recuentos" in capsys.readouterr().err
    assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


def test_t303_sc15_sin_detector_no_se_corta(scene):
    with pytest.raises(real.InputError, match="detector"):
        real.run_cut(real.load_config(_without_detector(scene)), scene.work, config_path=scene.path)


def test_t303_sc14_la_configuracion_de_finalf_no_cambia_ningun_umbral():
    t294 = fx.BASE_CONFIG
    cfg = real.load_config(fx.ROOT / "benchmarks" / "points" / "t303.json")
    for section in ("calib", "pose_align"):
        assert cfg[section] == {**t294[section], "first_frame": 0}
    assert not set(cfg) & {"detector", "clips", "sheet"}
    assert cfg["video"] == {"file": "runs/marcas_FinalF_1/2022_BCN_FinalF_1.mp4",
                            "sha256": "ae0df5e0c3852d087f2972087198d1170f63b48edd3f2e92e5c917d9b66b93ad",
                            "frames": 45934, "fps": 30, "image_size": [1920, 1080]}
    assert cfg["expected"] == {"records": 45934, "players": 183744}


# ------------------------------------------------------------------------------------------ SC8: calibración
CALIB_CFG = fx.BASE_CONFIG["calib"]
GROUPS = ("service_near", "service_far", "center_near", "center_far")


def test_sc8_i_exact_homography_is_kept():
    start = cs.true_calibration()
    got, report = real.calibrate(cs.images(), start, CALIB_CFG)
    assert report["decision"] == "pt100"
    assert np.array_equal(got.H_img2court, start.H_img2court)
    for group, n in zip(GROUPS, (16, 16, 11, 5), strict=True):
        stats = report["after"][group]
        assert stats["n_segments"] == n and stats["valid"]
        assert abs(stats["signed_median_m"]) <= 0.03, (group, stats)
        assert stats["median_cm"] <= stats["p90_cm"] <= stats["max_cm"]
        assert stats["median_px"] <= stats["p90_px"] <= stats["max_px"]
        assert len(report["thirds"][group]) == 3


def test_sc8_ii_displaced_homography_is_aligned():
    start = cs.displaced(cs.true_calibration())
    assert cs.ground_error(start) > 0.4
    got, report = real.calibrate(cs.images(), start, CALIB_CFG)
    assert report["decision"] == "pt100_aligned"
    assert cs.ground_error(got) <= 0.05
    assert report["correction"]["s"] == pytest.approx(1 / 0.98, abs=0.003)
    assert max(abs(report["before"][g]["signed_median_m"]) for g in GROUPS) > 0.15
    assert max(abs(report["after"][g]["signed_median_m"]) for g in GROUPS) <= 0.1


def test_sc8_iii_without_the_far_service_line_it_fails_closed():
    got, report = real.calibrate(cs.images(("service_near", "center")), cs.true_calibration(), CALIB_CFG)
    assert got is None and report["decision"] == "rejected"
    assert not report["before"]["service_far"]["valid"] and "service_far" in report["reason"]


def test_sc8_iv_camera_moved_in_the_last_third():
    got, report = real.calibrate(cs.images(moved_tilt=0.5), cs.true_calibration(), CALIB_CFG)
    assert got is None and report["decision"] == "rejected"
    assert "tercios" in report["reason"]


@pytest.mark.parametrize("tx", [0.3, -0.5])
def test_sc8_displaced_in_x_is_aligned(tx):
    start = cs.shifted(cs.true_calibration(), tx)
    assert cs.ground_error(start) == pytest.approx(abs(tx), abs=0.01)
    got, report = real.calibrate(cs.images(), start, CALIB_CFG)
    assert report["decision"] == "pt100_aligned", report["reason"]
    assert report["correction"]["tx"] == pytest.approx(-tx, abs=0.02)
    assert cs.ground_error(got) <= 0.05


def test_sc8_a_scale_out_of_range_is_rejected():
    got, report = real.calibrate(cs.images(), cs.displaced(cs.true_calibration(), s=0.93, b=0.6), CALIB_CFG)
    assert got is None and "escala" in report["reason"]


def calib_work(tmp_path, monkeypatch, imgs, start: CourtCalibration):
    """Config y ficheros de la etapa `calib` con los fotogramas sintéticos en lugar del vídeo."""
    H_pt = np.array([[1.0, 0, 0], [0, -1.0, 20.0], [0, 0, 1.0]]) @ start.H_img2court
    hom = fx.write_json(tmp_path / "hom.json", {"homography": [
        {"image_id": 1, "H": H_pt.tolist(), "extent": [0, 10, 0, 20], "location_m": {}}]})
    pose = fx.write_json(tmp_path / "pose.json", {"annotations": [], "images": [
        {"id": 1, "width": 1280, "height": 720, "file_name": "frame_000000.PNG"}]})
    work = tmp_path / "work"
    work.mkdir()
    (work / "v.mp4").write_bytes(b"video")
    cfg = {**fx.BASE_CONFIG, "calib": {**CALIB_CFG, "first_frame": 2}}
    cfg["video"] = {"file": "v.mp4", "sha256": fx.sha(work / "v.mp4"), "frames": 100, "fps": 30,
                    "image_size": [1280, 720]}
    cfg["homography"] = {"path": str(hom), "sha256": fx.sha(hom)}
    cfg["pose"] = {"path": str(pose), "sha256": fx.sha(pose)}
    asked = []

    def read(video, indices):
        asked.extend(indices)
        return imgs

    monkeypatch.setattr(real, "read_gray_frames", read)
    return cfg, work, asked


def test_sc8_stage_writes_calib_and_report(tmp_path, monkeypatch):
    start = cs.displaced(cs.true_calibration())
    cfg, work, asked = calib_work(tmp_path, monkeypatch, cs.images(), start)
    report = real.run_calib(cfg, work)
    assert len(asked) == 48 and asked[0] == 2 and asked[-1] == 99 and sorted(set(asked)) == asked
    saved = fx.json.loads((work / "calib.json").read_text())
    assert saved["source"] == "pt100_aligned"
    assert cs.ground_error(CourtCalibration.load(work / "calib.json")) <= 0.05
    assert fx.json.loads((work / "calib_report.json").read_text()) == report


def test_sc8_stage_rejected_leaves_no_calib(tmp_path, monkeypatch):
    cfg, work, _ = calib_work(tmp_path, monkeypatch, cs.images(("service_near", "center")), cs.true_calibration())
    (work / "calib.json").write_text("{}")  # de una pasada anterior
    with pytest.raises(real.CalibRejected):
        real.run_calib(cfg, work)
    assert not (work / "calib.json").exists()
    assert fx.json.loads((work / "calib_report.json").read_text())["decision"] == "rejected"


def test_sc8_stage_with_clicks_is_only_measured(tmp_path, monkeypatch):
    cfg, work, _ = calib_work(tmp_path, monkeypatch, cs.images(), cs.true_calibration())
    clicks = tmp_path / "clicks.json"
    cs.true_calibration().save(clicks)
    assert real.run_calib(cfg, work, start_path=clicks)["decision"] == "padel_calib"
    cs.displaced(cs.true_calibration()).save(clicks)
    with pytest.raises(real.CalibRejected):  # los clics no se corrigen: tienen que cumplir la regla
        real.run_calib(cfg, work, start_path=clicks)


def test_gray_frames_are_the_asked_ones(tmp_path):
    require_ffmpeg()
    scene = fx.scene(tmp_path)
    got = real.read_gray_frames(scene.work / "v.mp4", [0, 5, 59])
    assert [decode_number(g[..., None]) for g in got] == [0, 5, 59]
    with pytest.raises(real.InputError):
        real.read_gray_frames(scene.work / "v.mp4", [0, 60])
