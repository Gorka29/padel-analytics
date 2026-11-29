"""Conversión de CVAT («CVAT for video 1.1») al GT del proyecto (T-121), con XML generado desde
el ground truth exacto de `padel.sim` (`cvat_scenarios.py`)."""

import json

import numpy as np
import pytest
from cvat_scenarios import FPS, shot_scenario, to_cvat_xml

from padel.bench.score import load_events, score
from padel.cli import main
from padel.court import CourtCalibration
from padel.detections_io import read_detections
from padel.labels.cvat import convert, read_cvat_video_xml


@pytest.fixture
def calib():
    sc = shot_scenario()
    return CourtCalibration.from_points(sc.cam.reference_image_points(), image_size=(sc.cam.width, sc.cam.height))


def _convert(tmp_path, sc, calib=None, extra=""):
    p = tmp_path / "annotations.xml"
    p.write_text(to_cvat_xml(sc, extra))
    return convert(read_cvat_video_xml(p), fps=FPS, calib=calib)


@pytest.mark.parametrize(("start", "step"), [(0, 1), (120, 1), (120, 2)])
def test_round_trip_from_simulated_ground_truth(tmp_path, calib, start, step):
    sc = shot_scenario(start_frame=start, step=step)
    assert sc.bounces and sc.walls  # el escenario tiene de verdad botes y paredes
    conv = _convert(tmp_path, sc, calib)
    assert conv.report.ok, conv.report.errors
    vfs = [sc.video_frame(i) for i in range(sc.n_task)]
    assert [f.frame for f in conv.frames] == vfs  # números de fotograma del vídeo original
    for fd in conv.frames:
        assert fd.t == pytest.approx(fd.frame / FPS)
        if fd.frame in sc.ball_hidden:
            assert fd.ball is None
        else:
            assert (fd.ball.u, fd.ball.v, fd.ball.conf) == (*sc.ball_uv[fd.frame], 1.0)
        assert [p.track_id for p in fd.players] == [1, 2, 3, 4]
        for p in fd.players:
            assert p.bbox == sc.players[f"P{p.track_id}"][fd.frame] and p.conf == 1.0
    meta = conv.header.meta
    assert meta["rallies"] == [[vfs[0], vfs[-1]]]
    assert meta["ball_occluded_frames"] == sorted(sc.ball_occluded)
    assert conv.header.image_size == (sc.cam.width, sc.cam.height) and conv.header.fps == FPS
    ev = conv.events["events"]
    bounces = [e for e in ev if e["kind"] == "bounce"]
    assert [e["frame"] for e in bounces] == [f for f, _, _ in sc.bounces]
    for e, (_, _, xy) in zip(bounces, sc.bounces, strict=True):
        assert np.hypot(e["xy"][0] - xy[0], e["xy"][1] - xy[1]) < 0.005  # 2 decimales de px → < 5 mm
    assert [(e["frame"], e["wall"]) for e in ev if e["kind"] == "wall"] == [(f, w) for f, _, w in sc.walls]
    assert [(e["frame"], e["player"]) for e in ev if e["kind"] == "hit"] == sc.hits
    assert conv.events["rallies"] == [{"start": vfs[0], "end": vfs[-1], "winner": "T1", "reason": "double_bounce"}]


def test_bounces_without_calibration_keep_only_pixels(tmp_path):
    conv = _convert(tmp_path, shot_scenario())
    b = [e for e in conv.events["events"] if e["kind"] == "bounce"]
    assert b and all("xy" not in e and len(e["uv"]) == 2 for e in b)
    assert conv.header.meta["calibrated_events"] is False


def test_only_frames_inside_rallies_are_exported(tmp_path):
    sc = shot_scenario()
    sc.rallies = [(10, 20, "T2", "out"), (30, 40, "T1", "net")]
    sc.hits = [(12, "P3")]
    conv = _convert(tmp_path, sc)
    assert conv.report.ok, conv.report.errors
    assert [f.frame for f in conv.frames] == list(range(10, 21)) + list(range(30, 41))
    assert conv.header.meta["rallies"] == [[10, 20], [30, 40]]
    # los eventos del golpe simulado que caen fuera de los dos rallies se avisan, no se borran
    outside = [e for e in conv.events["events"] if not (10 <= e["frame"] <= 20 or 30 <= e["frame"] <= 40)]
    assert len([w for w in conv.report.warnings if "fuera de todo rally" in w]) == len(outside)


@pytest.mark.parametrize(("extra", "message"), [
    (('<track id="90" label="ball" source="manual"><points frame="3" outside="0" occluded="0" keyframe="1" '
     'points="10,10" z_order="0"></points></track>'), "más de una pelota"),
    (('<track id="91" label="player" source="manual"><box frame="3" outside="0" occluded="0" keyframe="1" '
     'xtl="1" ytl="1" xbr="5" ybr="9" z_order="0"><attribute name="pid">P2</attribute></box></track>'),
     "P2 aparece dos veces"),
    (('<track id="92" label="player" source="manual"><box frame="3" outside="0" occluded="0" keyframe="1" '
     'xtl="1" ytl="1" xbr="5" ybr="9" z_order="0"><attribute name="pid">P7</attribute></box></track>'),
     "sin pid válido"),
    (('<track id="93" label="wall" source="manual"><points frame="3" outside="0" occluded="0" keyframe="1" '
     'points="10,10" z_order="0"></points></track>'), "pared sin valor válido"),
    ('<tag label="hit" frame="4" source="manual"></tag>', "golpe sin jugador"),
    ('<tag label="rally_start" frame="50" source="manual"></tag>', "inicios de rally"),
])
def test_quality_errors_are_reported(tmp_path, extra, message):
    conv = _convert(tmp_path, shot_scenario(), extra=extra)
    assert not conv.report.ok
    assert any(message in e for e in conv.report.errors), conv.report.errors


def test_bounce_outside_the_court_is_a_warning(tmp_path, calib):
    sc = shot_scenario()
    u, v = sc.cam.project(np.array([5.0, -2.0, 0.0]))[0]  # 2 m por detrás del fondo cercano
    extra = (f'<track id="95" label="bounce" source="manual"><points frame="8" outside="0" occluded="0" '
             f'keyframe="1" points="{u:.2f},{v:.2f}" z_order="0"></points></track>')
    conv = _convert(tmp_path, sc, calib, extra)
    assert conv.report.ok
    assert any("bote fuera de la pista" in w for w in conv.report.warnings)


def test_rejects_other_cvat_formats(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text('<annotations><version>1.0</version></annotations>')
    with pytest.raises(ValueError, match="CVAT for video 1.1"):
        read_cvat_video_xml(p)


def test_cli_writes_ground_truth_that_padel_bench_accepts(tmp_path, calib):
    """Fin a fin: XML → `padel labels cvat` → GT que `padel bench score` lee; el GT contra sí mismo
    puntúa perfecto (pelota, tracking y eventos)."""
    sc = shot_scenario()
    (tmp_path / "annotations.xml").write_text(to_cvat_xml(sc))
    calib.save(tmp_path / "calib.json")
    gt, ev = tmp_path / "gt.jsonl", tmp_path / "gt_events.json"
    rc = main(["labels", "cvat", "--xml", str(tmp_path / "annotations.xml"), "--fps", str(FPS),
               "--calib", str(tmp_path / "calib.json"), "--out-jsonl", str(gt), "--out-events", str(ev)])
    assert rc == 0
    header, frames = read_detections(gt)
    assert header.meta["kind"] == "ground_truth" and len(frames) == sc.n_task
    assert {e.kind for e in load_events(ev)} == {"hit", "bounce", "wall"}
    m, info = score(gt, gt, events_gt=ev, events_pred=ev)
    assert m["ball_f1@4px"]["value"] == 1.0
    assert m["track_HOTA"]["value"] == pytest.approx(1.0) and m["track_IDF1"]["value"] == pytest.approx(1.0)
    assert info["skipped"] == []
    assert json.loads(ev.read_text())["rallies"][0]["winner"] == "T1"


def test_cli_refuses_to_write_when_there_are_errors(tmp_path):
    sc = shot_scenario()
    bad = '<tag label="hit" frame="4" source="manual"></tag>'
    (tmp_path / "annotations.xml").write_text(to_cvat_xml(sc, bad))
    gt, ev = tmp_path / "gt.jsonl", tmp_path / "gt_events.json"
    rc = main(["labels", "cvat", "--xml", str(tmp_path / "annotations.xml"), "--fps", str(FPS),
               "--out-jsonl", str(gt), "--out-events", str(ev)])
    assert rc == 1 and not gt.exists() and not ev.exists()


def test_event_track_counts_only_its_keyframes(tmp_path):
    """Si un bote se dibuja como pista de varios fotogramas, CVAT exporta también los interpolados
    (keyframe=0): sólo cuenta el fotograma marcado a mano."""
    sc = shot_scenario()
    sc.bounces, sc.walls = [], []
    extra = ('<track id="96" label="bounce" source="manual">'
             + "".join(f'<points frame="{f}" outside="0" occluded="0" keyframe="{int(f == 8)}" '
                       f'points="600,500" z_order="0"></points>' for f in (8, 9, 10))
             + '<points frame="11" outside="1" occluded="0" keyframe="1" points="600,500" z_order="0"></points>'
             + "</track>")
    conv = _convert(tmp_path, sc, extra=extra)
    assert [e["frame"] for e in conv.events["events"] if e["kind"] == "bounce"] == [8]


def test_cvat_label_file_matches_the_converter():
    """`docs/data/cvat_labels.json` (lo que se pega en CVAT) y el conversor no pueden divergir."""
    from pathlib import Path

    from padel.labels import cvat as c

    labels = json.loads((Path(__file__).parents[1] / "docs/data/cvat_labels.json").read_text())
    by_name = {lab["name"]: lab for lab in labels}
    assert set(by_name) == {c.BALL, c.PLAYER, *c.POINT_EVENTS, *c.TAG_EVENTS, c.RALLY_START, c.RALLY_END}
    assert by_name[c.BALL]["type"] == "points" and by_name[c.PLAYER]["type"] == "rectangle"
    assert all(by_name[n]["type"] == "points" for n in c.POINT_EVENTS)
    assert all(by_name[n]["type"] == "tag" for n in (*c.TAG_EVENTS, c.RALLY_START, c.RALLY_END))
    values = {(lab["name"], a["name"]): tuple(a["values"]) for lab in labels for a in lab["attributes"]}
    assert values[("player", "pid")] == c.PIDS and values[("hit", "player")] == c.PIDS
    assert values[("wall", "wall")] == c.WALLS
