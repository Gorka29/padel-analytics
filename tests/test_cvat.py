"""T-121: conversor CVAT («for video 1.1») → GT de `padel bench score`.

Escenario S-CVAT (tests/cvat_export.py): simulador con 4 jugadores, pelota con oclusiones y salidas
de imagen y ≥ 10 eventos. La exportación se genera a partir del simulador, se convierte y se puntúa
con `padel bench score` contra la GT exacta del simulador.
"""

import json
import re
import zipfile

import pytest
from cvat_export import OCCLUDED, OUT_ATTR, OUTSIDE, VISIBLE, build_scenario, to_cvat_xml

from padel.bench import cvat
from padel.bench.cvat import CvatFormatError, convert
from padel.cli import main
from padel.detections_io import read_detections

FPS = 30.0


@pytest.fixture(scope="module")
def sc():
    return build_scenario()


def _xml(tmp_path, sc, name="annotations.xml", **kw):
    p = tmp_path / name
    p.write_text(sc.xml(**kw), encoding="utf-8")
    return p


def _score(tmp_path, gt, ev_gt, pred, ev_pred, out="res"):
    rc = main(["bench", "score", "--gt", str(gt), "--pred", str(pred), "--events-gt", str(ev_gt),
               "--events-pred", str(ev_pred), "--suite", "ball@v1", "--dataset", "S-CVAT@v1",
               "--model", "cvat", "--host", "ci", "--components", "ball,tracking,events",
               "--out", str(tmp_path / out)])
    assert rc == 0
    (path,) = list((tmp_path / out).iterdir())
    return json.loads(path.read_text())["metrics"]


def _cli_convert(tmp_path, sc, xml_name="annotations.xml"):
    src = _xml(tmp_path, sc, xml_name)
    rc = main(["bench", "cvat-gt", "--cvat", str(src), "--fps", "30",
               "--gt", str(tmp_path / "cv_gt.jsonl"), "--events", str(tmp_path / "cv_ev.json")])
    assert rc == 0
    return tmp_path / "cv_gt.jsonl", tmp_path / "cv_ev.json"


# --------------------------------------------------------------------------- escenario


def test_scenario_meets_acceptance_requirements(sc):
    assert sc.size >= 6 * FPS
    assert len(sc.events) >= 10 and {"hit", "bounce", "net"} <= {e[0] for e in sc.events}
    assert len(sc.occluded_frames) >= 20 and len(sc.out_frames) >= 5
    assert len(sc.rallies) == 2 and sc.rallies[1][0] - sc.rallies[0][1] >= FPS
    assert len(sc.gt_frames[0].players) == 4
    modes = {s[0] for s in sc.ball_states if s}
    assert {VISIBLE, OCCLUDED, OUTSIDE, OUT_ATTR} <= modes
    # P2 sale de la pista durante ≥ 15 fotogramas (su caja se conserva)
    assert all(len(f.players) == 4 for f in sc.gt_frames)


# --------------------------------------------------------------------------- SC1-SC3 (CLI)


def test_roundtrip_scores_perfect_through_cli(tmp_path, sc):
    sim_gt, sim_ev = sc.write_gt(tmp_path)
    cv_gt, cv_ev = _cli_convert(tmp_path, sc)
    m = _score(tmp_path, sim_gt, sim_ev, cv_gt, cv_ev)
    assert m["ball_f1@4px"]["value"] == 1.0  # SC1
    assert m["track_IDF1"]["value"] == 1.0  # SC2
    assert m["track_HOTA"]["value"] == pytest.approx(1.0)
    assert m["event_f1[all]"]["value"] == 1.0  # SC3
    for kind in {e[0] for e in sc.events}:
        assert m[f"event_f1[{kind}]"]["value"] == 1.0


# --------------------------------------------------------------------------- SC4


def test_converted_gt_matches_simulator_exactly(tmp_path, sc):
    cv_gt, cv_ev = _cli_convert(tmp_path, sc)
    header, frames = read_detections(cv_gt)
    assert len(frames) == sc.size
    assert header.fps == FPS and header.image_size == (sc.width, sc.height)
    assert header.meta["rallies"] == sc.rallies and header.meta["source"] == "cvat"
    for k in sc.occluded_frames + sc.out_frames:
        assert frames[k].ball is None, k
    assert all(frames[k].ball is not None and frames[k].ball.conf == 1.0 for k in sc.visible_frames)
    for f, ref in zip(frames, sc.gt_frames, strict=True):
        assert [p.track_id for p in f.players] == [1, 2, 3, 4]
        assert [p.bbox for p in f.players] == [p.bbox for p in ref.players]
        assert f.t == pytest.approx(f.frame / FPS, abs=1e-6)
        if ref.ball is None:
            assert f.ball is None
        else:
            assert (f.ball.u, f.ball.v) == (ref.ball.u, ref.ball.v)
    ev = json.loads(cv_ev.read_text())["events"]
    assert [(e["frame"], e["kind"]) for e in ev] == [(f, k) for k, f, _, _ in sc.events]
    assert all(e["xy"] is None and len(e["uv"]) == 2 for e in ev)


# --------------------------------------------------------------------------- SC5


def test_ball_displacements_change_f1_by_hand_count(tmp_path, sc):
    """3, 5 y 20 px de error en 3 fotogramas visibles. La imagen es de 720p (factor 1,5 a 1080p):
    3, 5 y 20 px son 4,5, 7,5 y 30 px a 1080p. A 4 px fallan los 3 (FP+FN cada uno); a 8 px sólo
    el de 20 px. F1 = 2·TP / (2·TP + FP + FN) con N fotogramas visibles."""
    sim_gt, sim_ev = sc.write_gt(tmp_path)
    n_ball = len(sc.visible_frames)
    ks = sc.visible_frames[2:5]
    states = list(sc.ball_states)
    for k, d in zip(ks, (3.0, 5.0, 20.0), strict=True):
        s, u, v = states[k]
        states[k] = (s, u + d, v)
    src = tmp_path / "shift.xml"
    src.write_text(to_cvat_xml(sc.size, sc.width, sc.height, states, sc.players_rows,
                               _pts(sc)), encoding="utf-8")
    convert(src, FPS, tmp_path / "g.jsonl", tmp_path / "e.json")
    m = _score(tmp_path, sim_gt, sim_ev, tmp_path / "g.jsonl", tmp_path / "e.json")
    tp = n_ball - 3
    assert m["ball_f1@4px"]["value"] == pytest.approx(2 * tp / (2 * tp + 3 + 3))
    assert m["ball_f1@4px"]["value"] < 1.0
    assert m["ball_f1@8px"]["value"] == pytest.approx(2 * (n_ball - 1) / (2 * (n_ball - 1) + 2))
    assert m["track_IDF1"]["value"] == 1.0  # los jugadores no se tocan


def _pts(sc):
    pts = list(sc.events)
    for i, (a, b) in enumerate(sc.rallies):
        pts += [("point_start", a, 100.0 + i, 100.0), ("point_end", b, 200.0 + i, 100.0)]
    return pts


# --------------------------------------------------------------------------- SC11


def test_zip_and_plain_xml_give_identical_gt(tmp_path, sc):
    xml = _xml(tmp_path, sc)
    z = tmp_path / "export.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("annotations.xml", sc.xml())
    convert(xml, FPS, tmp_path / "a.jsonl", tmp_path / "a.json")
    convert(z, FPS, tmp_path / "b.jsonl", tmp_path / "b.json")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_zip_without_annotations_is_rejected(tmp_path):
    z = tmp_path / "e.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("otro.xml", "<x/>")
    with pytest.raises(CvatFormatError, match="annotations.xml"):
        parse = cvat.parse_cvat
        parse(z)


# --------------------------------------------------------------------------- casos límite


def _mini(extra="", ball=None, players=None, events=(), size=40, **kw):
    ball = ball if ball is not None else [None] * size
    return to_cvat_xml(size, 1280, 720, ball, players or {}, list(events), extra_tracks=extra, **kw)


def _conv(tmp_path, xml, fps=30.0):
    src = tmp_path / "x.xml"
    src.write_text(xml, encoding="utf-8")
    return convert(src, fps, tmp_path / "gt.jsonl", tmp_path / "ev.json")


def _no_files(tmp_path):
    assert not (tmp_path / "gt.jsonl").exists() and not (tmp_path / "ev.json").exists()


def test_track_hole_and_new_track_with_same_id(tmp_path):
    def track(tid, frames, pid="P1"):
        rows = "\n".join(
            f'<box frame="{k}" outside="0" occluded="0" keyframe="1" xtl="10.00" ytl="20.00" xbr="50.00" '
            f'ybr="90.00" rotation="0.0"><attribute name="id">{pid}</attribute></box>' for k in frames)
        return f'<track id="{tid}" label="player">{rows}</track>'

    xml = _mini(extra=track(50, range(20)) + track(51, range(30, 40)))  # hueco 20..29
    _conv(tmp_path, xml)
    _, frames = read_detections(tmp_path / "gt.jsonl")
    assert [bool(f.players) for f in frames] == [True] * 20 + [False] * 10 + [True] * 10
    assert all(p.track_id == 1 for f in frames for p in f.players)


def test_fps_sets_time_axis(tmp_path):
    _conv(tmp_path, _mini(), fps=25.0)
    header, frames = read_detections(tmp_path / "gt.jsonl")
    assert header.fps == 25.0 and frames[25].t == pytest.approx(1.0)


def test_two_walls_same_frame_and_event_in_last_frame_and_rally_last_frame(tmp_path):
    xml = _mini(events=[("wall", 39, 5.0, 6.0), ("wall", 39, 7.0, 8.0), ("point_start", 30, 1.0, 1.0),
                        ("point_end", 39, 1.0, 1.0)])
    _conv(tmp_path, xml)
    ev = json.loads((tmp_path / "ev.json").read_text())["events"]
    assert [(e["frame"], e["kind"]) for e in ev] == [(39, "wall"), (39, "wall")]
    assert read_detections(tmp_path / "gt.jsonl")[0].meta["rallies"] == [[30, 39]]


def test_no_point_labels_means_empty_rallies(tmp_path):
    _conv(tmp_path, _mini())
    assert read_detections(tmp_path / "gt.jsonl")[0].meta["rallies"] == []


def test_occluded_flag_alone_hides_ball_but_keeps_occluded_player(tmp_path):
    ball = [(VISIBLE, 100.0, 100.0), (OCCLUDED, 5.0, 5.0)] + [None] * 38
    # visible con occluded=1 (aunque el atributo diga visible) → null
    xml = _mini(ball=ball, players={"P3": [((10.0, 20.0, 50.0, 90.0), True)] * 40})
    xml = xml.replace('<points frame="0" outside="0" occluded="0"', '<points frame="0" outside="0" occluded="1"')
    _conv(tmp_path, xml)
    _, frames = read_detections(tmp_path / "gt.jsonl")
    assert frames[0].ball is None and frames[1].ball is None
    assert [p.track_id for p in frames[5].players] == [3]


# --------------------------------------------------------------------------- errores SC6-SC10


def _track_player(tid, frame, pid, extra=""):
    attr = f'<attribute name="id">{pid}</attribute>' if pid else ""
    return (f'<track id="{tid}" label="player"><box frame="{frame}" outside="0" occluded="0" keyframe="1" '
            f'xtl="10.00" ytl="20.00" xbr="50.00" ybr="90.00" {extra}>{attr}</box></track>')


def test_unknown_label_names_label_and_track(tmp_path):  # SC6
    xml = _mini(extra='<track id="77" label="racket"><points frame="3" outside="0" occluded="0" '
                      'points="1.00,2.00"/></track>')
    with pytest.raises(CvatFormatError, match=r"racket") as e:
        _conv(tmp_path, xml)
    assert "track id=77" in str(e.value)
    _no_files(tmp_path)


def test_duplicate_player_id_in_frame(tmp_path):  # SC7
    xml = _mini(extra=_track_player(60, 12, "P3") + _track_player(61, 12, "P3"))
    with pytest.raises(CvatFormatError) as e:
        _conv(tmp_path, xml)
    assert "frame=12" in str(e.value) and "P3" in str(e.value)
    _no_files(tmp_path)


@pytest.mark.parametrize("pid", ["P5", None, "p1", "1"])
def test_player_id_outside_p1_p4_or_missing(tmp_path, pid):  # SC8
    with pytest.raises(CvatFormatError) as e:
        _conv(tmp_path, _mini(extra=_track_player(62, 4, pid)))
    assert "track id=62" in str(e.value)
    _no_files(tmp_path)


@pytest.mark.parametrize("frame", [40, -1, 100])
def test_event_outside_frame_range(tmp_path, frame):  # SC9
    xml = _mini(extra=f'<track id="9" label="bounce"><points frame="{frame}" outside="0" occluded="0" '
                      'points="1.00,2.00"/></track>')
    with pytest.raises(CvatFormatError) as e:
        _conv(tmp_path, xml)
    assert f"frame={frame}" in str(e.value) and "track id=9" in str(e.value)
    _no_files(tmp_path)


def _pt(label, frame, tid, extra=""):
    return (f'<track id="{tid}" label="{label}"><points frame="{frame}" outside="0" occluded="0" '
            f'points="1.00,2.00"{extra}/></track>')


@pytest.mark.parametrize("extra,needle", [
    (_pt("point_start", 5, 20), "point_start sin point_end"),
    (_pt("point_start", 5, 20) + _pt("point_start", 9, 21), "frame=9"),
    (_pt("point_end", 5, 20), "point_end sin point_start"),
    (_pt("point_end", 3, 20) + _pt("point_start", 8, 21), "point_end sin point_start"),
    (_pt("hit", 3, 20) + _pt("hit", 3, 20).replace("frame=\"3\"", "frame=\"4\""), "exactamente un fotograma"),
    ('<track id="30" label="hit"><points frame="1" outside="1" occluded="0" points="1.00,2.00"/></track>',
     "track id=30"),
    (('<track id="31" label="ball"><points frame="2" outside="0" occluded="0" points="1.00,2.00">'
     '<attribute name="visibility">visible</attribute></points></track>'
     '<track id="32" label="ball"><points frame="2" outside="0" occluded="0" points="3.00,4.00">'
     '<attribute name="visibility">visible</attribute></points></track>'), "frame=2"),
    (('<track id="33" label="ball"><points frame="2" outside="0" occluded="0" points="2000.00,4.00">'
     '<attribute name="visibility">visible</attribute></points></track>'), "track id=33"),
    (('<track id="34" label="ball"><points frame="2" outside="0" occluded="0" points="2.00,4.00">'
     '<attribute name="visibility">quizas</attribute></points></track>'), "track id=34"),
    (('<track id="35" label="ball"><box frame="2" outside="0" occluded="0" xtl="1" ytl="1" xbr="2" ybr="2"/>'
     "</track>"), "track id=35"),
    (_track_player(36, 3, "P1", 'rotation="12.0"'), "track id=36"),
])
def test_malformed_inputs_fail_closed_without_writing(tmp_path, extra, needle):  # SC10
    with pytest.raises(CvatFormatError, match=re.escape(needle)):
        _conv(tmp_path, _mini(extra=extra))
    _no_files(tmp_path)


def test_two_start_in_a_row_and_end_before_start_name_frames(tmp_path):
    with pytest.raises(CvatFormatError, match=r"frame=9"):
        _conv(tmp_path, _mini(extra=_pt("point_start", 5, 20) + _pt("point_start", 9, 21)))
    with pytest.raises(CvatFormatError, match=r"frame=3"):
        _conv(tmp_path, _mini(extra=_pt("point_end", 3, 20) + _pt("point_start", 8, 21)))


@pytest.mark.parametrize("kw,needle", [
    ({"start_frame": 5}, "start_frame"),
    ({"frame_filter": "step=2"}, "frame_filter"),
])
def test_task_must_be_contiguous_clip(tmp_path, kw, needle):
    with pytest.raises(CvatFormatError, match=needle):
        _conv(tmp_path, _mini(**kw))
    _no_files(tmp_path)


def test_project_export_is_rejected(tmp_path):
    xml = _mini().replace("<meta>", "<meta><project><name>p</name></project>")
    with pytest.raises(CvatFormatError, match="proyecto"):
        _conv(tmp_path, xml)
    xml2 = _mini().replace("</task>", "</task><task><size>3</size></task>")
    with pytest.raises(CvatFormatError, match="proyecto"):
        _conv(tmp_path, xml2)


@pytest.mark.parametrize("bomb", [
    '<!DOCTYPE annotations [<!ENTITY a "x">]>',
    '<!ENTITY a "x">',
])
def test_doctype_and_entity_are_rejected(tmp_path, bomb):
    xml = _mini().replace("<annotations>", bomb + "\n<annotations>", 1)
    with pytest.raises(CvatFormatError, match="DOCTYPE|ENTITY"):
        _conv(tmp_path, xml)
    _no_files(tmp_path)


def test_not_xml_and_wrong_root(tmp_path):
    with pytest.raises(CvatFormatError, match="XML no válido"):
        _conv(tmp_path, "esto no es xml")
    with pytest.raises(CvatFormatError, match="raíz"):
        _conv(tmp_path, "<otra/>")


def test_invalid_fps_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="fps"):
        _conv(tmp_path, _mini(), fps=0)


# --------------------------------------------------------------------------- SC12 (CLI)


def test_cli_requires_fps(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["bench", "cvat-gt", "--cvat", "x.xml", "--gt", "g", "--events", "e"])
    assert e.value.code == 2
    assert "--fps" in capsys.readouterr().err


def test_cli_invalid_xml_exits_2_without_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.xml"
    bad.write_text("<annotations>", encoding="utf-8")
    rc = main(["bench", "cvat-gt", "--cvat", str(bad), "--fps", "30",
               "--gt", str(tmp_path / "g.jsonl"), "--events", str(tmp_path / "e.json")])
    err = capsys.readouterr().err
    assert rc == 2 and "XML no válido" in err and "Traceback" not in err
    _no_files_named(tmp_path)


def _no_files_named(tmp_path):
    assert not (tmp_path / "g.jsonl").exists() and not (tmp_path / "e.json").exists()


def test_cli_format_error_names_frame(tmp_path, capsys):
    src = tmp_path / "x.xml"
    src.write_text(_mini(extra=_track_player(60, 12, "P3") + _track_player(61, 12, "P3")), encoding="utf-8")
    rc = main(["bench", "cvat-gt", "--cvat", str(src), "--fps", "30",
               "--gt", str(tmp_path / "g.jsonl"), "--events", str(tmp_path / "e.json")])
    assert rc == 2 and "frame=12" in capsys.readouterr().err
