"""Formato `detections.jsonl` (T-005): ida y vuelta, versión, robustez."""

import gzip
import json

import numpy as np
import pytest

from padel.detections_io import (
    VERSION,
    DetectionsFormatError,
    DetectionsHeader,
    DetectionsWriter,
    iter_detections,
    read_detections,
    write_detections,
)
from padel.sim import Camera, make_frames, simulate_ball
from padel.types import FrameDetections, PlayerDetection

HEADER = DetectionsHeader(fps=30.0, image_size=(1280, 720), meta={"detector": "sim", "commit": "abc"})


def _frames(n=60, seed=0):
    """Fotogramas sintéticos con jugadores (bbox, keypoints, embedding), pelota y huecos."""
    cam = Camera.default()
    t, xyz, _ = simulate_ball([5, 3, 1], [1, 10, 3], n / 30)
    rng = np.random.default_rng(seed)
    players = {"P1": np.c_[np.linspace(2, 3, n), np.full(n, 4.0)], "P3": np.c_[np.full(n, 6.0), np.linspace(15, 14, n)]}
    frames = make_frames(cam, t, players_xy=players, ball_xyz=xyz, rng=rng, ball_drop_rate=0.2,
                         extra_people=[(-2.0, 5.0)])
    for fd in frames[::3]:
        fd.players[0].keypoints = [tuple(rng.uniform(0, 700, 2)) + (float(rng.uniform()),) for _ in range(17)]
        fd.players[0].embedding = list(rng.normal(size=8))
    return frames


def _assert_same(a: list[FrameDetections], b: list[FrameDetections], tol=1e-3):
    assert len(a) == len(b)
    for fa, fb in zip(a, b):
        assert fa.frame == fb.frame and fa.t == pytest.approx(fb.t, abs=1e-6)
        assert (fa.ball is None) == (fb.ball is None)
        if fa.ball:
            assert (fa.ball.u, fa.ball.v, fa.ball.conf) == pytest.approx((fb.ball.u, fb.ball.v, fb.ball.conf), abs=tol)
        assert len(fa.players) == len(fb.players)
        for pa, pb in zip(fa.players, fb.players):
            assert pa.bbox == pytest.approx(pb.bbox, abs=tol)
            assert pa.conf == pb.conf  # las confianzas no se redondean
            assert (pa.keypoints is None) == (pb.keypoints is None)
            if pa.keypoints:
                assert np.allclose(pa.keypoints, pb.keypoints, atol=tol)
            assert (pa.embedding is None) == (pb.embedding is None)
            if pa.embedding is not None:
                assert np.allclose(pa.embedding, pb.embedding, atol=1e-5)


@pytest.mark.parametrize("name", ["detections.jsonl", "detections.jsonl.gz"])
def test_round_trip(tmp_path, name):
    frames = _frames()
    path = tmp_path / name
    assert write_detections(path, HEADER, frames) == len(frames)
    header, back = read_detections(path)
    assert header == HEADER
    _assert_same(frames, back)
    # el punto de apoyo (lo que usa el tracker) sobrevive al redondeo a 0,001 px
    for fa, fb in zip(frames, back):
        for pa, pb in zip(fa.players, fb.players):
            assert pa.foot_point() == pytest.approx(pb.foot_point(), abs=1e-3)


def test_gzip_is_really_compressed(tmp_path):
    write_detections(tmp_path / "d.jsonl.gz", HEADER, _frames())
    with gzip.open(tmp_path / "d.jsonl.gz", "rt") as f:
        assert json.loads(f.readline())["format"] == "padel-detections"


def test_header_is_first_line_and_versioned(tmp_path):
    write_detections(tmp_path / "d.jsonl", HEADER, _frames(5))
    first = json.loads((tmp_path / "d.jsonl").read_text().splitlines()[0])
    assert first == {"format": "padel-detections", "version": VERSION, "fps": 30.0,
                     "image_size": [1280, 720], "meta": {"detector": "sim", "commit": "abc"}}


def test_lazy_iteration(tmp_path):
    write_detections(tmp_path / "d.jsonl", HEADER, _frames(30))
    header, stream = iter_detections(tmp_path / "d.jsonl")
    with stream:
        it = iter(stream)
        assert header.fps == 30.0
        assert next(it).frame == 0 and next(it).frame == 1


def test_newer_version_is_rejected(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({**HEADER.to_dict(), "version": VERSION + 1}) + "\n")
    with pytest.raises(DetectionsFormatError, match="no soportada"):
        read_detections(p)


@pytest.mark.parametrize("first", ["", "{}\n", "[1]\n", "null\n", '{"format":"otra","version":1}\n', "no es json\n",
                                   '{"format":"padel-detections","version":1,"fps":NaN,"image_size":[1,1]}\n',
                                   '{"format":"padel-detections","version":1,"fps":30,"image_size":[1.5,2]}\n',
                                   '{"format":"padel-detections","version":1,"fps":30}\n',
                                   '{"format":"padel-detections","version":0,"fps":30,"image_size":[1,1]}\n'])
def test_bad_header(tmp_path, first):
    p = tmp_path / "d.jsonl"
    p.write_text(first)
    with pytest.raises(DetectionsFormatError, match="línea 1"):
        read_detections(p)


def test_unknown_fields_are_ignored(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({**HEADER.to_dict(), "futuro": 1}) + "\n"
                 + json.dumps({"frame": 0, "t": 0.0, "players": [], "ball": None, "audio": [1, 2]}) + "\n")
    _, frames = read_detections(p)
    assert frames[0].frame == 0 and frames[0].ball is None


def test_track_id_round_trip_and_optional(tmp_path):
    """`track_id` (GT y trackers externos, T-130) va y vuelve; sin él la línea no cambia."""
    p = tmp_path / "d.jsonl"
    with_id = PlayerDetection((1.0, 2.0, 3.0, 4.0), 0.9, track_id=7)
    without = PlayerDetection((1.0, 2.0, 3.0, 4.0), 0.9)
    write_detections(p, HEADER, [FrameDetections(0, 0.0, [with_id, without], None)])
    _, (f,) = read_detections(p)
    assert [x.track_id for x in f.players] == [7, None]
    line = json.loads(p.read_text().splitlines()[1])
    assert line["players"][0]["track_id"] == 7 and "track_id" not in line["players"][1]


@pytest.mark.parametrize("bad", ["3", 2.5, True])
def test_track_id_must_be_integer(tmp_path, bad):
    p = tmp_path / "d.jsonl"
    player = {"bbox": [1, 2, 3, 4], "conf": 0.9, "track_id": bad}
    p.write_text(json.dumps(HEADER.to_dict()) + "\n"
                 + json.dumps({"frame": 0, "t": 0.0, "players": [player], "ball": None}) + "\n")
    with pytest.raises(DetectionsFormatError, match="track_id"):
        read_detections(p)


def test_truncated_last_line(tmp_path):
    """Un trabajo de detección interrumpido deja la última línea a medias."""
    p = tmp_path / "d.jsonl"
    write_detections(p, HEADER, _frames(10))
    p.write_text(p.read_text() + '{"frame": 10, "t": 0.33, "players": [{"bbox": [1, 2')
    with pytest.raises(DetectionsFormatError, match="línea 12"):
        read_detections(p)
    with pytest.warns(UserWarning, match="truncado"):
        _, frames = read_detections(p, allow_truncated=True)
    assert [f.frame for f in frames] == list(range(10))
    _, stream = iter_detections(p, allow_truncated=True)
    with stream, pytest.warns(UserWarning):
        assert len(list(stream)) == 10
    assert stream.truncated


def test_corrupt_line_in_the_middle_is_always_an_error(tmp_path):
    p = tmp_path / "d.jsonl"
    write_detections(p, HEADER, _frames(5))
    lines = p.read_text().splitlines(keepends=True)
    lines[3] = "{roto\n"
    p.write_text("".join(lines))
    with pytest.raises(DetectionsFormatError, match="línea 4"):
        read_detections(p, allow_truncated=True)


def test_frame_order_is_enforced(tmp_path):
    p = tmp_path / "d.jsonl"
    fd = FrameDetections(frame=3, t=0.1)
    with pytest.raises(ValueError, match="orden"), DetectionsWriter(p, HEADER) as w:
        w.write(fd)
        w.write(FrameDetections(frame=3, t=0.1))
    p.write_text(json.dumps(HEADER.to_dict()) + "\n"
                 + json.dumps({"frame": 5, "t": 0.2}) + "\n" + json.dumps({"frame": 4, "t": 0.1}) + "\n")
    with pytest.raises(DetectionsFormatError, match="línea 3"):
        read_detections(p)


def test_bad_bbox_is_reported_with_line(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps(HEADER.to_dict()) + "\n"
                 + json.dumps({"frame": 0, "t": 0.0, "players": [{"bbox": [1, 2, 3], "conf": 0.5}]}) + "\n")
    with pytest.raises(DetectionsFormatError, match="línea 2"):
        read_detections(p)


def test_size_per_frame_is_reasonable(tmp_path):
    """Un partido de 90 min a 30 fps son 162.000 fotogramas: el formato debe ser compacto.
    Salida típica de una red: float32 (las confianzas se escriben con su forma corta exacta)."""
    rng = np.random.default_rng(0)
    frames = [FrameDetections(frame=i, t=i / 30, players=[PlayerDetection(
        bbox=tuple(float(x) for x in rng.uniform(0, 1280, 4).astype(np.float32)),
        conf=float(np.float32(rng.uniform())),
        keypoints=[tuple(float(x) for x in np.r_[rng.uniform(0, 720, 2), rng.uniform()].astype(np.float32))
                   for _ in range(17)]) for _ in range(4)]) for i in range(100)]
    write_detections(tmp_path / "d.jsonl", HEADER, frames)
    write_detections(tmp_path / "d.jsonl.gz", HEADER, frames)
    per_frame = (tmp_path / "d.jsonl").stat().st_size / 100
    per_frame_gz = (tmp_path / "d.jsonl.gz").stat().st_size / 100
    assert per_frame < 2500  # 4 jugadores con 17 keypoints
    assert per_frame_gz < per_frame / 2  # medido: 2325 → 987 B con datos aleatorios float32


def test_confidence_near_threshold_is_not_rounded(tmp_path):
    """Las confianzas no se redondean: 0,49996 → 0,5 cambiaría el punto de apoyo (umbral 0,5)."""
    kps = [(0.0, 0.0, 0.0)] * 15 + [(300.0, 500.0, 0.49996), (310.0, 505.0, 0.9)]
    fd = FrameDetections(frame=0, t=0.0, players=[PlayerDetection(bbox=(280, 300, 330, 520), conf=0.9, keypoints=kps)])
    write_detections(tmp_path / "d.jsonl", HEADER, [fd])
    _, (back,) = read_detections(tmp_path / "d.jsonl")
    assert back.players[0].foot_point() == fd.players[0].foot_point() == (310.0, 505.0)


def test_numpy_keypoints_from_the_detector(tmp_path):
    """YOLO-Pose da arrays numpy float32: se escriben bien y vuelven con la misma confianza."""
    kps = np.c_[np.random.default_rng(1).uniform(0, 700, (17, 2)), np.full(17, 0.75)].astype(np.float32)
    fd = FrameDetections(frame=0, t=0.0, players=[PlayerDetection(bbox=(1, 2, 3, 4), conf=np.float32(0.6), keypoints=kps)])
    write_detections(tmp_path / "d.jsonl", HEADER, [fd])
    _, (back,) = read_detections(tmp_path / "d.jsonl")
    assert np.allclose(back.players[0].keypoints, kps, atol=1e-3)
    assert np.float32(back.players[0].conf) == np.float32(0.6)  # exacto en float32
    assert '"conf":0.6,' in (tmp_path / "d.jsonl").read_text()


def test_interrupted_gzip_keeps_flushed_frames(tmp_path):
    """Trabajo GPU cortado a mitad de un `.gz`: se recupera lo que se vació a disco."""
    p = tmp_path / "d.jsonl.gz"
    frames = _frames(60)
    w = DetectionsWriter(p, HEADER, flush_every=20)
    w.__enter__()
    for fd in frames[:50]:
        w.write(fd)
    w._gz.fileobj.flush()  # simulamos el corte: el proceso muere sin cerrar el gzip
    raw = p.read_bytes()
    w.__exit__(None, None, None)
    cut = tmp_path / "cut.jsonl.gz"
    cut.write_bytes(raw)
    with pytest.raises(DetectionsFormatError, match="cortado"):
        read_detections(cut)
    with pytest.warns(UserWarning, match="truncado"):
        _, back = read_detections(cut, allow_truncated=True)
    assert [f.frame for f in back] == list(range(40))  # los dos bloques vaciados (flush cada 20)


def test_meta_not_json_does_not_leave_a_file(tmp_path):
    p = tmp_path / "d.jsonl"
    with pytest.raises(TypeError), DetectionsWriter(p, DetectionsHeader(30, (1, 1), meta={"video": tmp_path})):
        pass
    assert not p.exists()


@pytest.mark.parametrize("line", ["null", "[1]", '{"frame": 0, "t": NaN}'])
def test_bad_frame_objects_are_format_errors(tmp_path, line):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps(HEADER.to_dict()) + "\n" + line + "\n")
    with pytest.raises(DetectionsFormatError, match="línea 2"):
        read_detections(p)


def test_gzip_renamed_as_plain_is_a_format_error(tmp_path):
    write_detections(tmp_path / "d.jsonl.gz", HEADER, _frames(3))
    (tmp_path / "x.jsonl").write_bytes((tmp_path / "d.jsonl.gz").read_bytes())
    with pytest.raises(DetectionsFormatError, match="línea 1"):
        read_detections(tmp_path / "x.jsonl")
