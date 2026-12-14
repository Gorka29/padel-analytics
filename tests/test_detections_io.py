"""Formato `detections.jsonl` (T-005): ida y vuelta, versión, robustez."""

import gzip
import json

import numpy as np
import pytest

from padel.detections_io import (
    TRACK_ID_MISSING,
    VERSION,
    DetectionsFormatError,
    DetectionsHeader,
    DetectionsWriter,
    iter_detections,
    read_detection_columns,
    read_detections,
    write_detections,
)
from padel.sim import Camera, make_frames, simulate_ball
from padel.types import BallDetection, FrameDetections, PlayerDetection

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


# --- lectura columnar (T-029) -------------------------------------------------------------------

def _pl(x=1.0, conf=0.9, kps=None, emb=None, tid=None):
    return PlayerDetection((x, 2.0, x + 10, 22.0), conf, keypoints=kps, embedding=emb, track_id=tid)


def _kps(rng, k=17):
    return [tuple(float(x) for x in rng.uniform(0, 700, 2)) + (float(rng.uniform()),) for _ in range(k)]


def _mixed_file(tmp_path, name):
    """Sim (pelota con huecos, persona fuera de pista, keypoints/embedding en 1 de cada 3) más
    fotogramas a mano: sin jugadores (`[]` y clave ausente), sin pelota, jugador sin keypoints junto
    a otro con ellos, `track_id` presente y ausente."""
    rng = np.random.default_rng(3)
    frames = _frames(30)
    n = frames[-1].frame + 1
    ball = BallDetection(10.0, 20.0, 0.7)
    frames += [
        FrameDetections(n, n / 30, [], None),
        FrameDetections(n + 1, (n + 1) / 30, [], ball),
        FrameDetections(n + 2, (n + 2) / 30, [_pl(5, kps=_kps(rng), emb=[0.5] * 8, tid=2), _pl(50, tid=None)], ball),
        FrameDetections(n + 3, (n + 3) / 30, [_pl(7, tid=9), _pl(8, kps=_kps(rng), tid=0)], None),
    ]
    p = tmp_path / name
    write_detections(p, HEADER, frames)
    line = json.dumps({"frame": n + 10, "t": 1.5, "ball": None}) + "\n"  # clave `players` ausente
    with gzip.open(p, "rt") if name.endswith(".gz") else open(p) as f:
        text = f.read()
    with gzip.open(p, "wt") if name.endswith(".gz") else open(p, "w") as f:
        f.write(text + line)
    return p


def test_infinite_frame_is_a_format_error_in_both_readers(tmp_path):
    p = _write_raw(tmp_path, ['{"frame": Infinity, "t": 0.0}'])
    with pytest.raises(DetectionsFormatError, match="línea 2") as row:
        read_detections(p)
    with pytest.raises(DetectionsFormatError, match="línea 2") as col:
        read_detection_columns(p)
    assert str(col.value) == str(row.value)


@pytest.mark.parametrize("name", ["d.jsonl", "d.jsonl.gz"])
def test_columns_round_trip_equals_row_reader(tmp_path, name):  # SC1
    p = _mixed_file(tmp_path, name)
    header, frames = read_detections(p)
    cols = read_detection_columns(p)
    assert cols.header == header
    assert cols.to_frames() == frames
    assert len(cols) == len(frames)
    assert cols.player_start[-1] == sum(len(f.players) for f in frames)
    assert np.all(np.diff(cols.player_start) >= 0)
    assert not cols.truncated
    assert any(not f.players for f in frames) and any(f.ball is None for f in frames)
    assert cols.frame_detections(len(frames) - 2) == frames[-2]


def test_columns_arrays_match_row_reader(tmp_path):  # SC2
    p = _mixed_file(tmp_path, "d.jsonl")
    _, frames = read_detections(p)
    c = read_detection_columns(p)
    n, m = len(frames), sum(len(f.players) for f in frames)
    shapes = {"frames": ((n,), np.int64), "t": ((n,), np.float64), "ball_uv": ((n, 2), np.float64),
              "ball_conf": ((n,), np.float64), "has_ball": ((n,), np.bool_),
              "player_start": ((n + 1,), np.int64), "player_frame": ((m,), np.int64),
              "bbox": ((m, 4), np.float64), "player_conf": ((m,), np.float64),
              "keypoints": ((m, 17, 3), np.float64), "has_keypoints": ((m,), np.bool_),
              "embedding": ((m, 8), np.float64), "has_embedding": ((m,), np.bool_),
              "track_id": ((m,), np.int64), "has_track_id": ((m,), np.bool_)}
    for name, (shape, dtype) in shapes.items():
        a = getattr(c, name)
        assert a.shape == shape and a.dtype == dtype, name
        assert not a.flags.writeable, name
    for i, f in enumerate(frames):
        assert c.frames[i] == f.frame and c.t[i] == f.t and c.has_ball[i] == (f.ball is not None)
        if f.ball is None:
            assert np.isnan(c.ball_uv[i]).all() and np.isnan(c.ball_conf[i])
        else:
            assert tuple(c.ball_uv[i]) == (f.ball.u, f.ball.v) and c.ball_conf[i] == f.ball.conf
        sl = c.players_of(i)
        assert sl.stop - sl.start == len(f.players)
        for j, pl in zip(range(sl.start, sl.stop), f.players):
            assert c.player_frame[j] == i
            assert tuple(c.bbox[j]) == pl.bbox and c.player_conf[j] == pl.conf
            assert c.has_keypoints[j] == (pl.keypoints is not None)
            if pl.keypoints is None:
                assert np.isnan(c.keypoints[j]).all()
            else:
                assert np.array_equal(c.keypoints[j], np.array(pl.keypoints), equal_nan=True)
            assert c.has_embedding[j] == (pl.embedding is not None)
            if pl.embedding is None:
                assert np.isnan(c.embedding[j]).all()
            else:
                assert np.array_equal(c.embedding[j], np.array(pl.embedding))
            assert c.has_track_id[j] == (pl.track_id is not None)
            assert c.track_id[j] == (TRACK_ID_MISSING if pl.track_id is None else pl.track_id)
    assert c.has_keypoints.any() and not c.has_keypoints.all() and (c.track_id == 0).any()
    assert (c.track_id == TRACK_ID_MISSING).any() and (c.track_id == 9).any()


def _write_raw(tmp_path, lines, head=None):
    p = tmp_path / "bad.jsonl"
    p.write_text("\n".join([head if head is not None else json.dumps(HEADER.to_dict()), *lines]) + "\n")
    return p


def _fr(frame=0, **kw):
    return json.dumps({"frame": frame, "t": frame / 30, "players": [], "ball": None, **kw})


_PLAYER = {"bbox": [1, 2, 3, 4], "conf": 0.5}
_BAD_FILES = {
    "empty": ("", []), "no_format": ("{}", []), "list_header": ("[1]", []), "other": ('{"format":"otra","version":1}', []),
    "not_json": ("no es json", []), "nan_fps": ('{"format":"padel-detections","version":1,"fps":NaN,"image_size":[1,1]}', []),
    "newer": (json.dumps({**HEADER.to_dict(), "version": VERSION + 1}), []),
    "corrupt_middle": (None, [_fr(0), "{roto", _fr(2)]),
    "order": (None, [_fr(5), _fr(4)]),
    "bbox3": (None, [_fr(0, players=[{"bbox": [1, 2, 3], "conf": 0.5}])]),
    "tid_str": (None, [_fr(0, players=[{**_PLAYER, "track_id": "3"}])]),
    "tid_float": (None, [_fr(0, players=[{**_PLAYER, "track_id": 2.5}])]),
    "tid_bool": (None, [_fr(0, players=[{**_PLAYER, "track_id": True}])]),
    "null": (None, ["null"]), "list": (None, ["[1]"]), "t_nan": (None, ['{"frame": 0, "t": NaN}']),
    "kp_short": (None, [_fr(0, players=[{**_PLAYER, "keypoints": [[1, 2]]}])]),
    "no_conf": (None, [_fr(0, players=[{"bbox": [1, 2, 3, 4]}])]),
}


@pytest.mark.parametrize("case", sorted(_BAD_FILES))
def test_columns_fail_like_row_reader(tmp_path, case):  # SC3
    head, lines = _BAD_FILES[case]
    p = _write_raw(tmp_path, lines, head)
    with pytest.raises(DetectionsFormatError) as row:
        read_detections(p)
    with pytest.raises(DetectionsFormatError) as col:
        read_detection_columns(p)
    assert str(col.value) == str(row.value)
    with pytest.raises(DetectionsFormatError) as col2:
        read_detection_columns(p, allow_truncated=True)  # línea corrupta con salto de línea: error siempre
    assert str(col2.value) == str(row.value)


def test_columns_gzip_renamed_as_plain(tmp_path):  # SC3
    write_detections(tmp_path / "d.jsonl.gz", HEADER, _frames(3))
    (tmp_path / "x.jsonl").write_bytes((tmp_path / "d.jsonl.gz").read_bytes())
    with pytest.raises(DetectionsFormatError) as row:
        read_detections(tmp_path / "x.jsonl")
    with pytest.raises(DetectionsFormatError) as col:
        read_detection_columns(tmp_path / "x.jsonl")
    assert str(col.value) == str(row.value)


def test_columns_truncated_last_line(tmp_path):  # SC4
    p = tmp_path / "d.jsonl"
    write_detections(p, HEADER, _frames(10))
    p.write_text(p.read_text() + '{"frame": 10, "t": 0.33, "players": [{"bbox": [1, 2')
    with pytest.raises(DetectionsFormatError, match="línea 12"):
        read_detection_columns(p)
    with pytest.warns(UserWarning, match="truncado"):
        cols = read_detection_columns(p, allow_truncated=True)
    with pytest.warns(UserWarning):
        _, frames = read_detections(p, allow_truncated=True)
    assert cols.truncated and len(cols) == 10
    assert len(cols.t) == len(cols.frames) == len(cols.player_start) - 1
    assert cols.to_frames() == frames


def test_columns_interrupted_gzip(tmp_path):  # SC4
    p = tmp_path / "d.jsonl.gz"
    w = DetectionsWriter(p, HEADER, flush_every=20)
    w.__enter__()
    for fd in _frames(60)[:50]:
        w.write(fd)
    w._gz.fileobj.flush()
    raw = p.read_bytes()
    w.__exit__(None, None, None)
    cut = tmp_path / "cut.jsonl.gz"
    cut.write_bytes(raw)
    with pytest.raises(DetectionsFormatError, match="cortado"):
        read_detection_columns(cut)
    with pytest.warns(UserWarning, match="truncado"):
        cols = read_detection_columns(cut, allow_truncated=True)
    with pytest.warns(UserWarning):
        _, frames = read_detections(cut, allow_truncated=True)
    assert cols.truncated and len(cols) == 40
    assert len(cols.t) == len(cols.frames) == len(cols.player_start) - 1
    assert cols.to_frames() == frames


def test_columns_header_only(tmp_path):  # SC5a
    p = _write_raw(tmp_path, [])
    c = read_detection_columns(p)
    assert len(c) == 0 and c.player_start.tolist() == [0]
    assert c.keypoints.shape == (0, 0, 3) and c.embedding.shape == (0, 0) and c.bbox.shape == (0, 4)
    assert c.ball_uv.shape == (0, 2) and c.to_frames() == []


def _kp_line(frame, k, emb=None):
    pl = {**_PLAYER, "keypoints": [[1, 2, 0.5]] * k}
    if emb is not None:
        pl["embedding"] = [0.1] * emb
    return _fr(frame, players=[pl])


def test_columns_keypoint_count_must_be_constant(tmp_path):  # SC5b
    p = _write_raw(tmp_path, [_kp_line(0, 17), _kp_line(1, 5)])
    with pytest.raises(DetectionsFormatError, match=r"línea 3.*5 keypoints.*17"):
        read_detection_columns(p)


def test_columns_embedding_size_must_be_constant(tmp_path):  # SC5c
    p = _write_raw(tmp_path, [_kp_line(0, 17, 8), _kp_line(1, 17, 4)])
    with pytest.raises(DetectionsFormatError, match=r"línea 3.*4.*8"):
        read_detection_columns(p)


def test_columns_without_embeddings(tmp_path):  # SC5d
    p = _mixed_file(tmp_path, "d.jsonl")
    _, frames = read_detections(p)
    c = read_detection_columns(p, embeddings=False)
    assert c.embedding.shape == (len(c.bbox), 0) and not c.has_embedding.any()
    for f in frames:
        for pl in f.players:
            pl.embedding = None
    assert c.to_frames() == frames


def test_columns_int64_overflow_is_format_error(tmp_path):  # SC5e
    p = _write_raw(tmp_path, [_fr(0, players=[{**_PLAYER, "track_id": 2**63}])])
    with pytest.raises(DetectionsFormatError, match="línea 2"):
        read_detection_columns(p)
    p = _write_raw(tmp_path, [_fr(2**63)])
    with pytest.raises(DetectionsFormatError, match="línea 2"):
        read_detection_columns(p)


def test_columns_null_in_bbox_is_not_a_nan(tmp_path):  # SC5f
    p = _write_raw(tmp_path, [_fr(0, players=[{"bbox": [1, None, 3, 4], "conf": 0.5}])])
    with pytest.raises(DetectionsFormatError, match="línea 2"):
        read_detection_columns(p)


def test_columns_failed_last_line_keeps_columns_aligned(tmp_path):  # decisión 3
    p = tmp_path / "d.jsonl"
    write_detections(p, HEADER, _frames(5))
    # primer jugador válido (con keypoints) y segundo con bbox roto, última línea sin salto de línea:
    # no debe quedar nada del fotograma a medias
    p.write_text(p.read_text() + '{"frame": 5, "t": 0.2, "players": [{"bbox": [1, 2, 3, 4], "conf": 0.5, '
                 '"keypoints": [[1, 2, 3]]}, {"bbox": [1, 2, 3], "conf": 0.5}]}')
    with pytest.warns(UserWarning):
        c = read_detection_columns(p, allow_truncated=True)
    assert len(c) == 5 and len(c.bbox) == c.player_start[-1] == len(c.keypoints) == len(c.player_conf)
    # sin jugadores con keypoints antes, el K del fotograma descartado tampoco se queda fijado
    q = _write_raw(tmp_path, [])
    q.write_text(q.read_text() + '{"frame": 0, "t": 0.0, "players": [{"bbox": [1, 2, 3, 4], "conf": 0.5, '
                 '"keypoints": [[1, 2, 3]]}, {"bbox": [1, 2, 3], "conf": 0.5}]}')
    with pytest.warns(UserWarning):
        c = read_detection_columns(q, allow_truncated=True)
    assert len(c) == 0 and c.keypoints.shape == (0, 0, 3)
