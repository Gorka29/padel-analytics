"""T-005: formato `detections.jsonl` versionado (contrato detect → analyze, ADR-001).

El criterio es la ida y vuelta EXACTA: lo que produce el simulador (con ruido, keypoints,
apariencias, pelota perdida y personas fuera de pista) se escribe, se lee y es idéntico campo a
campo; y el análisis sobre el fichero da exactamente el mismo resultado que sobre memoria.
"""

import gzip
import json

import numpy as np
import pytest
from helpers.scenarios import FPS, rally

from padel.court import CourtCalibration
from padel.io import (
    SCHEMA,
    SCHEMA_VERSION,
    DetectionsFormatError,
    DetectionsHeader,
    DetectionsWriter,
    iter_detections,
    read_detections,
    write_detections,
)
from padel.io import detections as det_mod
from padel.sim import Camera, make_frames, simulate_ball
from padel.tracking.players import track_players
from padel.types import BallDetection, FrameDetections, PlayerDetection

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), (CAM.width, CAM.height))
HEADER = DetectionsHeader(
    fps=FPS,
    image_size=(CAM.width, CAM.height),
    source="sim://rally",
    producer={"name": "padel.sim", "weights_sha256": None},
    created_at="2026-11-29T12:00:00Z",
    extra={"nota": "pista 1 · cámara fija"},  # no ASCII a propósito
)


def _write_lines(tmp_path, lines, name="d.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(x) if not isinstance(x, str) else x for x in lines) + "\n")
    return path


GOOD_H = {"schema": SCHEMA, "schema_version": 1}
GOOD_F = {"frame": 0, "t": 0.0, "players": [], "ball": None}
END1 = {"end": True, "n_frames": 1}


def sim_frames(seed=0, n_seconds=4.0):
    gt = rally(n_seconds)
    n = len(gt["A"])
    times = np.arange(n) / FPS
    rng = np.random.default_rng(seed)
    _, ball_xyz, _ = simulate_ball([2.0, 3.0, 1.0], [1.0, 9.0, 3.0], n_seconds, fps=FPS)
    ball_xyz = ball_xyz[:n]
    app = {k: rng.normal(size=8) for k in gt}
    return make_frames(
        CAM, times, gt, ball_xyz=ball_xyz, rng=rng, ball_noise_px=1.5, ball_drop_rate=0.2,
        extra_people=[(-2.0, 5.0)], with_keypoints=True, player_noise_px=1.0,
        player_drop_rate=0.05, appearance=app, appearance_noise=0.1,
    )


@pytest.fixture(scope="module")
def frames():
    fr = sim_frames()
    # el escenario cubre todos los casos del formato
    assert any(f.ball is None for f in fr) and any(f.ball is not None for f in fr)
    assert any(p.keypoints is None for f in fr for p in f.players)  # persona fuera de pista
    assert any(p.embedding is not None for f in fr for p in f.players)
    for f in fr:  # ids de un tracker externo en los jugadores con apariencia (np.int64 a propósito)
        for i, p in enumerate(f.players):
            if p.embedding is not None:
                p.track_id = np.int64(i + 1)
    return fr


@pytest.mark.parametrize("name", ["detections.jsonl", "detections.jsonl.gz"])
def test_round_trip_is_exact(tmp_path, frames, name):
    path = tmp_path / name
    n = write_detections(path, frames, HEADER)
    assert n == len(frames)
    header, back = read_detections(path)
    assert back == frames  # igualdad exacta de floats (JSON guarda repr de 17 dígitos)
    assert header == HEADER
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            assert json.loads(fh.readline())["schema"] == SCHEMA


def test_analysis_from_file_equals_analysis_in_memory(tmp_path, frames):
    path = tmp_path / "d.jsonl"
    write_detections(path, frames, HEADER)
    _, back = read_detections(path)
    a = track_players(CALIB, frames)
    b = track_players(CALIB, back)
    for pid in a.positions:
        np.testing.assert_array_equal(a.positions[pid], b.positions[pid])
    assert a.side_changes == b.side_changes


def test_track_id_round_trip_and_optional_fields_omitted(tmp_path):
    fr = [
        FrameDetections(0, 0.0, [PlayerDetection((1, 2, 3, 4), 0.5, track_id=7)], None),
        FrameDetections(2, 1 / 15, [PlayerDetection((1.5, 2, 3, 4.25), 1.0)], BallDetection(1, 2, 0)),
    ]
    path = tmp_path / "d.jsonl"
    write_detections(path, fr)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert json.loads(lines[-1]) == {"end": True, "n_frames": 2}
    h = json.loads(lines[0])
    assert h["schema"] == SCHEMA and h["schema_version"] == SCHEMA_VERSION == 1
    p0, p1 = json.loads(lines[1])["players"][0], json.loads(lines[2])["players"][0]
    assert p0 == {"bbox": [1.0, 2.0, 3.0, 4.0], "conf": 0.5, "track_id": 7}
    assert "keypoints" not in p1 and "embedding" not in p1 and "track_id" not in p1
    _, back = read_detections(path)
    assert back[0].players[0].track_id == 7 and back[1].players[0].track_id is None
    assert back == fr


def test_iter_is_lazy_and_streams(tmp_path, frames):
    path = tmp_path / "d.jsonl"
    write_detections(path, frames, HEADER)
    header, it = iter_detections(path)
    assert header.fps == FPS
    assert next(it) == frames[0]
    assert list(it) == frames[1:]
    # perezoso de verdad: con la última línea corrupta, los primeros fotogramas se leen y el error
    # sólo aparece al llegar a ella
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1] + ['{"end": tru']) + "\n", encoding="utf-8")
    _, it = iter_detections(path)
    got = [next(it) for _ in range(5)]
    assert got == frames[:5]
    with pytest.raises(DetectionsFormatError, match="JSON inválido"):
        list(it)


def test_discarded_iterator_leaves_no_open_file(tmp_path, frames, recwarn):
    import gc

    path = tmp_path / "d.jsonl"
    write_detections(path, frames, HEADER)
    _, it = iter_detections(path)
    del it
    gc.collect()
    assert not [w for w in recwarn if issubclass(w.category, ResourceWarning)]


# --------------------------------------------------------------------------- truncado y E/S


def test_truncated_at_line_boundary_is_detected(tmp_path, frames):
    """Copia a medias desde la GPU que termina justo en un salto de línea."""
    path = tmp_path / "d.jsonl"
    write_detections(path, frames, HEADER)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    cut = tmp_path / "cut.jsonl"
    cut.write_text("".join(lines[:6]), encoding="utf-8")  # cabecera + 5 fotogramas, sin cierre
    with pytest.raises(DetectionsFormatError, match="falta el registro de cierre tras 5"):
        read_detections(cut)


@pytest.mark.parametrize(
    "tail, match",
    [
        ([{"end": True, "n_frames": 2}], "cierre incoherente"),
        ([{"end": False, "n_frames": 1}], "cierre incoherente"),
        ([END1, {**GOOD_F, "frame": 1}], "después del cierre"),
        ([{"end": True}], "faltan"),
    ],
)
def test_bad_end_record(tmp_path, tail, match):
    with pytest.raises(DetectionsFormatError, match=match):
        read_detections(_write_lines(tmp_path, [GOOD_H, GOOD_F, *tail]))


def test_truncated_gzip_is_a_format_error(tmp_path, frames):
    path = tmp_path / "d.jsonl.gz"
    write_detections(path, frames, HEADER)
    data = path.read_bytes()
    cut = tmp_path / "cut.jsonl.gz"
    cut.write_bytes(data[: len(data) // 2])
    with pytest.raises(DetectionsFormatError, match="truncado"):
        read_detections(cut)
    notgz = tmp_path / "x.jsonl.gz"  # nombre .gz pero contenido de texto: se detecta por contenido
    write_detections(tmp_path / "x.jsonl", frames[:3], HEADER)
    (tmp_path / "x.jsonl").rename(notgz)
    assert read_detections(notgz)[1] == frames[:3]
    gz_named_plain = tmp_path / "y.jsonl"  # y al revés
    gz_named_plain.write_bytes(data)
    assert read_detections(gz_named_plain)[1] == frames
    binary = tmp_path / "bin.jsonl"
    binary.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(DetectionsFormatError):
        read_detections(binary)


@pytest.mark.parametrize("name", ["d.jsonl", "d.jsonl.gz"])
def test_writer_is_atomic_on_failure(tmp_path, frames, name):
    path = tmp_path / name
    with pytest.raises(RuntimeError, match="GPU caída"), DetectionsWriter(path, HEADER) as w:
        for fd in frames[:10]:
            w.write(fd)
        raise RuntimeError("GPU caída")
    assert not list(tmp_path.iterdir())  # ni el fichero ni el temporal
    # si ya existía un resultado anterior, un fallo no lo toca
    write_detections(path, frames[:3], HEADER)
    before = path.read_bytes()
    with pytest.raises(RuntimeError), DetectionsWriter(path, HEADER) as w:
        w.write(frames[0])
        raise RuntimeError("otra vez")
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_concurrent_writers_do_not_share_the_temporary(tmp_path, frames):
    path = tmp_path / "d.jsonl"
    with DetectionsWriter(path, HEADER) as w1, DetectionsWriter(path, HEADER) as w2:
        w1.write(frames[0])
        w2.write(frames[0])
        w2.write(frames[1])
    _, back = read_detections(path)  # gana el último en cerrar, completo y sin mezclas
    assert back == frames[:1]
    assert [p.name for p in tmp_path.iterdir()] == ["d.jsonl"]


def test_writer_is_not_reusable(tmp_path, frames):
    w = DetectionsWriter(tmp_path / "d.jsonl", HEADER)
    with w:
        w.write(frames[0])
    with pytest.raises(RuntimeError, match="reutilizable"), w:
        pass


# --------------------------------------------------------------------------- rechazo




@pytest.mark.parametrize(
    "lines, match",
    [
        ([], "vacío"),
        ([GOOD_F], "cabecera"),  # fichero sin cabecera (formato antiguo sin versión)
        ([{**GOOD_H, "schema_version": 2}, GOOD_F], "más nueva"),
        ([{**GOOD_H, "schema_version": 0}], "inválida"),
        ([{**GOOD_H, "schema_version": "1"}], "entero"),
        ([{**GOOD_H, "fps": -30}], "fps"),
        ([{**GOOD_H, "colour": 1}], "desconocidas"),
        ([GOOD_H, {**GOOD_F, "extra": 1}], "desconocidas"),
        ([GOOD_H, {**GOOD_F, "t": "NaN"}], "numérico"),
        ([GOOD_H, '{"frame": 0, "t": NaN, "players": [], "ball": null}'], "finito"),
        ([GOOD_H, GOOD_F, {**GOOD_F, "frame": 0}], "no creciente"),
        ([GOOD_H, {**GOOD_F, "frame": 1, "t": 1.0}, {**GOOD_F, "frame": 2, "t": 0.5}], "decreciente"),
        ([GOOD_H, {**GOOD_F, "frame": True}], "entero"),
        ([GOOD_H, {**GOOD_F, "ball": {"u": 1, "v": 2}}], "faltan"),
        ([GOOD_H, {**GOOD_F, "ball": {"u": 1, "v": 2, "conf": 1.5}}], r"\[0, 1\]"),
        ([GOOD_H, {**GOOD_F, "players": [{"bbox": [3, 0, 1, 1], "conf": 1}]}], "invertida"),
        ([GOOD_H, {**GOOD_F, "players": [{"bbox": [0, 0, 1], "conf": 1}]}], "bbox"),
        ([GOOD_H, {**GOOD_F, "players": [{"bbox": [0, 0, 1, 1], "conf": 1,
                                          "keypoints": [[0, 0, 1]] * 16}]}], "17"),
        ([GOOD_H, '{"frame": 0, "t": 0.0, "pla'], r"d\.jsonl:2.*truncado"),
        (['{"schema": "padel-detections", "schema_version": 1, "extra": {"x": NaN}}'],
         r"d\.jsonl:1.*no finito"),
        ([GOOD_H, {**GOOD_F, "t": -1.0}], "negativo"),
        ([GOOD_H, {**GOOD_F, "players": [{"bbox": [0, 0, 1, 1], "conf": 1,
                                          "keypoints": [[0, 0]] * 17}]}], "keypoint"),
    ],
)
def test_invalid_files_are_rejected_with_location(tmp_path, lines, match):
    path = _write_lines(tmp_path, lines) if lines else tmp_path / "d.jsonl"
    if not lines:
        path.write_text("")
    with pytest.raises(DetectionsFormatError, match=match):
        read_detections(path)


@pytest.mark.parametrize(
    "bad",
    [
        FrameDetections(0, float("nan"), [], None),
        FrameDetections(0, 0.0, [], BallDetection(float("inf"), 1.0, 0.5)),
        FrameDetections(0, 0.0, [PlayerDetection((0, 0, 1, 1), 1.2)], None),
    ],
)
def test_writer_refuses_invalid_frames(tmp_path, bad):
    path = tmp_path / "d.jsonl"
    with pytest.raises(DetectionsFormatError):
        write_detections(path, [bad])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad, match",
    [
        (FrameDetections(1.7, 0.0, [], None), "frame"),  # no se trunca a 1
        (FrameDetections(0, 0.0, [PlayerDetection((0, 0, 1, 1), 0.5, track_id=3.9)]), "track_id"),
        (FrameDetections(0, 0.0, [PlayerDetection((0, 0, 1, 1), True)]), "conf"),
        (FrameDetections(True, 0.0), "frame"),
        (FrameDetections(0, 0.0, [PlayerDetection((0, 0, 1, 1), 0.5, [(1, 2)] * 17)]), "keypoint"),
        (FrameDetections(0, -0.1), "negativo"),
    ],
)
def test_writer_does_not_coerce_silently(tmp_path, bad, match):
    with pytest.raises(DetectionsFormatError, match=match):
        write_detections(tmp_path / "d.jsonl", [bad])
    assert not list(tmp_path.iterdir())


def test_numpy_scalars_are_accepted(tmp_path):
    fd = FrameDetections(
        np.int64(3), np.float64(0.1),
        [PlayerDetection(tuple(np.float32([1, 2, 3, 4])), np.float32(0.5), track_id=np.int32(2))],
        BallDetection(np.float32(1.25), np.float64(2.0), np.float16(0.5)),
    )
    write_detections(tmp_path / "d.jsonl", [fd])
    (back,) = read_detections(tmp_path / "d.jsonl")[1]
    assert back.frame == 3 and type(back.frame) is int and back.players[0].track_id == 2
    assert back.ball.u == 1.25 and back.players[0].conf == 0.5


@pytest.mark.parametrize(
    "producer",
    [{"map50": float("nan")}, {"map50": np.float32(0.5)}, {"w": object()}],
)
def test_unserializable_header_fails_cleanly(tmp_path, producer):
    with pytest.raises(DetectionsFormatError, match="cabecera"):
        write_detections(tmp_path / "d.jsonl", [], DetectionsHeader(producer=producer))
    assert not list(tmp_path.iterdir())


def test_header_none_dicts_round_trip(tmp_path):
    h = DetectionsHeader(producer=None, extra=None)
    write_detections(tmp_path / "d.jsonl", [], h)
    assert read_detections(tmp_path / "d.jsonl") == (h, [])


def test_writer_refuses_out_of_order_frames(tmp_path):
    fr = [FrameDetections(1, 0.1, [], None), FrameDetections(1, 0.2, [], None)]
    with pytest.raises(DetectionsFormatError, match="no creciente"):
        write_detections(tmp_path / "d.jsonl", fr)


def test_older_versions_are_migrated(tmp_path, monkeypatch):
    """El mecanismo de migración: un fichero v1 se lee con un lector cuya versión actual es v2."""

    def v1_to_v2(rec, kind):
        if kind == "frame":  # en la hipotética v2 la pelota pasa a llamarse "shuttle" (prueba)
            rec = dict(rec)
            rec["ball"] = rec.pop("shuttle")
        return rec

    path = _write_lines(
        tmp_path,
        [GOOD_H, {"frame": 0, "t": 0.0, "players": [], "shuttle": {"u": 1, "v": 2, "conf": 0.5}},
         END1],
    )
    with pytest.raises(DetectionsFormatError, match="desconocidas"):
        read_detections(path)  # en v1 "shuttle" no existe
    monkeypatch.setattr(det_mod, "SCHEMA_VERSION", 2)
    monkeypatch.setitem(det_mod._UPGRADERS, 1, v1_to_v2)
    header, back = read_detections(path)
    assert header.schema_version == 1
    assert back[0].ball == BallDetection(1.0, 2.0, 0.5)
    # un upgrader que falla con un registro inesperado da error de formato con la línea
    bad = _write_lines(tmp_path, [GOOD_H, GOOD_F, END1], name="bad.jsonl")
    with pytest.raises(DetectionsFormatError, match=r"bad\.jsonl:2.*migrar"):
        read_detections(bad)
    monkeypatch.delitem(det_mod._UPGRADERS, 1)
    with pytest.raises(DetectionsFormatError, match=r"d\.jsonl:1.*no hay migración"):
        read_detections(path)


def test_final_file_respects_umask(tmp_path):
    import os
    import stat

    old = os.umask(0o022)
    try:
        write_detections(tmp_path / "d.jsonl", [FrameDetections(0, 0.0)])
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "d.jsonl").stat().st_mode) == 0o644


def test_upgrader_attribute_error_is_a_format_error(tmp_path, monkeypatch):
    monkeypatch.setattr(det_mod, "SCHEMA_VERSION", 2)
    monkeypatch.setitem(det_mod._UPGRADERS, 1, lambda r, k: (r["ball"].get("u"), r)[1]
                        if k == "frame" else r)
    path = _write_lines(tmp_path, [GOOD_H, GOOD_F, END1])
    with pytest.raises(DetectionsFormatError, match=r"d\.jsonl:2.*migrar"):
        read_detections(path)
