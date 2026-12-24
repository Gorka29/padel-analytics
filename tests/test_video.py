"""Tests de `padel.video` (T-032): lector FFmpeg por subprocess con ffmpeg real."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from video_fixtures import require_ffmpeg

from padel.video import VideoError, VideoReader, _container_end, probe

W, H = 640, 360


def _gen(path, rate: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc=size={W}x{H}:rate={rate}", "-t", "3", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    require_ffmpeg()
    d = tmp_path_factory.mktemp("videos")
    a, b = d / "a.mp4", d / "b.mp4"
    _gen(a, "25")
    _gen(b, "30000/1001")
    return {"A": a, "B": b}


def _ffprobe_json(path, extra=()):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", *extra, "-show_entries",
         "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)["streams"][0]


def _read_all(path, **kw):
    with VideoReader(path, **kw) as r:
        return r, list(r)


def _ref(path, k):
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-vf", f"select=eq(n\\,{k})",
         "-fps_mode", "passthrough", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.int16)


def test_sc1_probe_exacto(videos):
    for key, fps in (("A", Fraction(25)), ("B", Fraction(30000, 1001))):
        info = probe(videos[key])
        s = _ffprobe_json(videos[key])
        assert (info.width, info.height) == (s["width"], s["height"]) == (W, H)
        assert info.fps == Fraction(s["r_frame_rate"]) == fps
        assert not info.is_stream


def test_sc2_lectura_completa(videos):
    for key in ("A", "B"):
        info = probe(videos[key])
        n_ref = int(_ffprobe_json(videos[key], ("-count_frames",))["nb_read_frames"])
        _, frames = _read_all(videos[key])
        assert len(frames) == n_ref
        if key == "A":
            assert len(frames) == 75
        else:
            assert n_ref == 90
        for k, f in enumerate(frames):
            assert f.index == k
            assert abs(f.timestamp - k * info.fps.denominator / info.fps.numerator) < 1e-9
            assert f.image.dtype == np.uint8
            assert f.image.shape == (H, W, 3)
            assert f.image.flags["C_CONTIGUOUS"]


def test_sc3_fotograma_k_coincide(videos):
    for key in ("A", "B"):
        _, frames = _read_all(videos[key])
        n = len(frames)
        for k in (0, 1, 37, n - 1):
            ref = _ref(videos[key], k)
            d = [np.abs(f.image.astype(np.int16) - ref).mean() for f in frames]
            assert d[k] <= 1.0
            others = [d[j] for j in range(n) if j != k]
            assert d[k] < min(others)


def test_sc4_bgr24(videos):
    with VideoReader(videos["A"], pixel_format="bgr24") as rb:
        b = [f for _, f in zip(range(5), rb, strict=False)]
    with VideoReader(videos["A"]) as rr:
        r = [f for _, f in zip(range(5), rr, strict=False)]
    for fb, fr in zip(b, r, strict=True):
        assert np.array_equal(fb.image, fr.image[..., ::-1])


def test_sc4_pixel_format_invalido(videos):
    with pytest.raises(VideoError):
        VideoReader(videos["A"], pixel_format="yuv420p")


def test_sc5_inexistente(tmp_path):
    require_ffmpeg()
    p = tmp_path / "no_existe.mp4"
    with pytest.raises(VideoError) as e:
        VideoReader(p)
    assert str(p) in str(e.value)
    assert "No such file" in str(e.value)


def test_sc5_aleatorio(tmp_path):
    require_ffmpeg()
    p = tmp_path / "basura.mp4"
    p.write_bytes(np.random.default_rng(0).bytes(4096))
    with pytest.raises(VideoError) as e:
        VideoReader(p)
    assert str(p) in str(e.value)
    assert len(str(e.value)) > len(str(p)) + 10


def _gen_faststart(path) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc=size={W}x{H}:rate=25", "-t", "3", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        check=True,
    )


@pytest.mark.parametrize("faststart", [False, True])
def test_sc5_truncado(videos, tmp_path, faststart):
    """Sin faststart el moov falta y falla el probe; con faststart se llega a leer."""
    if faststart:
        src = tmp_path / "fs.mp4"
        _gen_faststart(src)
    else:
        src = videos["A"]
    data = src.read_bytes()
    p = tmp_path / "trunc.mp4"
    p.write_bytes(data[: len(data) // 2])
    reader = None
    frames = []
    error = None
    try:
        reader = VideoReader(p)
        frames.extend(reader)  # extend añade uno a uno: se conservan los previos al error
    except VideoError as e:
        error = e
    finally:
        if reader is not None:
            reader.close()
    if error is not None:
        assert str(p) in str(error)
        assert len(str(error)) > len(str(p)) + 10
    if faststart:
        assert reader is not None  # el probe pasa: se ejerce la lectura
    else:
        assert reader is None and error is not None
    if reader is not None:
        assert reader._proc.returncode is not None
        assert 0 < len(frames) < 75
    _, ref_frames = _read_all(src)
    for f in frames:
        ref = ref_frames[f.index].image.astype(np.int16)
        assert np.abs(f.image.astype(np.int16) - ref).mean() <= 1.0


def _cut(src: Path, dst: Path, fraction: float = 0.5) -> Path:
    data = src.read_bytes()
    dst.write_bytes(data[: int(len(data) * fraction)])
    return dst


@pytest.mark.parametrize(("suffix", "options"), [(".mp4", ["-movflags", "+faststart"]), (".mkv", [])])
def test_t030_truncated_marca_el_fichero_cortado(tmp_path, suffix, options):
    """T-030 SC7: el lector acaba sin error, pero `truncated` delata el fichero cortado."""
    require_ffmpeg()
    src = tmp_path / f"entero{suffix}"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc=size={W}x{H}:rate=25", "-t", "3", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", *options, str(src)],
        check=True,
    )
    with VideoReader(src) as r:
        assert r.truncated is False
        assert len(list(r)) == 75
        assert r.truncated is False
    with VideoReader(_cut(src, tmp_path / f"cortado{suffix}")) as r:
        n = len(list(r))
        assert 0 < n < 75
        assert r.truncated is True


def _box(kind: bytes, payload: bytes = b"") -> bytes:
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def _box64(kind: bytes, payload: bytes) -> bytes:
    return (1).to_bytes(4, "big") + kind + (16 + len(payload)).to_bytes(8, "big") + payload


def _riff(payload: bytes, size: int | None = None) -> bytes:
    size = len(payload) + 4 if size is None else size
    return b"RIFF" + size.to_bytes(4, "little") + b"AVI " + payload


_FTYP = _box(b"ftyp", b"isom")
_LARGE = _FTYP + _box64(b"mdat", bytes(100))
_AVI = _riff(bytes(100))
_AVIX = _riff(bytes(50))


@pytest.mark.parametrize(("data", "state"), [
    pytest.param(_LARGE, "ok", id="caja-64-bits"),
    pytest.param(_LARGE[:-1], "cut", id="caja-64-bits-cortada"),
    pytest.param(_FTYP + _box64(b"mdat", b"")[:12], "cut", id="cabecera-64-bits-a-medias"),
    pytest.param(_FTYP + bytes(4) + b"mdat" + bytes(30), "ok", id="tamano-0"),
    pytest.param(_FTYP + bytes(5000), "ok", id="cola-de-ceros"),
    pytest.param(_FTYP + b"esto es basura al final", "ok", id="cola-de-texto"),
    pytest.param(_FTYP + bytes(5), "cut", id="5-bytes-sueltos"),
    pytest.param(_FTYP + (3).to_bytes(4, "big") + b"free", "ok", id="tamano-imposible"),
    pytest.param(_FTYP + _box(b"pdin", bytes(8)) + _box(b"mdat", bytes(100))[:-1], "cut",
                 id="caja-desconocida-y-mdat-cortado"),
    pytest.param(_FTYP + _box64(b"ssix", bytes(8)) + _box(b"mdat", bytes(100))[:-1], "cut",
                 id="caja-desconocida-64-bits-y-mdat-cortado"),
    pytest.param(_FTYP + _box(b"ssix", bytes(8)) + _box(b"mdat", bytes(100)), "ok",
                 id="caja-desconocida-y-cajas-enteras"),
    pytest.param(_AVI + _AVIX, "ok", id="dos-riff"),
    pytest.param(_AVI + _AVIX[:-1], "cut", id="segundo-riff-cortado"),
    pytest.param(_AVI + _AVIX[:6], "cut", id="segundo-riff-cabecera-a-medias"),
    pytest.param(_AVI + bytes(20), "ok", id="basura-tras-riff"),
    pytest.param(_riff(bytes(100), 0), "unknown", id="riff-tamano-0"),
    pytest.param(_riff(bytes(100), 0xFFFFFFFF), "unknown", id="riff-tamano-ffffffff"),
    pytest.param(bytes.fromhex("1a45dfa3") + bytes(20), "ok", id="matroska"),
    pytest.param(b"", "unknown", id="vacio"),
    pytest.param(b"FLV\x01" + bytes(20), "unknown", id="flv"),
])
def test_t030_container_end(tmp_path, data, state):
    """T-030 SC7d: el estado sale de los bytes, no de la extensión."""
    path = tmp_path / "v.bin"
    path.write_bytes(data)
    got, reason = _container_end(path)
    assert got == state
    assert bool(reason) == (state != "ok")


def test_doble_iter_error(videos):
    r = VideoReader(videos["A"])
    it = iter(r)
    with pytest.raises(VideoError):
        iter(r)
    next(it)
    pid = r._proc.pid
    r.close()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_sc8_sin_huerfanos(videos):
    with VideoReader(videos["A"]) as r:
        for i, _f in enumerate(r):
            if i == 4:
                break
    assert r._proc.returncode is not None
    with pytest.raises(ProcessLookupError):
        os.kill(r._proc.pid, 0)
    r.close()
    r.close()


def test_sc8_close_doble_fuera_de_with(videos):
    r = VideoReader(videos["A"])
    next(iter(r))
    r.close()
    r.close()
    assert r._proc.returncode is not None


def test_sc9_nucleo_ligero():
    out = subprocess.run(
        [sys.executable, "-c",
         "import padel.video, sys; print('cv2' in sys.modules or 'torch' in sys.modules)"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert out == "False"


# --- RTSP simulado (SC6-SC7): sin ffmpeg real ni red ---------------------------------

FAKES = Path(__file__).parent / "fakes"
URL = "rtsp://camara.invalid/stream"


def _rtsp_reader(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("FAKE_FFMPEG_ARGV_LOG", str(tmp_path / "argv"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return VideoReader(
        URL, ffmpeg=str(FAKES / "fake_ffmpeg.py"), ffprobe=str(FAKES / "fake_ffprobe.py")
    )


def test_sc6_rtsp_simulado(monkeypatch, tmp_path):
    r = _rtsp_reader(monkeypatch, tmp_path, FAKE_FFMPEG_FRAMES="10")
    assert r.info.fps == Fraction(25)
    assert (r.info.height, r.info.width) == (180, 320)
    assert r.info.is_stream
    with r:
        frames = list(r)
    assert len(frames) == 10
    for k, f in enumerate(frames):
        assert f.index == k
        assert f.timestamp == k / 25
        assert (f.image == k).all()
    for name in ("ffmpeg", "ffprobe"):
        argv = json.loads((tmp_path / f"argv.{name}").read_text())
        assert argv[argv.index("-rtsp_transport") + 1] == "tcp"
        assert "-timeout" in argv
        assert argv[argv.index("-i") + 1] == URL


def test_sc7_rtsp_fallo(monkeypatch, tmp_path):
    r = _rtsp_reader(monkeypatch, tmp_path, FAKE_FFMPEG_FAIL="1")
    with pytest.raises(VideoError, match="Connection refused"), r:
        list(r)
    assert r._proc.returncode is not None


def test_esquema_no_soportado():
    with pytest.raises(VideoError, match="esquema no soportado"):
        probe("http://example.invalid/v.mp4")
    with pytest.raises(VideoError, match="esquema no soportado"):
        VideoReader("udp://127.0.0.1:1234")
