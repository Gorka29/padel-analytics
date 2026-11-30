"""Tests de `padel.video` (T-032): lector FFmpeg por subprocess con ffmpeg real."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from padel.video import VideoError, VideoReader, probe

W, H = 640, 360


def require_ffmpeg() -> None:
    """En el CI nunca se salta; en local sin ffmpeg se salta con motivo."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    if os.environ.get("CI"):
        pytest.fail("ffmpeg/ffprobe no están instalados en el CI")
    pytest.skip("ffmpeg/ffprobe no disponibles en este entorno")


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


def test_sc5_truncado(videos, tmp_path):
    data = videos["A"].read_bytes()
    p = tmp_path / "trunc.mp4"
    p.write_bytes(data[: len(data) // 2])
    reader = None
    frames = []
    try:
        reader = VideoReader(p)
        frames = list(reader)
    except VideoError:
        pass
    finally:
        if reader is not None:
            reader.close()
    if reader is not None and reader._proc is not None:
        assert reader._proc.returncode is not None
    assert len(frames) < 75 or reader is None
    _, ref_frames = _read_all(videos["A"])
    for f in frames:
        ref = ref_frames[f.index].image.astype(np.int16)
        d = [np.abs(f.image.astype(np.int16) - ref).mean()]
        assert d[0] <= 1.0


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
