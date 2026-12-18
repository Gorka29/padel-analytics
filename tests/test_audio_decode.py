"""T-141 SC4: `read_audio` con MP4 reales hechos por ffmpeg (vídeo 25 fps + AAC) con clics en instantes conocidos."""

from __future__ import annotations

import ast
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from video_fixtures import require_ffmpeg

from padel.audio.decode import AudioError, read_audio

CLICKS_S = [0.5, 1.2, 2.04, 3.1]  # instantes de los clics en tiempo de vídeo
DUR_S = 4.0
TOL_S = 0.003


def _click_signal(sr: int, times_s: list[float], dur_s: float, channels: int = 1) -> np.ndarray:
    """Audio con un clic (3 ms, seno de 3 kHz con ventana de Hann) centrado en cada instante."""
    x = np.zeros(round(dur_s * sr), dtype=np.float64)
    n = round(0.003 * sr)
    burst = 0.8 * np.hanning(n) * np.sin(2 * np.pi * 3000 * np.arange(n) / sr)
    for t in times_s:
        c = round(t * sr) - n // 2
        x[c:c + n] += burst
    return np.tile(x[:, None], (1, channels)) if channels > 1 else x


def _write_wav(path, x: np.ndarray, sr: int) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if x.ndim == 1 else x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def make_mp4(path, tmp_path, *, click_times_s, audio_delay_s=0.0, sr=48000, channels=1, audio=True) -> None:
    """MP4 de 4 s a 25 fps; el audio lleva clics en `click_times_s` (tiempo de vídeo) y arranca `audio_delay_s` tarde."""
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=25:d={DUR_S}",
    ]
    if audio:
        wav = tmp_path / f"clicks_{sr}_{channels}_{audio_delay_s}.wav"
        # lo que se oye en el instante T del vídeo es lo que el WAV tiene en T - delay
        x = _click_signal(sr, [t - audio_delay_s for t in click_times_s], DUR_S, channels)
        _write_wav(wav, x, sr)
        if audio_delay_s:
            cmd += ["-itsoffset", str(audio_delay_s)]
        cmd += ["-i", str(wav)]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    cmd += ["-t", str(DUR_S), str(path)]
    subprocess.run(cmd, check=True)


def click_times(clip, expected_s: list[float], half_window_s: float = 0.03) -> list[float]:
    """Instante (tiempo de vídeo) de cada clic: centroide de energía en una ventana alrededor del esperado."""
    out = []
    e = clip.samples.astype(np.float64) ** 2
    for t in expected_s:
        k0 = max(0, int((t - half_window_s - clip.t0_s) * clip.sr))
        k1 = min(len(e), int((t + half_window_s - clip.t0_s) * clip.sr))
        w = e[k0:k1]
        k = np.arange(k0, k1)
        out.append(float((clip.time_of(k) * w).sum() / w.sum()))
    return out


@pytest.fixture(scope="module", autouse=True)
def _need_ffmpeg():
    require_ffmpeg()


def test_sc4_audio_without_offset(tmp_path):
    p = tmp_path / "a.mp4"
    make_mp4(p, tmp_path, click_times_s=CLICKS_S)
    clip = read_audio(p)
    assert clip.sr == 48000 and clip.native_sr == 48000 and clip.channels == 1
    assert clip.samples.dtype == np.float32 and clip.samples.ndim == 1
    assert abs(clip.duration_s - DUR_S) < 0.1
    err = np.abs(np.array(click_times(clip, CLICKS_S)) - CLICKS_S)
    assert err.max() <= TOL_S, (err, clip.t0_s)


def test_sc4_audio_delayed_by_200_ms_is_in_video_time(tmp_path):
    p = tmp_path / "late.mp4"
    make_mp4(p, tmp_path, click_times_s=CLICKS_S, audio_delay_s=0.2)
    clip = read_audio(p)
    # los clics suenan en CLICKS_S en tiempo de vídeo, no en CLICKS_S - 0,2 (lo que dirían las muestras sin t0)
    err = np.abs(np.array(click_times(clip, CLICKS_S)) - CLICKS_S)
    assert err.max() <= TOL_S, (err, clip.t0_s)
    # control negativo: ignorar t0 (≈ 0,2 s menos el relleno del códec AAC, 1024 muestras) daría ~0,18 s de error
    assert clip.t0_s == pytest.approx(0.2 - 1024 / 48000, abs=0.002)
    naive = np.array(click_times(clip, CLICKS_S)) - clip.t0_s
    assert np.abs(naive - CLICKS_S).min() > 0.15


def test_sc4_stereo_44k_source_is_resampled_to_mono_48k(tmp_path):
    p = tmp_path / "st.mp4"
    make_mp4(p, tmp_path, click_times_s=CLICKS_S, sr=44100, channels=2)
    clip = read_audio(p)
    assert clip.native_sr == 44100 and clip.channels == 2 and clip.sr == 48000
    err = np.abs(np.array(click_times(clip, CLICKS_S)) - CLICKS_S)
    assert err.max() <= TOL_S, (err, clip.t0_s)


def test_sc4_other_target_rate(tmp_path):
    p = tmp_path / "a.mp4"
    make_mp4(p, tmp_path, click_times_s=CLICKS_S)
    clip = read_audio(p, sr=16000)
    assert clip.sr == 16000 and abs(len(clip.samples) / 16000 - DUR_S) < 0.1
    err = np.abs(np.array(click_times(clip, CLICKS_S)) - CLICKS_S)
    assert err.max() <= TOL_S


def test_sc4_video_without_audio_stream_is_an_error_with_cause(tmp_path):
    p = tmp_path / "mute.mp4"
    make_mp4(p, tmp_path, click_times_s=CLICKS_S, audio=False)
    with pytest.raises(AudioError, match="no tiene stream de audio"):
        read_audio(p)


def test_sc4_missing_or_broken_file_is_an_error(tmp_path):
    with pytest.raises(AudioError):
        read_audio(tmp_path / "no_existe.mp4")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"esto no es un mp4")
    with pytest.raises(AudioError):
        read_audio(bad)


def test_sc4_suspicious_offset_fails_closed(tmp_path):
    p = tmp_path / "very_late.mp4"
    make_mp4(p, tmp_path, click_times_s=[2.0, 3.0], audio_delay_s=0.8)
    with pytest.raises(AudioError, match="desfase"):
        read_audio(p)


def test_audio_package_never_imports_sim_and_analytics_never_imports_audio():
    """Invariante «Golpes por audio»/«Verdad de simulación aparte»: dependencias en una sola dirección."""
    src = Path(__file__).resolve().parents[1] / "src" / "padel"

    def imported(py: Path) -> set[str]:
        out: set[str] = set()
        for node in ast.walk(ast.parse(py.read_text())):
            if isinstance(node, ast.Import):
                out |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                out.add(mod)
                out |= {f"{mod}.{a.name}" for a in node.names}
        return out

    audio_files = list((src / "audio").glob("*.py"))
    assert audio_files
    for py in audio_files:
        bad = {m for m in imported(py) if m.startswith("padel.sim")}
        assert not bad, (py.name, bad)
    for pkg in ("analytics", "tracking"):
        for py in (src / pkg).rglob("*.py"):
            bad = {m for m in imported(py) if m.startswith("padel.audio")}
            assert not bad, (py.name, bad)
