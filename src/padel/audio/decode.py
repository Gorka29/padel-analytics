"""Decodificación del audio de un vídeo a mono float32 con el tiempo del vídeo (T-141).

`ffprobe` da `start_time`, `sample_rate` y `channels` del primer stream de audio y el `start_time` del primer
stream de vídeo; `ffmpeg` decodifica a `f32le` mono con el remuestreo pedido. Todo con argv en lista, sin shell.

Tiempo del audio = tiempo del vídeo (0 = primer fotograma): `t(muestra k) = t0_s + k / sr`, con
`t0_s = start_time(audio) - start_time(vídeo)`. Con `-vn -map 0:a:0 -f f32le` ffmpeg no rellena silencio al
principio: la primera muestra emitida es la del `start_time` del stream de audio (ya sin el relleno del códec AAC,
que el demultiplexor MP4 descarta con la lista de ediciones). Un `|t0_s|` mayor que `MAX_T0_S` es un desfase
sospechoso y falla cerrado.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGET_SR = 48000
MAX_T0_S = 0.5


class AudioError(Exception):
    """El vídeo no tiene audio utilizable (con la causa en el mensaje); nunca se devuelve un array vacío."""


@dataclass(frozen=True)
class AudioClip:
    samples: np.ndarray  # float32 mono
    sr: int
    t0_s: float  # instante (s, tiempo del vídeo) de la primera muestra
    native_sr: int
    channels: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sr

    def time_of(self, k: np.ndarray | int) -> np.ndarray:
        """Tiempo del vídeo (s) de la(s) muestra(s) `k`."""
        return self.t0_s + np.asarray(k, dtype=float) / self.sr


def _start_time(stream: dict, what: str) -> float:
    raw = stream.get("start_time")
    try:
        v = float(raw)
    except (TypeError, ValueError) as e:
        raise AudioError(f"el stream de {what} no declara start_time ({raw!r})") from e
    if not np.isfinite(v):
        raise AudioError(f"start_time de {what} no finito: {raw!r}")
    return v


def probe_audio(
    path: str | Path, *, ffprobe: str = "ffprobe", timeout: float = 60.0
) -> tuple[float, int, int]:
    """(t0_s, sample_rate nativa, canales) del primer stream de audio. `AudioError` con la causa si no hay audio."""
    src = str(path)
    cmd = [
        ffprobe, "-v", "error", "-show_entries", "stream=index,codec_type,start_time,sample_rate,channels",
        "-of", "json", src,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except OSError as e:
        raise AudioError(f"no se pudo ejecutar {ffprobe}: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise AudioError(f"ffprobe excedió {timeout}s con {src}") from e
    if res.returncode != 0:
        raise AudioError(f"ffprobe falló con {src}: {res.stderr.strip()}")
    try:
        streams = json.loads(res.stdout).get("streams", [])
    except ValueError as e:
        raise AudioError(f"salida de ffprobe ilegible para {src}: {e}") from e
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video"]
    if not audio:
        raise AudioError(f"{src} no tiene stream de audio")
    a = audio[0]
    try:
        native_sr, channels = int(a["sample_rate"]), int(a["channels"])
    except (KeyError, TypeError, ValueError) as e:
        raise AudioError(f"el stream de audio de {src} no declara sample_rate/channels") from e
    if native_sr <= 0 or channels <= 0:
        raise AudioError(f"sample_rate/channels no válidos en {src}: {native_sr}/{channels}")
    a_start = _start_time(a, "audio")
    v_start = _start_time(video[0], "vídeo") if video else 0.0
    t0 = a_start - v_start
    if abs(t0) > MAX_T0_S:
        raise AudioError(f"desfase audio-vídeo sospechoso en {src}: t0 = {t0:.3f} s (tope {MAX_T0_S} s)")
    return t0, native_sr, channels


def read_audio(
    path: str | Path,
    sr: int = TARGET_SR,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    timeout: float = 600.0,
) -> AudioClip:
    """Audio del vídeo como mono float32 a `sr` Hz, con `t0_s` en tiempo del vídeo. Falla con `AudioError`."""
    if sr <= 0:
        raise ValueError("sr debe ser > 0")
    t0, native_sr, channels = probe_audio(path, ffprobe=ffprobe)
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except OSError as e:
        raise AudioError(f"no se pudo ejecutar {ffmpeg}: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise AudioError(f"ffmpeg excedió {timeout}s decodificando {path}") from e
    if res.returncode != 0:
        raise AudioError(f"ffmpeg falló con {path}: {res.stderr.decode(errors='replace').strip()}")
    n = len(res.stdout) // 4
    if n == 0:
        raise AudioError(f"{path}: el audio decodificado está vacío")
    samples = np.frombuffer(res.stdout[: n * 4], dtype="<f4").astype(np.float32)
    if not np.isfinite(samples).all():
        raise AudioError(f"{path}: el audio decodificado trae valores no finitos")
    return AudioClip(samples=samples, sr=sr, t0_s=t0, native_sr=native_sr, channels=channels)
