"""Utilidades de test con ffmpeg real: vídeo con el número de fotograma codificado en los píxeles."""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest

from padel.video import VideoReader

BITS, BAR_W, BAR_H = 12, 16, 16


def require_ffmpeg() -> None:
    """En el CI nunca se salta; en local sin ffmpeg se salta con motivo."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    if os.environ.get("CI"):
        pytest.fail("ffmpeg/ffprobe no están instalados en el CI")
    pytest.skip("ffmpeg/ffprobe no disponibles en este entorno")


def gen_coded_video(path, rate: str, seconds: int, audio: bool) -> None:
    """Vídeo 192x16 donde el fotograma N son 12 barras binarias (bit i = barra i), `libx264 -g 48`."""
    expr = f"255*mod(floor(N/pow(2\\,floor(X/{BAR_W})))\\,2)"
    vf = f"color=c=black:s={BITS * BAR_W}x{BAR_H}:r={rate}:d={seconds},format=gray,geq=lum='{expr}'"
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", vf]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:d={seconds}"]
    cmd += ["-c:v", "libx264", "-g", "48", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)


def add_pts_jump(src, dst, at: int, seconds: float = 1.0) -> None:
    """Copia recodificada de `src` con los PTS desde el fotograma `at` retrasados `seconds`; mismos fotogramas."""
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-an",
                    "-vf", f"setpts=PTS+gte(N\\,{at})*{seconds}/TB", "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst)], check=True)


def gen_gray_video(path, frames: list[np.ndarray], fps: int = 30) -> None:
    """Vídeo con los fotogramas en gris dados (alto y ancho pares)."""
    h, w = frames[0].shape
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
                    "-crf", "10", "-pix_fmt", "yuv420p", str(path)],
                   input=b"".join(f.astype(np.uint8).tobytes() for f in frames), check=True)


def decode_number(image: np.ndarray) -> int:
    """Número de fotograma codificado en `image` (H, W, 3), por umbral en el centro de cada barra."""
    y = image[..., 0].astype(int)
    mid = BAR_H // 2
    bits = [y[mid - 2:mid + 2, b * BAR_W + 4:b * BAR_W + 12].mean() > 128 for b in range(BITS)]
    return sum(int(v) << i for i, v in enumerate(bits))


def read_numbers(path) -> list[int]:
    """Números de fotograma de todo el vídeo, leídos con `VideoReader`."""
    with VideoReader(path) as r:
        return [decode_number(f.image) for f in r]
