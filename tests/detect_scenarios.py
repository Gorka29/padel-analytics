"""Escenarios de T-030: escena de `rally(30, 25)`, pelota inventada, detectores falsos y vídeos."""

from __future__ import annotations

import subprocess
from pathlib import Path

from player_scenarios import detections, rally

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.types import PLAYER_IDS, BallDetection, FrameDetections, PlayerDetection

FPS = 25.0
SECONDS = 30
N_FRAMES = 750
CAM = Camera.default()


def scene() -> list[FrameDetections]:
    """Los 750 fotogramas sin ruido, con una pelota inventada que falta en uno de cada diez."""
    truth = dict(zip(PLAYER_IDS, rally(SECONDS, FPS).values(), strict=True))
    t = [k / FPS for k in range(len(truth["P1"]))]
    frames = detections(CAM, t, truth)
    for k, fd in enumerate(frames):
        fd.ball = None if k % 10 == 0 else BallDetection(100.0 + k, 200.0 + 0.1 * k, 0.8)
    return frames


def write_calib(path: Path) -> Path:
    CourtCalibration.from_points(CAM.reference_image_points(), (CAM.width, CAM.height)).save(path)
    return path


def gen_color_video(path: Path, color: str, size: str, seconds: int) -> Path:
    """Vídeo liso de `color` a 25 fps."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         f"color=c={color}:s={size}:r=25:d={seconds}", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


class ScenePlayers:
    """Devuelve los jugadores de la escena según el `index` del fotograma."""

    def __init__(self, frames: list[FrameDetections], pixel_format: str = "rgb24") -> None:
        self.frames = frames
        self.pixel_format = pixel_format
        self.delivered = -1  # último índice que ha recibido

    def detect(self, frames):
        self.delivered = max(self.delivered, *(f.index for f in frames))
        return [self.frames[f.index].players for f in frames]


class SceneBall:
    """Pelota de la escena según el `index` del fotograma central."""

    def __init__(self, frames: list[FrameDetections], window: int = 3,
                 pixel_format: str = "rgb24") -> None:
        self.frames = frames
        self.window = window
        self.pixel_format = pixel_format

    def detect(self, windows):
        return [self.frames[w[len(w) // 2].index].ball for w in windows]


class NoPlayers:
    """Nadie en ningún fotograma."""

    def __init__(self, pixel_format: str = "rgb24") -> None:
        self.pixel_format = pixel_format

    def detect(self, frames):
        return [[] for _ in frames]


def one_player() -> PlayerDetection:
    return PlayerDetection(bbox=(10.0, 20.0, 30.0, 80.0), conf=0.9)
