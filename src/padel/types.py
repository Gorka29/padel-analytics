"""Estructuras de datos compartidas entre etapas del pipeline.

Convención de coordenadas de pista (metros):
    x ∈ [0, 10]  ancho de la pista (de pared lateral izquierda a derecha, vista desde la cámara)
    y ∈ [0, 20]  largo de la pista (y=0 fondo cercano a la cámara, y=20 fondo lejano)
    red en y = 10
Coordenadas de imagen en píxeles (u, v), v crece hacia abajo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlayerDetection:
    """Detección de una persona en un fotograma (salida de YOLO-Pose)."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 en píxeles
    conf: float
    keypoints: list[tuple[float, float, float]] | None = None  # (u, v, conf) formato COCO-17
    embedding: list[float] | None = None  # descriptor de apariencia opcional (re-id)
    track_id: int | None = None  # id de un tracker externo (adaptadores de terceros, T-130)

    def foot_point(self) -> tuple[float, float]:
        """Aproximación en PÍXELES del punto de apoyo: media de tobillos o base-centro del bbox.

        Sesgada por perspectiva (hasta decenas de cm en pista). Para posiciones en metros usa
        `CourtCalibration.camera.foot_to_court(bbox, keypoints)` (T-006).
        """
        if self.keypoints and len(self.keypoints) >= 17:
            ankles = [self.keypoints[15], self.keypoints[16]]
            good = [(u, v) for u, v, c in ankles if c >= 0.5]
            if good:
                return (sum(p[0] for p in good) / len(good), max(p[1] for p in good))
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


@dataclass
class BallDetection:
    u: float
    v: float
    conf: float


@dataclass
class FrameDetections:
    """Todo lo que la etapa de detección (GPU) produce para un fotograma."""

    frame: int
    t: float  # segundos desde el inicio
    players: list[PlayerDetection] = field(default_factory=list)
    ball: BallDetection | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> FrameDetections:
        players = [
            PlayerDetection(
                bbox=tuple(p["bbox"]),
                conf=p["conf"],
                keypoints=[tuple(k) for k in p["keypoints"]] if p.get("keypoints") else None,
                embedding=p.get("embedding"),
                track_id=p.get("track_id"),
            )
            for p in d.get("players", [])
        ]
        ball = BallDetection(**d["ball"]) if d.get("ball") else None
        return FrameDetections(frame=d["frame"], t=d["t"], players=players, ball=ball)


PLAYER_IDS = ("P1", "P2", "P3", "P4")
TEAMS = {"T1": ("P1", "P2"), "T2": ("P3", "P4")}


def team_of(pid: str) -> str:
    return "T1" if pid in TEAMS["T1"] else "T2"


def partner_of(pid: str) -> str:
    a, b = TEAMS[team_of(pid)]
    return b if pid == a else a
