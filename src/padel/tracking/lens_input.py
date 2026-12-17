"""Entrada del análisis con una calibración con distorsión de lente (T-270, ADR-033).

Las detecciones (cajas, keypoints y pelota) salen del detector en píxeles REALES. Con `k1 ≠ 0` se les quita la
distorsión UNA vez, aquí, y todo el análisis (tracker de jugadores, pelota, juez de saque, `smooth_tracks`) usa la
vista sin distorsión de la calibración (`CourtCalibration.undistorted()`): el modelo pinhole queda exacto y sólo
cambia dónde está el borde del fotograma (`CourtCalibration.lens`). La fórmula de la lente vive sólo en `court.py`.

Un punto fuera del dominio del modelo (`NaN`) es una PÉRDIDA de esa detección, contada en `LensLosses`: nunca una
posición ni un 0. Los píxeles que salen del análisis (`PlayerTrack.bboxes`, `BallTrack.uv`, `BallEvent.uv`,
`ServeCall.bounce_uv`) están en el espacio de análisis (sin distorsión con `k1 ≠ 0`).

Con `k1 == 0` `prepare` devuelve los mismos objetos de entrada (salidas idénticas bit a bit a las de antes).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from padel.court import CourtCalibration, undistort_points
from padel.tracking.players import undistort_detection_bbox
from padel.types import BallDetection, FrameDetections, PlayerDetection


@dataclass(frozen=True)
class LensLosses:
    """Pérdidas por quedar fuera del dominio del modelo de la lente."""

    balls: int = 0  # pelotas que pasan a None
    keypoints: int = 0  # keypoints con conf > 0 que pasan a (nan, nan, 0.0)
    players: int = 0  # detecciones de persona descartadas (caja con NaN)


@dataclass
class PreparedInput:
    calib: CourtCalibration  # la vista (o la misma calibración si k1 = 0)
    frames: Sequence[FrameDetections]
    losses: LensLosses


def _check_resolution(calib: CourtCalibration, image_size) -> None:
    detected = tuple(int(v) for v in image_size) if image_size is not None else None
    if calib.image_size is None:
        if calib.k1 != 0.0:
            raise ValueError("calibración con distorsión (k1≠0) sin image_size: no se puede comprobar la resolución")
        return
    if detected is None:
        if calib.k1 != 0.0:
            raise ValueError("las detecciones no traen image_size y la calibración tiene distorsión (k1≠0): "
                             "no se puede comprobar que la resolución coincida")
        return
    cal = tuple(int(v) for v in calib.image_size)
    if cal != detected:
        raise ValueError(
            f"La calibración es de {cal[0]}×{cal[1]} px y las detecciones de {detected[0]}×{detected[1]} px: "
            "la homografía (y k1) sólo valen para la resolución en que se calibró; recalibra con un fotograma "
            "de este vídeo (padel calib frame/fit)")


def prepare(frames: Sequence[FrameDetections], calib: CourtCalibration,
            image_size: tuple[int, int] | None) -> PreparedInput:
    """Lleva las detecciones al espacio sin distorsión y devuelve la calibración con la que analizarlas.

    `image_size` es el de las detecciones (`DetectionsHeader.image_size`). Comprueba antes de nada que coincida con
    el de la calibración (`ValueError` con la causa), también con `k1 = 0`. Con `k1 == 0` devuelve los mismos
    objetos. Con `k1 ≠ 0` crea fotogramas nuevos (la entrada no se muta); lo que cae fuera del dominio del modelo
    se pierde y se cuenta en `losses`."""
    _check_resolution(calib, image_size)
    if calib.k1 == 0.0:
        return PreparedInput(calib, frames, LensLosses())
    view = calib.undistorted()
    k1, size = calib.k1, calib.image_size
    n_ball = n_kp = n_players = 0
    out: list[FrameDetections] = []
    for fd in frames:
        ball = fd.ball
        if ball is not None:
            u, v = undistort_points([(ball.u, ball.v)], k1, size)[0]
            if np.isnan(u) or np.isnan(v):
                ball = None
                n_ball += 1
            else:
                ball = BallDetection(float(u), float(v), ball.conf)
        players: list[PlayerDetection] = []
        for det in fd.players:
            bbox = undistort_detection_bbox(det.bbox, view)
            if np.isnan(bbox[0]):
                n_players += 1
                continue
            kps = det.keypoints
            if kps is not None:
                if len(kps) > 0:
                    pts = undistort_points([(k[0], k[1]) for k in kps], k1, size)
                    new_kps = []
                    for (u, v), k in zip(pts, kps):
                        if np.isnan(u) or np.isnan(v):
                            n_kp += int(k[2] > 0)
                            new_kps.append((float("nan"), float("nan"), 0.0))
                        else:
                            new_kps.append((float(u), float(v), k[2]))
                    kps = new_kps
                else:
                    kps = []
            players.append(dataclasses.replace(
                det, bbox=bbox, keypoints=kps,
                embedding=list(det.embedding) if det.embedding is not None else None))
        out.append(FrameDetections(frame=fd.frame, t=fd.t, players=players, ball=ball))
    return PreparedInput(view, out, LensLosses(n_ball, n_kp, n_players))
