"""Constructores de escenas compartidos por los tests del informe (T-015) y del reproductor web (T-053).

Movidos sin cambios desde `tests/test_report.py`: cadena del rally (25 fps, ruido en los tobillos, `track_players`
con control de identidad, `smooth_tracks` por defecto) y partidos sintéticos de `rally_scenarios.build_match` con la
pista de la verdad como `SmoothedTrack` a mano (un tramo por racha finita).
"""

from __future__ import annotations

from functools import cache

import numpy as np
from player_scenarios import add_ankle_noise, detections, identity_report, rally
from rally_scenarios import build_match

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS

FPS = 25.0
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


def scene(truth, t, noise_px: float = 0.0, seed: int = 0):
    frames = detections(CAM, t, truth)
    if noise_px:
        add_ankle_noise(frames, noise_px, seed)
    track = track_players(CALIB, frames)
    rep = identity_report(track, truth, far_m=1.0)
    assert rep["wrong"] == 0 and rep["switches"] == 0, rep
    return track


def _rally_sm(noise_px: float, seed: int) -> SmoothedTrack:
    truth = dict(zip(PLAYER_IDS, rally(6.0, FPS).values(), strict=True))
    t = np.arange(len(truth["P1"])) / FPS
    return smooth_tracks(scene(truth, t, noise_px, seed), CALIB)


rally_sm = cache(_rally_sm)


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    out, k, n = [], 0, len(ok)
    while k < n:
        if not ok[k]:
            k += 1
            continue
        j = k
        while j < n and ok[j]:
            j += 1
        out.append((k, j - 1))
        k = j
    return out


def smoothed_of(mt):
    """`SmoothedTrack` con la pista de la verdad de un `Match` de `build_match` (cualquier fps)."""
    n = len(mt.t)
    pos, interp, segs, noise = {}, {}, {}, {}
    for pid in PLAYER_IDS:
        xy = np.array(mt.players_xy[pid], float)
        pos[pid] = xy
        interp[pid] = np.zeros(n, bool)
        segs[pid] = _runs(np.isfinite(xy).all(axis=1))
        noise[pid] = 0.0
    return SmoothedTrack(times=np.array(mt.t, float), frames=np.arange(n), positions=pos, interpolated=interp,
                         segments=segs, noise_px=noise)


def _match_sm_build(m: int):
    mt = build_match(m)
    return mt, smoothed_of(mt)


match_sm = cache(_match_sm_build)


def with_players(sm: SmoothedTrack, blank=(), drop=()) -> SmoothedTrack:
    """Copia de `sm` con `blank` en NaN (sin tramos) y `drop` sin clave."""
    pos = {p: v.copy() for p, v in sm.positions.items() if p not in drop}
    interp = {p: v.copy() for p, v in sm.interpolated.items() if p not in drop}
    segs = {p: list(v) for p, v in sm.segments.items() if p not in drop}
    noise = {p: v for p, v in sm.noise_px.items() if p not in drop}
    for p in blank:
        pos[p][:] = np.nan
        interp[p][:] = False
        segs[p] = []
    return SmoothedTrack(times=sm.times, frames=sm.frames, positions=pos, interpolated=interp, segments=segs,
                         noise_px=noise)


# --------------------------------------------------------------------------------------------------------------
# Informes de prueba del reproductor web (T-053): R1…R6 como texto JSON (lo que recibe la página)
# --------------------------------------------------------------------------------------------------------------


def _report_text(name: str) -> str:
    from padel.analytics.report import match_report, report_json

    if name == "R2":
        return report_json(match_report(rally_sm(2.0, 0)))
    if name == "R3":
        return report_json(match_report(with_players(rally_sm(2.0, 0), blank=("P2",))))
    mt, sm = match_sm(0)
    if name == "R1":
        return report_json(match_report(sm, events=mt.events, ball_seen=mt.seen))
    if name == "R4":
        return report_json(match_report(with_players(sm, blank=("P2",)), events=mt.events, ball_seen=mt.seen))
    if name == "R5":
        return report_json(match_report(sm, events=mt.events))
    if name == "R6":
        return report_json(match_report(sm, events=[], ball_seen=mt.seen))
    raise KeyError(name)


report_text = cache(_report_text)
REPORT_NAMES = ("R1", "R2", "R3", "R4", "R5", "R6")
