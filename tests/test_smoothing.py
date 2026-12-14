"""T-010: suavizado e interpolación de huecos de las trayectorias de los jugadores, contra `padel.sim`.

La entrada es siempre `track_players` sobre detecciones sintéticas (control: identidades sin errores, así que el
test mide el suavizador y no el tracker). Parámetros por defecto salvo donde se dice.
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest
from player_scenarios import add_ankle_noise, detections, identity_report, times, wander

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTrack, track_players
from padel.tracking.smoothing import smooth_tracks, smooth_trajectory
from padel.types import PLAYER_IDS

FPS = 25.0
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


@cache
def _wander(seed: int, fps: float = FPS, duration: float = 20.0):
    t = times(duration, fps)
    return t, wander(t, seed)


def scene(truth, t, noise_px: float = 0.0, seed: int = 0) -> PlayerTrack:
    """Entrada cruda: `track_players` sobre las detecciones simuladas, con control de identidades."""
    frames = detections(CAM, t, truth)
    if noise_px:
        add_ankle_noise(frames, noise_px, seed)
    track = track_players(CALIB, frames)
    rep = identity_report(track, truth, far_m=1.0)
    assert rep["wrong"] == 0 and rep["switches"] == 0, rep
    return track


@cache
def noisy_wander(seed: int, fps: float = FPS):
    t, truth = _wander(seed, fps)
    return truth, scene(truth, t, 2.0, seed)


@cache
def clean_wander(seed: int, fps: float = FPS):
    t, truth = _wander(seed, fps)
    return truth, scene(truth, t, 0.0, seed)


def with_gaps(track: PlayerTrack, gaps: dict[str, list[tuple[int, int]]]) -> PlayerTrack:
    """Copia de `track` con los rangos [a, b) de cada jugador marcados ausentes (NaN)."""
    pos = {pid: xy.copy() for pid, xy in track.positions.items()}
    for pid, ranges in gaps.items():
        for a, b in ranges:
            pos[pid][a:b] = np.nan
    return dataclasses.replace(track, positions=pos)


def err(pos: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pos - truth, axis=1)


# ---------------------------------------------------------------------------------------------- SC8: (d)
def test_sc8_sin_ruido_ni_huecos_la_salida_coincide_con_la_entrada():
    worst = 0.0
    for seed in range(5):
        _, raw = clean_wander(seed)
        sm = smooth_tracks(raw, CALIB)
        for pid in PLAYER_IDS:
            ok = np.isfinite(raw.positions[pid]).all(axis=1)
            assert not sm.interpolated[pid].any()
            assert np.isfinite(sm.positions[pid][ok]).all()
            worst = max(worst, float(err(sm.positions[pid][ok], raw.positions[pid][ok]).max()))
    assert worst < 0.01, worst


def test_sc8_determinista_bytes_identicos():
    _, raw = noisy_wander(0)
    a, b = smooth_tracks(raw, CALIB), smooth_tracks(raw, CALIB)
    for pid in PLAYER_IDS:
        assert a.positions[pid].tobytes() == b.positions[pid].tobytes()
        assert a.interpolated[pid].tobytes() == b.interpolated[pid].tobytes()


# --------------------------------------------------------------------------------------- SC9: parámetros
def test_sc9_accel_sigma_mas_alto_sigue_mas_a_la_entrada():
    _, raw = noisy_wander(0)
    lo = smooth_tracks(raw, CALIB, accel_sigma=4.0)
    hi = smooth_tracks(raw, CALIB, accel_sigma=20.0)
    ok = np.isfinite(raw.positions["P1"]).all(axis=1)
    d_lo = err(lo.positions["P1"][ok], raw.positions["P1"][ok]).mean()
    d_hi = err(hi.positions["P1"][ok], raw.positions["P1"][ok]).mean()
    assert not np.array_equal(lo.positions["P1"], hi.positions["P1"], equal_nan=True)
    assert d_hi < d_lo


def test_sc9_meas_noise_px_fija_la_escala():
    _, raw = noisy_wander(0)
    sm = smooth_tracks(raw, CALIB, meas_noise_px=2.0)
    assert all(v == 2.0 for v in sm.noise_px.values())


@pytest.mark.parametrize(
    "kw",
    [
        {"max_gap_s": -0.1},
        {"accel_sigma": 0.0},
        {"meas_noise_px": 0.0},
        {"noise_floor_px": 0.0},
        {"jump_sigmas": 0.0},
        {"max_speed": 0.0},
    ],
)
def test_sc9_parametros_fuera_de_dominio(kw):
    t = np.arange(10) / FPS
    with pytest.raises(ValueError):
        smooth_trajectory(t, np.full((10, 2), 5.0), CALIB, **kw)


def test_tiempo_no_creciente_es_error():
    t = np.array([0.0, 0.04, 0.04, 0.12])
    with pytest.raises(ValueError):
        smooth_trajectory(t, np.full((4, 2), 5.0), CALIB)


def test_jugador_sin_observaciones():
    t = np.arange(10) / FPS
    pos, interp, segs, noise = smooth_trajectory(t, np.full((10, 2), np.nan), CALIB)
    assert np.isnan(pos).all() and not interp.any() and segs == [] and noise == 2.0


# --------------------------------------------------------------------------------------- SC12: ruido
def test_sc12_ruido_estimado():
    for seed in range(5):
        _, raw = noisy_wander(seed)
        for pid, s in smooth_tracks(raw, CALIB).noise_px.items():
            assert 1.6 <= s <= 2.4, (seed, pid, s)
        _, clean = clean_wander(seed)
        for pid, s in smooth_tracks(clean, CALIB).noise_px.items():
            assert s <= 0.5, (seed, pid, s)
