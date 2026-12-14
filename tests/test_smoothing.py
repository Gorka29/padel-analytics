"""T-010: suavizado e interpolación de huecos de las trayectorias de los jugadores, contra `padel.sim`.

La entrada es siempre `track_players` sobre detecciones sintéticas (control: identidades sin errores, así que el
test mide el suavizador y no el tracker). Parámetros por defecto salvo donde se dice.
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest
from player_scenarios import (
    HOME,
    add_ankle_noise,
    detections,
    identity_report,
    segment,
    times,
    wander,
)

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


# ------------------------------------------------------------------------------ stop-go (SC2, SC3)
def stop_go(seed: int, fps: float = FPS) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Paradas y giros bruscos: 0,5 s quieto y 8 desplazamientos de 1-3 m (pico ~3,9 m/s) con paradas de 0, 0,3 o
    0,8 s. Con parada 0 el jugador frena a 0 y sale en otra dirección. Las 4 trayectorias se recortan a la más corta."""
    rng = np.random.default_rng((seed, 0x10))
    raw = {}
    for pid in PLAYER_IDS:
        near = pid in ("P1", "P2")
        ylo, yhi = (1.5, 9.0) if near else (11.0, 18.5)
        cur = np.array(HOME[pid], float)
        pts = [np.tile(cur, (round(0.5 * fps), 1))]
        for _ in range(8):
            dist = rng.uniform(1.0, 3.0)
            ang = rng.uniform(0.0, 2 * np.pi)
            dest = cur + dist * np.array([np.cos(ang), np.sin(ang)])
            dest = np.array([np.clip(dest[0], 0.8, 9.2), np.clip(dest[1], ylo, yhi)])
            dur = max(float(np.linalg.norm(dest - cur)) / 2.5, 0.4)
            pts.append(segment(cur, dest, max(round(dur * fps), 2)))
            hold = rng.choice([0.0, 0.3, 0.8])
            if hold > 0:
                pts.append(np.tile(dest, (round(hold * fps), 1)))
            cur = dest
        raw[pid] = np.vstack(pts)
    n = min(len(v) for v in raw.values())
    return np.arange(n) / fps, {pid: v[:n] for pid, v in raw.items()}


@cache
def noisy_stop_go(seed: int):
    t, truth = stop_go(seed)
    return truth, scene(truth, t, 2.0, seed)


def stop_turn_mask(truth: np.ndarray, fps: float = FPS) -> np.ndarray:
    """±2 fotogramas de uno con velocidad real < 0,3 m/s o con cambio de signo de vx o vy."""
    v = np.gradient(truth, axis=0) * fps
    flag = np.linalg.norm(v, axis=1) < 0.3
    flag[:-1] |= (np.sign(v[:-1]) * np.sign(v[1:]) < 0).any(axis=1)
    out = flag.copy()
    for s in (1, 2):
        out[s:] |= flag[:-s]
        out[:-s] |= flag[s:]
    return out


# --------------------------------------------------------------------------------------- SC1: (a) ruido
def test_sc1_el_ruido_baja_al_menos_un_40_por_ciento():
    e_raw, e_sm = [], []
    for seed in range(5):
        truth, raw = noisy_wander(seed)
        sm = smooth_tracks(raw, CALIB)
        for pid in PLAYER_IDS:
            ok = np.isfinite(raw.positions[pid]).all(axis=1) & np.isfinite(sm.positions[pid]).all(axis=1)
            e_raw.append(err(raw.positions[pid][ok], truth[pid][ok]))
            e_sm.append(err(sm.positions[pid][ok], truth[pid][ok]))
    reduction = 1 - np.concatenate(e_sm).mean() / np.concatenate(e_raw).mean()
    assert reduction >= 0.40, reduction


# ------------------------------------------------------------------- SC2: (a) paradas y giros sin sesgo
@pytest.mark.parametrize("scenario", ["wander", "stop_go"])
def test_sc2_parada_y_giro_no_empeoran_mas_de_2_cm(scenario):
    for seed in range(5):
        truth, raw = noisy_wander(seed) if scenario == "wander" else noisy_stop_go(seed)
        sm = smooth_tracks(raw, CALIB)
        for pid in PLAYER_IDS:
            ok = np.isfinite(raw.positions[pid]).all(axis=1) & np.isfinite(sm.positions[pid]).all(axis=1)
            m = stop_turn_mask(truth[pid]) & ok
            assert m.sum() > 10, (scenario, seed, pid)
            delta = err(sm.positions[pid][m], truth[pid][m]).mean() - err(raw.positions[pid][m], truth[pid][m]).mean()
            assert delta <= 0.02, (scenario, seed, pid, delta)


# ------------------------------------------------------------------------------------ SC3: sin retraso
@pytest.mark.parametrize("scenario", ["wander", "stop_go"])
def test_sc3_sin_retraso(scenario):
    for seed in range(5):
        truth, raw = noisy_wander(seed) if scenario == "wander" else noisy_stop_go(seed)
        sm = smooth_tracks(raw, CALIB)
        for pid in PLAYER_IDS:
            costs = {}
            for s in range(-5, 6):
                n = len(truth[pid])
                ks = np.arange(max(0, -s), min(n, n - s))
                a, b = sm.positions[pid][ks], truth[pid][ks + s]
                ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
                costs[s] = err(a[ok], b[ok]).mean()
            assert min(costs, key=costs.get) == 0, (scenario, seed, pid, costs)


# ------------------------------------------------------------------------------ SC7: (c) jugador parado
@pytest.mark.parametrize(
    "who,pos,other",
    [("P2", (7.0, 6.5), (7.0, 14.0)), ("P4", (7.0, 14.0), (7.0, 6.0)), ("P4", (7.0, 18.0), (7.0, 6.0))],
)
def test_sc7_parado_con_ruido_se_mueve_menos_de_10_cm_por_fotograma(who, pos, other):
    t = times(20, FPS)
    for seed in range(5):
        fixed = {"P1": (3.0, 6.5), "P3": (3.0, 13.5)}
        fixed[who] = pos
        fixed["P4" if who == "P2" else "P2"] = other
        truth = {pid: np.tile(fixed[pid], (len(t), 1)) for pid in PLAYER_IDS}
        raw = scene(truth, t, 2.0, seed)
        sm = smooth_tracks(raw, CALIB)
        d = np.linalg.norm(np.diff(sm.positions[who], axis=0), axis=1)
        d = d[np.isfinite(d)]
        assert len(d) > 400
        assert np.percentile(d, 99) < 0.1, (who, pos, seed, np.percentile(d, 99))
