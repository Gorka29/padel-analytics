"""T-011: distancia recorrida y velocidad por jugador, contra `padel.sim` (verdad exacta).

Entrada = `track_players` -> `smooth_tracks` por defecto -> `player_movement` por defecto, a 25 fps. Ruido = 2 px
en los tobillos. Verdad de distancia = polilínea de `truth` en los tramos; verdad de máx./p95 = `np.gradient` de
`truth` en los fotogramas `sample` de `speed_profile`.
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest
from player_scenarios import (
    add_ankle_noise,
    detections,
    identity_report,
    rally,
    times,
)

from padel.analytics.movement import MovementReport, player_movement, speed_profile
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTrack, track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS

FPS = 25.0
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
SEEDS = range(5)


def scene(truth, t, noise_px: float = 0.0, seed: int = 0) -> PlayerTrack:
    """Entrada cruda: `track_players` sobre las detecciones simuladas, con control de identidades."""
    frames = detections(CAM, t, truth)
    if noise_px:
        add_ankle_noise(frames, noise_px, seed)
    track = track_players(CALIB, frames)
    rep = identity_report(track, truth, far_m=1.0)
    assert rep["wrong"] == 0 and rep["switches"] == 0, rep
    return track


def rally_truth() -> dict[str, np.ndarray]:
    return dict(zip(PLAYER_IDS, rally(6.0, FPS).values(), strict=True))


@cache
def rally_scene(noise_px: float, seed: int):
    truth = rally_truth()
    t = np.arange(len(truth["P1"])) / FPS
    raw = scene(truth, t, noise_px, seed)
    return t, truth, raw, smooth_tracks(raw, CALIB)


@cache
def still_scene(who: str, pos: tuple, seed: int):
    t = times(10, FPS)
    fixed = {"P1": (3.0, 6.5), "P3": (3.0, 13.5)}
    fixed[who] = pos
    fixed["P4" if who == "P2" else "P2"] = (7.0, 14.0) if who == "P2" else (7.0, 6.0)
    truth = {pid: np.tile(fixed[pid], (len(t), 1)) for pid in PLAYER_IDS}
    return smooth_tracks(scene(truth, t, 2.0, seed), CALIB)


LINES = {"P1": ((1.0, 7.0), (9.0, 1.0)), "P4": ((9.0, 13.0), (1.0, 19.0))}


def line_truth(who: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    t = np.arange(251) / FPS
    fixed = {"P1": (3.0, 6.5), "P2": (7.0, 8.0), "P3": (3.0, 13.5), "P4": (7.0, 14.0)}
    truth = {pid: np.tile(fixed[pid], (251, 1)) for pid in PLAYER_IDS}
    a, b = LINES[who]
    truth[who] = np.linspace(a, b, 251)
    return t, truth


@cache
def line_raw(who: str, noise_px: float, seed: int):
    t, truth = line_truth(who)
    return truth, scene(truth, t, noise_px, seed)


def seg_truth(sm: SmoothedTrack, pid: str, truth: np.ndarray) -> tuple[float, float]:
    """(distancia, tiempo) verdaderos sumados por tramo."""
    d = tt = 0.0
    for k0, k1 in sm.segments[pid]:
        d += float(np.linalg.norm(np.diff(truth[k0 : k1 + 1], axis=0), axis=1).sum())
        tt += float(sm.times[k1] - sm.times[k0])
    return d, tt


def rel(est: float, truth: float) -> float:
    return (est - truth) / truth


def true_speed_stats(sm: SmoothedTrack, pid: str, truth: np.ndarray) -> tuple[float, float]:
    _, _, sample = speed_profile(sm, pid)
    v = np.linalg.norm(np.gradient(truth, sm.times, axis=0), axis=1)[sample]
    return float(v.max()), float(np.percentile(v, 95))


def manual(t: np.ndarray, xy: np.ndarray, segs=None) -> SmoothedTrack:
    n = len(t)
    pos = {pid: np.full((n, 2), np.nan) for pid in PLAYER_IDS}
    segments = {pid: [] for pid in PLAYER_IDS}
    pos["P1"][:] = xy
    segments["P1"] = segs if segs is not None else [(0, n - 1)]
    return SmoothedTrack(
        times=t,
        frames=np.arange(n),
        positions=pos,
        interpolated={pid: np.zeros(n, bool) for pid in PLAYER_IDS},
        segments=segments,
        noise_px={pid: 2.0 for pid in PLAYER_IDS},
    )


# ------------------------------------------------------------------------------------------ SC1: (a)
def test_sc1_rally_sin_ruido():
    _, truth, _, sm = rally_scene(0.0, 0)
    rep = player_movement(sm)
    for pid in PLAYER_IDS:
        st = rep.players[pid]
        d, tt = seg_truth(sm, pid, truth[pid])
        assert abs(rel(st.distance_m, d)) < 0.005, (pid, rel(st.distance_m, d))
        assert abs(rel(st.mean_speed, d / tt)) < 0.005, pid
        vmax, p95 = true_speed_stats(sm, pid, truth[pid])
        assert abs(rel(st.max_speed, vmax)) < 0.015, (pid, rel(st.max_speed, vmax))
        assert abs(rel(st.p95_speed, p95)) < 0.015, (pid, rel(st.p95_speed, p95))


# ------------------------------------------------------------------------------------------ SC2: (b)
def test_sc2_rally_con_ruido():
    for seed in SEEDS:
        _, truth, _, sm = rally_scene(2.0, seed)
        rep = player_movement(sm)
        for pid in PLAYER_IDS:
            st = rep.players[pid]
            d, tt = seg_truth(sm, pid, truth[pid])
            assert abs(rel(st.distance_m, d)) < 0.04, (seed, pid, rel(st.distance_m, d))
            assert abs(rel(st.mean_speed, d / tt)) < 0.04, (seed, pid)
            vmax, p95 = true_speed_stats(sm, pid, truth[pid])
            assert abs(rel(st.max_speed, vmax)) < 0.12, (seed, pid, rel(st.max_speed, vmax))
            assert abs(rel(st.p95_speed, p95)) < 0.12, (seed, pid, rel(st.p95_speed, p95))


# ------------------------------------------------------------------------------------------ SC3: (c)
@pytest.mark.parametrize(
    "who,pos", [("P2", (7.0, 6.5)), ("P4", (7.0, 14.0)), ("P4", (7.0, 18.0))]
)
def test_sc3_parado_no_suma_distancia(who, pos):
    for seed in SEEDS:
        sm = still_scene(who, pos, seed)
        st = player_movement(sm).players[who]
        assert st.distance_m <= 0.2, (seed, st)
        assert st.max_speed is None or st.max_speed <= 0.5, (seed, st)


# ------------------------------------------------------------------------------------------ SC4: (c)
@pytest.mark.parametrize("who,limit", [("P1", 0.03), ("P4", 0.03)])
def test_sc4_linea_a_1_m_s_con_ruido(who, limit):
    for seed in SEEDS:
        _, raw = line_raw(who, 2.0, seed)
        st = player_movement(smooth_tracks(raw, CALIB)).players[who]
        assert abs(st.distance_m / 10.0 - 1) < limit, (seed, st.distance_m)
        assert abs(st.mean_speed - 1.0) < limit, (seed, st.mean_speed)


# ------------------------------------------------------------------------------------------ SC5: puerta
def test_sc5_la_puerta_se_declara_y_es_configurable():
    _, raw = line_raw("P1", 0.0, 0)
    sm = smooth_tracks(raw, CALIB)
    rep = player_movement(sm)
    assert rep.gate_speed == 0.3 and rep.window_s == 1.5 and rep.speed_order == 3
    assert rep.players["P1"].distance_m == pytest.approx(10.0, rel=0.005)
    hi = player_movement(sm, gate_speed=1.5)
    assert hi.gate_speed == 1.5
    assert hi.players["P1"].distance_m == 0.0 and hi.players["P1"].mean_speed == 0.0
    assert hi.players["P1"].max_speed is None


def test_sc5_sin_puerta_el_ruido_del_parado_suma():
    sm = still_scene("P4", (7.0, 18.0), 0)
    assert player_movement(sm, gate_speed=0.0).players["P4"].distance_m > 0.0


# ------------------------------------------------------------------------------------------ SC6: (d)
def holed(raw: PlayerTrack, ranges) -> PlayerTrack:
    pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
    for a, b in ranges:
        pos["P1"][a:b] = np.nan
    return dataclasses.replace(raw, positions=pos)


@pytest.mark.parametrize("noise,limit", [(0.0, 0.005), (2.0, 0.03)])
def test_sc6_huecos_no_se_cruzan_y_los_interpolados_cuentan(noise, limit):
    for seed in SEEDS if noise else [0]:
        truth, raw = line_raw("P1", noise, seed)
        sm = smooth_tracks(holed(raw, [(100, 125), (180, 188)]), CALIB)
        st = player_movement(sm).players["P1"]
        assert st.n_segments == 2 and st.n_interpolated == 8, st
        d, tt = seg_truth(sm, "P1", truth["P1"])
        assert d == pytest.approx(8.96, abs=0.01)
        assert abs(rel(st.distance_m, d)) < limit, (seed, rel(st.distance_m, d))
        assert st.time_s == pytest.approx(tt)


# ------------------------------------------------------------------------------------------ SC7: (d)
@pytest.mark.parametrize("noise,limit", [(0.0, 0.005), (2.0, 0.03)])
def test_sc7_un_salto_de_identidad_no_se_suma(noise, limit):
    for seed in SEEDS if noise else [0]:
        truth, raw = line_raw("P1", noise, seed)
        pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
        pos["P1"][125:, 1] += 3.0
        sm = smooth_tracks(dataclasses.replace(raw, positions=pos), CALIB)
        st = player_movement(sm).players["P1"]
        assert st.n_segments == 2
        d, _ = seg_truth(sm, "P1", truth["P1"])
        assert d == pytest.approx(9.96, abs=0.01)
        assert abs(rel(st.distance_m, d)) < limit, (seed, rel(st.distance_m, d))


# ------------------------------------------------------------------------------------------ SC8: (d)
def test_sc8_tramo_corto_via_tracker():
    _, raw = line_raw("P1", 0.0, 0)
    sm = smooth_tracks(holed(raw, [(0, 100), (125, 251)]), CALIB)
    assert sm.segments["P1"] == [(100, 124)]
    st = player_movement(sm).players["P1"]
    assert st.distance_m == pytest.approx(0.96, rel=0.005)
    assert st.n_speed_samples == 0 and st.max_speed is None and st.p95_speed is None


def test_sc8_tramo_de_un_fotograma_y_sin_observaciones():
    t = np.arange(10) / FPS
    xy = np.tile([5.0, 6.0], (10, 1))
    st = player_movement(manual(t, xy, [(3, 3)])).players["P1"]
    assert st.time_s == 0.0 and st.mean_speed is None and st.distance_m == 0.0 and st.n_segments == 1
    none = player_movement(manual(t, xy, [])).players["P2"]
    assert none == dataclasses.replace(none, n_segments=0)
    assert (none.distance_m, none.time_s, none.n_speed_samples, none.n_segments) == (0.0, 0.0, 0, 0)
    assert none.mean_speed is None and none.max_speed is None and none.p95_speed is None


def test_sc8_tramo_corto_a_mano_con_velocidad_constante():
    t = np.arange(25) / FPS
    xy = np.c_[1.0 + t, np.full(25, 5.0)]  # 1 m/s
    sm = manual(t, xy)
    speed, moving, sample = speed_profile(sm, "P1")
    assert np.allclose(speed, 1.0) and moving.all() and not sample.any()
    assert player_movement(sm).players["P1"].distance_m == pytest.approx(24 / FPS)


# ------------------------------------------------------------------------------------------ SC9: t real
@pytest.mark.parametrize("fps", [25.0, 30.0])
def test_sc9_recta_con_jitter_de_timestamps_da_1_m_s(fps):
    n = 200
    rng = np.random.default_rng(3)
    t = np.arange(n) / fps + rng.uniform(-0.0005, 0.0005, n)
    xy = np.c_[2.0 + 0.6 * t, 5.0 + 0.8 * t]  # 1 m/s
    speed, moving, sample = speed_profile(manual(t, xy), "P1")
    assert np.abs(speed - 1.0).max() < 1e-9
    assert moving.all() and sample.sum() == n - 2 * (round(1.5 * fps / 2))


# ------------------------------------------------------------------------------------------ SC10
def test_sc10_determinista():
    _, _, _, sm = rally_scene(2.0, 0)
    a, b = player_movement(sm), player_movement(sm)
    assert isinstance(a, MovementReport) and a == b


@pytest.mark.parametrize(
    "kw",
    [
        {"window_s": 0.0},
        {"speed_order": 0},
        {"gate_speed": -0.1},
        {"window_s": 0.1},
        {"gate_speed": float("nan")},
        {"window_s": float("inf")},
        {"window_s": float("nan")},
    ],
)
def test_sc10_dominio(kw):
    t = np.arange(100) / FPS
    sm = manual(t, np.c_[t, np.full(100, 5.0)])
    with pytest.raises(ValueError):
        player_movement(sm, **kw)


@pytest.mark.parametrize("caso", ["repetidos", "decrecientes", "nan", "inf"])
def test_sc10_tiempos_invalidos(caso):
    t = np.arange(100) / FPS
    if caso == "repetidos":
        t[50] = t[49]
    elif caso == "decrecientes":
        t[50], t[51] = t[51], t[50]
    elif caso == "nan":
        t[50] = np.nan
    else:
        t[50] = np.inf
    sm = manual(t, np.c_[np.arange(100) / FPS, np.full(100, 5.0)])
    with pytest.raises(ValueError):
        player_movement(sm)


def test_sc10_posiciones_no_finitas_en_un_tramo_es_error():
    t = np.arange(100) / FPS
    xy = np.c_[t, np.full(100, 5.0)]
    xy[40] = np.nan
    with pytest.raises(ValueError):
        player_movement(manual(t, xy))
