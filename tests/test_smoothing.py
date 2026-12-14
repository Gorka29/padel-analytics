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


# ------------------------------------------------------------------------------------ huecos (SC4-SC6, SC10)
def gap_ranges(length: int, i: int) -> list[tuple[int, int]]:
    """Tres huecos de `length` fotogramas del jugador `i` (desfasados por jugador)."""
    return [(a + 30 * i, a + 30 * i + length) for a in (50, 200, 340)]


def gapped(raw: PlayerTrack, length: int) -> tuple[PlayerTrack, dict[str, np.ndarray]]:
    """`raw` con huecos y la máscara de fotogramas de hueco por jugador."""
    gaps = {pid: gap_ranges(length, i) for i, pid in enumerate(PLAYER_IDS)}
    masks = {}
    for pid, ranges in gaps.items():
        m = np.zeros(len(raw.times), bool)
        for a, b in ranges:
            m[a:b] = True
        masks[pid] = m
    return with_gaps(raw, gaps), masks


@pytest.mark.parametrize("length", [3, 6, 12])
def test_sc4_hueco_corto_se_interpola_con_error_menor_de_10_cm(length):
    errs = []
    for seed in range(10):
        truth, raw = noisy_wander(seed)
        holed, masks = gapped(raw, length)
        sm = smooth_tracks(holed, CALIB)
        for pid in PLAYER_IDS:
            m = masks[pid]
            assert sm.interpolated[pid][m].all(), (seed, pid)
            errs.append(err(sm.positions[pid][m], truth[pid][m]))
    mean = float(np.concatenate(errs).mean())
    assert mean < 0.10, mean


@pytest.mark.parametrize("length", [13, 25])
def test_sc5_hueco_largo_queda_ausente_nunca_inventado(length):
    _, raw = noisy_wander(0)
    holed, masks = gapped(raw, length)
    sm = smooth_tracks(holed, CALIB)
    for pid in PLAYER_IDS:
        m = masks[pid]
        assert np.isnan(sm.positions[pid][m]).all()
        assert not sm.interpolated[pid][m].any()
        assert len(sm.segments[pid]) == 4  # tres cortes


def test_sc5_hueco_de_12_marca_exactamente_los_rellenados():
    _, raw = noisy_wander(0)
    holed, masks = gapped(raw, 12)
    sm = smooth_tracks(holed, CALIB)
    for pid in PLAYER_IDS:
        assert np.array_equal(sm.interpolated[pid], masks[pid])
        assert len(sm.segments[pid]) == 1


def test_sc6_bordes_sin_extrapolar():
    _, raw = clean_wander(0)
    holed = with_gaps(raw, {"P1": [(0, 5), (len(raw.times) - 5, len(raw.times))]})
    sm = smooth_tracks(holed, CALIB)
    ok = np.isfinite(holed.positions["P1"]).all(axis=1)
    first, last = np.flatnonzero(ok)[[0, -1]]
    pos = sm.positions["P1"]
    assert np.isnan(pos[:first]).all() and np.isnan(pos[last + 1 :]).all()
    assert first >= 5 and last <= len(ok) - 6
    assert not sm.interpolated["P1"][:first].any() and not sm.interpolated["P1"][last + 1 :].any()
    assert np.isfinite(pos[first : last + 1]).all()
    assert sm.segments["P1"] == [(first, last)]


def test_sc9_max_gap_s_configurable():
    _, raw = noisy_wander(0)
    holed, masks = gapped(raw, 6)  # 6 fotogramas a 25 fps = 0,24 s
    sm = smooth_tracks(holed, CALIB, max_gap_s=0.2)
    for pid in PLAYER_IDS:
        assert np.isnan(sm.positions[pid][masks[pid]]).all()
        assert not sm.interpolated[pid].any()
    assert smooth_tracks(holed, CALIB).interpolated["P1"][masks["P1"]].all()


def test_sc10_el_hueco_se_mide_en_tiempo_no_en_fotogramas():
    _, raw = noisy_wander(0, 30.0)
    holed = with_gaps(raw, {"P1": [(100, 115), (200, 216)]})  # 15 y 16 fotogramas a 30 fps (0,50 s y 0,533 s)
    sm = smooth_tracks(holed, CALIB)
    assert sm.interpolated["P1"][100:115].all() and np.isfinite(sm.positions["P1"][100:115]).all()
    assert not sm.interpolated["P1"][200:216].any() and np.isnan(sm.positions["P1"][200:216]).all()


# ------------------------------------------------------------------------------------ SC11: salto imposible
def with_jump(raw: PlayerTrack, k: int, dy: float = 3.0) -> PlayerTrack:
    """`raw` con P1 desplazado `dy` m en `y` desde el fotograma `k` (un cambio de identidad)."""
    pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
    pos["P1"][k:, 1] += dy
    return dataclasses.replace(raw, positions=pos)


@pytest.mark.parametrize("noisy", [False, True])
def test_sc11_un_salto_de_3_m_corta_el_tramo(noisy):
    _, raw = noisy_wander(0) if noisy else clean_wander(0)
    jumped = with_jump(raw, 250)
    sm = smooth_tracks(jumped, CALIB)
    ends = [b for _, b in sm.segments["P1"]]
    starts = [a for a, _ in sm.segments["P1"]]
    assert 249 in ends and 250 in starts and len(sm.segments["P1"]) == 2
    assert not sm.interpolated["P1"].any()
    if not noisy:
        for k in (249, 250):
            assert err(sm.positions["P1"][k : k + 1], jumped.positions["P1"][k : k + 1])[0] < 0.01


def test_sc11_un_salto_no_se_rellena_aunque_haya_hueco_corto():
    _, raw = clean_wander(0)
    holed = with_gaps(with_jump(raw, 250), {"P1": [(246, 254)]})
    sm = smooth_tracks(holed, CALIB)
    assert np.isnan(sm.positions["P1"][246:254]).all() and not sm.interpolated["P1"][246:254].any()
    assert len(sm.segments["P1"]) == 2


def test_sc11_sin_falsos_cortes_con_ruido_de_2_px():
    for seed in range(5):
        _, raw = noisy_wander(seed)
        sm = smooth_tracks(raw, CALIB)
        for pid in PLAYER_IDS:
            assert len(sm.segments[pid]) == 1, (seed, pid, sm.segments[pid])


# ------------------------------------------------------------- ronda de revisión: frenadas, jitter, redondeo
def high_accel_mask(truth: np.ndarray, fps: float = FPS, frac: float = 0.05) -> np.ndarray:
    """El `frac` de fotogramas de mayor aceleración real (frenadas y arranques, sin quietud)."""
    a = np.linalg.norm(np.gradient(np.gradient(truth, axis=0), axis=0) * fps**2, axis=1)
    return a >= np.quantile(a, 1 - frac)


def high_accel_delta(accel_sigma: float) -> float:
    """Peor (suave - crudo) del error medio en los fotogramas de alta aceleración real, stop-go, 5 semillas."""
    worst = -np.inf
    for seed in range(5):
        truth, raw = noisy_stop_go(seed)
        sm = smooth_tracks(raw, CALIB, accel_sigma=accel_sigma)
        for pid in PLAYER_IDS:
            ok = np.isfinite(raw.positions[pid]).all(axis=1) & np.isfinite(sm.positions[pid]).all(axis=1)
            m = high_accel_mask(truth[pid]) & ok
            d = err(sm.positions[pid][m], truth[pid][m]).mean() - err(raw.positions[pid][m], truth[pid][m]).mean()
            worst = max(worst, float(d))
    return worst


def test_sc2b_frenadas_y_arranques_no_empeoran_mas_de_2_cm():
    assert high_accel_delta(4.0) <= 0.02


def test_sc2b_la_mascara_detecta_el_sobresuavizado():
    """Control de sensibilidad: con `accel_sigma` muy bajo la máscara de alta aceleración sí lo nota."""
    assert high_accel_delta(1.0) > 0.02


def jittered_wander(seed: int, jitter_s: float = 0.0005):
    t = times(20, FPS)
    rng = np.random.default_rng((seed, 0x77))
    t = t + rng.uniform(-jitter_s, jitter_s, len(t))
    truth = wander(t, seed)
    return t, truth


def test_sc12b_el_ruido_se_estima_con_jitter_de_timestamps():
    t, truth = jittered_wander(0)
    raw = scene(truth, t, 2.0, 0)
    for pid, s in smooth_tracks(raw, CALIB).noise_px.items():
        assert 1.6 <= s <= 2.4, (pid, s)


def test_sc12b_el_respaldo_del_ruido_avisa():
    t = np.arange(10) / FPS
    xy = np.tile([5.0, 6.0], (10, 1))
    with pytest.warns(UserWarning, match="respaldo"):
        smooth_trajectory(t, xy, CALIB)


def test_sc10b_huecos_de_0_5_s_con_t_redondeado_a_6_decimales_se_rellenan():
    """`detections_io` redondea `t` a 6 decimales: 15 fotogramas a 30 fps (0,5 s) deben rellenarse siempre."""
    n = 1200
    t = np.round(np.arange(n) / 30.0, 6)
    xy = np.column_stack([5.0 + np.sin(t), 8.0 + 0.3 * np.cos(t)])
    starts = list(range(20, n - 40, 25))
    for a in starts:
        xy[a : a + 15] = np.nan
    pos, interp, _, _ = smooth_trajectory(t, xy, CALIB, meas_noise_px=1.0)
    for a in starts:
        assert interp[a : a + 15].all(), a
        assert np.isfinite(pos[a : a + 15]).all(), a


def test_entrada_vacia_y_de_un_fotograma():
    pos, interp, segs, _ = smooth_trajectory(np.zeros(0), np.zeros((0, 2)), CALIB)
    assert pos.shape == (0, 2) and interp.shape == (0,) and segs == []
    pos, interp, segs, _ = smooth_trajectory(np.array([0.0]), np.array([[5.0, 6.0]]), CALIB)
    assert np.array_equal(pos, [[5.0, 6.0]]) and not interp.any() and segs == [(0, 0)]


def test_inf_en_xy_cuenta_como_ausente():
    t = np.arange(40) / FPS
    xy = np.column_stack([5.0 + 0.01 * np.arange(40), np.full(40, 8.0)])
    xy[20] = np.inf
    pos, interp, _, _ = smooth_trajectory(t, xy, CALIB, meas_noise_px=1.0)
    assert interp[20] and np.isfinite(pos[20]).all() and abs(pos[20, 0] - 5.20) < 0.02


# ------------------------------------------------------------------------------ SC13: islas entre dos saltos
def island_input(raw: PlayerTrack, k0: int, k1: int, dy: float = 3.0) -> PlayerTrack:
    """`raw` con P1 desplazado `dy` m en `y` sólo en los fotogramas k0..k1 (un error aislado del detector)."""
    pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
    pos["P1"][k0 : k1 + 1, 1] += dy
    return dataclasses.replace(raw, positions=pos)


@pytest.mark.parametrize("k1,tol_clean", [(250, 0.02), (252, 0.02), (261, 0.05)])
def test_sc13_la_isla_entre_dos_saltos_se_descarta_y_se_rellena(k1, tol_clean):
    island = slice(250, k1 + 1)
    # sin ruido
    _, raw = clean_wander(0)
    truth0 = _wander(0)[1]
    jumped = island_input(raw, 250, k1)
    sm = smooth_tracks(jumped, CALIB)
    expected = np.zeros(len(raw.times), bool)
    expected[island] = True
    assert len(sm.segments["P1"]) == 1, sm.segments["P1"]
    assert np.array_equal(sm.interpolated["P1"], expected)
    assert np.isfinite(sm.positions["P1"][island]).all()
    assert err(sm.positions["P1"][island], truth0["P1"][island]).mean() < tol_clean
    for k in (249, k1 + 1):  # vecinos de la isla: siguen a la entrada
        assert err(sm.positions["P1"][k : k + 1], jumped.positions["P1"][k : k + 1])[0] < 0.01
    # con 2 px, media de la isla y de las 5 semillas
    errs = []
    for seed in range(5):
        truth, raw = noisy_wander(seed)
        sm = smooth_tracks(island_input(raw, 250, k1), CALIB)
        assert len(sm.segments["P1"]) == 1, (seed, sm.segments["P1"])
        assert np.array_equal(sm.interpolated["P1"], expected), seed
        errs.append(err(sm.positions["P1"][island], truth["P1"][island]))
    assert np.concatenate(errs).mean() < 0.10


def test_sc13_una_isla_de_13_fotogramas_no_es_isla_y_se_conserva():
    _, raw = clean_wander(0)
    sm = smooth_tracks(island_input(raw, 250, 262), CALIB)
    segs = sm.segments["P1"]
    assert len(segs) == 3 and segs[1] == (250, 262), segs
    assert not sm.interpolated["P1"].any()
