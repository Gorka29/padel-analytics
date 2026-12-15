"""T-012: mapas de calor (rejilla 0,5 m) y tiempo por zona, contra `padel.sim` (ground truth exacto).

La verdad se calcula aquí de forma independiente (contar fotogramas de `truth` por zona y por celda x 1/25), no con
`player_occupancy`. Entrada: `track_players` -> `smooth_tracks` por defecto -> `player_occupancy`.
"""

from __future__ import annotations

import dataclasses
import json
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

from padel.analytics.heatmap import (
    CELL_M,
    NX,
    NY,
    frame_weights,
    player_occupancy,
    zone_labels,
)
from padel.court import ZONES, CourtCalibration, in_court, side_of, zone_of
from padel.sim import Camera
from padel.tracking.players import PlayerTrack, track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS

FPS = 25.0
DT = 1.0 / FPS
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


def hand(positions, segments, t=None, pid="P1", interpolated=None) -> SmoothedTrack:
    """`SmoothedTrack` a mano de un solo jugador: `positions` (N, 2) con NaN fuera de los tramos."""
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    t = np.arange(n) * DT if t is None else np.asarray(t, dtype=float)
    interp = np.zeros(n, bool) if interpolated is None else interpolated
    return SmoothedTrack(
        times=t,
        frames=np.arange(n),
        positions={pid: pos},
        interpolated={pid: interp},
        segments={pid: list(segments)},
        noise_px={pid: 2.0},
    )


def path(x: float, plan) -> np.ndarray:
    """`plan` = [(y, espera_s, movimiento_s)]: espera en (x, y) y luego movimiento coseno al siguiente y."""
    out = []
    for i, (y, wait, move) in enumerate(plan):
        out.append(np.tile([x, y], (round(wait * FPS), 1)))
        if i < len(plan) - 1:
            n = round(move * FPS)
            out.append(segment((x, y), (x, plan[i + 1][0]), n + 2)[1:-1])
    return np.vstack(out)


# ---------------------------------------------------------------------------------------------- SC1: (a)
@cache
def _wander_gaps():
    t = times(20, FPS)
    truth = wander(t, 0)
    raw = scene(truth, t, 2.0, 0)
    pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
    pos["P1"][200:220] = np.nan
    pos["P1"][300:308] = np.nan
    return smooth_tracks(dataclasses.replace(raw, positions=pos), CALIB)


def test_sc1_suma_del_mapa_es_el_tiempo_con_posicion():
    sm = _wander_gaps()
    rep = player_occupancy(sm)
    for pid in PLAYER_IDS:
        occ = rep.players[pid]
        n_pos = int(np.isfinite(sm.positions[pid]).all(axis=1).sum())
        assert abs(occ.grid_s.sum() - n_pos * DT) <= 1e-9
        assert abs(occ.occupied_s - occ.grid_s.sum()) <= 1e-9
        assert abs(sum(v for zs in occ.zones_s.values() for v in zs.values()) - occ.occupied_s) <= 1e-9
    # el hueco largo corta el tramo y no suma; el corto se rellena
    assert len(sm.segments["P1"]) >= 2
    assert not np.isfinite(sm.positions["P1"][205]).any()
    p1 = rep.players["P1"]
    assert abs(p1.interpolated_s - 8 * DT) <= 1e-9
    assert p1.occupied_s <= (500 - 20) * DT + 1e-9


def test_sc1_pesos_cero_fuera_de_los_tramos_y_suma_por_tramo_con_jitter():
    rng = np.random.default_rng(1)
    n = 60
    t = np.arange(n) * DT + rng.uniform(-0.0005, 0.0005, n)
    segs = [(5, 20), (30, 31), (40, 59)]
    pos = np.full((n, 2), np.nan)
    for k0, k1 in segs:
        pos[k0 : k1 + 1] = (5.0, 5.0)
    w = frame_weights(t, segs)
    inside = np.zeros(n, bool)
    for k0, k1 in segs:
        inside[k0 : k1 + 1] = True
    assert (w[~inside] == 0).all()
    assert (w[inside] > 0).all()
    period = float(np.median(np.diff(t)))
    expected = sum(t[k1] - t[k0] + period for k0, k1 in segs)
    assert abs(w.sum() - expected) <= 1e-12
    occ = player_occupancy(hand(pos, segs, t=t)).players["P1"]
    assert abs(occ.occupied_s - expected) <= 1e-9
    assert abs(occ.grid_s[10, 10] - expected) <= 1e-9


def test_pesos_tramo_de_un_fotograma_pesa_un_periodo():
    t = np.arange(10) * DT
    w = frame_weights(t, [(3, 3)])
    assert abs(w[3] - DT) <= 1e-12 and w.sum() == w[3]


def test_tramo_fuera_de_rango_es_error():
    with pytest.raises(ValueError):
        frame_weights(np.arange(10) * DT, [(5, 10)])


# ---------------------------------------------------------------------------------------------- SC2: (b)
SC2_PLANS = {
    "base": {
        "near": ((1.5, 4.5, 8.0), (8.0, 4.5, 1.5)),
        "far": ((18.5, 15.5, 12.0), (12.0, 15.5, 18.5)),
    },
    "fronteras": {
        "near": ((2.5, 4.5, 7.0), (7.0, 4.5, 2.5)),
        "far": ((17.5, 15.5, 13.0), (13.0, 15.5, 17.5)),
    },
}


def _plan(abc):
    a, b, c = abc
    return [(a, 3, 1.2), (b, 3, 1.2), (c, 3, 1.2), (b, 2.1, 1.2), (a, 2.1, 0)]


@cache
def _sc2(variant: str, noise_px: float, seed: int):
    p = SC2_PLANS[variant]
    truth = {
        "P1": path(3.0, _plan(p["near"][0])),
        "P2": path(7.0, _plan(p["near"][1])),
        "P3": path(3.0, _plan(p["far"][0])),
        "P4": path(7.0, _plan(p["far"][1])),
    }
    n = len(truth["P1"])
    assert n == 449 and all(len(v) == n for v in truth.values())
    t = times(n / FPS, FPS)
    sm = smooth_tracks(scene(truth, t, noise_px, seed), CALIB)
    return truth, sm


def _truth_zones(xy: np.ndarray) -> dict[tuple[str, str], float]:
    out = {(s, z): 0.0 for s in ("near", "far") for z in ZONES}
    for _, y in xy:
        out[(side_of(float(y)), zone_of(float(y)))] += DT
    return out


@pytest.mark.parametrize("variant", ["base", "fronteras"])
def test_sc2_zonas_sin_ruido(variant):
    truth, sm = _sc2(variant, 0.0, 0)
    rep = player_occupancy(sm)
    for pid in PLAYER_IDS:
        assert sm.segments[pid] == [(0, 448)]
        tz = _truth_zones(truth[pid])
        for (side, zone), v in tz.items():
            assert abs(rep.players[pid].zones_s[side][zone] - v) <= DT, (pid, side, zone)


@pytest.mark.parametrize("variant", ["base", "fronteras"])
@pytest.mark.parametrize("seed", SEEDS)
def test_sc2_zonas_con_ruido(variant, seed):
    truth, sm = _sc2(variant, 2.0, seed)
    rep = player_occupancy(sm)
    for pid in PLAYER_IDS:
        assert sm.segments[pid] == [(0, 448)]
        occ = rep.players[pid]
        tz = _truth_zones(truth[pid])
        for (side, zone), v in tz.items():
            assert abs(occ.zones_s[side][zone] - v) <= 0.03 * occ.occupied_s, (pid, side, zone)


# ---------------------------------------------------------------------------------------------- SC3: (c)
SC3_CASES = [
    ((1.25, 10.25), (2.75, 7.25)),
    ((3.25, 13.75), (2.75, 7.25)),
    ((6.25, 16.25), (2.75, 7.25)),
    ((9.75, 17.25), (2.75, 7.25)),
    ((1.25, 18.25), (0.25, 9.75)),
    ((3.25, 18.75), (0.25, 9.75)),
    ((6.25, 19.25), (0.25, 9.75)),
    ((9.75, 19.75), (0.25, 9.75)),
]
OFFSETS = [(dx, dy) for dx in (-0.05, 0.0, 0.05) for dy in (-0.05, 0.0, 0.05)]


@pytest.mark.parametrize("rows,cols", SC3_CASES)
def test_sc3_parado_en_una_celda(rows, cols):
    (yn, yf), (xl, xr) = rows, cols
    centers = {"P1": (xl, yn), "P2": (xr, yn), "P3": (xl, yf), "P4": (xr, yf)}
    n = round(10 * FPS)
    t = times(10, FPS)
    worst = 1.0
    for seed in SEEDS:
        for dx, dy in OFFSETS:
            truth = {pid: np.tile([cx + dx, cy + dy], (n, 1)) for pid, (cx, cy) in centers.items()}
            sm = smooth_tracks(scene(truth, t, 2.0, seed), CALIB)
            rep = player_occupancy(sm)
            for pid, (cx, cy) in centers.items():
                occ = rep.players[pid]
                frac = occ.grid_s[int(cy // CELL_M), int(cx // CELL_M)] / occ.occupied_s
                worst = min(worst, frac)
                assert frac >= 0.95, (pid, seed, dx, dy, frac)
    assert worst >= 0.95


# ---------------------------------------------------------------------------------------------- SC4: (d)
@cache
def _sc4(noise_px: float):
    n_out = 75
    p1 = np.vstack(
        [segment((1.0, 6.5), (-0.5, 6.5), n_out), np.tile([-0.5, 6.5], (25, 1)), segment((-0.5, 6.5), (1.0, 6.5), n_out)]
    )
    p4 = np.vstack([segment((7.0, 18.0), (7.0, 20.6), n_out), np.tile([7.0, 20.6], (25, 1)),
                    segment((7.0, 20.6), (7.0, 18.0), n_out)])
    n = len(p1)
    truth = {pid: np.tile(HOME[pid], (n, 1)) for pid in PLAYER_IDS}
    truth["P1"], truth["P4"] = p1, p4
    t = times(n / FPS, FPS)
    return truth, smooth_tracks(scene(truth, t, noise_px, 0), CALIB)


@pytest.mark.parametrize("noise_px", [0.0, 2.0])
def test_sc4_fuera_de_pista_se_recorta_sin_perderse(noise_px):
    _truth, sm = _sc4(noise_px)
    rep = player_occupancy(sm)
    for pid, edge in (("P1", "col0"), ("P4", "row39")):
        assert sm.segments[pid] == [(0, 174)]
        occ = rep.players[pid]
        assert abs(occ.grid_s.sum() - 175 * DT) <= 1e-9
        assert abs(occ.occupied_s - 175 * DT) <= 1e-9
        out = sum(DT for p in sm.positions[pid] if not in_court(p))
        assert abs(occ.clipped_s - out) <= 1e-9
        assert out > 0
        edge_s = occ.grid_s[:, 0].sum() if edge == "col0" else occ.grid_s[NY - 1, :].sum()
        assert edge_s >= occ.clipped_s - 1e-9


def test_sc4_a_mano_celdas_de_borde():
    pts = [(-0.4, 5), (10.3, 5), (5, -0.5), (5, 20.4), (-3, 25), (10, 20), (0.5, 9.999999)]
    occ = player_occupancy(hand(pts, [(0, 6)])).players["P1"]
    cells = [(0, 10), (19, 10), (10, 0), (10, 39), (0, 39), (19, 39), (1, 19)]
    for ix, iy in cells:
        assert abs(occ.grid_s[iy, ix] - DT) <= 1e-12, (ix, iy)
    assert abs(occ.grid_s.sum() - 7 * DT) <= 1e-12
    assert abs(occ.clipped_s - 5 * DT) <= 1e-12


# ---------------------------------------------------------------------------------------------- SC5: (d)
def test_sc5_determinista_y_serializable():
    outs = []
    for _ in range(2):
        _sc2.cache_clear()
        _, sm = _sc2("base", 2.0, 0)
        outs.append(json.dumps(player_occupancy(sm).to_dict(), sort_keys=True))
    assert outs[0] == outs[1]
    d = json.loads(outs[0])
    assert json.dumps(d, sort_keys=True) == outs[0]
    assert d["cell_m"] == 0.5 and d["nx"] == NX == 20 and d["ny"] == NY == 40
    assert set(d["players"]) == set(PLAYER_IDS)
    p = d["players"]["P1"]
    assert len(p["grid_s"]) == 40 and all(len(r) == 20 for r in p["grid_s"])
    assert set(p["zones_s"]) == {"near", "far"} and all(set(z) == set(ZONES) for z in p["zones_s"].values())


def test_sc5_sin_observaciones():
    sm = hand(np.full((10, 2), np.nan), [])
    occ = player_occupancy(sm).players["P1"]
    assert not occ.grid_s.any() and occ.grid_s.shape == (NY, NX)
    assert all(v == 0 for zs in occ.zones_s.values() for v in zs.values())
    assert occ.occupied_s == occ.interpolated_s == occ.clipped_s == 0
    assert len(occ.zones_s["near"]) == 3 and len(occ.zones_s["far"]) == 3


def test_sc5_un_solo_fotograma_todo_cero():
    occ = player_occupancy(hand([[5.0, 5.0]], [(0, 0)])).players["P1"]
    assert occ.occupied_s == 0 and not occ.grid_s.any()


@pytest.mark.parametrize("bad", [[np.nan, np.nan], [np.nan, 5.0], [5.0, np.nan], [np.inf, 5.0], [5.0, -np.inf]])
def test_sc5_nan_dentro_de_un_tramo_es_error(bad):
    pos = np.full((10, 2), 5.0)
    pos[4] = bad
    with pytest.raises(ValueError):
        player_occupancy(hand(pos, [(0, 9)]))


# ---------------------------------------------------------------------------------------------- SC6
def test_sc6_zone_labels_en_las_fronteras():
    eps = 1e-9
    ys = []
    for y in (3.0, 6.0, 9.999, 10.0, 14.0, 17.0):
        ys += [y - eps, y, y + eps]
    ys += [-0.5, 20.5]
    pos = np.array([[5.0, y] for y in ys] + [[np.nan, np.nan]] * 2)
    n = len(ys)
    labels = zone_labels(hand(pos, [(0, n - 1)]), "P1")
    for y, lab in zip(ys, labels[:n], strict=True):
        yc = min(max(y, 0.0), 20.0)
        assert lab == (side_of(yc), zone_of(yc)), y
    assert labels[n] is None and labels[n + 1] is None


def test_sc6_none_fuera_de_los_tramos():
    pos = np.full((10, 2), 5.0)
    pos[0:2] = np.nan
    labels = zone_labels(hand(pos, [(2, 9)]), "P1")
    assert labels[0] is None and labels[1] is None and labels[2] is not None
