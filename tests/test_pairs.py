"""T-013: separación entre compañeros y cobertura (casco convexo) por pareja, contra `padel.sim`.

Entrada: `detections` -> (ruido) -> `track_players` -> `smooth_tracks` por defecto -> `partner_stats`, con control de
identidad por pareja (en cada fotograma con posición el jugador real más cercano es de la misma pareja). La verdad se
calcula aquí de forma independiente (norma sobre `truth`, fórmulas, `ConvexHull`), nunca con `partner_stats`.
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pytest
from player_scenarios import add_ankle_noise, detections, rally, segment, times
from scipy.spatial import ConvexHull

from padel.analytics.pairs import AREA_BIAS, PartnerReport, hull_area, partner_stats
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

FPS = 25.0
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


def run(truth: dict[str, np.ndarray], noise_px: float = 0.0, seed: int = 0) -> SmoothedTrack:
    """Cadena completa con control de identidad por pareja (0 fotogramas de la otra pareja)."""
    n = len(next(iter(truth.values())))
    t = np.arange(n) / FPS
    frames = detections(CAM, t, truth)
    if noise_px:
        add_ankle_noise(frames, noise_px, seed)
    raw = track_players(CALIB, frames)
    wrong = 0
    for pid in PLAYER_IDS:
        team = next(tt for tt, ps in TEAMS.items() if pid in ps)
        for k in range(n):
            p = raw.positions[pid][k]
            if np.isnan(p).any():
                continue
            nearest = min(PLAYER_IDS, key=lambda q: np.linalg.norm(p - truth[q][k]))
            wrong += nearest not in TEAMS[team]
    assert wrong == 0, wrong
    return smooth_tracks(raw, CALIB)


def hand(positions, segments, interpolated=None) -> SmoothedTrack:
    """SmoothedTrack a mano: positions/segments por pid (los pid ausentes de `positions` quedan sin tramos)."""
    n = len(next(iter(positions.values())))
    pos, itp, seg = {}, {}, {}
    for pid in PLAYER_IDS:
        pos[pid] = positions.get(pid, np.full((n, 2), np.nan)).astype(float)
        itp[pid] = (interpolated or {}).get(pid, np.zeros(n, dtype=bool))
        seg[pid] = list(segments.get(pid, []))
    return SmoothedTrack(
        times=np.arange(n) / FPS,
        frames=np.arange(n),
        positions=pos,
        interpolated=itp,
        segments=seg,
        noise_px={pid: 1.0 for pid in PLAYER_IDS},
    )


# --------------------------------------------------------------------------------------------- SC1: (a)
@cache
def sc1_truth(sep: float, ang_deg: int) -> dict[str, np.ndarray]:
    t = times(10.0, FPS)
    ang = np.deg2rad(ang_deg)
    u = np.array([np.cos(ang), np.sin(ang)])
    ax = min(1.5, 0.9 * (4 - abs(u[0]) * sep / 2))
    ay = min(1.0, 0.9 * (4 - abs(u[1]) * sep / 2))
    out = {}
    for (a, b), yc in zip(TEAMS.values(), (5.0, 15.0), strict=True):
        c = np.c_[5 + ax * np.sin(2 * np.pi * 0.15 * t), yc + ay * np.sin(2 * np.pi * 0.11 * t + 0.7)]
        out[a] = c - sep / 2 * u
        out[b] = c + sep / 2 * u
    return out


@cache
def sc1_run(sep: float, ang_deg: int, noise_px: float, seed: int) -> SmoothedTrack:
    return run(sc1_truth(sep, ang_deg), noise_px, seed)


SC1_CASES = [(s, a) for s in (1.0, 3.0, 5.0) for a in (0, 45, 80)]


@pytest.mark.parametrize(("sep", "ang"), SC1_CASES)
def test_sc1_separacion_sin_ruido_a_2_cm(sep, ang):
    rep = partner_stats(sc1_run(sep, ang, 0.0, 0))
    for team in ("T1", "T2"):
        s = rep.teams[team].separation
        assert abs(s.mean_m - sep) <= 0.02, (team, s)
        assert s.n_frames == 250
        assert all(np.isfinite(x) for x in (s.median_m, s.min_m, s.max_m))


@pytest.mark.parametrize(("sep", "ang"), SC1_CASES)
def test_sc1_separacion_con_ruido_a_5_por_ciento(sep, ang):
    for seed in range(5):
        rep = partner_stats(sc1_run(sep, ang, 2.0, seed))
        for team in ("T1", "T2"):
            s = rep.teams[team].separation
            assert abs(s.mean_m - sep) <= 0.05 * sep, (seed, team, s)
            assert s.n_frames == 250
            assert all(np.isfinite(x) for x in (s.median_m, s.min_m, s.max_m))


# --------------------------------------------------------------------------------------------- SC2: (b)
CORNERS = np.array([(3.0, 3.0), (7.0, 3.0), (7.0, 6.0), (3.0, 6.0)])


def lap_path(start: int, dy: float, v: float, laps: int) -> np.ndarray:
    pieces = []
    for _ in range(laps):
        for i in range(4):
            p0, p1 = CORNERS[(start + i) % 4], CORNERS[(start + i + 1) % 4]
            n = round(float(np.linalg.norm(p1 - p0)) / v * FPS)
            pieces.append(segment(p0, p1, n + 1)[:-1])
    pieces.append(CORNERS[start % 4][None, :])
    return np.vstack(pieces) + np.array([0.0, dy])


def sc2_truth(v: float, laps: int) -> dict[str, np.ndarray]:
    return {
        "P1": lap_path(0, 0.0, v, laps),
        "P2": lap_path(2, 0.0, v, laps),
        "P3": lap_path(0, 11.0, v, laps),
        "P4": lap_path(2, 11.0, v, laps),
    }


SC2_VARIANTS = [(2.0, 1), (1.0, 1), (2.0, 2)]


@cache
def sc2_run(v: float, laps: int, noise_px: float, seed: int) -> SmoothedTrack:
    return run(sc2_truth(v, laps), noise_px, seed)


def test_sc2_longitudes_de_las_variantes():
    assert [len(sc2_truth(v, n)["P1"]) for v, n in SC2_VARIANTS] == [177, 351, 353]


@pytest.mark.parametrize(("v", "laps"), SC2_VARIANTS)
def test_sc2_area_12_m2_sin_ruido(v, laps):
    rep = partner_stats(sc2_run(v, laps, 0.0, 0))
    for team in ("T1", "T2"):
        assert abs(rep.teams[team].area_m2 / 12.0 - 1) <= 0.01, (team, rep.teams[team].area_m2)


@pytest.mark.parametrize(("v", "laps"), SC2_VARIANTS)
def test_sc2_area_con_ruido_sobrestimada_y_acotada(v, laps):
    for seed in range(5):
        rep = partner_stats(sc2_run(v, laps, 2.0, seed))
        e1 = rep.teams["T1"].area_m2 / 12.0 - 1
        e2 = rep.teams["T2"].area_m2 / 12.0 - 1
        assert -0.01 <= e1 <= 0.09, (seed, e1)
        assert -0.01 <= e2 <= 0.16, (seed, e2)


# --------------------------------------------------------------------------------------------- SC3: (c)
def test_sc3_separacion_solo_con_los_dos_presentes_y_pareja_incompleta():
    n = 150
    k = np.arange(n)
    p1 = np.tile([3.0, 5.0], (n, 1))
    p2 = np.c_[3 + 0.01 * k, np.full(n, 5.0)]
    p4 = np.tile([10.0, 10.0], (n, 1))
    itp = np.zeros(n, dtype=bool)
    itp[60:70] = True
    sm = hand(
        {"P1": p1, "P2": p2, "P4": p4},
        {"P1": [(0, 99)], "P2": [(50, 149)], "P4": [(20, 20)]},
        {"P2": itp},
    )
    rep = partner_stats(sm)
    s = rep.teams["T1"].separation
    d = 0.01 * np.arange(50, 100)
    assert s.n_frames == 50 and s.n_interpolated == 10
    assert s.mean_m == pytest.approx(d.mean(), abs=1e-12)
    assert s.median_m == pytest.approx(float(np.median(d)), abs=1e-12)
    assert s.min_m == pytest.approx(0.50, abs=1e-12)
    assert s.max_m == pytest.approx(0.99, abs=1e-12)
    t2 = rep.teams["T2"]
    assert (t2.separation.mean_m, t2.separation.median_m, t2.separation.min_m, t2.separation.max_m) == (None,) * 4
    assert t2.separation.n_frames == 0
    assert t2.area_m2 == 0.0
    assert t2.n_points == 1


def test_sc3_n_interpolated_con_los_dos_interpolados_y_solapados():
    n = 150
    k = np.arange(n)
    p1 = np.tile([3.0, 5.0], (n, 1))
    p2 = np.c_[3 + 0.01 * k, np.full(n, 5.0)]
    i1 = np.zeros(n, dtype=bool)
    i2 = np.zeros(n, dtype=bool)
    i1[55:65] = True  # 55..64
    i2[60:70] = True  # 60..69: solapa 60..64 con P1
    i1[20:30] = True  # interpolado de P1 fuera de los fotogramas comunes (50..99): no cuenta
    i2[120:130] = True  # ídem para P2
    sm = hand({"P1": p1, "P2": p2}, {"P1": [(0, 99)], "P2": [(50, 149)]}, {"P1": i1, "P2": i2})
    s = partner_stats(sm).teams["T1"].separation
    assert s.n_frames == 50
    assert s.n_interpolated == 15  # unión 55..69, contada a mano


def test_sc3_n_interpolated_solo_p1():
    n = 30
    i1 = np.zeros(n, dtype=bool)
    i1[5:9] = True
    sm = hand(
        {"P1": np.tile([3.0, 5.0], (n, 1)), "P2": np.tile([4.0, 5.0], (n, 1))},
        {"P1": [(0, n - 1)], "P2": [(0, n - 1)]},
        {"P1": i1},
    )
    assert partner_stats(sm).teams["T1"].separation.n_interpolated == 4


def test_sc3_pid_ausente_cuenta_como_sin_tramos():
    sm = hand({"P1": np.tile([3.0, 5.0], (10, 1))}, {"P1": [(0, 9)]})
    del sm.positions["P3"], sm.segments["P3"], sm.interpolated["P3"]
    rep = partner_stats(sm)
    assert rep.teams["T2"].separation.n_frames == 0 and rep.teams["T2"].area_m2 == 0.0


# --------------------------------------------------------------------------------------------- SC4: (c)
@pytest.mark.parametrize(
    "pts",
    [
        np.empty((0, 2)),
        [[1.0, 2.0]],
        [[0.0, 0.0], [1.0, 1.0]],
        [[0, 0], [1, 1], [2, 2]],
        np.c_[np.linspace(0, 5, 50), 2 * np.linspace(0, 5, 50) + 1],
        np.tile([[1.0, 2.0], [3.0, 4.0]], (100, 1)),
        [[0, 0], [1, 1], [2, 2 + 1e-12]],
    ],
)
def test_sc4_hull_degenerado_es_cero(pts):
    assert hull_area(pts) == 0.0


def test_sc4_hull_ignora_no_finitos():
    pts = [[0, 0], [1, 0], [0, 1], [np.nan, 3], [np.inf, 2], [1, -np.inf]]
    assert hull_area(pts) == pytest.approx(0.5, abs=1e-12)


def test_sc4_hull_triangulo_y_rectangulo_con_interiores_y_barajado():
    assert hull_area([[0, 0], [1, 0], [0, 1]]) == pytest.approx(0.5, abs=1e-12)
    rng = np.random.default_rng(1)
    inner = np.c_[rng.uniform(0.1, 3.9, 40), rng.uniform(0.1, 2.9, 40)]
    sides = np.c_[np.linspace(0, 4, 9), np.zeros(9)]
    rect = np.vstack([[(0, 0), (4, 0), (4, 3), (0, 3)], inner, sides])
    a = hull_area(rect)
    assert a == pytest.approx(12.0, abs=1e-12)
    assert hull_area(rect[rng.permutation(len(rect))]) == pytest.approx(a, abs=1e-12)


# --------------------------------------------------------------------------------------------- SC5
def test_sc5_nan_dentro_de_un_tramo_es_valueerror():
    pos = np.tile([3.0, 5.0], (20, 1))
    pos[7] = np.nan
    with pytest.raises(ValueError):
        partner_stats(hand({"P1": pos, "P2": np.tile([4.0, 5.0], (20, 1))}, {"P1": [(0, 19)], "P2": [(0, 19)]}))


def test_sc5_nan_fuera_de_los_tramos_no_se_mira():
    pos = np.tile([3.0, 5.0], (20, 1))
    pos[15:] = np.nan
    rep = partner_stats(hand({"P1": pos, "P2": np.tile([4.0, 5.0], (20, 1))}, {"P1": [(0, 14)], "P2": [(0, 19)]}))
    assert rep.teams["T1"].separation.n_frames == 15


@pytest.mark.parametrize("seg", [(0, 20), (-1, 5), (5, 25)])
def test_sc5_tramo_fuera_de_rango_es_valueerror(seg):
    pos = np.tile([3.0, 5.0], (20, 1))
    with pytest.raises(ValueError):
        partner_stats(hand({"P1": pos, "P2": pos + 1}, {"P1": [seg], "P2": [(0, 19)]}))


def _scalars_only(x):
    if isinstance(x, dict):
        return all(isinstance(k, str) and _scalars_only(v) for k, v in x.items())
    if isinstance(x, list):
        return all(_scalars_only(v) for v in x)
    return x is None or type(x) in (float, int, str)


def test_sc5_determinista_y_serializable():
    sm = sc2_run(2.0, 1, 2.0, 0)
    a, b = partner_stats(sm), partner_stats(sm)
    da, db = a.to_dict(), b.to_dict()
    ja = json.dumps(da, sort_keys=True)
    assert ja == json.dumps(db, sort_keys=True)
    assert json.loads(ja) == da
    assert _scalars_only(da)
    assert isinstance(a, PartnerReport)
    assert a.area_bias == AREA_BIAS == "overestimate" and da["area_bias"] == "overestimate"
    assert list(da["teams"]) == ["T1", "T2"] and da["teams"]["T1"]["players"] == ["P1", "P2"]
    assert set(da["teams"]["T1"]["area_by_side_m2"]) == {"near", "far"}


def test_sc5_to_dict_con_none_serializa():
    sm = hand({"P1": np.tile([3.0, 5.0], (5, 1))}, {"P1": [(0, 4)]})
    d = partner_stats(sm).to_dict()
    assert d["teams"]["T2"]["separation"]["mean_m"] is None
    assert json.loads(json.dumps(d)) == d


# --------------------------------------------------------------------------------------------- SC6: (d)
def test_sc6_rally_sin_ruido_coincide_con_la_verdad():
    r = rally(6.0, FPS)
    truth = dict(zip(PLAYER_IDS, (r["A"], r["B"], r["C"], r["D"]), strict=True))
    sm = run(truth)
    rep = partner_stats(sm)
    for team, (a, b) in TEAMS.items():
        st = rep.teams[team]
        ok = np.isfinite(sm.positions[a]).all(axis=1) & np.isfinite(sm.positions[b]).all(axis=1)
        assert st.separation.n_frames == int(ok.sum()) > 0
        ref_sep = float(np.linalg.norm(truth[a][ok] - truth[b][ok], axis=1).mean())
        assert abs(st.separation.mean_m / ref_sep - 1) <= 0.01
        ref_area = float(ConvexHull(np.vstack([truth[a], truth[b]])).volume)
        assert abs(st.area_m2 / ref_area - 1) <= 0.01, (team, st.area_m2, ref_area)


# --------------------------------------------------------------------------------------------- SC7
def test_sc7_borde_de_la_red_y_10_cae_en_far_y_justo_debajo_en_near():
    eps = 1e-9
    p1 = np.array([[2.0, 8.0], [2.0, 10.0 - eps], [2.0, 10.0], [2.0, 12.0]])
    p2 = p1 + np.array([4.0, 0.0])
    seg = [(0, 3)]
    rep = partner_stats(hand({"P1": p1, "P2": p2}, {"P1": seg, "P2": seg}))
    t1 = rep.teams["T1"]
    # near: y en {8, 10-eps} -> 4 x (2 - eps); far: y en {10, 12} -> 4 x 2 (si y=10 fuese near, near sería 4 x 4)
    assert t1.area_by_side_m2["near"] == pytest.approx(4 * (2 - eps), abs=1e-6)
    assert t1.area_by_side_m2["far"] == pytest.approx(8.0, abs=1e-6)
    assert t1.area_m2 == pytest.approx(16.0, abs=1e-9)


def test_sc7_cobertura_por_mitad_con_cambio_de_lado():
    lap = sc2_truth(2.0, 1)
    p1, p2 = lap["P1"], lap["P2"]
    gap = np.full((10, 2), np.nan)
    n1 = len(p1)
    shift = np.array([0.0, 8.0])
    pos1 = np.vstack([p1, gap, p1 + shift])
    pos2 = np.vstack([p2, gap, p2 + shift])
    seg = [(0, n1 - 1), (n1 + 10, 2 * n1 + 9)]
    rep = partner_stats(hand({"P1": pos1, "P2": pos2}, {"P1": seg, "P2": seg}))
    t1 = rep.teams["T1"]
    assert t1.area_by_side_m2["near"] == pytest.approx(12.0, abs=1e-9)
    assert t1.area_by_side_m2["far"] == pytest.approx(12.0, abs=1e-9)
    assert t1.area_m2 == pytest.approx(44.0, abs=1e-9)
    assert rep.teams["T2"].area_by_side_m2 == {"near": 0.0, "far": 0.0}
