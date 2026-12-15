"""T-025: métricas tácticas (regiones, cuerda, desplazamientos conjuntos, modo de pareja) contra `padel.sim`.

Cadena: `detections` -> (ruido) -> `track_players` -> control de identidad por pareja -> `smooth_tracks` por defecto
-> `tactical_stats`. La verdad se calcula aquí de forma independiente: región y estado de cuerda con la regla escrita
abajo sobre `truth`, y la velocidad de la verdad con `np.gradient(truth_x, t)` (no con el estimador del módulo).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from functools import cache

import numpy as np
import pytest
from player_scenarios import add_ankle_noise, detections, rally, segment

from padel.analytics.positioning import pair_positioning
from padel.analytics.tactics import (
    FAR_M,
    JOINT_SPEED,
    NEAR_M,
    REGIONS,
    ROPE_MAX_M,
    ROPE_MIN_M,
    ROPE_STATES,
    VEL_WINDOW_S,
    lateral_velocity,
    region_labels,
    tactical_stats,
)
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTrack, track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

FPS = 25.0
DT = 1.0 / FPS
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
TOL = DT + 1e-9
SEEDS = (None, 0, 1, 2, 3, 4)  # None = sin ruido


# La regla del PO, escrita aquí a propósito (no se importa del módulo).
def truth_region(d: float) -> str:
    return "too_close" if d < 2.25 else ("ideal" if d <= 5.5 else "back")


def truth_rope(sep: float) -> str:
    return "narrow" if sep < 2.75 else ("on_rope" if sep <= 5.5 else "wide")


def truth_joint(xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
    t = np.arange(len(xa)) / FPS
    va, vb = np.gradient(xa, t), np.gradient(xb, t)
    return ((va >= 0.5) & (vb >= 0.5)) | ((va <= -0.5) & (vb <= -0.5))


def truth_region_time(truth, pid) -> dict[str, float]:
    labs = [truth_region(abs(float(y) - 10.0)) for y in truth[pid][:, 1]]
    return {r: labs.count(r) * DT for r in REGIONS}


def runs_of(labels: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for s in labels:
        if out and out[-1][0] == s:
            out[-1] = (s, out[-1][1] + 1)
        else:
            out.append((s, 1))
    return out


# --------------------------------------------------------------------------------------------- cadena
@cache
def raw_chain(key: tuple, noise_px: float, seed: int) -> PlayerTrack:
    truth = SCENES[key]()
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
    return raw


@cache
def chain(key: tuple, noise_px: float, seed: int) -> SmoothedTrack:
    return smooth_tracks(raw_chain(key, noise_px, seed), CALIB)


def sm_of(key, seed):
    return chain(key, 0.0, 0) if seed is None else chain(key, 2.0, seed)


def pair_truth(xa, da, xb, db) -> dict[str, np.ndarray]:
    """Escena espejo: T1 en y = 10 - d, T2 en y = 10 + d; P1/P3 con (xa, da) y P2/P4 con (xb, db)."""
    return {"P1": np.c_[xa, 10 - da], "P2": np.c_[xb, 10 - db], "P3": np.c_[xa, 10 + da], "P4": np.c_[xb, 10 + db]}


# --------------------------------------------------------------------------------------------- escena R (a)
PLAN_R = [(1.0, 8.0, 3.0), (4.0, 4.0, 2.5), (8.0, 1.0, 3.0), (4.0, 1.0, 2.5), (1.0, 4.0, 2.5), (4.0, 8.0, 3.0)]


def d_path(plan, v: float) -> np.ndarray:
    """(N, 2) distancias a la red (a, b): esperas quietas y pasos con perfil coseno a velocidad media `v`."""
    pieces = []
    for i, (da, db, wait) in enumerate(plan):
        pieces.append(np.tile([da, db], (round(wait * FPS), 1)))
        if i + 1 < len(plan):
            da2, db2, _ = plan[i + 1]
            n = round(max(abs(da2 - da), abs(db2 - db)) / v * FPS)
            fa = segment((0, da), (0, da2), n + 2)[1:-1][:, 1]
            fb = segment((0, db), (0, db2), n + 2)[1:-1][:, 1]
            pieces.append(np.c_[fa, fb])
    return np.vstack(pieces)


def scene_r(v: float):
    d = d_path(PLAN_R, v)
    n = len(d)
    return pair_truth(np.full(n, 3.0), d[:, 0], np.full(n, 7.0), d[:, 1])


# --------------------------------------------------------------------------------------------- escena C (b)
def scene_rope(s: float):
    lo, hi = 1.0, 9.0 - s
    n = round((hi - lo) / 1.6 * FPS)
    xs = np.concatenate([
        np.full(25, lo), segment((lo, 0), (hi, 0), n)[:, 0], np.full(25, hi),
        segment((hi, 0), (lo, 0), n)[:, 0], np.full(25, lo),
    ])
    m = len(xs)
    return pair_truth(xs, np.full(m, 4.0), xs + s, np.full(m, 4.0))


# --------------------------------------------------------------------------------------------- escena J (b)
J_PLAN = [  # (xa, xb, duración del tramo que LLEGA aquí)
    (1.0, 9.0, 0.0),
    (3.5, 6.5, 2.0),  # opuestos
    (6.0, 9.0, 2.0),  # los dos a la derecha
    (1.0, 4.0, 3.0),  # los dos a la izquierda
    (1.0, 8.0, 2.48),  # a parado
    (4.0, 8.0, 2.0),  # b parado
]
J_NAMES = ("opuestos", "derecha", "izquierda", "parado_a", "parado_b")
J_EXPECTED = (0, 42, 67, 0, 0)  # fotogramas conjuntos de la verdad por tramo


def scene_j_bounds():
    xa, xb, bounds, k = [np.full(10, J_PLAN[0][0])], [np.full(10, J_PLAN[0][1])], [], 10
    for (a0, b0, _), (a1, b1, dur) in itertools.pairwise(J_PLAN):
        n = round(dur * FPS)
        xa.append(segment((a0, 0), (a1, 0), n + 2)[1:-1, 0])
        xb.append(segment((b0, 0), (b1, 0), n + 2)[1:-1, 0])
        bounds.append((k, k + n))
        k += n
    xa.append(np.full(10, J_PLAN[-1][0]))
    xb.append(np.full(10, J_PLAN[-1][1]))
    xa, xb = np.concatenate(xa), np.concatenate(xb)
    m = len(xa)
    return pair_truth(xa, np.full(m, 4.0), xb, np.full(m, 3.0)), bounds


def scene_j():
    return scene_j_bounds()[0]


# --------------------------------------------------------------------------------------------- paradas (c)
# (da, db, xa, xb) -> (región a, región b, cuerda)
STOPS = {
    "cerca": ((1.0, 1.0, 3.0, 7.0), ("too_close", "too_close", "on_rope")),
    "ideal_juntos": ((4.0, 4.0, 2.0, 3.5), ("ideal", "ideal", "narrow")),
    "fondo_separados": ((8.0, 8.0, 1.5, 8.5), ("back", "back", "wide")),
    "mixta": ((1.0, 8.0, 3.0, 7.0), ("too_close", "back", "on_rope")),
    "borde1": ((1.75, 2.75, 2.0, 4.25), ("too_close", "ideal", "narrow")),
    "borde2": ((5.0, 6.0, 2.0, 5.25), ("ideal", "back", "on_rope")),
    "borde3": ((6.0, 1.75, 2.0, 7.0), ("back", "too_close", "on_rope")),
    "borde4": ((2.75, 5.0, 1.0, 7.0), ("ideal", "ideal", "wide")),
}


def scene_stop(name: str):
    da, db, xa, xb = STOPS[name][0]
    return pair_truth(np.full(250, xa), np.full(250, da), np.full(250, xb), np.full(250, db))


def rally_truth():
    r = rally(6.0, FPS)
    return dict(zip(PLAYER_IDS, (r["A"], r["B"], r["C"], r["D"]), strict=True))


SCENES = {
    ("R", 1.0): lambda: scene_r(1.0),
    ("R", 2.5): lambda: scene_r(2.5),
    **{("rope", s): (lambda s=s: scene_rope(s)) for s in (2.0, 4.0, 6.0)},
    ("J",): scene_j,
    **{("stop", n): (lambda n=n: scene_stop(n)) for n in STOPS},
    ("rally",): rally_truth,
}


def hand_truth(truth) -> SmoothedTrack:
    n = len(truth["P1"])
    return SmoothedTrack(
        times=np.arange(n) / FPS,
        frames=np.arange(n),
        positions={pid: truth[pid].astype(float) for pid in PLAYER_IDS},
        interpolated={pid: np.zeros(n, dtype=bool) for pid in PLAYER_IDS},
        segments={pid: [(0, n - 1)] for pid in PLAYER_IDS},
        noise_px={pid: 1.0 for pid in PLAYER_IDS},
    )


# --------------------------------------------------------------------------------------------- SC1 (a)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("v", [1.0, 2.5])
def test_sc1_regiones_por_jugador_coinciden_con_la_verdad(v, seed):
    key = ("R", v)
    truth = SCENES[key]()
    rep = tactical_stats(sm_of(key, seed))
    for pid in PLAYER_IDS:
        labs = [truth_region(abs(float(y) - 10.0)) for y in truth[pid][:, 1]]
        assert all(n * DT >= 2.0 for _, n in runs_of(labs)), (pid, runs_of(labs))
        speed = np.abs(np.diff(truth[pid][:, 1])).max() * FPS
        assert speed <= 4.0
        pr = rep.players[pid]
        assert pr.no_data_frames == 0
        tol = 0.03 * pr.total_s if seed is not None else TOL
        exp = truth_region_time(truth, pid)
        for r in REGIONS:
            assert abs(pr.time_s[r] - exp[r]) <= tol, (pid, r, pr.time_s[r], exp[r])


def test_sc1_la_escena_cruza_las_tres_regiones_en_las_dos_mitades():
    truth = SCENES[("R", 1.0)]()
    for pid in PLAYER_IDS:
        regs = {r for r, _ in runs_of([truth_region(abs(float(y) - 10.0)) for y in truth[pid][:, 1]])}
        assert regs == set(REGIONS)
    assert truth["P1"][:, 1].max() < 10 < truth["P3"][:, 1].min()


# --------------------------------------------------------------------------------------------- SC2 (b, cuerda)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("s", [2.0, 4.0, 6.0])
def test_sc2_separacion_media_y_cuerda(s, seed):
    rep = tactical_stats(sm_of(("rope", s), seed))
    exp_pct = {2.0: 0.0, 4.0: 100.0, 6.0: 0.0}[s]
    for team in TEAMS:
        rope = rep.teams[team].rope
        assert rep.teams[team].no_data_frames == 0
        if seed is None:
            assert abs(rope.mean_sep_m - s) <= 0.02
            assert rope.pct["on_rope"] == exp_pct
        else:
            assert abs(rope.mean_sep_m - s) <= 0.05 * s, (team, rope.mean_sep_m)


# --------------------------------------------------------------------------------------------- SC3 (b, conjuntos)
def test_sc3_la_verdad_de_la_escena_j_es_la_esperada():
    truth, bounds = scene_j_bounds()
    n = len(truth["P1"])
    for (k0, k1), name in zip(bounds, J_NAMES, strict=True):
        assert (k1 - k0) * DT >= 2.0, name
    for pid in PLAYER_IDS:
        sp = np.abs(np.gradient(truth[pid][:, 0], np.arange(n) / FPS))
        assert sp.max() <= 3.0
    j = truth_joint(truth["P1"][:, 0], truth["P2"][:, 0])
    assert tuple(int(j[k0:k1].sum()) for k0, k1 in bounds) == J_EXPECTED
    # medias por tramo (el que se mueve) entre 1 y 3 m/s
    for (k0, k1), name in zip(bounds, J_NAMES, strict=True):
        dx = max(abs(truth[p][k1, 0] - truth[p][k0, 0]) for p in ("P1", "P2"))
        assert 1.0 <= dx / ((k1 - k0) * DT) <= 3.0, name


@pytest.mark.parametrize("seed", SEEDS)
def test_sc3_desplazamientos_conjuntos_por_tramo_y_total(seed):
    truth, bounds = scene_j_bounds()
    sm = sm_of(("J",), seed)
    rep = tactical_stats(sm)
    w = DT
    for team, (a, b) in TEAMS.items():
        jt = truth_joint(truth[a][:, 0], truth[b][:, 0])
        va, vb = lateral_velocity(sm, a), lateral_velocity(sm, b)
        jg = ((va >= 0.5) & (vb >= 0.5)) | ((va <= -0.5) & (vb <= -0.5))
        tol = 0.03 * rep.teams[team].total_s if seed is not None else TOL
        for (k0, k1), name in zip(bounds, J_NAMES, strict=True):
            e = abs(int(jg[k0:k1].sum()) - int(jt[k0:k1].sum())) * w
            assert e <= tol, (team, name, e)
        assert abs(rep.teams[team].joint.joint_s - jg.sum() * w) <= 1e-9
        assert abs(rep.teams[team].joint.joint_s - jt.sum() * w) <= tol


# --------------------------------------------------------------------------------------------- SC4 (c)
@pytest.mark.parametrize("name", list(STOPS))
def test_sc4_pareja_parada_con_ruido_esta_en_su_region_y_cuerda_y_no_se_desplaza(name):
    key = ("stop", name)
    ra, rb, rope_exp = STOPS[name][1]
    for seed in range(5):
        rep = tactical_stats(chain(key, 2.0, seed))
        for team, (a, b) in TEAMS.items():
            assert rep.players[a].time_s[ra] / rep.players[a].data_s >= 0.98, (seed, a)
            assert rep.players[b].time_s[rb] / rep.players[b].data_s >= 0.98, (seed, b)
            pt = rep.teams[team]
            assert pt.rope.time_s[rope_exp] / pt.data_s >= 0.98, (seed, team)
            assert pt.joint.pct <= 2.0, (seed, team, pt.joint.pct)


# --------------------------------------------------------------------------------------------- SC5 (d, modo)
@pytest.mark.parametrize("dwell", [0.5, 0.2])
@pytest.mark.parametrize("key", [("J",), ("stop", "mixta")])
def test_sc5_modo_de_pareja_es_el_de_pair_positioning(key, dwell):
    sm = chain(key, 2.0, 0)
    rep = tactical_stats(sm, min_dwell_s=dwell)
    ref = pair_positioning(sm, dwell).to_dict()
    assert rep.params.min_dwell_s == dwell
    for team in TEAMS:
        got = json.dumps(rep.to_dict()["teams"][team]["mode"], sort_keys=True)
        assert got == json.dumps(ref["teams"][team], sort_keys=True)


# --------------------------------------------------------------------------------------------- SC6 (d, huecos)
def gap_track(raw: PlayerTrack, k0: int, n: int) -> SmoothedTrack:
    pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
    for pid in ("P1", "P3"):
        pos[pid][k0 : k0 + n] = np.nan
    return smooth_tracks(dataclasses.replace(raw, positions=pos), CALIB)


@pytest.mark.parametrize("name", ["mixta", "cerca"])
def test_sc6_hueco_en_la_cadena_se_cuenta_y_no_suma_a_ninguna_region_ni_a_la_cuerda(name):
    key = ("stop", name)
    ra, rb, _ = STOPS[name][1]
    rep = tactical_stats(gap_track(raw_chain(key, 2.0, 0), 100, 25))
    for team, (a, b) in TEAMS.items():
        pt = rep.teams[team]
        assert pt.no_data_frames == 25 and abs(pt.no_data_s - 1.0) <= 1e-9
        assert abs(sum(pt.rope.time_s.values()) - 9.0) <= 1e-9
        assert abs(pt.joint.data_s - 9.0) <= 1e-9
        assert pt.joint.joint_s == 0.0
        assert pt.mode.no_data_frames == 25
        assert abs(pt.total_s - 10.0) <= 1e-9
        assert rep.players[a].no_data_frames == 25 and rep.players[b].no_data_frames == 0
        assert abs(rep.players[a].time_s[ra] - 9.0) <= 1e-9
        assert abs(rep.players[b].time_s[rb] - 10.0) <= 1e-9
        for pid in (a, b):
            pr = rep.players[pid]
            assert abs(sum(pr.time_s.values()) + pr.no_data_s - pr.total_s) <= 1e-9
            assert abs(pr.total_s - 10.0) <= 1e-9


# --------------------------------------------------------------------------------------------- SC7 (a mano)
def hand(pos: dict[str, np.ndarray], segs: dict[str, list] | None = None, times=None, absent=()) -> SmoothedTrack:
    """`pos`: pid -> (N, 2); el resto de P1–P4 sin tramos (NaN). `segs` por defecto: un tramo completo."""
    n = len(next(iter(pos.values())))
    nan = np.full((n, 2), np.nan)
    positions = {pid: np.asarray(pos.get(pid, nan), float).copy() for pid in PLAYER_IDS if pid not in absent}
    segments = {pid: ([(0, n - 1)] if pid in pos else []) for pid in PLAYER_IDS}
    if segs:
        segments.update(segs)
    return SmoothedTrack(
        times=np.arange(n) / FPS if times is None else np.asarray(times, float),
        frames=np.arange(n),
        positions=positions,
        interpolated={pid: np.zeros(n, dtype=bool) for pid in positions},
        segments=segments,
        noise_px={pid: 1.0 for pid in PLAYER_IDS},
    )


def const(n, x, y):
    return np.tile([x, y], (n, 1))


def line(n, x0, v, y):
    return np.c_[x0 + v * np.arange(n) / FPS, np.full(n, y)]


@pytest.mark.parametrize("half", [-1, 1])
def test_sc7_i_bordes_de_region(half):
    ds = [2.2499, 2.25, 5.5, 5.5001]
    sm = hand({"P1": np.array([[3.0, 10 + half * d] for d in ds])})
    assert region_labels(sm, "P1") == ["too_close", "ideal", "ideal", "back"]
    out = hand({"P1": np.array([[3.0, -0.5], [3.0, 20.5]])})
    assert region_labels(out, "P1") == ["back", "back"]
    assert region_labels(sm, "P2") == [None] * 4


@pytest.mark.parametrize("sep, state", [(2.7499, "narrow"), (2.75, "on_rope"), (5.5, "on_rope"), (5.5001, "wide")])
def test_sc7_ii_bordes_de_cuerda(sep, state):
    sm = hand({"P1": const(10, 3.0, 7.0), "P2": const(10, 3.0 + sep, 7.0)})
    rope = tactical_stats(sm).teams["T1"].rope
    assert abs(rope.time_s[state] - 10 * DT) <= 1e-9
    assert sum(rope.time_s[s] for s in ROPE_STATES if s != state) == 0.0
    assert abs(rope.mean_sep_m - sep) <= 1e-9


@pytest.mark.parametrize("va, vb, joint", [(0.6, -0.6, False), (0.6, 0.4, False), (0.0, 0.0, False), (-0.6, -0.9, True)])
def test_sc7_iii_conjunto_con_rectas(va, vb, joint):
    sm = hand({"P1": line(50, 4.0, va, 7.0), "P2": line(50, 8.0, vb, 7.0)})
    j = tactical_stats(sm).teams["T1"].joint
    assert j.no_velocity_frames == 0
    assert abs(j.data_s - 50 * DT) <= 1e-9
    assert abs(j.joint_s - (50 * DT if joint else 0.0)) <= 1e-9
    assert j.pct == (100.0 if joint else 0.0) or abs(j.pct - (100.0 if joint else 0.0)) <= 1e-9


@pytest.mark.parametrize("sign", [1, -1])
def test_sc7_iii_el_umbral_es_inclusivo(sign):
    sm = hand({"P1": line(50, 4.0, 0.5 * sign, 7.0), "P2": line(50, 8.0, 0.5 * sign, 7.0)})
    vmin = min(float(np.abs(lateral_velocity(sm, p)).min()) for p in ("P1", "P2"))
    assert abs(vmin - 0.5) <= 1e-9
    j_eq = tactical_stats(sm, joint_speed=vmin).teams["T1"].joint
    assert abs(j_eq.joint_s - 50 * DT) <= 1e-9  # velocidad == umbral cuenta
    j_up = tactical_stats(sm, joint_speed=float(np.nextafter(vmin, 1.0))).teams["T1"].joint
    assert j_up.joint_s < 50 * DT
    # con el umbral por defecto la recta de 0,5 m/s cuenta (salvo redondeo del ajuste, ±1e-9 m/s)
    assert tactical_stats(sm, joint_speed=0.5 - 1e-9).teams["T1"].joint.joint_s == pytest.approx(50 * DT)


def test_sc7_iv_la_velocidad_no_cruza_el_corte_de_tramo():
    x = np.concatenate([1.0 + 0.5 * np.arange(30) / FPS, 4.0 + 1.0 * np.arange(30, 60) / FPS])
    sm = hand({"P1": np.c_[x, np.full(60, 7.0)]}, segs={"P1": [(0, 29), (30, 59)]})
    v = lateral_velocity(sm, "P1")
    assert np.allclose(v[:30], 0.5, atol=1e-9) and np.allclose(v[30:], 1.0, atol=1e-9)


def test_sc7_v_tramo_de_un_fotograma_no_tiene_velocidad_pero_cuenta_en_la_cuerda():
    sm = hand({"P1": const(20, 3.0, 7.0), "P2": const(20, 7.0, 7.0)}, segs={"P2": [(5, 5)]})
    pt = tactical_stats(sm).teams["T1"]
    assert pt.joint.no_velocity_frames == 1 and pt.joint.data_s == 0.0 and pt.joint.pct is None
    assert abs(sum(pt.rope.time_s.values()) - DT) <= 1e-9
    assert pt.no_data_frames == 19
    assert np.isnan(lateral_velocity(sm, "P2")).all()


def test_sc7_vi_jugador_sin_tramo_es_sin_dato_para_la_pareja():
    sm = hand({"P1": const(100, 3.0, 7.0), "P2": const(100, 7.0, 7.0)}, segs={"P2": [(0, 24), (50, 99)]})
    rep = tactical_stats(sm)
    t1 = rep.teams["T1"]
    assert t1.no_data_frames == 25 and rep.players["P2"].no_data_frames == 25
    assert rep.players["P1"].no_data_frames == 0
    assert abs(t1.data_s + t1.no_data_s - t1.total_s) <= 1e-9 and abs(t1.total_s - 100 * DT) <= 1e-9
    assert abs(sum(t1.rope.time_s.values()) - 75 * DT) <= 1e-9


def test_sc7_vii_jugador_ausente_y_pareja_sin_tramos_no_rompen_y_serializan():
    sm = hand({"P1": const(30, 3.0, 7.0)}, absent=("P2",))
    rep = tactical_stats(sm)
    for team in TEAMS:
        pt = rep.teams[team]
        assert pt.no_data_frames == 30 and pt.rope.mean_sep_m is None
        assert all(v is None for v in pt.rope.pct.values()) and pt.joint.pct is None
    pr = rep.players["P2"]
    assert pr.no_data_frames == 30 and all(v is None for v in pr.pct.values())
    json.dumps(rep.to_dict(), allow_nan=False)


def test_sc7_viii_tiempo_con_jitter_usa_el_t_real():
    rng = np.random.default_rng(3)
    t = np.arange(60) / FPS + rng.uniform(-0.0005, 0.0005, 60)
    sm = hand({"P1": const(60, 3.0, 7.0), "P2": const(60, 7.0, 7.0)}, times=t)
    rep = tactical_stats(sm)
    exp = t[-1] - t[0] + float(np.median(np.diff(t)))
    assert abs(rep.teams["T1"].total_s - exp) <= 1e-9
    assert abs(rep.players["P1"].total_s - exp) <= 1e-9


def test_sc7_ix_un_fotograma_todo_cero_y_none():
    sm = hand({"P1": const(1, 3.0, 7.0), "P2": const(1, 7.0, 7.0)})
    rep = tactical_stats(sm)
    pt = rep.teams["T1"]
    assert pt.total_s == 0.0 and pt.joint.joint_s == 0.0 and pt.joint.pct is None
    assert all(v is None for v in rep.players["P1"].pct.values())
    json.dumps(rep.to_dict(), allow_nan=False)


def test_sc7_x_nan_dentro_de_un_tramo_y_tramo_fuera_de_rango_son_valueerror():
    bad = const(20, 3.0, 7.0)
    bad[7] = np.nan
    with pytest.raises(ValueError):
        tactical_stats(hand({"P1": bad}))
    with pytest.raises(ValueError):
        tactical_stats(hand({"P1": const(20, 3.0, 7.0)}, segs={"P1": [(0, 20)]}))
    with pytest.raises(ValueError):
        region_labels(hand({"P1": bad}), "P1")


@pytest.mark.parametrize(
    "kw",
    [
        {"near_m": 5.5, "far_m": 2.25}, {"near_m": 3.0, "far_m": 3.0}, {"near_m": -1.0}, {"far_m": float("nan")},
        {"near_m": float("inf")}, {"far_m": float("inf")}, {"near_m": float("nan")},
        {"rope_min_m": 5.5, "rope_max_m": 2.75}, {"rope_min_m": -0.1}, {"rope_min_m": float("nan")},
        {"rope_max_m": float("inf")}, {"rope_max_m": float("nan")}, {"rope_min_m": float("inf")},
        {"joint_speed": 0.0}, {"joint_speed": -1.0}, {"joint_speed": float("nan")}, {"joint_speed": float("inf")},
        {"vel_window_s": 0.0}, {"vel_window_s": -0.4}, {"vel_window_s": float("nan")},
        {"vel_window_s": float("inf")}, {"vel_window_s": 0.04},
        {"min_dwell_s": -0.1}, {"min_dwell_s": float("nan")}, {"min_dwell_s": float("inf")},
    ],
)
def test_sc7_xi_parametros_invalidos(kw):
    sm = hand({"P1": const(30, 3.0, 7.0), "P2": const(30, 7.0, 7.0)})
    with pytest.raises(ValueError):
        tactical_stats(sm, **kw)


def test_sc7_xii_intercambiar_companeros_no_cambia_cuerda_ni_conjunto_e_intercambia_regiones():
    p1 = np.c_[1.0 + 0.8 * np.arange(60) / FPS, np.full(60, 9.0)]
    p2 = np.c_[5.0 + 0.9 * np.arange(60) / FPS, np.full(60, 3.0)]
    a = tactical_stats(hand({"P1": p1, "P2": p2}))
    b = tactical_stats(hand({"P1": p2, "P2": p1}))
    assert a.teams["T1"].rope.to_dict() == b.teams["T1"].rope.to_dict()
    assert a.teams["T1"].joint.to_dict() == b.teams["T1"].joint.to_dict()
    assert a.players["P1"].to_dict() == b.players["P2"].to_dict()
    assert a.players["P2"].to_dict() == b.players["P1"].to_dict()
    assert a.players["P1"].to_dict() != a.players["P2"].to_dict()


def test_sc7_xiii_umbrales_no_por_defecto_cambian_la_clasificacion_y_salen_en_params():
    pos = {"P1": line(50, 3.0, 0.8, 7.0), "P2": line(50, 6.5, 0.8, 4.0)}  # d = 3 y 6; sep = 3,5; v = 0,8
    sm = hand(pos)
    base = tactical_stats(sm)
    assert base.players["P1"].time_s["ideal"] > 0 and base.players["P2"].time_s["back"] > 0
    assert base.teams["T1"].rope.pct["on_rope"] == 100.0 and base.teams["T1"].joint.pct == 100.0
    alt = tactical_stats(sm, near_m=1.0, far_m=7.0, rope_min_m=2.0, rope_max_m=3.0, joint_speed=1.0)
    assert alt.players["P2"].time_s["ideal"] > 0 and alt.players["P2"].time_s["back"] == 0.0
    assert alt.teams["T1"].rope.pct["wide"] == 100.0
    assert alt.teams["T1"].joint.joint_s == 0.0
    assert alt.params.to_dict() == {
        "near_m": 1.0, "far_m": 7.0, "rope_min_m": 2.0, "rope_max_m": 3.0, "joint_speed": 1.0,
        "vel_window_s": VEL_WINDOW_S, "min_dwell_s": 0.5,
    }


# --------------------------------------------------------------------------------------------- SC8 (e)
def test_sc8_rally_sin_ruido_coincide_con_la_verdad():
    key = ("rally",)
    truth = SCENES[key]()
    ref = tactical_stats(hand_truth(truth))
    rep = tactical_stats(chain(key, 0.0, 0))
    for pid in PLAYER_IDS:
        for r in REGIONS:
            assert abs(rep.players[pid].time_s[r] - ref.players[pid].time_s[r]) <= TOL, (pid, r)
    for team in TEAMS:
        g, r = rep.teams[team], ref.teams[team]
        assert g.no_data_frames == 0
        assert abs(g.rope.time_s["on_rope"] - r.rope.time_s["on_rope"]) <= TOL
        assert abs(g.joint.joint_s - r.joint.joint_s) <= TOL
        pct_tol = 100 * DT / g.data_s + 1e-9
        assert abs(g.rope.pct["on_rope"] - r.rope.pct["on_rope"]) <= pct_tol
        assert abs(g.joint.pct - r.joint.pct) <= 100 * DT / g.joint.data_s + 1e-9


# --------------------------------------------------------------------------------------------- SC9 (e)
def test_sc9_determinista_y_serializable_a_json():
    sm = chain(("J",), 2.0, 0)
    a, b = tactical_stats(sm), tactical_stats(sm)
    ja = json.dumps(a.to_dict(), sort_keys=True, allow_nan=False)
    assert ja == json.dumps(b.to_dict(), sort_keys=True, allow_nan=False)
    d = a.to_dict()
    assert json.loads(ja) == d

    def only_json_types(o):
        if isinstance(o, dict):
            return all(isinstance(k, str) and only_json_types(v) for k, v in o.items())
        if isinstance(o, list):
            return all(only_json_types(v) for v in o)
        return o is None or type(o) in (float, int, str)

    assert only_json_types(d)
    assert d["params"] == {
        "near_m": NEAR_M, "far_m": FAR_M, "rope_min_m": ROPE_MIN_M, "rope_max_m": ROPE_MAX_M,
        "joint_speed": JOINT_SPEED, "vel_window_s": VEL_WINDOW_S, "min_dwell_s": 0.5,
    }
    assert tuple(d["players"]) == PLAYER_IDS and tuple(d["teams"]) == ("T1", "T2")
    for pid in PLAYER_IDS:
        assert tuple(d["players"][pid]["time_s"]) == REGIONS
        assert abs(sum(d["players"][pid]["pct"].values()) - 100.0) <= 1e-9
    for team in TEAMS:
        assert tuple(d["teams"][team]["rope"]["time_s"]) == ROPE_STATES
        assert abs(sum(d["teams"][team]["rope"]["pct"].values()) - 100.0) <= 1e-9
