"""T-014: posicionamiento por pareja (ataque / mixto / defensa) y transiciones, contra `padel.sim`.

Cadena: `detections` -> (ruido) -> `track_players` -> control de identidad por pareja -> `smooth_tracks` por defecto
-> `pair_positioning`. La verdad se calcula aquí de forma independiente: estado crudo por fotograma con `zone_of`
sobre `truth` y la tabla de la regla escrita abajo, y tramos por recorrido simple. Todos los tramos de la verdad de
los escenarios de (a) y (b) duran >= 2 s y el test lo comprueba, así que la histéresis es la identidad sobre la
verdad y no hay que reimplementarla. En el rally (d) la verdad de T1 tiene un tramo de 0,28 s (se comprueba y se
absorbe); allí la referencia es `pair_positioning` sobre la verdad, como pide el criterio.
"""

from __future__ import annotations

import dataclasses
import json
from functools import cache

import numpy as np
import pytest
from player_scenarios import add_ankle_noise, detections, rally, segment

from padel.analytics.positioning import (
    MIN_DWELL_S,
    STATES,
    PositioningReport,
    pair_positioning,
    pair_states,
)
from padel.court import CourtCalibration, zone_of
from padel.sim import Camera
from padel.tracking.players import PlayerTrack, track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

FPS = 25.0
DT = 1.0 / FPS
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
TOL = DT + 1e-9

# La regla del PO, escrita aquí a propósito (no se importa del módulo).
RULE = {("net", "net"): "attack", ("defense", "defense"): "defense"}


def rule(za: str, zb: str) -> str:
    return RULE.get((za, zb), "mixed")


# --------------------------------------------------------------------------------------------- cadena y verdad
@cache
def raw_chain(key: tuple, noise_px: float, seed: int) -> PlayerTrack:
    """Detecciones -> tracker, con control de identidad por pareja (0 fotogramas de la otra pareja).
    `key` = `truth_key` de la escena (los arrays no son hashables)."""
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


def pair_truth(d_a, d_b, x=(3.0, 7.0)) -> dict[str, np.ndarray]:
    """Escena espejo: T1 en y = 10 - d, T2 en y = 10 + d; P1/P3 en x[0] y P2/P4 en x[1]."""
    d_a, d_b = np.asarray(d_a, float), np.asarray(d_b, float)
    n = len(d_a)
    xa, xb = np.full(n, x[0]), np.full(n, x[1])
    return {
        "P1": np.c_[xa, 10 - d_a],
        "P2": np.c_[xb, 10 - d_b],
        "P3": np.c_[xa, 10 + d_a],
        "P4": np.c_[xb, 10 + d_b],
    }


def truth_states(truth, team: str) -> list[str]:
    a, b = TEAMS[team]
    return [rule(zone_of(float(ya)), zone_of(float(yb))) for ya, yb in zip(truth[a][:, 1], truth[b][:, 1], strict=True)]


def runs_of(states: list[str]) -> list[tuple[str, int, int]]:
    """(estado, primer fotograma, nº de fotogramas) por tramo."""
    out: list[tuple[str, int, int]] = []
    for k, s in enumerate(states):
        if out and out[-1][0] == s:
            out[-1] = (s, out[-1][1], out[-1][2] + 1)
        else:
            out.append((s, k, 1))
    return out


def truth_time(states: list[str]) -> dict[str, float]:
    return {s: states.count(s) * DT for s in STATES}


# --------------------------------------------------------------------------------------------- escena A
PLAN_A = [(8.5, 8.5, 3.0), (5.5, 5.5, 2.5), (2.0, 2.0, 3.0), (2.0, 8.5, 2.5), (8.5, 8.5, 2.5), (2.0, 8.5, 2.5),
          (2.0, 2.0, 3.0)]
STATES_A = ["defense", "mixed", "attack", "mixed", "defense", "mixed", "attack"]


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


def scene_a(v: float) -> dict[str, np.ndarray]:
    d = d_path(PLAN_A, v)
    return pair_truth(d[:, 0], d[:, 1])


# --------------------------------------------------------------------------------------------- escena B
def scene_b() -> dict[str, np.ndarray]:
    def hold(d, n):
        return np.full(n, d)

    def out_back(d0, d1, n_out, n_hold):
        go = segment((0, d0), (0, d1), n_out + 2)[1:-1][:, 1]
        return np.concatenate([go, np.full(n_hold, d1), go[::-1]])

    d_b = np.concatenate([
        hold(3.5, 75), out_back(3.5, 4.3, 10, 1), hold(3.5, 75), out_back(3.5, 5.0, 18, 12), hold(3.5, 75),
    ])
    return pair_truth(np.full(len(d_b), 2.0), d_b)


# --------------------------------------------------------------------------------------------- escenas de parada
STOP_SCENES = {
    "ataque": (2.0, 2.0, (3.0, 7.0), "attack"),
    "defensa": (8.5, 8.5, (3.0, 7.0), "defense"),
    "mixto_a": (2.0, 8.5, (3.0, 7.0), "mixed"),
    "mixto_b": (5.5, 5.5, (3.0, 7.0), "mixed"),
    "ataque_borde": (0.5, 3.5, (0.5, 9.5), "attack"),
    "defensa_borde": (7.5, 9.5, (0.5, 9.5), "defense"),
    "mixto_borde": (3.5, 7.5, (0.5, 9.5), "mixed"),
}


def stop_scene(name: str) -> dict[str, np.ndarray]:
    da, db, x, _ = STOP_SCENES[name]
    return pair_truth(np.full(250, da), np.full(250, db), x)


def rally_truth() -> dict[str, np.ndarray]:
    r = rally(6.0, FPS)
    return dict(zip(PLAYER_IDS, (r["A"], r["B"], r["C"], r["D"]), strict=True))


SCENES = {
    ("A", 1.0): lambda: scene_a(1.0),
    ("A", 2.5): lambda: scene_a(2.5),
    ("B",): scene_b,
    ("rally",): rally_truth,
    **{("stop", n): (lambda n=n: stop_scene(n)) for n in STOP_SCENES},
}

SEEDS = (None, 0, 1, 2, 3, 4)  # None = sin ruido


def sm_of(key, seed):
    return chain(key, 0.0, 0) if seed is None else chain(key, 2.0, seed)


def raw_of(key, seed):
    return raw_chain(key, 0.0, 0) if seed is None else raw_chain(key, 2.0, seed)


def check_runs(rep, truth, team, noisy, instants_expected, from_to):
    pp = rep.teams[team]
    st = truth_states(truth, team)
    n = len(st)
    assert pp.no_data_frames == 0
    assert abs(pp.total_s - n * DT) <= 1e-9
    exp = truth_time(st)
    for s in STATES:
        tol = 0.03 * pp.total_s if noisy else TOL
        assert abs(pp.time_s[s] - exp[s]) <= tol, (team, s, pp.time_s[s], exp[s])
    assert [(t.from_state, t.to_state) for t in pp.transitions] == from_to, (team, pp.transitions)
    for t, e in zip(pp.transitions, instants_expected, strict=True):
        assert abs(t.t_s - e) <= (0.2 if noisy else TOL), (team, t, e)


# --------------------------------------------------------------------------------------------- SC1 (a)
def test_sc1_longitudes_y_verdad_de_la_escena_a():
    assert [len(scene_a(v)["P1"]) for v in (1.0, 2.5)] == [1284, 798]
    for v in (1.0, 2.5):
        for team in TEAMS:
            runs = runs_of(truth_states(scene_a(v), team))
            assert [r[0] for r in runs] == STATES_A
            assert all(r[2] * DT >= 2.0 for r in runs), runs


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("v", [1.0, 2.5])
def test_sc1_tiempo_por_estado_y_transiciones(v, seed):
    key = ("A", v)
    truth = SCENES[key]()
    rep = pair_positioning(sm_of(key, seed))
    for team in TEAMS:
        runs = runs_of(truth_states(truth, team))
        check_runs(
            rep, truth, team, seed is not None,
            [r[1] * DT for r in runs[1:]],
            [(runs[i][0], runs[i + 1][0]) for i in range(len(runs) - 1)],
        )
        assert len(rep.teams[team].transitions) == 6


# --------------------------------------------------------------------------------------------- SC2 (a, histéresis)
def test_sc2_verdad_de_la_escena_b():
    truth = scene_b()
    assert len(truth["P1"]) == 294
    runs = runs_of(truth_states(truth, "T1"))
    assert [r[0] for r in runs] == ["attack", "mixed", "attack", "mixed", "attack"]
    assert [round(r[2] * DT, 6) for r in runs] == [3.24, 0.36, 3.52, 1.36, 3.28]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dwell", [0.5, 0.2])
def test_sc2_excursion_corta_se_absorbe_y_larga_cuenta(dwell, seed):
    key = ("B",)
    truth = SCENES[key]()
    rep = pair_positioning(sm_of(key, seed), min_dwell_s=dwell)
    assert rep.min_dwell_s == dwell
    for team in TEAMS:
        runs = runs_of(truth_states(truth, team))
        pp = rep.teams[team]
        noisy = seed is not None
        if dwell == 0.5:
            exp_runs = runs[3:5]
            from_to = [("attack", "mixed"), ("mixed", "attack")]
            mixed = 1.36
        else:
            exp_runs = runs[1:5]
            from_to = [("attack", "mixed"), ("mixed", "attack")] * 2
            mixed = 0.36 + 1.36
        assert [(t.from_state, t.to_state) for t in pp.transitions] == from_to, (team, pp.transitions)
        for t, r in zip(pp.transitions, exp_runs, strict=True):
            assert abs(t.t_s - r[1] * DT) <= (0.2 if noisy else TOL), (team, t, r)
        assert abs(pp.time_s["mixed"] - mixed) <= (0.03 * pp.total_s if noisy else TOL)
        assert abs(pp.time_s["attack"] + pp.time_s["mixed"] - pp.total_s) <= 1e-9
        assert pp.time_s["defense"] == 0.0


# --------------------------------------------------------------------------------------------- SC3 (b)
@pytest.mark.parametrize("name", list(STOP_SCENES))
def test_sc3_pareja_parada_no_transita(name):
    key = ("stop", name)
    expected = STOP_SCENES[name][3]
    for seed in range(5):
        rep = pair_positioning(chain(key, 2.0, seed))
        for team in TEAMS:
            pp = rep.teams[team]
            assert len(pp.transitions) == 0, (seed, team, pp.transitions)
            assert pp.time_s[expected] / pp.total_s >= 0.98, (seed, team, pp.time_s)
            assert abs(pp.total_s - 250 * DT) <= 1e-9


# --------------------------------------------------------------------------------------------- SC4 (c)
def gap_track(raw: PlayerTrack, k0: int, n: int) -> SmoothedTrack:
    """`smooth_tracks` del crudo con P1 y P3 a NaN en `[k0, k0 + n)`."""
    pos = {pid: xy.copy() for pid, xy in raw.positions.items()}
    for pid in ("P1", "P3"):
        pos[pid][k0 : k0 + n] = np.nan
    return smooth_tracks(dataclasses.replace(raw, positions=pos), CALIB)


def check_sum(pp, n):
    assert abs(sum(pp.time_s.values()) + pp.no_data_s - pp.total_s) <= 1e-9
    assert abs(pp.total_s - n * DT) <= 1e-9
    assert abs(pp.data_s - sum(pp.time_s.values())) <= 1e-9


@pytest.mark.parametrize("scene", ["ataque", "mixto_a"])
def test_sc4_hueco_de_1s_en_estado_estable_no_crea_transicion(scene):
    key = ("stop", scene)
    sm = gap_track(raw_chain(key, 2.0, 0), 100, 25)
    rep = pair_positioning(sm)
    for team in TEAMS:
        pp = rep.teams[team]
        assert pp.no_data_frames == 25
        assert abs(pp.no_data_s - 1.0) <= 1e-9
        assert pp.transitions == ()
        assert abs(pp.time_s[STOP_SCENES[scene][3]] - 9.0) <= 1e-9
        check_sum(pp, 250)


@pytest.mark.parametrize("seed", SEEDS)
def test_sc4_hueco_en_la_espera_de_ataque_no_cambia_la_historia(seed):
    key = ("A", 2.5)
    raw = raw_of(key, seed)
    base = pair_positioning(smooth_tracks(raw, CALIB))
    gap = pair_positioning(gap_track(raw, 228, 25))
    n = len(raw.times)
    for team in TEAMS:
        b, g = base.teams[team], gap.teams[team]
        assert g.no_data_frames == 25
        check_sum(g, n)
        assert [(t.from_state, t.to_state) for t in g.transitions] == [(t.from_state, t.to_state) for t in b.transitions]
        for tg, tb in zip(g.transitions, b.transitions, strict=True):
            assert abs(tg.t_s - tb.t_s) <= TOL
        for s in ("mixed", "defense"):
            assert abs(g.time_s[s] - b.time_s[s]) <= TOL, (team, s)
        assert abs(g.time_s["attack"] - (b.time_s["attack"] - 1.0)) <= TOL


# --------------------------------------------------------------------------------------------- SC5 (a mano)
Y_OF = {"A": 8.0, "B": 4.5, "C": 1.5}  # net, transition, defense (T1: y = distancia a la red invertida)
ZONE_OF_LABEL = {"A": "net", "B": "transition", "C": "defense"}


def hand(spec, positions2=None, times=None) -> SmoothedTrack:
    """SmoothedTrack a mano para T1: `spec` = [(etiqueta, n)]; 'A' net, 'B' transition, 'C' defense, '-' = P2 sin
    tramo (hueco). P1 siempre presente; P3/P4 sin tramos."""
    ys = []
    seg2 = []
    k = 0
    for lab, n in spec:
        if lab == "-":
            ys += [np.nan] * n
        else:
            ys += [Y_OF[lab]] * n
            seg2.append((k, k + n - 1))
        k += n
    n_tot = k
    # P1 sigue la etiqueta; durante un hueco de P2 se queda en la zona de la etiqueta anterior (da igual: sin dato)
    y1 = np.array([Y_OF[lab] if lab != "-" else Y_OF["A"] for lab, n in spec for _ in range(n)])
    p1 = np.c_[np.full(n_tot, 3.0), y1]
    p2 = np.c_[np.full(n_tot, 7.0), np.array(ys)]
    nan = np.full((n_tot, 2), np.nan)
    pos = {"P1": p1, "P2": p2, "P3": nan.copy(), "P4": nan.copy()}
    seg = {"P1": [(0, n_tot - 1)], "P2": seg2, "P3": [], "P4": []}
    if positions2 is not None:
        pos["P2"] = positions2
    return SmoothedTrack(
        times=np.arange(n_tot) / FPS if times is None else np.asarray(times, float),
        frames=np.arange(n_tot),
        positions=pos,
        interpolated={pid: np.zeros(n_tot, dtype=bool) for pid in PLAYER_IDS},
        segments=seg,
        noise_px={pid: 1.0 for pid in PLAYER_IDS},
    )


A, B, C = "attack", "mixed", "defense"  # estados esperados de las etiquetas 'A', 'B', 'C' (misma zona en los dos)
LAB = {"A": A, "B": B, "C": C}


def t1(sm, dwell=MIN_DWELL_S):
    return pair_positioning(sm, dwell).teams["T1"]


def test_sc5_i_excursion_corta_entre_dos_tramos_iguales_se_absorbe():
    pp = t1(hand([("A", 25), ("B", 12), ("A", 25)]))
    assert pp.transitions == ()
    assert abs(pp.time_s[A] - 62 * DT) <= 1e-9 and pp.time_s[B] == 0.0


def test_sc5_ii_excursion_de_0_52_s_cuenta():
    pp = t1(hand([("A", 25), ("B", 13), ("A", 25)]))
    assert [(t.from_state, t.to_state, t.frame) for t in pp.transitions] == [(A, B, 25), (B, A, 38)]
    assert abs(pp.transitions[0].t_s - 25 * DT) <= 1e-12


def test_sc5_iii_corto_seguido_de_otro_confirmado_es_una_transicion_directa():
    pp = t1(hand([("A", 25), ("B", 5), ("C", 25)]))
    assert [(t.from_state, t.to_state, t.frame) for t in pp.transitions] == [(A, C, 30)]
    assert abs(pp.time_s[A] - 30 * DT) <= 1e-9 and pp.time_s[B] == 0.0


def test_sc5_iv_el_tramo_corto_inicial_suma_al_primer_confirmado():
    pp = t1(hand([("B", 5), ("A", 25)]))
    assert pp.transitions == ()
    assert abs(pp.time_s[A] - 30 * DT) <= 1e-9


def test_sc5_v_todo_corto_conserva_el_estado_crudo_sin_transiciones():
    sm = hand([("A", 5), ("B", 5)])
    pp = t1(sm)
    assert pp.transitions == ()
    assert abs(pp.time_s[A] - 5 * DT) <= 1e-9 and abs(pp.time_s[B] - 5 * DT) <= 1e-9
    assert pair_states(sm, ("P1", "P2")) == [A] * 5 + [B] * 5


def test_sc5_vi_hueco_entre_dos_tramos_cortos_los_encadena():
    pp = t1(hand([("A", 25), ("B", 8), ("-", 25), ("B", 8), ("A", 25)]))
    assert [(t.from_state, t.to_state, t.frame) for t in pp.transitions] == [(A, B, 25), (B, A, 66)]
    assert pp.no_data_frames == 25
    assert abs(pp.time_s[B] - 16 * DT) <= 1e-9
    assert abs(pp.time_s[A] - 50 * DT) <= 1e-9


def test_sc5_vii_hueco_entre_dos_tramos_iguales_no_crea_transicion():
    pp = t1(hand([("A", 25), ("-", 25), ("A", 25)]))
    assert pp.transitions == ()
    assert pp.no_data_frames == 25 and abs(pp.time_s[A] - 50 * DT) <= 1e-9


def test_sc5_viii_hueco_entre_dos_estados_distintos_cambia_en_el_primer_fotograma_posterior():
    pp = t1(hand([("A", 25), ("-", 25), ("B", 25)]))
    assert [(t.from_state, t.to_state, t.frame) for t in pp.transitions] == [(A, B, 50)]
    assert pp.no_data_frames == 25


def test_sc5_ix_permanencia_cero_y_borde_exacto():
    sm = hand([("A", 25), ("B", 3), ("A", 25)])
    assert [(t.from_state, t.to_state) for t in t1(sm, 0.0).transitions] == [(A, B), (B, A)]
    assert pair_states(sm, ("P1", "P2"), 0.0) == [A] * 25 + [B] * 3 + [A] * 25
    borde = hand([("A", 25), ("B", 5), ("A", 25)])  # 5 fotogramas = 0,2 s: confirmado (tolerancia de coma flotante)
    assert [(t.from_state, t.to_state) for t in t1(borde, 0.2).transitions] == [(A, B), (B, A)]
    assert t1(borde, 0.2 + 0.04).transitions == ()


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_sc5_x_permanencia_invalida_es_valueerror(bad):
    sm = hand([("A", 25)])
    with pytest.raises(ValueError):
        pair_positioning(sm, bad)
    with pytest.raises(ValueError):
        pair_states(sm, ("P1", "P2"), bad)


def test_sc5_xi_tabla_de_la_regla_en_los_dos_ordenes():
    for za, ya in Y_OF.items():
        for zb, yb in Y_OF.items():
            for pa, pb, ya_, yb_ in (("P1", "P2", ya, yb), ("P2", "P1", yb, ya)):
                pos = {
                    "P1": np.array([[3.0, ya_ if pa == "P1" else yb_]]),
                    "P2": np.array([[7.0, yb_ if pa == "P1" else ya_]]),
                }
                sm = hand([("A", 1)])
                sm = dataclasses.replace(sm, positions={**sm.positions, **pos}, segments={**sm.segments, "P2": [(0, 0)]})
                exp = rule(ZONE_OF_LABEL[za], ZONE_OF_LABEL[zb])
                assert pair_states(sm, ("P1", "P2")) == [exp], (za, zb)
                assert pair_states(sm, ("P2", "P1")) == [exp], (zb, za)


def test_sc5_xii_jugador_ausente_o_sin_tramos_es_todo_sin_dato():
    sm = hand([("A", 20)])
    del sm.positions["P2"], sm.segments["P2"], sm.interpolated["P2"]
    rep = pair_positioning(sm)
    for team in TEAMS:  # T1 sin P2 y T2 sin tramos (P3 y P4 vacíos)
        pp = rep.teams[team]
        assert pp.no_data_frames == 20 and pp.data_s == 0.0 and pp.transitions == ()
        assert all(v == 0.0 for v in pp.time_s.values())
        assert all(v is None for v in pp.pct.values())
        assert abs(pp.no_data_s - 20 * DT) <= 1e-9 and abs(pp.total_s - 20 * DT) <= 1e-9
    assert json.loads(json.dumps(rep.to_dict())) == rep.to_dict()


def test_sc5_xiii_tiempo_real_con_jitter():
    rng = np.random.default_rng(3)
    n = 120
    t = np.arange(n) / FPS + rng.uniform(-0.0005, 0.0005, n)
    sm = hand([("A", 40), ("-", 20), ("C", 60)], times=t)
    pp = t1(sm)
    assert abs(pp.total_s - (t[-1] - t[0] + float(np.median(np.diff(t))))) <= 1e-9
    assert abs(sum(pp.time_s.values()) + pp.no_data_s - pp.total_s) <= 1e-9
    assert pp.no_data_frames == 20


def test_sc5_xiii_permanencia_en_segundos_no_en_fotogramas():
    # a 5 fps, 3 fotogramas = 0,6 s (confirmado con 0,5 s); a 25 fps esos mismos 3 serían 0,12 s (corto)
    n = 15
    sm = hand([("A", 6), ("B", 3), ("A", 6)], times=np.arange(n) / 5.0)
    assert [(t.from_state, t.to_state) for t in t1(sm).transitions] == [(A, B), (B, A)]


def test_sc5_xiv_un_solo_fotograma_no_falla():
    pp = t1(hand([("A", 1)]))
    assert pp.total_s == 0.0 and pp.data_s == 0.0 and pp.transitions == ()
    assert all(v == 0.0 for v in pp.time_s.values()) and all(v is None for v in pp.pct.values())


def test_sc5_xv_nan_dentro_de_un_tramo_y_tramo_fuera_de_rango_son_valueerror():
    sm = hand([("A", 20)])
    bad = sm.positions["P2"].copy()
    bad[7] = np.nan
    with pytest.raises(ValueError):
        pair_positioning(dataclasses.replace(sm, positions={**sm.positions, "P2": bad}))
    for seg in [(0, 20), (-1, 5), (5, 25)]:
        with pytest.raises(ValueError):
            pair_positioning(dataclasses.replace(sm, segments={**sm.segments, "P2": [seg]}))


def test_sc5_to_dict_con_none_serializa_y_pct_suma_cien():
    rep = pair_positioning(hand([("A", 25), ("C", 25)]))
    d = rep.to_dict()
    assert d["teams"]["T2"]["pct"] == {"attack": None, "mixed": None, "defense": None}
    assert json.loads(json.dumps(d)) == d
    assert abs(sum(rep.teams["T1"].pct.values()) - 100.0) <= 1e-9


# --------------------------------------------------------------------------------------------- SC6 (d)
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


def test_sc6_rally_sin_ruido_coincide_con_la_verdad():
    key = ("rally",)
    truth = SCENES[key]()
    ref = pair_positioning(hand_truth(truth))
    rep = pair_positioning(chain(key, 0.0, 0))
    for team in TEAMS:
        g, r = rep.teams[team], ref.teams[team]
        assert g.no_data_frames == 0 and r.no_data_frames == 0
        for s in STATES:
            assert abs(g.time_s[s] - r.time_s[s]) <= TOL, (team, s)
        assert [(t.from_state, t.to_state) for t in g.transitions] == [(t.from_state, t.to_state) for t in r.transitions]
        for tg, tr in zip(g.transitions, r.transitions, strict=True):
            assert abs(tg.t_s - tr.t_s) <= TOL
    # La verdad de T1 tiene un tramo crudo de defensa de 0,28 s (< 0,5 s): la histéresis lo absorbe en el mixto
    # vigente (tiempo por estado = estado confirmado) y no hay transición. T2 tiene tres transiciones.
    t1_runs = runs_of(truth_states(truth, "T1"))
    assert [(s, round(n * DT, 6)) for s, _, n in t1_runs] == [("mixed", 4.32), ("defense", 0.28), ("mixed", 1.4)]
    assert rep.teams["T1"].transitions == ()
    assert abs(rep.teams["T1"].time_s["mixed"] - 6.0) <= TOL and rep.teams["T1"].time_s["defense"] == 0.0
    assert [(t.from_state, t.to_state) for t in rep.teams["T2"].transitions] == [
        ("mixed", "defense"), ("defense", "mixed"), ("mixed", "defense")]


# --------------------------------------------------------------------------------------------- SC7 (d)
def _scalars_only(x):
    if isinstance(x, dict):
        return all(isinstance(k, str) and _scalars_only(v) for k, v in x.items())
    if isinstance(x, list):
        return all(_scalars_only(v) for v in x)
    return x is None or type(x) in (float, int, str)


def test_sc7_determinista_y_serializable():
    sm = chain(("A", 2.5), 2.0, 0)
    a, b = pair_positioning(sm), pair_positioning(sm)
    da, db = a.to_dict(), b.to_dict()
    ja = json.dumps(da, sort_keys=True)
    assert ja == json.dumps(db, sort_keys=True)
    assert json.loads(ja) == da
    assert _scalars_only(da)
    assert isinstance(a, PositioningReport)
    assert da["min_dwell_s"] == 0.5 and list(da["teams"]) == ["T1", "T2"]
    for team in TEAMS:
        td = da["teams"][team]
        assert tuple(td["time_s"]) == STATES and tuple(td["pct"]) == STATES
        assert abs(sum(td["pct"].values()) - 100.0) <= 1e-9
        assert set(td["transitions"][0]) == {"t_s", "frame", "from_state", "to_state"}
    assert da["teams"]["T1"]["players"] == ["P1", "P2"]
