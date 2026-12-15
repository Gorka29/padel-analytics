"""T-021: golpes por jugador, velocidad horizontal media estimada y zonas de impacto (`padel.analytics.shots`).

Casos a mano (SC5, SC8, SC9, SC10) y escenarios contra `padel.sim` (SC1-SC4, SC6, SC7, SC10b) con rallies
completos de T-020 (verdad exacta). La lógica se mide separada del detector de pelota.
"""

from __future__ import annotations

import functools
import json
import math

import numpy as np
import pytest
from shot_scenarios import (
    assign_accuracy,
    cell_accuracy,
    noisy_bounces,
    noisy_track,
    rally,
    shift_hits,
    speed_errors,
    truth_events,
    truth_track,
)

from padel.analytics.shots import SPEED_KIND, shot_stats
from padel.tracking.ball import BallEvent
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS, partner_of

FPS = 25.0
N = 251  # 10 s a 25 fps
SEEDS = range(100)

DEFAULT_POS = {"P1": (2.0, 3.0), "P2": (8.0, 3.0), "P3": (2.0, 17.0), "P4": (8.0, 17.0)}


def track(overrides=None, n=N, segments=None) -> SmoothedTrack:
    """Jugadores quietos (o con la trayectoria dada: pid -> (n, 2)) a 25 fps."""
    pos = {}
    for pid in PLAYER_IDS:
        v = (overrides or {}).get(pid, DEFAULT_POS[pid])
        pos[pid] = np.array(v, float) if np.ndim(v) == 2 else np.tile(np.array(v, float), (n, 1))
    segs = segments or {pid: [(0, n - 1)] for pid in PLAYER_IDS}
    return SmoothedTrack(
        times=np.arange(n) / FPS, frames=np.arange(n), positions=pos,
        interpolated={p: np.zeros(n, bool) for p in PLAYER_IDS}, segments=segs, noise_px={p: 0.0 for p in PLAYER_IDS},
    )


def ev(t, kind="hit", xy=None, player=None):
    return BallEvent(frame_idx=round(t * FPS), t=t, kind=kind, uv=(math.nan, math.nan), court_xy=xy, player=player)


def one_hit(xy, overrides=None, **kw):
    r = shot_stats([ev(1.0, "hit", xy)], track(overrides), **kw)
    return r.shots[0], r


# ---------------------------------------------------------------- SC5: velocidad exacta


def test_sc5_velocidad_exacta_y_casos_sin_dato():
    events = [
        ev(1.0, "hit", (2.0, 3.0)), ev(1.5, "bounce", (8.0, 11.0)),            # P1 -> bote: 10 m en 0,5 s
        ev(2.0, "hit", (2.0, 17.0)), ev(2.6, "hit", (8.0, 3.0)),               # P3 -> P2 (volea)
        ev(3.0, "other", (5.0, 5.0)),                                            # barrera tras el golpe de P2
        ev(4.0, "hit", (2.0, 3.0)), ev(4.4, "bounce", None),                    # bote sin posición
        ev(5.0, "hit", (2.0, 3.0)), ev(5.5, "hit", (5.0, 8.0)),                 # siguiente golpe sin asignar
        ev(6.0, "hit", (2.0, 3.0)), ev(6.05, "bounce", (5.0, 5.0)),             # dt < min_dt_s
        ev(7.0, "hit", (2.0, 3.0)),                                              # sin siguiente
    ]
    rep = shot_stats(events, track())
    s = rep.shots
    assert [x.t for x in s] == [1.0, 2.0, 2.6, 4.0, 5.0, 5.5, 6.0, 7.0]
    assert s[0].player == "P1" and s[0].next_kind == "bounce"
    assert s[0].speed_ms == pytest.approx(20.0, abs=1e-9)
    assert s[0].speed_kmh == pytest.approx(72.0, abs=1e-9)
    assert s[0].dt_s == pytest.approx(0.5, abs=1e-9)
    assert (s[1].player, s[2].player) == ("P3", "P2") and s[1].next_kind == "hit"
    assert s[1].speed_ms == pytest.approx(math.hypot(6.0, 14.0) / 0.6, abs=1e-9)
    assert s[1].speed_kmh == pytest.approx(s[1].speed_ms * 3.6, abs=1e-9)
    assert s[1].dt_s == pytest.approx(0.6, abs=1e-9)
    assert s[2].next_kind == "other"
    for k in (2, 3, 4, 5, 6, 7):  # barrera, sin posición, sin asignar, sin asignar, dt corto, último
        assert s[k].speed_ms is None and s[k].speed_kmh is None and s[k].dt_s is None, k
    assert s[3].next_kind == "bounce" and s[6].next_kind == "bounce" and s[7].next_kind is None
    assert s[5].player is None and rep.n_unassigned == 1 and rep.n_hits == 8
    p = rep.players
    assert p["P1"].n_shots == 5 and p["P1"].n_with_speed == 1
    assert p["P1"].mean_speed_ms == pytest.approx(20.0) and p["P1"].max_speed_kmh == pytest.approx(72.0)
    assert p["P2"].n_with_speed == 0 and p["P2"].mean_speed_ms is None and p["P2"].max_speed_ms is None


def test_sc5_min_dt_configurable():
    events = [ev(6.0, "hit", (2.0, 3.0)), ev(6.05, "bounce", (5.0, 3.0))]
    assert shot_stats(events, track()).shots[0].speed_ms is None
    s = shot_stats(events, track(), min_dt_s=0.0).shots[0]
    assert s.speed_ms == pytest.approx(3.0 / 0.05)


def test_sc5_media_y_maximo_por_jugador():
    events = [ev(1.0, "hit", (2.0, 3.0)), ev(2.0, "bounce", (2.0, 13.0)),    # 10 m/s
              ev(3.0, "hit", (2.0, 3.0)), ev(4.0, "bounce", (2.0, 9.0))]     # 6 m/s
    p = shot_stats(events, track()).players["P1"]
    assert p.mean_speed_ms == pytest.approx(8.0) and p.max_speed_ms == pytest.approx(10.0)
    assert p.mean_speed_kmh == pytest.approx(28.8) and p.max_speed_kmh == pytest.approx(36.0)


# ---------------------------------------------------------------- SC8: casos límite de asignación y celda


def test_sc8_i_sin_candidato_queda_sin_asignar():
    s, rep = one_hit((5.0, 5.0), {"P1": (7.5, 5.0), "P2": (2.5, 5.0)})
    assert s.player is None and s.cell is None and s.player_xy is None and s.speed_ms is None
    assert rep.n_unassigned == 1 and rep.n_hits == 1
    assert all(p.n_shots == 0 for p in rep.players.values())


def test_sc8_ii_guarda_de_mitad():
    over = {"P1": np.full((N, 2), np.nan), "P2": (5.0, 7.0), "P3": (5.0, 10.5)}
    seg = {"P1": [], "P2": [(0, N - 1)], "P3": [(0, N - 1)], "P4": [(0, N - 1)]}
    rep = shot_stats([ev(1.0, "hit", (5.0, 9.5))], track(over, segments=seg))
    assert rep.shots[0].player is None and rep.n_unassigned == 1  # sin la guarda iría al rival (1,0 m)


def test_sc8_iii_el_rival_mas_cerca_no_se_lleva_el_golpe():
    s, _ = one_hit((5.0, 9.5), {"P1": (5.0, 8.5), "P2": (5.0, 6.0), "P3": (5.0, 10.2)})
    assert s.player == "P1" and s.distance_m == pytest.approx(1.0)


def test_sc8_iv_jugador_fuera_de_pista_es_candidato():
    s, _ = one_hit((-0.5, 5.0), {"P1": (-0.8, 5.0)})
    assert s.player == "P1" and s.cell == ("near", "transition", "left")


@pytest.mark.parametrize("xy,cell", [
    ((5.0, 6.0), ("near", "net", "right")),       # x = 5 -> right; |y-10| = 4 -> net
    ((2.0, 3.0), ("near", "transition", "left")),  # |y-10| = 7 -> transition
    ((2.0, 2.9), ("near", "defense", "left")),
    ((2.0, 10.0), ("far", "net", "left")),         # y = 10 -> far
    ((4.999, 15.0), ("far", "transition", "left")),
    ((9.0, 18.0), ("far", "defense", "right")),
])
def test_sc8_v_bordes_de_celda(xy, cell):
    s, rep = one_hit(xy, {"P1": xy, "P2": (9.5, 1.0), "P3": (9.5, 19.0), "P4": (0.5, 19.0)})
    assert s.cell == cell
    c = cell
    owner = rep.players[s.player].cells
    assert owner[c[0]][c[1]][c[2]] == 1


def test_sc8_vi_radio_exacto_y_configurable():
    over = {"P1": (5.0, 7.0)}
    s, _ = one_hit((5.0, 5.0), over)
    assert s.player == "P1" and s.distance_m == pytest.approx(2.0, abs=1e-12)
    s, rep = one_hit((5.0, 5.0), over, radius_m=1.0)
    assert s.player is None and rep.radius_m == 1.0


def test_sc8_vii_nunca_lee_el_player_del_evento():
    rep = shot_stats([ev(1.0, "hit", (2.0, 3.0), player="P4")], track())
    assert rep.shots[0].player == "P1"


def test_sc8_empate_gana_el_primero_de_player_ids():
    s, _ = one_hit((5.0, 3.0), {"P1": (4.0, 3.0), "P2": (6.0, 3.0)})
    assert s.player == "P1"


def test_golpe_sin_posicion_no_se_asigna():
    for xy in (None, (math.nan, 3.0)):
        rep = shot_stats([ev(1.0, "hit", xy)], track())
        assert rep.shots[0].player is None and rep.shots[0].event_xy is None and rep.n_unassigned == 1


# ---------------------------------------------------------------- SC9: posición en el tiempo y validación


def _moving():
    n = N
    p1 = np.stack([np.linspace(1.0, 6.0, n), np.full(n, 3.0)], axis=1)  # 0,5/s... x = 1 + 0,5 t
    p1[51:60] = np.nan
    p1[:5] = np.nan
    p1[201:] = np.nan
    seg = {"P1": [(5, 50), (60, 200)], "P2": [(0, N - 1)], "P3": [(0, N - 1)], "P4": [(0, N - 1)]}
    return track({"P1": p1}, segments=seg), p1


def test_sc9_interpolacion_lineal_y_huecos():
    sm, p1 = _moving()
    t = 1.02  # entre los fotogramas 25 y 26
    expect = 0.5 * (p1[25] + p1[26])
    rep = shot_stats([ev(t, "hit", (float(expect[0]), 3.0))], sm)
    assert rep.shots[0].player == "P1"
    assert rep.shots[0].player_xy == pytest.approx(tuple(expect), abs=1e-9)
    # en un fotograma exacto
    rep = shot_stats([ev(25 / FPS, "hit", (float(p1[25, 0]), 3.0))], sm)
    assert rep.shots[0].player_xy == pytest.approx(tuple(p1[25]), abs=1e-9)
    # hueco entre tramos (fotogramas 50-51 y 51-60), antes del primero, tras el último
    for t in (2.02, 2.1, 55 / FPS, 0.04, 0.12 - 1e-9, 8.04, 9.0):
        rep = shot_stats([ev(t, "hit", (3.0, 3.0))], sm)
        assert rep.shots[0].player is None, t


def test_sc9_nan_en_fotograma_usado_es_error():
    sm, _ = _moving()
    sm.positions["P1"][30] = np.nan
    for t in (30 / FPS, 1.22, 1.18):
        with pytest.raises(ValueError):
            shot_stats([ev(t, "hit", (3.0, 3.0))], sm)


def test_sc9_validacion():
    ok = [ev(1.0, "hit", (2.0, 3.0))]
    with pytest.raises(ValueError):
        shot_stats([ev(2.0, "hit", (2.0, 3.0)), ev(1.0, "bounce", (1.0, 1.0))], track())
    with pytest.raises(ValueError):
        shot_stats([ev(math.nan, "hit", (2.0, 3.0))], track())
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            shot_stats(ok, track(), radius_m=bad)
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            shot_stats(ok, track(), min_dt_s=bad)
    sm = track()
    bad = SmoothedTrack(times=np.array([0.0, 0.04, 0.04]), frames=np.arange(3),
                        positions={p: sm.positions[p][:3] for p in PLAYER_IDS},
                        interpolated={p: np.zeros(3, bool) for p in PLAYER_IDS},
                        segments={p: [(0, 2)] for p in PLAYER_IDS}, noise_px={p: 0.0 for p in PLAYER_IDS})
    with pytest.raises(ValueError):
        shot_stats(ok, bad)
    assert shot_stats(ok, track(), radius_m=2.0, min_dt_s=0.0).n_hits == 1  # 0 es válido
    assert shot_stats([], track()).n_hits == 0


def test_sc9_instantes_iguales_el_orden_de_entrada_decide():
    events = [ev(1.0, "hit", (2.0, 3.0)), ev(1.0, "bounce", (2.0, 8.0))]
    assert shot_stats(events, track(), min_dt_s=0.0).shots[0].speed_ms is None  # dt = 0 -> sin velocidad


# ---------------------------------------------------------------- SC10: salida determinista y serializable


def _plain(o):
    if isinstance(o, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in o.items())
    if isinstance(o, list):
        return all(_plain(v) for v in o)
    return o is None or type(o) in (str, float, int, bool)


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


def test_sc10_salida_serializable_y_declarada():
    rep = shot_stats(truth_events(rally(3)), truth_track(rally(3)))
    d = rep.to_dict()
    assert json.loads(json.dumps(d)) == d and _plain(d)
    assert d["speed_kind"] == SPEED_KIND == "velocidad horizontal media estimada"
    assert list(d["players"]) == list(PLAYER_IDS)
    assert not any(w in k.lower() for k in _keys(d) for w in ("3d", "exit", "salida"))
    for p in d["players"].values():
        assert [len(p["cells"][s][z]) for s in p["cells"] for z in p["cells"][s]] == [2] * 6
        assert list(p["cells"]) == ["near", "far"]
    # sin golpes: las 4 claves y ceros
    d0 = shot_stats([], track()).to_dict()
    assert list(d0["players"]) == list(PLAYER_IDS) and d0["players"]["P1"]["mean_speed_ms"] is None


def test_sc10_determinista_con_ruido():
    def run():
        r = rally(5)
        return json.dumps(shot_stats(shift_hits(truth_events(r), r), noisy_track(5)).to_dict(), sort_keys=True)

    assert run() == run()


# ---------------------------------------------------------------- escenarios contra padel.sim


@functools.cache
def _sc1(swap: bool = False):
    ok = tot = 0
    for seed in SEEDS:
        r = rally(seed)
        tt = truth_track(r)
        if swap:
            pos = dict(tt.positions)
            pos["P1"], pos["P2"] = pos["P2"], pos["P1"]
            tt = SmoothedTrack(tt.times, tt.frames, pos, tt.interpolated, tt.segments, tt.noise_px)
        a, n = assign_accuracy(shot_stats(truth_events(r), tt), r)
        ok, tot = ok + a, tot + n
    return ok, tot


def test_sc1_asignacion_sin_ruido():
    ok, tot = _sc1()
    assert tot == 751
    assert ok / tot >= 0.99, (ok, tot)


def test_sc1c_control_identidades_intercambiadas():
    ok, tot = _sc1(True)
    assert ok / tot < 0.60, (ok, tot)


@functools.cache
def _sc2():
    ok = tot = unassigned = shots = 0
    for seed in SEEDS:
        r = rally(seed)
        rep = shot_stats(shift_hits(truth_events(r), r), noisy_track(seed))
        a, n = assign_accuracy(rep, r)
        ok, tot = ok + a, tot + n
        unassigned += rep.n_unassigned
        assert rep.n_hits - rep.n_unassigned == sum(p.n_shots for p in rep.players.values())
        shots += sum(p.n_shots for p in rep.players.values())
    return ok, tot, unassigned, shots


def test_sc2_asignacion_con_ruido_y_desplazamiento():
    ok, tot, unassigned, shots = _sc2()
    assert ok / tot >= 0.95, (ok, tot)
    assert shots == tot - unassigned


def _stats(errs):
    a = np.array(errs)
    return float(np.median(a)), float(np.percentile(a, 90))


@functools.cache
def _sc3():
    errs = []
    for seed in SEEDS:
        r = rally(seed)
        errs += speed_errors(shot_stats(truth_events(r), truth_track(r)), r)
    return errs


def test_sc3_velocidad_sin_ruido():
    errs = _sc3()
    assert len(errs) == 722
    assert _stats(errs)[0] <= 0.10


@functools.cache
def _sc4(control: bool = False):
    errs = []
    for seed in SEEDS:
        r = rally(seed)
        if control:  # sin ruido, origen = compañero del que golpea (verdad)
            rep = shot_stats(truth_events(r), truth_track(r))
            errs += speed_errors(rep, r, origin=lambda h, r=r: r.players_xy[partner_of(h.player)][round(h.t * r.fps)])
        else:
            rep = shot_stats(noisy_bounces(truth_events(r), seed), noisy_track(seed))
            errs += speed_errors(rep, r)
    return errs


def test_sc4_velocidad_con_ruido():
    med, p90 = _stats(_sc4())
    assert med <= 0.15 and p90 <= 0.35, (med, p90)


def test_sc4c_control_el_oraculo_distingue():
    med, p90 = _stats(_sc4(True))
    assert med > 0.10 and p90 > 0.35, (med, p90)


@functools.cache
def _sc6(control: bool = False):
    ok = both = tot = 0
    for seed in SEEDS:
        r = rally(seed)
        rep = shot_stats(truth_events(r), noisy_track(seed))
        o, b, n = cell_accuracy(rep, r, who=(lambda h: partner_of(h.player)) if control else None)
        ok, both, tot = ok + o, both + b, tot + n
    return ok, both, tot


def test_sc6_celda_con_ruido():
    ok, both, tot = _sc6()
    assert tot == 751
    assert ok / tot >= 0.95, (ok, tot)
    assert both <= ok  # dato: celda y jugador correctos


def test_sc6c_control_celda_del_companero():
    ok, _, tot = _sc6(True)
    assert ok / tot < 0.50, (ok, tot)


def test_sc7_suma_de_celdas_por_jugador():
    for seed in SEEDS:
        r = rally(seed)
        rep = shot_stats(truth_events(r), noisy_track(seed))
        for p in rep.players.values():
            assert sum(n for s in p.cells.values() for z in s.values() for n in z.values()) == p.n_shots
            assert [len(z) for s in p.cells.values() for z in s.values()] == [2] * 6
            assert list(p.cells) == ["near", "far"] and all(len(s) == 3 for s in p.cells.values())
        assert sum(p.n_shots for p in rep.players.values()) + rep.n_unassigned == rep.n_hits


def test_sc10b_fps_30():
    ok = tot = 0
    errs = []
    for seed in range(20):
        r = rally(seed, 30.0)
        rep = shot_stats(truth_events(r), truth_track(r))
        a, n = assign_accuracy(rep, r)
        ok, tot = ok + a, tot + n
        errs += speed_errors(rep, r)
    assert ok / tot >= 0.99, (ok, tot)
    assert _stats(errs)[0] <= 0.10
