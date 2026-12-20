"""T-277: colocación de golpes (`padel.analytics.placement`).

SC5 a mano (cada fila de la definición); SC1-SC4 y SC6 contra `padel.sim` con un oráculo independiente
(`placement_scenarios`) que aplica la definición a la verdad con el jugador verdadero.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math

import numpy as np
import pytest
from placement_scenarios import degrade_indexed, match_truth, place_eval_c, rally_truth
from report_scenarios import match_sm
from shot_scenarios import noisy_bounces, noisy_track, rally, truth_events, truth_track

from padel.analytics.placement import (
    DIRECTIONS,
    NO_PLACEMENT_REASONS,
    PlacementReport,
    shot_placement,
)
from padel.analytics.shots import shot_stats
from padel.court import ZONES
from padel.tracking.ball import BallEvent
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS

FPS = 25.0
N = 251
SEEDS = range(100)
DEFAULT_POS = {"P1": (2.0, 3.0), "P2": (8.0, 3.0), "P3": (2.0, 17.0), "P4": (8.0, 17.0)}


def track(n=N) -> SmoothedTrack:
    pos = {pid: np.tile(np.array(DEFAULT_POS[pid], float), (n, 1)) for pid in PLAYER_IDS}
    return SmoothedTrack(
        times=np.arange(n) / FPS, frames=np.arange(n), positions=pos,
        interpolated={p: np.zeros(n, bool) for p in PLAYER_IDS}, segments={p: [(0, n - 1)] for p in PLAYER_IDS},
        noise_px={p: 0.0 for p in PLAYER_IDS},
    )


def ev(t, kind="hit", xy=None, **kw):
    return BallEvent(frame_idx=round(t * FPS), t=t, kind=kind, uv=(math.nan, math.nan), court_xy=xy, **kw)


def place(events):
    return shot_placement(events, shot_stats(events, track()))


def first(events):
    return place(events).records[0]


P1_HIT = (2.0, 3.0)
P3_HIT = (2.0, 17.0)


# ---------------------------------------------------------------- SC4: coherencia (se usa también en SC1-SC3)


def check_report(rep: PlacementReport, shots) -> None:
    assert rep.reasons == NO_PLACEMENT_REASONS
    assert rep.n_hits == len(rep.records) == shots.n_hits
    assert rep.n_unassigned == shots.n_unassigned == sum(r.player is None for r in rep.records)
    assert tuple(rep.players) == PLAYER_IDS
    assert sum(p.n_shots for p in rep.players.values()) + rep.n_unassigned == rep.n_hits
    for pid, p in rep.players.items():
        assert p.n_shots == shots.players[pid].n_shots
        n_cells = sum(n for zz in p.cells.values() for n in zz.values())
        assert tuple(p.cells) == ZONES and all(tuple(zz) == ("left", "right") for zz in p.cells.values())
        assert tuple(p.directions) == DIRECTIONS
        assert tuple(p.no_placement) == NO_PLACEMENT_REASONS
        assert n_cells == sum(p.directions.values()) == p.n_placed
        assert p.n_placed + sum(p.no_placement.values()) == p.n_shots
    for r in rep.records:
        if r.player is None:
            assert (r.player_xy, r.bounce_t, r.bounce_xy, r.bounce_half, r.cell, r.direction, r.reason) == (None,) * 7
        else:
            assert (r.cell is None) != (r.reason is None)
            assert all(v is not None for v in (r.bounce_t, r.bounce_xy, r.bounce_half, r.direction)) == (
                r.cell is not None)
            assert r.reason is None or r.reason in NO_PLACEMENT_REASONS


def check_all(reps, n):
    assert len(reps) == n
    for rep, shots in reps:
        check_report(rep, shots)


# ---------------------------------------------------------------- SC1: sin ruido


def _run(events, sm):
    shots = shot_stats(events, sm)
    return shot_placement(events, shots), shots


@functools.cache
def _sc1(mode: str = ""):
    """mode: "" normal, "swap" P1<->P2 en la pista, "mirror" x de cada bote reflejada. Devuelve
    (colocaciones verdaderas, correctas con jugador+celda+dirección, celdas correctas, de más, [(rep, shots)])."""
    tp = ok = cell_ok = extra = 0
    reps = []
    for seed in SEEDS:
        r = rally(seed)
        sm = truth_track(r)
        events = truth_events(r)
        if mode == "swap":
            pos = dict(sm.positions)
            pos["P1"], pos["P2"] = pos["P2"], pos["P1"]
            sm = SmoothedTrack(sm.times, sm.frames, pos, sm.interpolated, sm.segments, sm.noise_px)
        if mode == "mirror":
            events = [dataclasses.replace(e, court_xy=(10.0 - e.court_xy[0], e.court_xy[1]))
                      if e.kind == "bounce" else e for e in events]
        rep, shots = _run(events, sm)
        reps.append((rep, shots))
        truth = rally_truth(r)
        assert len(truth) == len(rep.records)
        for rec, (pl, cell, direction, _reason) in zip(rep.records, truth, strict=True):
            if cell is None:
                extra += rec.cell is not None
                continue
            tp += 1
            if rec.cell is not None and tuple(rec.cell) == cell:
                cell_ok += 1
                ok += rec.player == pl and rec.direction == direction
    return tp, ok, cell_ok, extra, reps


def test_sc1_sin_ruido():
    tp, ok, _cell_ok, extra, reps = _sc1()
    check_all(reps, 100)  # SC4
    assert tp == 547, tp  # recuento del oráculo (la sonda del TL dio 547)
    assert ok / tp >= 0.99, (ok, tp)
    assert extra == 0


def test_sc1c_control_identidades_intercambiadas():
    tp, ok, _, _, _ = _sc1("swap")
    assert ok / tp < 0.60, (ok, tp)


def test_sc1m_control_lateral_reflejado():
    tp, _, cell_ok, _, _ = _sc1("mirror")
    assert cell_ok / tp < 0.10, (cell_ok, tp)


# ---------------------------------------------------------------- SC2: ruido de botes y de jugadores


@functools.cache
def _sc2():
    tp = ok = 0
    reps = []
    for seed in SEEDS:
        r = rally(seed)
        rep, shots = _run(noisy_bounces(truth_events(r), seed), noisy_track(seed))
        reps.append((rep, shots))
        for rec, (_pl, cell, _d, _reason) in zip(rep.records, rally_truth(r), strict=True):
            if cell is None:
                continue
            tp += 1
            ok += rec.cell is not None and tuple(rec.cell) == cell
    return tp, ok, reps


def test_sc2_ruido():
    tp, ok, reps = _sc2()
    check_all(reps, 100)  # SC4
    assert ok / tp >= 0.90, (ok, tp)


# ---------------------------------------------------------------- SC3: eventos degradados (T-026 b)


@functools.cache
def _sc3():
    """Por rep: (emitidas, correctas, conservados con verdad, cubiertos), sumado en los 10 partidos."""
    per_rep = []
    reps = []
    for rp in range(5):
        tot = np.zeros(4, int)
        for m in range(10):
            mt, sm = match_sm(m)
            events, src = degrade_indexed(mt, rp)
            rep, shots = _run(events, sm)
            reps.append((rep, shots))
            tot += np.array(place_eval_c(mt, rep, events, src))
        per_rep.append(tuple(int(v) for v in tot))
    return per_rep, reps


def test_sc3_eventos_degradados():
    per_rep, reps = _sc3()
    check_all(reps, 50)  # SC4
    prec = [c / e for e, c, _, _ in per_rep]
    cov = [cv / cons for _, _, cons, cv in per_rep]
    assert sum(prec) / 5 >= 0.90, (prec, per_rep)
    assert sum(cov) / 5 >= 0.70, (cov, per_rep)


def test_match_truth_cubre_golpes():
    mt, _ = match_sm(0)
    tr = match_truth(mt)
    assert len(tr) == sum(e.kind == "hit" for e in mt.events)
    assert any(v[1] is not None for v in tr.values())


# ---------------------------------------------------------------- SC4: suma exacta en todos los informes
# SC4 se comprueba con `check_report` dentro de test_sc1_sin_ruido, test_sc2_ruido y test_sc3_eventos_degradados.


# ---------------------------------------------------------------- SC5: filas de la definición


def test_sc5_volea_golpe_asignado_y_sin_asignar():
    rec = place([ev(1.0, "hit", P1_HIT), ev(1.5, "hit", P3_HIT)]).records
    assert (rec[0].player, rec[0].reason, rec[0].cell) == ("P1", "volley", None)
    assert rec[1].reason == "no_bounce"
    rec = place([ev(1.0, "hit", P1_HIT), ev(1.5, "hit", (5.0, 9.5))]).records  # el segundo no se asigna
    assert rec[0].reason == "volley"
    assert rec[1].player is None


def test_sc5_pared_directa_con_y_sin_posicion():
    r = first([ev(1.0, "hit", P1_HIT), ev(1.4, "wall", (0.0, 15.0)), ev(1.6, "bounce", (3.0, 15.0))])
    assert (r.reason, r.cell, r.bounce_xy) == ("direct_wall", None, None)
    r = first([ev(1.0, "hit", P1_HIT), ev(1.4, "wall", None), ev(1.6, "bounce", (3.0, 15.0))])
    assert r.reason == "direct_wall"


def test_sc5_red_primer_bote_en_la_mitad_propia():
    r = first([ev(1.0, "hit", P1_HIT), ev(1.4, "bounce", (3.0, 6.0)), ev(1.8, "bounce", (3.0, 15.0))])
    assert (r.reason, r.cell, r.direction) == ("net", None, None)


def test_sc5_otro_contacto_es_barrera():
    r = first([ev(1.0, "hit", P1_HIT), ev(1.4, "other", None), ev(1.6, "bounce", (3.0, 15.0))])
    assert (r.reason, r.cell) == ("other_contact", None)


def test_sc5_sin_bote():
    assert first([ev(1.0, "hit", P1_HIT)]).reason == "no_bounce"
    assert first([ev(1.0, "hit", P1_HIT), ev(1.4, "bounce", None)]).reason == "no_bounce"


def test_sc5_bote_sin_posicion_se_salta_y_el_siguiente_se_toma():
    for bad in (None, (math.nan, 15.0), (3.0, math.inf), "x"):
        r = first([ev(1.0, "hit", P1_HIT), ev(1.3, "bounce", bad), ev(1.5, "bounce", (3.0, 15.0))])
        assert r.cell == ("transition", "left")
        assert r.bounce_xy == (3.0, 15.0) and r.bounce_t == 1.5 and r.bounce_half == "far"
        assert r.player_xy == P1_HIT and r.direction == "parallel"


@pytest.mark.parametrize("hit,pid,bx,cell_lat,direction", [
    (P1_HIT, "P1", 5.0, "right", "cross"),
    (P1_HIT, "P1", 4.999, "left", "parallel"),
    ((8.0, 3.0), "P2", 5.0, "right", "parallel"),
    ((8.0, 3.0), "P2", 4.999, "left", "cross"),
])
def test_sc5_borde_lateral_x_igual_a_5(hit, pid, bx, cell_lat, direction):
    r = first([ev(1.0, "hit", hit), ev(1.5, "bounce", (bx, 15.0))])
    assert r.player == pid
    assert (r.cell[1], r.direction) == (cell_lat, direction)


@pytest.mark.parametrize("hit,by,zone", [
    (P1_HIT, 14.0, "net"), (P1_HIT, 14.01, "transition"), (P1_HIT, 17.0, "transition"), (P1_HIT, 17.01, "defense"),
    (P3_HIT, 6.0, "net"), (P3_HIT, 5.99, "transition"), (P3_HIT, 3.0, "transition"), (P3_HIT, 2.99, "defense"),
])
def test_sc5_bordes_de_zona(hit, by, zone):
    r = first([ev(1.0, "hit", hit), ev(1.5, "bounce", (3.0, by))])
    assert r.cell[0] == zone


def test_sc5_golpe_en_la_mitad_lejana():
    r = first([ev(1.0, "hit", P3_HIT), ev(1.5, "bounce", (7.0, 4.0))])
    assert (r.player, r.cell, r.direction, r.bounce_half) == ("P3", ("transition", "right"), "cross", "near")


def test_sc5_golpe_sin_asignar_no_entra_en_ningun_jugador():
    rep = place([ev(1.0, "hit", (5.0, 9.5)), ev(1.5, "bounce", (3.0, 15.0))])
    assert rep.n_hits == 1 and rep.n_unassigned == 1
    rec = rep.records[0]
    assert rec.player is None and rec.cell is None and rec.reason is None and rec.bounce_xy is None
    assert all(p.n_shots == 0 and p.n_placed == 0 for p in rep.players.values())


def test_sc5_instantes_iguales_decide_el_orden_de_entrada():
    r = first([ev(1.0, "hit", P1_HIT), ev(1.0, "bounce", (3.0, 15.0))])
    assert r.cell == ("transition", "left")
    rep = place([ev(1.0, "bounce", (3.0, 15.0)), ev(1.0, "hit", P1_HIT)])
    assert rep.records[0].reason == "no_bounce"


def test_sc5_no_lee_player_side_ni_wall():
    base = [ev(1.0, "hit", P1_HIT), ev(1.4, "bounce", (3.0, 15.0))]
    alt = [ev(1.0, "hit", P1_HIT, player="P4", side="far", wall="left"),
           ev(1.4, "bounce", (3.0, 15.0), player="P2", side="near", wall="right")]
    assert place(base).to_dict() == place(alt).to_dict()


def test_sc5_conteos_por_jugador():
    events = [ev(1.0, "hit", P1_HIT), ev(1.4, "bounce", (7.0, 15.0)),
              ev(2.0, "hit", P1_HIT), ev(2.4, "bounce", (3.0, 6.0)),
              ev(3.0, "hit", P1_HIT), ev(3.2, "hit", P3_HIT)]
    shots = shot_stats(events, track())
    rep = shot_placement(events, shots)
    p = rep.players["P1"]
    assert (p.n_shots, p.n_placed) == (3, 1)
    assert p.cells["transition"]["right"] == 1 and p.directions == {"cross": 1, "parallel": 0}
    assert p.no_placement == {"volley": 1, "direct_wall": 0, "net": 1, "other_contact": 0, "no_bounce": 0}
    assert rep.players["P3"].no_placement["no_bounce"] == 1 and rep.players["P2"].n_shots == 0
    check_report(rep, shots)


def test_sc5_shots_de_otros_eventos_falla_cerrado():
    events = [ev(1.0, "hit", P1_HIT), ev(1.4, "bounce", (3.0, 15.0))]
    sm = track()
    other_n = shot_stats(events + [ev(2.0, "hit", P1_HIT)], sm)
    with pytest.raises(ValueError):
        shot_placement(events, other_n)
    other_t = shot_stats([ev(1.04, "hit", P1_HIT), ev(1.4, "bounce", (3.0, 15.0))], sm)
    with pytest.raises(ValueError):
        shot_placement(events, other_t)


def test_sc5_eventos_desordenados_o_no_finitos():
    sm = track()
    good = [ev(1.0, "hit", P1_HIT), ev(1.4, "bounce", (3.0, 15.0))]
    shots = shot_stats(good, sm)
    with pytest.raises(ValueError):
        shot_placement(list(reversed(good)), shots)
    with pytest.raises(ValueError):
        shot_placement([ev(1.0, "hit", P1_HIT), ev(math.nan, "bounce", (3.0, 15.0))], shots)
    with pytest.raises(ValueError):
        shot_placement([ev(1.0, "hit", P1_HIT),
                        BallEvent(frame_idx=0, t=math.inf, kind="bounce", uv=(0.0, 0.0), court_xy=(3.0, 15.0))],
                       shots)


def test_sc5_sin_golpes():
    rep = place([ev(1.0, "bounce", (3.0, 15.0))])
    assert rep.n_hits == 0 and rep.records == ()
    assert all(p.n_shots == 0 for p in rep.players.values())


# ---------------------------------------------------------------- SC6: determinismo y JSON


def _dump(d):
    return json.dumps(d, allow_nan=False, sort_keys=True)


def test_sc6_determinista_y_serializable():
    r0 = rally(0)
    a = _run(noisy_bounces(truth_events(r0), 0), noisy_track(0))[0].to_dict()
    b = _run(noisy_bounces(truth_events(r0), 0), noisy_track(0))[0].to_dict()
    assert a == b
    assert json.loads(_dump(a)) == a
    mt, sm = match_sm(0)
    events, _ = degrade_indexed(mt, 0)
    c = _run(events, sm)[0].to_dict()
    assert c == _run(events, sm)[0].to_dict()
    assert json.loads(_dump(c)) == c
    assert c["reasons"] == list(NO_PLACEMENT_REASONS)
