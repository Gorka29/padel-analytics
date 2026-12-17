"""Winners y errores por jugador (T-267): SC1–SC7 del diseño.

SC4 y SC7 (módulo) usan `Point` y `ShotReport` construidos a mano; SC1, SC1w, SC2, SC2r y SC6 usan los partidos
sintéticos de `padel.sim` (`tests/rally_scenarios.py`): verdad de cada punto = (jugador del último golpe del rally,
winner si `cause == "double_bounce"`, error si no).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from rally_scenarios import SIDES_SIM, build_match, degrade, evaluate_attribution
from report_scenarios import match_sm, smoothed_of

from padel.analytics.points import Point, detect_points
from padel.analytics.rallies import segment_rallies
from padel.analytics.shots import ShotRecord, ShotReport, shot_stats
from padel.analytics.winners import KIND_OF_CAUSE, UNATTRIBUTED_REASONS, attribute_points
from padel.tracking.ball import BallEvent
from padel.tracking.smoothing import SmoothedTrack

# --------------------------------------------------------------------------- a mano


def pt(cause="double_bounce", loser="far", winner="T1", t=1.0, half="near", rule="second_bounce"):
    return Point(start=0.5, end=3.0, closed_at=4.0, cause=cause, loser_half=loser, winner=winner, rule=rule,
                 evidence="observed", last_hit_t=t, last_hit_half=half)


def rec(t, player):
    return ShotRecord(t=t, player=player, event_xy=None, player_xy=None, distance_m=None, cell=None, next_kind=None,
                      dt_s=None, speed_ms=None, speed_kmh=None)


def report(*recs):
    return ShotReport(speed_kind="x", radius_m=2.0, min_dt_s=0.1, lateral_split_x=5.0, n_hits=len(recs),
                      n_unassigned=sum(r.player is None for r in recs), shots=tuple(recs), players={})


def one_att(p, *recs):
    we = attribute_points([p], report(*recs))
    assert we.n_points == 1 and we.n_attributed + sum(we.unattributed.values()) == 1
    a = we.points[0]
    return a.player, a.kind, a.reason


def test_sc4_double_bounce_es_winner_del_golpeador():
    assert one_att(pt(), rec(1.0, "P1")) == ("P1", "winner", None)


@pytest.mark.parametrize("cause", ["net", "out", "direct_wall"])
def test_sc4_net_out_pared_son_error_del_golpeador(cause):
    # pierde la mitad cercana (la del golpeador): gana T2, el golpeador es de T1
    p = pt(cause=cause, loser="near", winner="T2", half="near")
    assert one_att(p, rec(1.0, "P2")) == ("P2", "error", None)


def test_sc4_tabla_de_causas_cerrada():
    assert KIND_OF_CAUSE == {"double_bounce": "winner", "net": "error", "out": "error", "direct_wall": "error"}
    assert set(UNATTRIBUTED_REASONS) == {"point_unknown", "last_hit_inferred", "hitter_half_mismatch",
                                         "last_hit_ambiguous", "last_hit_unassigned", "team_mismatch"}


def test_sc4_golpeador_de_la_mitad_lejana():
    # pierde la mitad cercana por doble bote: el golpeador es de la mitad lejana, pareja T2
    p = pt(loser="near", winner="T2", half="far")
    assert one_att(p, rec(1.0, "P3")) == ("P3", "winner", None)


@pytest.mark.parametrize("p", [
    pt(cause="unknown", loser=None, winner="unknown", rule="lost_ball"),
    pt(winner="unknown"),
    pt(loser=None),
])
def test_sc4_point_unknown(p):
    assert one_att(p, rec(1.0, "P1")) == (None, None, "point_unknown")


def test_sc4_ultimo_golpe_inferido_no_elige_companero():
    p = pt(t=None)
    assert one_att(p, rec(1.0, "P1"), rec(1.1, "P2")) == (None, None, "last_hit_inferred")


def test_sc4_hitter_half_mismatch_con_net_after_wall():
    # `net_after_wall`: pierde la mitad lejana (el receptor mandó a la red un golpe no detectado); el último golpe
    # detectado es de la mitad cercana, no de la del golpeador del error (lejana)
    p = pt(cause="net", loser="far", winner="T1", half="near", rule="net_after_wall")
    assert one_att(p, rec(1.0, "P1")) == (None, None, "hitter_half_mismatch")


def test_sc4_dos_golpes_en_el_mismo_instante_con_jugadores_distintos():
    assert one_att(pt(), rec(1.0, "P1"), rec(1.0, "P2")) == (None, None, "last_hit_ambiguous")


def test_sc4_dos_golpes_en_el_mismo_instante_del_mismo_jugador_no_son_ambiguos():
    assert one_att(pt(), rec(1.0, "P1"), rec(1.0, "P1")) == ("P1", "winner", None)


def test_sc4_golpe_sin_asignar():
    assert one_att(pt(), rec(1.0, None)) == (None, None, "last_hit_unassigned")


def test_sc4_team_mismatch_con_sides_al_reves():
    # T-022 con `sides` al revés daría winner T2 para el mismo punto; el golpeador es de T1
    assert one_att(pt(winner="T2"), rec(1.0, "P1")) == (None, None, "team_mismatch")
    # error: pierde la cercana; el golpeador (cercana) debe ser de la pareja que NO gana
    assert one_att(pt(cause="out", loser="near", winner="T1", half="near"), rec(1.0, "P1")) == \
        (None, None, "team_mismatch")


def test_sc4_golpe_que_no_esta_en_shots_falla_cerrado():
    with pytest.raises(ValueError, match="no está en `shots`"):
        attribute_points([pt(t=1.0)], report(rec(2.0, "P1")))


@pytest.mark.parametrize("p, recs, esperado", [
    # winner desconocido y sin último golpe: gana point_unknown (primera regla)
    (pt(winner="unknown", t=None), [], "point_unknown"),
    # mitad que pierde desconocida, golpe de mitad que no casa y fuera de shots: point_unknown, sin ValueError
    (pt(loser=None, half="far"), [], "point_unknown"),
    # sin último golpe y mitad que no casa: last_hit_inferred antes que hitter_half_mismatch
    (pt(t=None, half="far"), [rec(1.0, "P1")], "last_hit_inferred"),
    # mitad que no casa y golpe ausente de shots: hitter_half_mismatch, sin ValueError
    (pt(t=9.0, half="far"), [rec(1.0, "P1")], "hitter_half_mismatch"),
    # mitad que no casa con golpe simultáneo de P1 y None: hitter_half_mismatch antes que ambiguo
    (pt(half="far"), [rec(1.0, "P1"), rec(1.0, None)], "hitter_half_mismatch"),
    # golpes simultáneos de P1 y sin asignar: last_hit_ambiguous (no unassigned)
    (pt(), [rec(1.0, "P1"), rec(1.0, None)], "last_hit_ambiguous"),
    # ambiguo y además de la pareja que no toca (P1, P3): last_hit_ambiguous antes que team_mismatch
    (pt(winner="T2"), [rec(1.0, "P1"), rec(1.0, "P3")], "last_hit_ambiguous"),
    # sin asignar (no tiene pareja que comparar): last_hit_unassigned
    (pt(winner="T2"), [rec(1.0, None)], "last_hit_unassigned"),
])
def test_sc4_prioridad_entre_motivos(p, recs, esperado):
    assert one_att(p, *recs) == (None, None, esperado)


def test_sc4_totales_por_jugador_y_pareja():
    pts = [pt(t=1.0), pt(t=2.0), pt(cause="net", loser="near", winner="T2", t=3.0),
           pt(cause="out", loser="far", winner="T1", t=4.0, half="far"),
           pt(t=None), pt(t=6.0)]
    # el 4.º: pierde la lejana por «out»: el golpeador es de la lejana (P3) pero gana T1 -> error de T2 (esperado T2)
    recs = [rec(1.0, "P1"), rec(2.0, "P2"), rec(3.0, "P2"), rec(4.0, "P3"), rec(6.0, None)]
    we = attribute_points(pts, report(*recs))
    assert we.players == {"P1": {"winners": 1, "errors": 0}, "P2": {"winners": 1, "errors": 1},
                          "P3": {"winners": 0, "errors": 1}, "P4": {"winners": 0, "errors": 0}}
    assert we.teams == {"T1": {"winners": 2, "errors": 1}, "T2": {"winners": 0, "errors": 1}}
    assert (we.n_points, we.n_attributed) == (6, 4)
    assert we.unattributed["last_hit_inferred"] == 1 and we.unattributed["last_hit_unassigned"] == 1
    assert set(we.unattributed) == set(UNATTRIBUTED_REASONS)
    assert we.n_points == we.n_attributed + sum(we.unattributed.values())


# --------------------------------------------------------------------------- casos límite con eventos
# (pasan por `detect_points` + `shot_stats` + `attribute_points`, con un `SmoothedTrack` a mano)

FPS = 25.0
B1 = 1.5
B2 = B1 + 0.75 * (0.5 + 2 * 1.0 / (9.81 * 0.5))  # 2.º bote del golpe de z = 1 m (como en test_points)


def hev(kind, t, xy):
    return BallEvent(frame_idx=round(t * FPS), t=t, kind=kind, uv=(float("nan"), float("nan")), court_xy=xy)


def fixed_track(**xy):
    """`SmoothedTrack` con cada jugador quieto en `xy[pid]` durante 12 s."""
    n = int(12 * FPS)
    times = np.arange(n) / FPS
    pos = {pid: np.tile(np.asarray(p, dtype=float), (n, 1)) for pid, p in xy.items()}
    return SmoothedTrack(times=times, frames=np.arange(n), positions=pos,
                         interpolated={pid: np.zeros(n, bool) for pid in pos},
                         segments={pid: [(0, n - 1)] for pid in pos}, noise_px={pid: 1.0 for pid in pos})


def chain(events, sm):
    t = np.arange(int(12 * FPS)) / FPS
    seen = (t >= 0.9) & (t <= 3.5)
    segs = segment_rallies(events, t, seen)
    pts = detect_points(segs, events, t, seen, [(0.0, "T1")])
    assert len(pts) == 1
    return attribute_points(pts, shot_stats(events, sm)).points[0]


def test_sc4_pelota_de_pista_vecina_golpe_sin_jugador_cerca():
    # golpe a x = -3 m (pista vecina): último golpe, de la mitad cercana, sin jugador a <= 2 m
    sm = fixed_track(P1=(5.0, 3.0), P2=(8.0, 3.0), P3=(5.0, 15.0), P4=(8.0, 15.0))
    a = chain([hev("hit", 1.0, (-3.0, 3.0)), hev("bounce", B1, (5.0, 15.0)), hev("bounce", B2, (5.0, 15.0))], sm)
    assert (a.point.cause, a.point.last_hit_half) == ("double_bounce", "near")
    assert (a.player, a.kind, a.reason) == (None, None, "last_hit_unassigned")


def test_sc4_jugador_fuera_de_la_pista_se_atribuye_normal():
    # golpe a y = -1 m con P1 a y = -1,2 m (tras el fondo): se atribuye a P1
    sm = fixed_track(P1=(5.0, -1.2), P2=(8.0, 3.0), P3=(5.0, 15.0), P4=(8.0, 15.0))
    a = chain([hev("hit", 1.0, (5.0, -1.0)), hev("bounce", B1, (5.0, 15.0)), hev("bounce", B2, (5.0, 15.0))], sm)
    assert (a.point.cause, a.point.last_hit_half) == ("double_bounce", "near")
    assert (a.player, a.kind, a.reason) == ("P1", "winner", None)


# --------------------------------------------------------------------------- partidos sintéticos


def attribution(mt, sm, evs):
    segs = segment_rallies(evs, mt.t, mt.seen)
    pts = detect_points(segs, evs, mt.t, mt.seen, SIDES_SIM)
    return attribute_points(pts, shot_stats(evs, sm))


def _sum(rows, key):
    return sum(r[key] for r in rows)


def test_sc1_sc1w_eventos_de_la_verdad():
    """SC1 (a): acertados >= 95 de 100; SC1w: emitidas y no correctas (también en puntos sin rally único) <= 1."""
    rows = []
    for m in range(10):
        mt, sm = match_sm(m)
        rows.append(evaluate_attribution(mt, attribution(mt, sm, mt.events).points))
    assert _sum(rows, "n_rallies") == 100
    assert _sum(rows, "ok") >= 95
    assert _sum(rows, "emitted_wrong") <= 1


def test_sc2_sc2r_eventos_degradados():
    """SC2 (b), rep 0-4: precisión media >= 90 %, cobertura media >= 80 %; SC2r: motivos e identidad de recuentos."""
    data = [match_sm(m) for m in range(10)]
    prec, cov = [], []
    for rep in range(5):
        rows = []
        for mt, sm in data:
            evs, _kept = degrade(mt, rep)
            we = attribution(mt, sm, evs)
            rows.append(evaluate_attribution(mt, we.points))
            # SC2r
            assert set(we.unattributed) == set(UNATTRIBUTED_REASONS)
            assert we.n_points == we.n_attributed + sum(we.unattributed.values())
            for a in we.points:
                assert (a.reason is None) == (a.player is not None) == (a.kind is not None)
                if a.reason is not None:
                    assert a.reason in UNATTRIBUTED_REASONS
                else:
                    assert a.point.winner != "unknown" and a.kind in ("winner", "error")
        n_attr, n_pts = _sum(rows, "n_attributed"), _sum(rows, "n_points")
        prec.append(_sum(rows, "ok") / n_attr)
        cov.append(n_attr / n_pts)
    assert sum(prec) / 5 >= 0.90, prec
    assert sum(cov) / 5 >= 0.80, cov


@pytest.mark.parametrize("fps", [30.0, 30000 / 1001])
def test_sc6_otros_fps(fps):
    rows = []
    for m in range(10):
        mt = build_match(m, fps=fps)
        rows.append(evaluate_attribution(mt, attribution(mt, smoothed_of(mt), mt.events).points))
    assert _sum(rows, "n_rallies") == 100
    assert _sum(rows, "ok") >= 95


# --------------------------------------------------------------------------- SC7 (módulo): determinismo y JSON


def test_sc7_modulo_determinista_y_json():
    pts = [pt(t=1.0), pt(t=None), pt(winner="unknown")]
    sh = report(rec(1.0, "P1"))
    a, b = attribute_points(pts, sh).to_dict(), attribute_points(pts, sh).to_dict()
    assert a == b
    assert json.loads(json.dumps(a, allow_nan=False)) == a
    assert [r["reason"] for r in a["points"]] == [None, "last_hit_inferred", "point_unknown"]
    assert a["points"][0]["player"] == "P1" and a["points"][1]["player"] is None
    assert a["points"][0]["point"]["last_hit_t"] == 1.0
