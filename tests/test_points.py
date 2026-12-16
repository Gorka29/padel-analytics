"""Detección de puntos por reglas (T-022): SC1–SC7 del diseño.

SC1, SC1w, SC2, SC5, SC6 y SC7 usan los partidos sintéticos de `padel.sim` (`tests/rally_scenarios.py`; verdad de
cada punto: inicio = saque, fin = `t_end`, causa y ganador del evento `end`); SC3 y SC4 son flujos hechos a mano a
25 fps con el ganador esperado calculado a mano.
"""

from __future__ import annotations

import dataclasses
import json
import random

import numpy as np
import pytest
from rally_scenarios import SIDES_SIM, build_match, degrade, evaluate, evaluate_points

from padel.analytics.points import (
    PointRules,
    _replay,
    _segment_items,
    detect_points,
    points_to_dict,
)
from padel.analytics.rallies import RallyRules, _clean_presence, _hit_validator, segment_rallies
from padel.tracking.ball import BallEvent

FPS = 25.0
NAN2 = (float("nan"), float("nan"))
NEAR, FAR = 3.0, 15.0
T1_NEAR = [(0.0, "T1")]


# --------------------------------------------------------------------------- flujos a mano


def ev(kind: str, t: float, y: float | None = None, x: float = 5.0) -> BallEvent:
    return BallEvent(frame_idx=round(t * FPS), t=t, kind=kind, uv=NAN2,
                     court_xy=None if y is None else (x, y))


def flow(events, seen=((0.9, 12.0),), duration=12.0, sides=T1_NEAR, rules=None, rally_rules=None):
    """Segmenta y detecta puntos de un flujo a 25 fps; pelota vista en los intervalos `seen` (s)."""
    t = np.arange(round(duration * FPS)) / FPS
    s = np.zeros(len(t), bool)
    for a, b in seen:
        s |= (t >= a - 1e-9) & (t <= b + 1e-9)
    segs = segment_rallies(events, t, s, rally_rules)
    return detect_points(segs, events, t, s, sides, rules, rally_rules)


def one(events, **kw):
    pts = flow(events, **kw)
    assert len(pts) == 1, pts
    return pts[0]


def check(p, rule, cause, loser, winner, evidence, end=None):
    assert (p.rule, p.cause, p.loser_half, p.winner, p.evidence) == (rule, cause, loser, winner, evidence), p
    if end is not None:
        assert p.end == pytest.approx(end, abs=1e-9), p


# Saque de la pareja de la mitad cercana en t = 1,0 (golpe a y = 3); el receptor ocupa la mitad lejana.
HIT = ev("hit", 1.0, NEAR)
# Un golpe de z = 1 m desde T = 1,0: 1.er bote a 1,5 s y 2.º a 1,5 + Δ, Δ = e·(T₁ + 2z/(g·T₁)) = 0,680 s
B1 = 1.5
B2 = B1 + 0.75 * (0.5 + 2 * 1.0 / (9.81 * 0.5))


# --------------------------------------------------------------------------- SC3: una prueba por fila de la tabla


def test_sc3_net_bounce():
    p = one([HIT, ev("bounce", 2.0, 9.9)], seen=((0.9, 3.0),))
    check(p, "net_bounce", "net", "near", "T2", "observed", end=2.0 - 0.43)


def test_sc3_net_bounce_lejos_de_la_red_es_inconsistente():
    p = one([HIT, ev("bounce", 2.0, 5.0)], seen=((0.9, 3.0),))
    check(p, "inconsistent", "unknown", None, "unknown", "none", end=2.0)


def test_sc3_pared_directa():
    p = one([HIT, ev("wall", 2.0, 19.9)], seen=((0.9, 3.0),))
    check(p, "wall_before_bounce", "direct_wall", "near", "T2", "observed", end=2.0)


def test_sc3_red_tras_pared():
    p = one([HIT, ev("wall", 1.8, 19.9), ev("bounce", 2.6, 10.1)], seen=((0.9, 3.5),))
    check(p, "net_after_wall", "net", "far", "T1", "inferred", end=2.6 - 0.43)


def test_sc3_primer_bote_perdido_tras_pared():
    p = one([HIT, ev("wall", 1.9, 19.9), ev("bounce", 2.5, FAR), ev("bounce", 2.9, FAR)], seen=((0.9, 4.0),))
    check(p, "first_bounce_lost_wall", "double_bounce", "far", "T1", "extrapolated", end=2.5)


def test_sc3_doble_bote_normal():
    p = one([HIT, ev("bounce", B1, FAR), ev("bounce", B2, FAR)], seen=((0.9, 3.5),))
    check(p, "second_bounce", "double_bounce", "far", "T1", "observed", end=B2)


def test_sc3_primer_bote_perdido():
    # prev = 2,2 − 0,3/0,75 = 1,8 > T + 0,25: el primer bote visto es el 2.º
    p = one([HIT, ev("bounce", 2.2, FAR), ev("bounce", 2.5, FAR)], seen=((0.9, 4.0),))
    check(p, "first_bounce_lost", "double_bounce", "far", "T1", "extrapolated", end=2.2)


def test_sc3_segundo_bote_perdido():
    # Δ = 1,5 s ⇒ ẑ = 3,9 m > 3,5 m: faltaba un bote entre los dos vistos; t₂ = t₁ + Δ/(1+e)
    p = one([HIT, ev("bounce", 1.5, FAR), ev("bounce", 3.0, FAR)], seen=((0.9, 4.5),))
    check(p, "second_bounce_lost", "double_bounce", "far", "T1", "extrapolated", end=1.5 + 1.5 / 1.75)


def test_sc3_fuera():
    p = one([HIT], seen=((0.9, 2.0),))
    check(p, "out_after_hit", "out", "near", "T2", "inferred", end=1.0 + 0.8)


def test_sc3_perdida_por_no_hit_long():
    p = one([HIT], seen=((0.9, 8.0),))  # sin eventos y con pelota vista siempre: cierra a los 5 s
    check(p, "lost_ball", "unknown", None, "unknown", "none", end=1.0 + 0.8)


def test_sc3_perdida_por_poca_pelota_tras_el_golpe():
    rr = RallyRules(open_min_seen=0.2)  # golpe válido con 0,2 s de pelota tras él: < out_min_seen_s
    p = one([HIT], seen=((0.9, 1.2),), rally_rules=rr)
    check(p, "lost_ball", "unknown", None, "unknown", "none", end=1.0 + 0.8)


def test_sc3_un_solo_bote_del_receptor_es_ambiguo():  # SC4 (viii)
    p = one([HIT, ev("bounce", 2.0, FAR)], seen=((0.9, 2.5),))
    check(p, "single_receiver_bounce", "unknown", None, "unknown", "inferred", end=2.0)


def test_sc3_cola_inconsistente():
    p = one([HIT, ev("wall", 2.0, 0.1)], seen=((0.9, 3.0),))  # pared en la mitad del que golpea sin bote previo
    check(p, "inconsistent_tail", "unknown", None, "unknown", "none")
    assert p.end == pytest.approx(1.8, abs=1e-9)  # `segment.end` de T-026 (golpe + 0,8 s)


def test_sc3_mitad_desconocida():
    h = ev("hit", 1.0, None)
    p = one([h], seen=((0.9, 2.0),))
    check(p, "unknown_side", "unknown", None, "unknown", "none")


# --------------------------------------------------------------------------- SC4: límites


def test_sc4_i_pelota_de_pista_vecina_no_cuenta():
    evs = [HIT, ev("bounce", B1, FAR), ev("bounce", 1.9, FAR, x=11.5), ev("bounce", B2, FAR)]
    check(one(evs, seen=((0.9, 3.5),)), "second_bounce", "double_bounce", "far", "T1", "observed", end=B2)
    sin_filtro = one(evs, seen=((0.9, 3.5),), rules=PointRules(court_margin_m=5.0))
    assert sin_filtro.end == pytest.approx(1.9, abs=1e-9)  # sin el filtro el bote vecino cuenta como el 2.º


def test_sc4_ii_reflejo_invierte_el_ganador():
    # una pared falsa del receptor antes del 1.er bote: límite conocido (la verdad: doble bote, gana T1)
    evs = [HIT, ev("wall", 1.2, 19.9), ev("bounce", B1, FAR), ev("bounce", B2, FAR)]
    check(one(evs, seen=((0.9, 3.5),)), "wall_before_bounce", "direct_wall", "near", "T2", "observed", end=1.2)


def test_sc4_iii_red_sin_botes_visibles_da_fuera_y_el_mismo_ganador():
    red = one([HIT, ev("bounce", 2.0, 9.9)], seen=((0.9, 3.0),))
    fuera = one([HIT], seen=((0.9, 2.0),))
    assert (red.cause, fuera.cause) == ("net", "out")
    assert red.winner == fuera.winner == "T2"


def test_sc4_iv_golpe_de_jugador_fuera_de_pista_cuenta_para_su_mitad():
    h = ev("hit", 1.0, NEAR, x=11.0)
    p = one([h, ev("bounce", B1, FAR), ev("bounce", B2, FAR)], seen=((0.9, 3.5),))
    check(p, "second_bounce", "double_bounce", "far", "T1", "observed", end=B2)


def test_sc4_v_cambio_de_lado_entre_dos_puntos():
    rally = [ev("hit", 1.0, NEAR), ev("bounce", B1, FAR), ev("bounce", B2, FAR)]
    rally2 = [ev("hit", 14.0, NEAR), ev("bounce", 14.0 + 0.5, FAR), ev("bounce", 14.0 + B2 - 1.0, FAR)]
    pts = flow(rally + rally2, seen=((0.9, 3.5), (13.9, 16.5)), duration=22.0, sides=[(0.0, "T1"), (10.0, "T2")])
    assert [p.winner for p in pts] == ["T1", "T2"]  # pierde la mitad lejana: gana la que ocupa la cercana
    assert [p.loser_half for p in pts] == ["far", "far"]


@pytest.mark.parametrize("sides", [[], [(5.0, "T1")]])
def test_sc4_v_sin_entrada_en_vigor_el_ganador_es_desconocido(sides):
    p = one([HIT, ev("bounce", B1, FAR), ev("bounce", B2, FAR)], seen=((0.9, 3.5),), sides=sides)
    assert (p.winner, p.loser_half, p.rule) == ("unknown", "far", "second_bounce")


def test_sc4_vii_golpe_del_receptor_perdido_tras_su_pared():
    # la pelota sale a la pared lejana, vuelve a la mitad cercana sin que se vea el golpe del receptor y da en la
    # pared cercana: fin en esa pared, pierde la mitad del receptor (lejana), la evidencia baja a «inferida»
    evs = [HIT, ev("wall", 1.8, 19.9), ev("wall", 2.4, 0.1)]
    p = one(evs, seen=((0.9, 3.5),))
    check(p, "wall_before_bounce", "direct_wall", "far", "T1", "inferred", end=2.4)


def test_sc4_vii_max_relabels_cero_no_reetiqueta():
    evs = [HIT, ev("wall", 1.8, 19.9), ev("wall", 2.4, 0.1)]
    p = one(evs, seen=((0.9, 3.5),), rules=PointRules(max_relabels=0))
    check(p, "wall_before_bounce", "direct_wall", "near", "T2", "observed", end=1.8)


# --------------------------------------------------------------------------- SC8 (T-267): último golpe del punto


def test_sc8_ultimo_golpe_detectado():
    p = one([HIT, ev("bounce", B1, FAR), ev("bounce", B2, FAR)], seen=((0.9, 3.5),))
    assert (p.last_hit_t, p.last_hit_half) == (1.0, "near")
    d = p.to_dict()
    assert (d["last_hit_t"], d["last_hit_half"]) == (1.0, "near")
    assert d["rule"] == "second_bounce" and d["winner"] == "T1"  # el resto no cambia


def test_sc8_ultimo_golpe_tras_golpe_del_receptor():
    evs = [HIT, ev("bounce", 1.5, FAR), ev("hit", 2.0, FAR), ev("bounce", 2.4, NEAR), ev("bounce", 3.1, NEAR)]
    p = one(evs, seen=((0.9, 4.5),))
    assert (p.last_hit_t, p.last_hit_half) == (2.0, "far")
    assert (p.cause, p.loser_half) == ("double_bounce", "near")


def test_sc8_golpe_inferido_por_cambio_de_mitad_no_tiene_instante():
    evs = [HIT, ev("bounce", 1.5, FAR), ev("bounce", 2.0, NEAR), ev("bounce", 2.7, NEAR)]
    p = one(evs, seen=((0.9, 4.0),))
    assert (p.cause, p.loser_half) == ("double_bounce", "near")
    assert (p.last_hit_t, p.last_hit_half) == (None, "far")
    assert p.to_dict()["last_hit_t"] is None


def test_sc8_golpe_reetiquetado_tras_pared_no_tiene_instante():
    p = one([HIT, ev("wall", 1.8, 19.9), ev("wall", 2.4, 0.1)], seen=((0.9, 3.5),))
    assert (p.last_hit_t, p.last_hit_half) == (None, "far")


def test_sc8_mitad_desconocida():
    p = one([ev("hit", 1.0, None)], seen=((0.9, 2.0),))
    assert (p.last_hit_t, p.last_hit_half) == (1.0, None)  # golpe detectado, sin mitad


# --------------------------------------------------------------------------- SC5: validación y determinismo


def test_sc5_validacion_de_entrada():
    t = np.arange(50) / FPS
    s = np.ones(50, bool)
    segs = segment_rallies([HIT], t, s)
    with pytest.raises(ValueError):
        detect_points(segs, [HIT], t[::-1], s, T1_NEAR)
    bad = t.copy()
    bad[3] = float("nan")
    with pytest.raises(ValueError):
        detect_points(segs, [HIT], bad, s, T1_NEAR)
    with pytest.raises(ValueError):
        detect_points(segs, [HIT], t, s[:-1], T1_NEAR)
    with pytest.raises(ValueError):
        detect_points(segs, [ev("hit", float("nan"), NEAR)], t, s, T1_NEAR)
    with pytest.raises(ValueError):
        detect_points(segs, [HIT], t, s, [(0.0, "T3")])
    with pytest.raises(ValueError):
        detect_points(segs, [HIT], t, s, [(5.0, "T1"), (1.0, "T2")])
    with pytest.raises(ValueError):
        detect_points(segs, [HIT], t, s, [(float("nan"), "T1")])


# --------------------------------------------------------------------------- partidos de padel.sim


def _sum(rows: list[dict], key: str) -> int:
    return sum(r[key] for r in rows)


def _run(mt, evs, kept=None, rules=None):
    segs = segment_rallies(evs, mt.t, mt.seen)
    pts = detect_points(segs, evs, mt.t, mt.seen, SIDES_SIM, rules)
    return segs, pts, evaluate_points(mt, pts, kept)


def test_partidos_sinteticos_sc1_sc2_sc5_sc7():
    """Los partidos 0–9 se generan una sola vez (~2 s de CPU): SC1, SC1w, SC2a–f, SC5 y SC7 salen de ellos."""
    matches = [build_match(m) for m in range(10)]
    degraded = {rep: [degrade(mt, rep) for mt in matches] for rep in range(5)}
    _sc1(matches)
    _sc2(matches, degraded)
    _sc5(matches, degraded)
    _sc7(matches, degraded)


def _sc1(matches):
    rows = [_run(mt, mt.events)[2] for mt in matches]
    assert _sum(rows, "n") == 100
    assert _sum(rows, "ok") >= 95  # inicio y fin a ±0,5 s
    assert _sum(rows, "n_segments") == 100
    assert _sum(rows, "split") == 0
    assert _sum(rows, "merged") == 0
    assert _sum(rows, "cause_ok") >= 90
    assert _sum(rows, "winner_ok") >= 90
    assert _sum(rows, "winner_wrong") == 0  # SC1w


def _sc2(matches, degraded):
    glob, sub_end, win, wrong, c_glob, c_sub = [], [], [], [], [], []
    for rep in range(5):
        rows, ctrl = [], []
        for mt, (evs, kept) in zip(matches, degraded[rep], strict=True):
            segs, _, res = _run(mt, evs, kept)
            rows.append(res)
            ctrl.append(evaluate(mt, segs, kept))
        glob.append(100 * _sum(rows, "ok") / _sum(rows, "n"))  # SC2a
        sub_end.append(100 * _sum(rows, "out_ok_end") / _sum(rows, "out_n"))  # SC2b
        win.append(100 * _sum(rows, "winner_ok") / _sum(rows, "n"))  # SC2c
        wrong.append(100 * _sum(rows, "winner_wrong") / _sum(rows, "n"))  # SC2d
        assert 97 <= _sum(rows, "n_segments") <= 103, (rep, _sum(rows, "n_segments"))  # SC2e
        c_glob.append(100 * _sum(ctrl, "ok") / _sum(ctrl, "n"))
        c_sub.append(100 * _sum(ctrl, "out_ok") / _sum(ctrl, "out_n"))
    # SC2f control: con el fin de T-026 (`segment.end`) la reconstrucción es lo que hace pasar SC2a y SC2b
    assert float(np.mean(c_glob)) < 90.0 and float(np.mean(c_sub)) < 60.0, (c_glob, c_sub)
    assert float(np.mean(glob)) >= 90.0, glob
    assert float(np.mean(sub_end)) >= 60.0, sub_end
    assert float(np.mean(win)) >= 80.0, win
    assert float(np.mean(wrong)) <= 5.0, wrong


def _sc5(matches, degraded):
    mt = matches[0]
    for evs in (mt.events, degraded[0][0][0]):
        segs = segment_rallies(evs, mt.t, mt.seen)
        pts = detect_points(segs, evs, mt.t, mt.seen, SIDES_SIM)
        doc = points_to_dict(pts, PointRules())
        assert json.loads(json.dumps(doc)) == doc
        assert doc == points_to_dict(detect_points(segs, evs, mt.t, mt.seen, SIDES_SIM), PointRules())
        shuffled = list(evs)
        random.Random(7).shuffle(shuffled)
        # el orden de entrada de eventos con el mismo `t` es el desempate: sólo se baraja si no hay empates
        if len({e.t for e in shuffled}) == len(shuffled):
            assert detect_points(segs, shuffled, mt.t, mt.seen, SIDES_SIM) == pts
        assert doc["rules"]["restitution"] == 0.75 and doc["rules"]["max_relabels"] == 3
        assert all(set(p) == {"start", "end", "closed_at", "cause", "loser_half", "winner", "rule", "evidence",
                              "last_hit_t", "last_hit_half"}
                   for p in doc["points"])


def _sc7(matches, degraded):
    """Reproducción: la máquina de mitades de `points.py` da el mismo estado que T-026 en cada segmento."""
    rr = RallyRules()
    for mt, (evs, _) in zip(matches, degraded[0], strict=True):
        segs = segment_rallies(evs, mt.t, mt.seen)
        clean = _clean_presence(mt.t, mt.seen, rr.min_seen_run_s)
        valid = _hit_validator(mt.t, clean, rr)
        sorted_evs = sorted(((float(e.t), i, e) for i, e in enumerate(evs)), key=lambda x: (x[0], x[1]))
        times = np.array([x[0] for x in sorted_evs])
        for seg in segs:
            items = _segment_items(sorted_evs, times, seg, valid, 0.5)
            st = _replay(items, rr).state
            assert st.n_inferred == seg.n_inferred_hits
            assert st.evidence == seg.end_evidence
            if seg.n_inferred_hits == 0:
                assert st.T == max(it.t for it in items if it.kind == "hit")


@pytest.mark.parametrize("fps", [30.0, 50.0])
def test_sc6_otros_fps(fps):
    rows = []
    for m in range(3):
        mt = build_match(m, fps=fps)
        rows.append(_run(mt, mt.events)[2])
    assert _sum(rows, "n") == 30
    assert _sum(rows, "ok") == 30
    assert _sum(rows, "cause_ok") == 30
    assert _sum(rows, "winner_ok") == 30


def test_sc5_los_eventos_other_y_la_verdad_no_se_leen():
    """Los eventos `other` se ignoran y quitar el campo `player` del golpe no cambia nada."""
    mt = build_match(0)
    sin_player = [dataclasses.replace(e, player=None) for e in mt.events]
    base = _run(mt, mt.events)[1]
    assert _run(mt, sin_player)[1] == base
    extra = list(mt.events) + [ev("other", 3.0, 5.0)]
    assert _run(mt, extra)[1] == base
