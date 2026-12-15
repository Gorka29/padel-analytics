"""Segmentación de rallies por reglas de tiempo (T-026): SC1–SC7 del diseño.

SC1, SC1c, SC2, SC6 completo y SC7 usan partidos sintéticos de `padel.sim` (`tests/rally_scenarios.py`);
SC3, SC4 y SC5 flujos hechos a mano a 25 fps. La verdad (inicio = saque, fin = `t_end`) viene del simulador.
"""

from __future__ import annotations

import dataclasses
import json
import random

import numpy as np
import pytest
from rally_scenarios import build_match, degrade, evaluate

from padel.analytics.rallies import (
    RallyRules,
    ball_presence,
    rallies_to_dict,
    segment_rallies,
)
from padel.tracking.ball import BallEvent
from padel.types import BallDetection, FrameDetections

FPS = 25.0
DT = 1.0 / FPS
NAN2 = (float("nan"), float("nan"))
NEAR, FAR = 3.0, 15.0  # y de un punto en la mitad cercana / lejana


# --------------------------------------------------------------------------- ayudantes de flujos a mano


def ev(kind: str, t: float, y: float | None = None) -> BallEvent:
    return BallEvent(frame_idx=round(t * FPS), t=t, kind=kind, uv=NAN2,
                     court_xy=None if y is None else (5.0, y))


def timeline(duration: float, seen: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Flujo a 25 fps de `duration` s; pelota vista en cada intervalo [a, b] de `seen` (s)."""
    t = np.arange(round(duration * FPS)) / FPS
    s = np.zeros(len(t), bool)
    for a, b in seen:
        s |= (t >= a - 1e-9) & (t <= b + 1e-9)
    return t, s


def hits_every_s(t_last: float, first: float = 1.0) -> list[BallEvent]:
    """Golpes cada 1 s de `first` a `t_last`, alternando de mitad."""
    n = round(t_last - first) + 1
    return [ev("hit", first + i, NEAR if i % 2 == 0 else FAR) for i in range(n)]


def bound(closed_at: float, expected: float) -> None:
    """`closed_at` es el primer fotograma con t >= expected (a un epsilon de redondeo)."""
    assert -1e-9 <= closed_at - expected < DT


# --------------------------------------------------------------------------- partidos de padel.sim


def test_partidos_sinteticos_sc1_sc2_sc6():
    """Los partidos 0–9 se generan una sola vez (~3 s de CPU) y de ellos salen SC1, SC1c, SC2, SC2e y SC6.
    Un test único evita que cada worker de xdist los regenere por separado."""
    matches = [build_match(m) for m in range(10)]
    # `rep` → lista por partido de (eventos degradados, máscara de conservados)
    degraded = {rep: [degrade(mt, rep) for mt in matches] for rep in range(5)}
    _sc1(matches)
    _sc1c(matches)
    _sc2(matches, degraded)
    _sc2e(matches, degraded)
    _sc6(matches, degraded)


def _sum(rows: list[dict], key: str) -> int:
    return sum(r[key] for r in rows)


def _eval_rep(matches, degraded, rep: int, rules: RallyRules | None = None) -> list[dict]:
    return [evaluate(mt, segment_rallies(evs, mt.t, mt.seen, rules), kept)
            for mt, (evs, kept) in zip(matches, degraded[rep], strict=True)]


def _sc1(matches):
    """(a): eventos de la verdad y pelota de `simulate_rally` con drop 0,1."""
    rows = [evaluate(mt, segment_rallies(mt.events, mt.t, mt.seen)) for mt in matches]
    assert _sum(rows, "n") == 100
    assert _sum(rows, "ok") >= 95
    assert _sum(rows, "n_segments") == 100
    assert _sum(rows, "split") == 0
    assert _sum(rows, "merged") == 0


def _sc1c(matches):
    """Control: sin `court_xy` en botes y paredes no hay evidencia de fin y SC1 deja de pasar."""
    rows = []
    for mt in matches:
        evs = [e if e.kind == "hit" else dataclasses.replace(e, court_xy=None) for e in mt.events]
        rows.append(evaluate(mt, segment_rallies(evs, mt.t, mt.seen)))
    assert _sum(rows, "ok") < 95
    assert _sum(rows, "ok_start") >= 95  # el inicio no depende de las mitades


def _sc2(matches, degraded):
    """(b) con B1: subgrupo con evidencia ≥ 90 %, global ≥ 80 %, inicio ≥ 95 %, 100 ± 3 rallies por degradación."""
    sub, glob, start = [], [], []
    for rep in range(5):
        rows = _eval_rep(matches, degraded, rep)
        sub.append(100 * _sum(rows, "sub_ok") / _sum(rows, "sub_n"))  # SC2a
        glob.append(100 * _sum(rows, "ok") / _sum(rows, "n"))  # SC2b
        start.append(100 * _sum(rows, "ok_start") / _sum(rows, "n"))  # SC2c
        assert 97 <= _sum(rows, "n_segments") <= 103, (rep, _sum(rows, "n_segments"))  # SC2d
    assert float(np.mean(sub)) >= 90.0, sub
    assert float(np.mean(glob)) >= 80.0, glob
    assert float(np.mean(start)) >= 95.0, start


def _sc2e(matches, degraded):
    """Control (sin umbral de recuento, va al diario): con `infer_hits=False` nunca hay golpes inferidos."""
    rules = RallyRules(infer_hits=False)
    for mt, (evs, _) in zip(matches[:3], degraded[0][:3], strict=True):
        segs = segment_rallies(evs, mt.t, mt.seen, rules)
        assert segs and all(s.n_inferred_hits == 0 for s in segs)
    inferred = [s.n_inferred_hits
                for mt, (evs, _) in zip(matches, degraded[0], strict=True)
                for s in segment_rallies(evs, mt.t, mt.seen)]
    assert sum(inferred) > 0  # y con la regla por defecto sí los hay en los degradados


@pytest.mark.parametrize("fps", [30.0, 50.0])
def test_sc7_otros_fps(fps):
    ok = n = 0
    for m in range(3):
        mt = build_match(m, fps=fps)
        res = evaluate(mt, segment_rallies(mt.events, mt.t, mt.seen))
        ok += res["ok"]
        n += res["n"]
        assert res["n_segments"] == res["n"]
    assert (ok, n) == (30, 30)


# --------------------------------------------------------------------------- SC3: reglas


@pytest.mark.parametrize("seen_until", [7.2, 8.0])
def test_sc3_i_sin_golpe_y_sin_pelota(seen_until):
    T = 6.0
    t, s = timeline(20.0, [(1.0, seen_until)])
    segs = segment_rallies(hits_every_s(T), t, s)
    assert len(segs) == 1
    seg = segs[0]
    assert seg.rule == "no_hit_no_ball"
    assert seg.start == 1.0 and seg.n_hits == 6
    S = seen_until
    bound(seg.closed_at, max(T + 2.5, S + 1.0))


def test_sc3_ii_pelota_siempre_vista_cierra_a_los_5_s():
    T = 6.0
    t, s = timeline(30.0, [(1.0, 29.0)])
    seg, = segment_rallies(hits_every_s(T), t, s)
    assert seg.rule == "no_hit_long"
    bound(seg.closed_at, T + 5.0)


def test_sc3_iii_datos_que_acaban_abiertos():
    t, s = timeline(8.0, [(1.0, 8.0)])
    seg, = segment_rallies(hits_every_s(6.0), t, s)
    assert seg.rule == "end_of_data"
    assert seg.closed_at == float(t[-1])
    assert seg.end <= seg.closed_at


def test_sc3_iv_umbrales_configurables():
    T = 6.0
    t, s = timeline(30.0, [(1.0, 29.0)])
    seg, = segment_rallies(hits_every_s(T), t, s, RallyRules(max_no_hit_s=3.0))
    assert seg.rule == "no_hit_long"
    bound(seg.closed_at, T + 3.0)
    t, s = timeline(20.0, [(1.0, 7.2)])
    seg, = segment_rallies(hits_every_s(T), t, s, RallyRules(no_hit_s=1.5, no_ball_s=0.5))
    assert seg.rule == "no_hit_no_ball"
    bound(seg.closed_at, max(T + 1.5, 7.2 + 0.5))
    # la regla de 5 s se puede alargar y entonces el rally sigue abierto
    t, s = timeline(11.5, [(1.0, 11.5)])
    seg, = segment_rallies(hits_every_s(T), t, s, RallyRules(max_no_hit_s=9.0))
    assert seg.rule == "end_of_data"


def test_fotogramas_irregulares_y_fps():
    """Los umbrales son segundos sobre `t` real: a 50 fps la misma regla cierra en el mismo instante."""
    for fps in (25.0, 50.0):
        t = np.arange(round(20 * fps)) / fps
        s = (t >= 1.0) & (t <= 7.2)
        seg, = segment_rallies(hits_every_s(6.0), t, s)
        bound_t = max(6.0 + 2.5, 7.2 + 1.0)
        assert -1e-9 <= seg.closed_at - bound_t < 1.0 / fps + 1e-9


# --------------------------------------------------------------------------- SC4: controles negativos


def test_sc4_golpe_suelto_con_presencia_de_pausa():
    rng = np.random.default_rng(4)
    t = np.arange(round(60 * FPS)) / FPS
    s = rng.random(len(t)) < 0.01
    assert segment_rallies([ev("hit", 30.0, NEAR)], t, s) == []


def test_sc4_racha_corta_no_cuenta_como_pelota():
    T = 6.0
    base = [(1.0, 6.5)]
    for run_frames, extends in ((2, False), (3, True)):
        t, s = timeline(20.0, base + [(8.0, 8.0 + (run_frames - 1) * DT)])
        seg, = segment_rallies(hits_every_s(T), t, s)
        last_seen = 8.0 + (run_frames - 1) * DT if extends else 6.5
        bound(seg.closed_at, max(T + 2.5, last_seen + 1.0))
    assert extends  # 3 fotogramas (0,12 s) sí alargan; 2 (0,08 s) no


def test_sc4_golpe_falso_en_la_cola_sin_pelota_no_alarga():
    t, s = timeline(20.0, [(1.0, 7.2)])
    plain = segment_rallies(hits_every_s(6.0), t, s)
    con_falso = segment_rallies([*hits_every_s(6.0), ev("hit", 7.5, FAR)], t, s)
    assert plain == con_falso and len(plain) == 1


def test_sc4_golpe_invalido_antes_del_saque_no_abre():
    t, s = timeline(20.0, [(1.0, 7.2)])
    segs = segment_rallies([ev("hit", 0.4, FAR), *hits_every_s(6.0)], t, s)
    assert len(segs) == 1 and segs[0].start == 1.0 and segs[0].n_hits == 6


def test_ball_presence():
    fr = [FrameDetections(frame=i, t=i * DT, ball=BallDetection(1.0, 2.0, 0.9) if i % 2 else None)
          for i in range(4)]
    t, s = ball_presence(fr)
    assert t.tolist() == [0.0, DT, 2 * DT, 3 * DT] and s.tolist() == [False, True, False, True]


# --------------------------------------------------------------------------- SC5: máquina de mitades


def one(events: list[BallEvent], seen_until: float = 4.0, duration: float = 20.0, rules=None, first: float = 1.0):
    t, s = timeline(duration, [(first, seen_until)])
    segs = segment_rallies(events, t, s, rules)
    assert len(segs) == 1
    return segs[0]


def test_sc5_segundo_bote_del_receptor():
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.5, FAR), ev("bounce", 2.2, FAR)])
    assert (seg.end_evidence, seg.end) == ("second_bounce", 2.2)
    assert seg.n_hits == 1 and seg.n_inferred_hits == 0


def test_sc5_pared_antes_de_bote():
    seg = one([ev("hit", 1.0, NEAR), ev("wall", 1.5, 19.0)])
    assert (seg.end_evidence, seg.end) == ("wall_before_bounce", 1.5)


def test_sc5_pared_tras_un_bote_no_cierra():
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.5, FAR), ev("wall", 1.8, 19.0), ev("bounce", 2.4, FAR)])
    assert (seg.end_evidence, seg.end) == ("second_bounce", 2.4)


def test_sc5_bote_en_la_mitad_del_que_golpea():
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.8, 8.0)])
    assert seg.end_evidence == "bounce_hitter_side"
    assert seg.end == pytest.approx(1.8 - 0.35)
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.8, 8.0)], rules=RallyRules(net_bounce_lead_s=0.2))
    assert seg.end == pytest.approx(1.6)


def test_sc5_sin_evidencia():
    seg = one([ev("hit", 1.0, NEAR)])
    assert (seg.end_evidence, seg.end) == ("after_last_hit", 1.8)
    seg = one([ev("hit", 1.0, NEAR)], rules=RallyRules(end_after_hit_s=0.5))
    assert seg.end == 1.5


def test_sc5_golpe_inferido():
    flujo = [ev("hit", 1.0, NEAR), ev("bounce", 1.5, FAR), ev("bounce", 2.5, NEAR), ev("bounce", 3.2, NEAR)]
    seg = one(flujo)
    assert (seg.n_hits, seg.n_inferred_hits) == (1, 1)
    assert (seg.end_evidence, seg.end) == ("second_bounce", 3.2)
    # sin 2.º bote el fin sale del instante inferido (punto medio 2,0) + 0,8
    seg = one(flujo[:3])
    assert (seg.n_hits, seg.n_inferred_hits) == (1, 1)
    assert (seg.end_evidence, seg.end) == ("after_last_hit", pytest.approx(2.8))
    # con la regla literal el mismo flujo no infiere ni fecha el fin con el 2.º bote del otro lado
    seg = one(flujo, rules=RallyRules(infer_hits=False))
    assert (seg.n_hits, seg.n_inferred_hits) == (1, 0)
    assert (seg.end_evidence, seg.end) == ("after_last_hit", 1.8)


def test_sc5_el_golpe_inferido_cuenta_para_la_regla_de_tiempo():
    """Bote del receptor en la mitad del que golpeó, 4 s después del saque: sin inferido cierra por `T + 2,5`."""
    flujo = [ev("hit", 1.0, NEAR), ev("bounce", 1.5, FAR), ev("bounce", 4.5, NEAR)]
    t, s = timeline(20.0, [(1.0, 5.48)])
    con = segment_rallies(flujo, t, s)[0]
    sin = segment_rallies(flujo, t, s, RallyRules(infer_hits=False))[0]
    assert con.closed_at > sin.closed_at
    bound(con.closed_at, max(3.0 + 2.5, 5.48 + 1.0))  # inferido en el punto medio (1,5 + 4,5) / 2 = 3,0


def test_sc5_eventos_tras_un_candidato_se_ignoran():
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.5, FAR), ev("bounce", 2.2, FAR),
               ev("bounce", 2.6, NEAR), ev("bounce", 2.9, FAR), ev("wall", 3.0, 19.0)])
    assert (seg.end_evidence, seg.end, seg.n_inferred_hits) == ("second_bounce", 2.2, 0)


def test_sc5_un_golpe_real_anula_el_candidato():
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.5, FAR), ev("bounce", 2.0, FAR), ev("hit", 2.3, FAR),
               ev("bounce", 2.8, NEAR), ev("bounce", 3.3, NEAR)])
    assert (seg.end_evidence, seg.end, seg.n_hits) == ("second_bounce", 3.3, 2)


def test_sc5_recorte_a_inicio_y_cierre():
    # fin anterior al saque (bote − 0,35 < inicio) → se recorta a [inicio, ...]
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.2, 8.0)])
    assert seg.end == 1.0
    # sin evidencia y datos que acaban antes de T + 0,8 → se recorta al cierre
    t, s = timeline(1.3, [(1.0, 1.3)])
    seg, = segment_rallies([ev("hit", 1.0, NEAR)], t, s)
    assert seg.rule == "end_of_data" and seg.end == seg.closed_at == float(t[-1])
    assert seg.start <= seg.end <= seg.closed_at


def test_sc5_mitad_desconocida_se_ignora():
    seg = one([ev("hit", 1.0, NEAR), ev("bounce", 1.5), ev("bounce", 1.6, 10.0),
               BallEvent(frame_idx=40, t=1.7, kind="bounce", uv=NAN2, court_xy=(5.0, float("nan"))),
               ev("wall", 1.8)])
    assert (seg.end_evidence, seg.end, seg.n_inferred_hits) == ("after_last_hit", 1.8, 0)


def test_sc5_golpe_sin_court_xy_toma_la_mitad_contraria():
    # el 2.º golpe (sin mitad) es de la mitad lejana: su receptor es la cercana → 2 botes cercanos = fin
    seg = one([ev("hit", 1.0, NEAR), ev("hit", 2.0), ev("bounce", 2.5, NEAR), ev("bounce", 3.0, NEAR)])
    assert (seg.end_evidence, seg.end, seg.n_hits) == ("second_bounce", 3.0, 2)


def test_sc5_primer_golpe_sin_mitad_la_fija_el_primer_bote():
    seg = one([ev("hit", 1.0), ev("bounce", 1.5, FAR), ev("bounce", 2.0, FAR)])
    assert (seg.end_evidence, seg.end) == ("second_bounce", 2.0)


def test_sc5_eventos_other_se_ignoran():
    seg = one([ev("hit", 1.0, NEAR), BallEvent(frame_idx=30, t=1.2, kind="other", uv=NAN2, court_xy=(5.0, FAR))])
    assert (seg.end_evidence, seg.n_hits) == ("after_last_hit", 1)


# --------------------------------------------------------------------------- SC6: salida y validación


def _sc6(matches, degraded):
    rules = RallyRules()
    casos = [(mt.events, mt) for mt in matches] + [(degraded[0][i][0], mt) for i, mt in enumerate(matches)]
    for events, mt in casos:
        segs = segment_rallies(events, mt.t, mt.seen, rules)
        d = rallies_to_dict(segs, rules)
        assert json.loads(json.dumps(d)) == d
        assert d["rules"]["no_hit_s"] == 2.5 and d["rules"]["infer_hits"] is True
        assert [r["start"] for r in d["rallies"]] == sorted(r["start"] for r in d["rallies"])
        assert set(d["rallies"][0]) == {"start", "end", "closed_at", "rule", "end_evidence", "n_hits",
                                        "n_inferred_hits"}
        assert segment_rallies(events, mt.t, mt.seen, rules) == segs
        barajados = list(events)
        random.Random(6).shuffle(barajados)
        assert segment_rallies(barajados, mt.t, mt.seen, rules) == segs


def test_sc6_validacion_de_entrada():
    t, s = timeline(5.0, [(1.0, 4.0)])
    with pytest.raises(ValueError):
        segment_rallies([], np.array([0.0, 0.2, 0.2, 0.4]), np.ones(4, bool))
    with pytest.raises(ValueError):
        segment_rallies([], np.array([0.0, 0.2, 0.1]), np.ones(3, bool))
    with pytest.raises(ValueError):
        segment_rallies([], np.array([0.0, np.nan, 0.4]), np.ones(3, bool))
    with pytest.raises(ValueError):
        segment_rallies([], t, s[:-1])
    assert segment_rallies([], t, s) == []
    assert segment_rallies([], np.zeros(0), np.zeros(0, bool)) == []
