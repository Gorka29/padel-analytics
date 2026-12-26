"""T-301: puntos a partir de los saques, con casos a mano (SC9, SC10)."""

from __future__ import annotations

import numpy as np
import pytest
import serve_points_scenarios as sc

from padel.analytics import serve_points as sp
from padel.analytics.serves import Serve, ServeResult, player_tracks
from padel.bench.serve_marks import PointMark
from padel.bench.serve_points_real import EmittedPoint, score_points
from padel.tracking.ball import BallEvent

FPS = 25.0
SIDES = [(0.0, "T1")]
_BASE = np.array([[5.0, 2.0], [5.0, 7.0], [5.0, 13.0], [5.0, 18.0]])


def clock(duration_s: float) -> np.ndarray:
    return np.arange(round(duration_s * FPS)) / FPS


def feet_of(t, moving=(), nan=()):
    """Cuatro jugadores quietos que en los tramos `moving` van y vienen en x a 6 m/s; NaN en los tramos `nan`."""
    feet = np.repeat(_BASE[None], len(t), axis=0).copy()
    for a, b in moving:
        on = (t >= a) & (t < b)
        for k, lag in enumerate((0.0, 0.4, 0.8, 1.2)):  # desfasados: siempre hay alguien a plena velocidad
            phase = ((t[on] - a + lag) / 1.6) % 1.0
            feet[on, k, 0] = 2.6 + 4.8 * (1.0 - np.abs(2.0 * phase - 1.0))
    for a, b in nan:
        feet[(t >= a) & (t < b)] = np.nan
    return feet


def ev(t, kind, y, x=5.0):
    return BallEvent(frame_idx=0, t=t, kind=kind, uv=(np.nan, np.nan), court_xy=(x, y))


def rally_events(t0):
    """Saque cercano en `t0`, dos intercambios y doble bote en la mitad lejana a `t0 + 3,0`."""
    return [ev(t0, "hit", 2.0), ev(t0 + 0.5, "bounce", 14.0), ev(t0 + 1.0, "hit", 18.0),
            ev(t0 + 1.5, "bounce", 6.0), ev(t0 + 2.0, "hit", 2.0), ev(t0 + 2.5, "bounce", 14.0),
            ev(t0 + 3.0, "bounce", 15.0)]


def seen_of(t, *spans):
    seen = np.zeros(len(t), bool)
    for a, b in spans:
        seen[(t >= a - 1e-9) & (t <= b + 1e-9)] = True
    return seen


def serves_at(*groups):
    """`ServeResult` a mano: cada argumento son los instantes de los saques de un punto."""
    out = []
    for point, times in enumerate(groups):
        for k, ts in enumerate(times):
            kind = "second" if k else ("first_fault" if len(times) > 1 else "first")
            out.append(Serve(t=ts, frame=0, half="near", side="right", kind=kind, point=point, evidence="players",
                             confidence=1.0, server_xy=(5.0, 2.0)))
    return ServeResult("ok", None, out)


def run(t, feet, serves, events, seen, sides=SIDES):
    tracks = None if feet is None else player_tracks(t, feet)
    return sp.points_from_serves(serves, t, tracks, events, seen, sides)


def test_sc1_sc2_y_sc4_a_sc7_en_los_partidos_0_a_9():
    """En una sola función: los cinco comparten partidos, jugadores preparados y saques."""
    figures = sc.figures(sc.evaluate(range(10), sc.REQUESTS))
    assert sc.failures(figures) == {}, figures


def test_sc9_dos_puntos_y_el_ultimo_llega_al_final():
    t = clock(30.0)
    feet = feet_of(t, moving=[(2.0, 6.0), (14.0, 18.0)])
    events = rally_events(2.0) + rally_events(14.0)
    out = run(t, feet, serves_at([1.0, 2.0], [14.0]), events, seen_of(t, (2.0, 5.5), (14.0, 17.5)))
    assert (out.status, out.reason, len(out.points)) == ("ok", None, 2)
    first, last = out.points
    assert (first.serve_times, first.play_start, first.point.start) == ((1.0, 2.0), 2.0, 1.0)
    assert (last.serve_times, last.play_start, last.point.start) == ((14.0,), 14.0, 14.0)
    for p, t0 in ((first, 2.0), (last, 14.0)):
        assert p.end_source == "ball" and p.point.end == pytest.approx(t0 + 3.0)  # segundo bote del doble bote
        assert (p.point.cause, p.point.loser_half, p.point.winner) == ("double_bounce", "far", "T1")
        assert (p.n_fragments, p.unverified_gap) == (1, False)
        assert p.point.start <= p.play_start <= p.point.end <= p.point.closed_at
    assert first.point.closed_at < 14.0 and last.point.closed_at <= t[-1]


def test_sc9_sin_pelota_con_parada_y_sin_ella():
    t = clock(20.0)
    stop = run(t, feet_of(t, moving=[(2.0, 6.0)]), serves_at([2.0]), None, None)
    [p] = stop.points
    assert p.end_source == "players_stop" and p.point.end == pytest.approx(6.0, abs=0.5)
    assert (p.point.cause, p.point.winner, p.point.rule, p.point.evidence) == ("unknown", "unknown", "lost_ball",
                                                                               "none")
    assert (p.point.loser_half, p.point.last_hit_t, p.point.last_hit_half, p.n_fragments) == (None, None, None, 0)
    assert p.point.closed_at == p.point.end
    [q] = run(t, feet_of(t, moving=[(0.0, 20.0)]), serves_at([2.0]), None, None).points
    assert q.end_source == "none" and q.point.end == pytest.approx(2.8)


def test_sc9_una_parada_nunca_va_antes_del_ultimo_golpe():
    t = clock(20.0)  # quietos todo el rato y eventos incoherentes (bote en la mitad del que golpea)
    events = [ev(2.0, "hit", 2.0), ev(2.5, "bounce", 14.0), ev(3.0, "hit", 18.0), ev(3.5, "bounce", 14.0)]
    [p] = run(t, feet_of(t), serves_at([2.0]), events, seen_of(t, (2.0, 4.0))).points
    assert p.point.evidence == "none" and p.end_source == "players_stop" and p.point.end == pytest.approx(3.0)


def test_sc9_nan_nunca_es_parada_y_sin_jugadores_no_se_une():
    t = clock(24.0)
    # NaN tras el rally: no hay parada que ver, ni se afirma ninguna
    [p] = run(t, feet_of(t, moving=[(2.0, 6.0)], nan=[(6.0, 24.0)]), serves_at([2.0]), None, None).points
    assert p.end_source == "none"
    # dos fragmentos separados por un hueco de pelota: con jugadores en movimiento se unen ...
    events = rally_events(2.0)[:5] + rally_events(12.0)
    seen = seen_of(t, (2.0, 4.5), (12.0, 15.5))
    [joined] = run(t, feet_of(t, moving=[(2.0, 16.0)]), serves_at([2.0]), events, seen).points
    assert (joined.n_fragments, joined.unverified_gap, joined.point.end) == (2, False, pytest.approx(15.0))
    # ... y sin jugadores conocidos en el hueco, ni se unen ni es una parada, y se declara
    [cut] = run(t, feet_of(t, moving=[(2.0, 16.0)], nan=[(5.0, 11.0)]), serves_at([2.0]), events, seen).points
    assert (cut.n_fragments, cut.unverified_gap) == (1, True) and cut.point.end < 6.0
    # con parada de los jugadores entre los dos, se corta sin marca
    [stop] = run(t, feet_of(t, moving=[(2.0, 5.0), (12.0, 16.0)]), serves_at([2.0]), events, seen).points
    assert (stop.n_fragments, stop.unverified_gap) == (1, False) and stop.point.end < 6.0


def test_sc9_saque_falso_en_una_pausa_y_a_mitad_de_rally():
    t = clock(30.0)
    feet = feet_of(t, moving=[(2.0, 6.0)])
    events, seen = rally_events(2.0), seen_of(t, (2.0, 5.5))
    pause = run(t, feet, serves_at([2.0], [20.0]), events, seen).points
    assert len(pause) == 2 and pause[0].point.end == pytest.approx(5.0)
    assert (pause[1].n_fragments, pause[1].end_source) == (0, "players_stop")
    mid = run(t, feet, serves_at([2.0], [3.6]), events, seen).points
    assert len(mid) == 2 and mid[0].point.closed_at < 3.6 and mid[1].point.start == 3.6
    emitted = [EmittedPoint(p.point.start, p.point.end, p.serve_times, p.point.loser_half) for p in mid]
    s = score_points([PointMark(1, 2.0, 5.0, "cercana", "", "", "")], emitted, cut_s=0.0, tol_s=1.0, fp_margin_s=1.0)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 0)


def test_sc9_no_data_es_nulo_y_sin_saques_es_lista_vacia():
    t = clock(5.0)
    no = sp.points_from_serves(ServeResult("no_data", "no_players_no_ball"), t, None, None, None, None)
    assert (no.status, no.reason, no.points) == ("no_data", "no_players_no_ball", None)
    assert no.to_dict()["points"] is None and no.to_dict()["schema"] == "padel.serve_points/1"
    empty = sp.points_from_serves(ServeResult("ok", None), t, None, None, None, None)
    assert (empty.status, empty.points, empty.to_dict()["points"]) == ("ok", [], [])


def test_sc9_sin_sides_no_hay_ganador():
    t = clock(12.0)
    [p] = run(t, feet_of(t, moving=[(2.0, 6.0)]), serves_at([2.0]), rally_events(2.0), seen_of(t, (2.0, 5.5)),
              sides=None).points
    assert (p.point.loser_half, p.point.winner) == ("far", "unknown")


def _sc10_play_start():
    t = clock(12.0)
    events = [ev(2.00006, "hit", 2.0), ev(2.5, "bounce", 14.0), ev(3.0, "bounce", 15.0)]
    [p] = run(t, feet_of(t, moving=[(2.0, 4.0)]), serves_at([2.0001]), events, seen_of(t, (2.0, 3.5))).points
    return p


def _sc10_next_serve():
    # a 30 fps el golpe cae en un fotograma (242/30 = 8,0666…) y el saque redondeado, 8.0667, queda por encima: sin
    # holgura, ese fotograma y su golpe entran en la ventana anterior
    t = np.arange(600) / 30.0
    hit = float(t[242])
    events = rally_events(2.0) + [ev(hit, "hit", 2.0), ev(8.5, "bounce", 14.0), ev(9.0, "bounce", 15.0)]
    return run(t, feet_of(t, moving=[(2.0, 10.0)]), serves_at([2.0], [round(hit, 4)]), events,
               seen_of(t, (2.0, 5.5), (8.0, 9.5))).points[0]


def test_sc10_el_golpe_del_saque_cae_dentro_de_su_ventana(monkeypatch):
    p = _sc10_play_start()
    assert (p.n_fragments, p.point.cause) == (1, "double_bounce")
    q = _sc10_next_serve()
    assert q.n_fragments == 1 and q.point.end == pytest.approx(5.0) and q.point.closed_at < 8.0
    monkeypatch.setattr(sp, "_SLACK_S", 0.0)  # sin la holgura fallan los dos
    assert _sc10_play_start().n_fragments == 0
    r = _sc10_next_serve()
    assert r.n_fragments == 2 and r.point.end > 8.0
