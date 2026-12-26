"""T-300: la fase previa al saque de la simulación (SC11, SC12) y el emparejado de saques."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from rally_scenarios import build_match
from serve_scenarios import evaluate_serves, match, pair_up
from sim_hashes import all_digests

from padel.analytics.serves import Serve
from padel.court import NET_Y
from padel.sim_serve_phase import ServeTruth, calendar

# SC11: calculadas en `origin/main` (merge fec5df4) ANTES de tocar la simulación, con `tests/sim_hashes.py`.
_DIGESTS_MAIN = {
    "match_25": "511aae93d9647d9346c44d72fa4c35e41c4bd356b3be0a25b5665c166d407b9f",
    "degrade_25": "8ca2e2f83cc81b3fdcc9448e0cde77a4f7763140f2e433aba2d9e865045b1ef1",
    "match_30": "b76f65e5ee8c23b311f328ddc6ede67b79591555a15444b336c37881618f3b48",
    "degrade_30": "9280e2eaaa1aed58817b0d2c7452ee22ecf610bc100668eadc40c8af4c016d78",
    "rally_25": "5fb68612610ae5cfd7e0f8f6b98fae723eed8ed8fa744f2ca84535f7443f2084",
    "rally_30": "2f9fb80989c5800b4cac381c1b401574bdcb1dc6afc929ea5e83ea95fb62d274",
}


def test_sc11_sin_preserve_la_simulacion_no_cambia():
    assert all_digests() == _DIGESTS_MAIN


def test_emparejado_uno_a_uno_el_mas_cercano():
    # 10,3 está más cerca de 10,4 que de 10,0: la verdad 10,0 se queda con la otra detección a ≤ 0,5 s
    assert pair_up([10.0, 10.4], [9.7, 10.3], 0.5) == {1: 1, 0: 0}
    assert pair_up([10.0], [10.6], 0.5) == {}
    assert pair_up([10.0, 11.0], [10.5], 0.5) == {0: 0}  # empate de |Δt|: la verdad más temprana


def test_evaluate_serves_cuenta_clases_puntos_y_fallados():
    def truth(t, kind, point):
        return ServeTruth(t, round(t * 25), "near", "left", kind, point, (2.0, 1.0))

    def det(t, kind, point, side="left"):
        return Serve(t, round(t * 25), "near", side, kind, point, "players", 0.5, (2.0, 1.0))

    mt = SimpleNamespace(serves=[truth(10, "first_fault", 0), truth(16, "second", 0), truth(40, "first", 1),
                                 truth(70, "first", 2)])
    res = SimpleNamespace(serves=[det(10.1, "first_fault", 0), det(16.3, "second", 0), det(40.0, "first", 1, "right"),
                                  det(55.0, "first", 2)])
    c = evaluate_serves(mt, res)
    assert (c["ok"], c["det"], c["n"], c["ok_second"], c["det_ok_first"]) == (3, 4, 4, 1, 2)
    assert (c["faults"], c["faults_ok"], c["double"], c["merged"], c["close"], c["side_ok"]) == (1, 1, 0, 0, 2, 2)
    split = SimpleNamespace(serves=[det(10.0, "first", 0), det(16.0, "first", 1), det(40.0, "first_fault", 2),
                                    det(70.0, "second", 2)])
    c = evaluate_serves(mt, split)
    assert (c["faults_ok"], c["double"], c["merged"]) == (0, 1, 1)


@pytest.fixture(scope="module")
def matches():
    return [match(m) for m in range(10)]


def _players(match) -> np.ndarray:
    return np.stack([match.players_xy[p] for p in ("P1", "P2", "P3", "P4")], axis=1)


def test_sc12_fallos_y_distractores(matches):
    serves = [s for m in matches for s in m.serves]
    points = sum(len(m.truth) for m in matches)
    assert points == 100
    faults = sum(s.kind == "first_fault" for s in serves)
    assert faults / points >= 0.20
    assert faults == sum(s.kind == "second" for s in serves)
    assert len(serves) == points + faults
    n = {k: sum(d[0] == k for m in matches for d in m.distractors) for k in ("D1", "D2", "D3")}
    assert min(n.values()) >= 5 and sum(n.values()) >= 20, n


def test_sc12_verdad_de_saques_calendario_y_lado_alterno(matches):
    for m in matches:
        slots = calendar(len(m.truth), np.random.default_rng([26, m.m, 299]))
        for k, (slot, tr) in enumerate(zip(slots, m.truth)):
            own = [s for s in m.serves if s.point == k]
            assert [s.kind for s in own] in (["first"], ["first_fault", "second"])
            assert own[-1].t == tr.t0
            for s in own:
                assert s.half == slot.half == ("near" if s.server_xy[1] < NET_Y else "far")
                assert s.side == ("left" if s.server_xy[0] < 5.0 else "right")
                ev = [e for e in m.events if e.kind == "hit" and e.t == s.t]
                assert len(ev) == 1 and s.frame == round(s.t * m.fps)
                np.testing.assert_allclose(ev[0].court_xy, s.server_xy)
            # derecha del sacador: x > 5 en la mitad cercana, x < 5 en la lejana
            right = (own[0].side == "right") == (slot.half == "near")
            assert right == (slot.point % 2 == 0)


def test_sc12_cambios_de_lado_p0_y_eventos_reflejados(matches):
    walls = {"left": (0, 0.0), "right": (0, 10.0), "back_near": (1, 0.0), "back_far": (1, 20.0)}
    seen_flips = set()
    for m in matches:
        xy = _players(m)
        assert np.isfinite(xy).all()
        assert xy[..., 0].min() >= 0 and xy[..., 0].max() <= 10
        assert xy[..., 1].min() >= 0 and xy[..., 1].max() <= 20
        slots = calendar(len(m.truth), np.random.default_rng([26, m.m, 299]))
        d3 = [(t0, t1) for kind, t0, t1 in m.distractors if kind == "D3"]
        assert len(d3) == sum(s.change for s in slots)
        for k, (a, b) in enumerate(m.pauses[1:-1], start=1):
            crossed = (xy[a, :, 1] < NET_Y) != (xy[b - 1, :, 1] < NET_Y)
            assert crossed.all() if slots[k].change else not crossed.any()
        for _a, b in m.pauses[:-1]:
            np.testing.assert_allclose(xy[b - 1], xy[b], atol=1e-9)  # P0 = último fotograma de la pausa
        for e in m.events:
            x, y = e.court_xy
            assert -1e-9 <= x <= 10 + 1e-9 and -1e-9 <= y <= 20 + 1e-9
            if e.wall is not None:
                axis, value = walls[e.wall]
                assert e.court_xy[axis] == pytest.approx(value, abs=1e-9)
        seen_flips.update(m.transforms)
    assert len(seen_flips) == 4  # las cuatro combinaciones de reflejo aparecen


def test_sc12_un_rally_sin_reflejo_es_el_de_siempre(matches):
    for m in matches[:3]:
        base = build_match(m.m)
        for k, (fx, fy) in enumerate(m.transforms):
            a, b = m.pauses[k][1], m.pauses[k + 1][0]
            want = _players(base)[a:b].copy()
            if fx:
                want[..., 0] = 10.0 - want[..., 0]
            if fy:
                want[..., 1] = 20.0 - want[..., 1]
            np.testing.assert_array_equal(_players(m)[a:b], want)
            if not (fx or fy):
                np.testing.assert_array_equal(m.uv[a:b], base.uv[a:b])
    assert [m.pauses for m in matches] == [build_match(m).pauses for m in range(10)]
