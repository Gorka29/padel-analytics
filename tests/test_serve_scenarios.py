"""T-300: la fase previa al saque de la simulación (SC11, SC12) y el emparejado de saques."""

from __future__ import annotations

import contextlib
import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rally_scenarios import build_match
from serve_detect_scenarios import (
    detect,
    evaluate_both,
    evaluate_serves,
    failures,
    match,
    observe_players,
    pair_up,
)
from sim_hashes import all_digests

from padel.analytics.serves import Serve, detect_serves
from padel.court import NET_Y
from padel.sim_serve_phase import ServeTruth, calendar

_SPEC = importlib.util.spec_from_file_location(
    "serves_eval", Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "serves_eval.py")
serves_eval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(serves_eval)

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


def test_umbrales_de_sc1_a_sc4():
    good = {k: 100 for k in ("n", "n_first", "n_second", "ok", "ok_first", "ok_second", "det", "det_first",
                             "det_second", "det_ok_first", "det_ok_second", "close", "half_ok", "side_ok", "faults",
                             "faults_ok", "points")} | {"double": 0, "merged": 2}
    assert failures([good], [good]) == {}
    bad = good | {"ok": 96, "det": 103, "double": 1, "merged": 3, "faults_ok": 89}
    assert set(failures([bad], [bad])) == {"SC1 precision", "SC2 recall", "SC2 precision", "SC3 faults", "SC3 dobles",
                                          "SC3m fusiones"}
    assert set(failures([bad], [good], ("recall", "precision"), 0.90)) == set()


def test_el_desempate_de_la_etapa_c_mira_los_puntos_dobles_y_los_fallados():
    r = {"recall": 1.0, "precision": 1.0, "close": 1.0, "faults": 0.9}
    clean, dirty = [{"double": 0}], [{"double": 1}]
    assert serves_eval.stage_c_score(r, clean) > serves_eval.stage_c_score(r | {"faults": 1.0}, dirty)
    assert serves_eval.stage_c_score(r | {"faults": 1.0}, clean) > serves_eval.stage_c_score(r, clean)
    assert serves_eval.stage_c_score(r, dirty) > serves_eval.stage_c_score(r | {"close": 0.9}, clean)


def test_sc18_confirm_se_niega_si_el_detector_tiene_cambios_sin_commit(tmp_path):
    def git(*args):
        subprocess.run(("git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args), check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "serves.py").write_text("a = 1\n")
    assert serves_eval.uncommitted(tmp_path, "serves.py")  # sin versionar
    git("add", "serves.py")
    git("commit", "-q", "-m", "x")
    assert not serves_eval.uncommitted(tmp_path, "serves.py")
    (tmp_path / "serves.py").write_text("a = 2\n")
    assert serves_eval.uncommitted(tmp_path, "serves.py")


def test_sc18_confirm_no_se_repite(tmp_path, monkeypatch):
    record = tmp_path / "confirm.json"
    ran = []
    monkeypatch.setattr(serves_eval, "CONFIRM_RECORD", record)
    monkeypatch.setattr(serves_eval, "uncommitted", lambda root, path: False)
    monkeypatch.setattr(serves_eval, "ProcessPoolExecutor", lambda jobs: contextlib.nullcontext())
    monkeypatch.setattr(serves_eval, "confirm", lambda pool: ran.append(1) is None)
    assert serves_eval.main(["confirm"]) == 0 and record.is_file()
    assert serves_eval.main(["confirm"]) == 2 and ran == [1]


def test_sc18_la_confirmacion_ya_hecha_consta_versionada():
    assert (Path(__file__).resolve().parents[1] / "benchmarks/serves/t300_confirm.json").is_file()


def test_sc8_tramo_sin_jugadores_en_una_pausa_queda_declarado():
    mt = match(0)
    feet = observe_players(0, 25.0, 0).copy()
    a, b = max(mt.pauses, key=lambda p: p[1] - p[0])
    t0 = float(mt.t[a]) - 10.0
    gap = (mt.t >= t0) & (mt.t < t0 + 30.0)
    assert t0 >= 0 and gap[a:b].sum() > 0
    feet[gap] = np.nan
    res = detect_serves(mt.t, feet)
    assert any(x <= t0 + 0.1 and y >= t0 + 30.0 - 0.1 for x, y in res.no_data_intervals)


def test_sc9_una_quinta_persona_fija_no_cambia_los_saques():
    mt = match(0)
    feet = observe_players(0, 25.0, 0)
    base = detect_serves(mt.t, feet).serves
    assert base
    for extra in ((-1.0, 6.0), (10.3, 10.0)):
        more = np.concatenate([feet, np.broadcast_to(extra, (len(feet), 1, 2))], axis=1)
        got = detect_serves(mt.t, more).serves
        assert [(s.t, s.half, s.side, s.kind, s.point) for s in got] == [
            (s.t, s.half, s.side, s.kind, s.point) for s in base]


def test_sc10_sin_jugadores_la_pelota_sola_da_el_saque():
    mt = match(0)
    feet = observe_players(0, 25.0, 0).copy()
    # los tres primeros saques de rally con golpe y bote previo en los eventos de la verdad
    chosen = [s for s in mt.serves if s.kind != "first_fault" and any(
        e.kind == "bounce" and 0.2 <= s.t - e.t <= 1.5 for e in mt.events)][:3]
    assert len(chosen) == 3
    for s in chosen:
        feet[(mt.t >= s.t - 3.0) & (mt.t <= s.t + 3.0)] = np.nan
    res = detect_serves(mt.t, feet, events=mt.events, ball_seen=mt.seen)
    for s in chosen:
        got = [d for d in res.serves if abs(d.t - s.t) <= 0.5]
        assert [(d.evidence, d.half, d.side) for d in got] == [("ball", s.half, s.side)]


def test_sc20_partido_8_el_golpe_falso_entre_los_dos_saques_no_parte_el_punto():
    """R13: en el punto 9 un golpe falso junto al sacador cae entre el fallado y el segundo."""
    c = evaluate_serves(match(8), detect(8, 1, True))
    assert (c["double"], c["faults_ok"]) == (0, c["faults"])


def test_partidos_0_a_9_con_fase_previa():
    """SC1–SC4, la segunda parte de SC10 y SC12. En una sola prueba para generar los partidos una vez (SC16)."""
    matches = [match(m) for m in range(10)]
    _sc12_fallos_y_distractores(matches)
    _sc12_verdad_de_saques_calendario_y_lado_alterno(matches)
    _sc12_cambios_de_lado_p0_y_eventos_reflejados(matches)
    _sc12_un_rally_sin_reflejo_es_el_de_siempre(matches)
    a, b = evaluate_both(range(10))
    assert failures(a, b) == {}
    assert [c["ball"] for c in b] == [0] * 5  # SC10: con jugadores presentes la pelota sola nunca emite


def test_sc5g_centinela_a_30_fps():
    """(b) con los umbrales de SC2 y SC3; (a) recall y precisión ≥ 90 %: centinela de regresión, no es criterio."""
    a, b = evaluate_both(range(3), fps=30.0)
    found = failures(a, b, ("recall", "precision"), 0.90)
    assert {k: v for k, v in found.items() if k.startswith(("SC1", "SC2", "SC3 "))} == {}


def _players(match) -> np.ndarray:
    return np.stack([match.players_xy[p] for p in ("P1", "P2", "P3", "P4")], axis=1)


def _sc12_fallos_y_distractores(matches):
    serves = [s for m in matches for s in m.serves]
    points = sum(len(m.truth) for m in matches)
    assert points == 100
    faults = sum(s.kind == "first_fault" for s in serves)
    assert faults / points >= 0.20
    assert faults == sum(s.kind == "second" for s in serves)
    assert len(serves) == points + faults
    n = {k: sum(d[0] == k for m in matches for d in m.distractors) for k in ("D1", "D2", "D3")}
    assert min(n.values()) >= 5 and sum(n.values()) >= 20, n


def _sc12_verdad_de_saques_calendario_y_lado_alterno(matches):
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


def _sc12_cambios_de_lado_p0_y_eventos_reflejados(matches):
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


def _sc12_un_rally_sin_reflejo_es_el_de_siempre(matches):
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
