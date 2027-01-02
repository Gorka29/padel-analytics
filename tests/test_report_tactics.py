"""T-321: la táctica en el informe de jugadores (diseño `docs/designs/T-321.md`, SC1–SC19)."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from clear_report_scenarios import MATCHES, match_views, never_together_report, scene
from play_scenarios import PIDS, sm_of
from report_scenarios import report_text, to_v13
from tactics_report_scenarios import PAIRS, diffs, figures, scene_b, truth_tactics
from test_tactics import DT, const, hand, hand_truth, line, scene_j

from padel.analytics import tactics
from padel.analytics.play_map import PlayPoints, mask_runs
from padel.analytics.report import match_report, report_json, validate_report
from padel.analytics.tactics import lateral_velocity, tactical_stats

DATA = Path(__file__).parent / "data"


@cache
def stats(m: int, scope: str) -> dict:
    """`to_dict()` del partido `m`, entero (`whole`) o sólo juego (`play`)."""
    _, sm, _, mask = scene(m)
    return tactical_stats(sm, mask=mask if scope == "play" else None).to_dict()


def truth_of(m: int, scope: str) -> dict:
    mt, _, _, mask = scene(m)
    return truth_tactics(mt.players_xy, mask if scope == "play" else np.ones(len(mt.t), bool))


def close(a, b, tol: float = 1e-9) -> None:
    """`a` y `b` con la misma forma y cada número a menos de `tol`."""
    assert type(a) is type(b), (a, b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            close(a[k], b[k], tol)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            close(x, y, tol)
    elif isinstance(a, float):
        assert abs(a - b) <= tol, (a, b)
    else:
        assert a == b


# --------------------------------------------------------------------------------------------- SC1, SC2 (a)
@pytest.mark.parametrize("scope", ["whole", "play"])
@pytest.mark.parametrize("m", MATCHES)
def test_sc1_regiones_cuerda_y_separacion_son_los_de_la_verdad(m, scope):
    got, want = figures(stats(m, scope)), truth_of(m, scope)
    assert got.keys() == want.keys()
    for key in want:
        assert abs(got[key] - want[key]) <= 1e-6, (key, got[key], want[key])


@pytest.mark.parametrize("m", MATCHES)
def test_sc2_control_sin_quitar_las_pausas_falla(m):
    seconds, metres = diffs(figures(stats(m, "whole")), truth_of(m, "play"))
    assert seconds > 1e-6 and metres > 1e-6, (seconds, metres)


# --------------------------------------------------------------------------------------------- SC3 (a)
@cache
def moved_in_the_pauses(m: int):
    """Partido `m` con posiciones al azar en la pista en todos los fotogramas de pausa."""
    mt, _, _, mask = scene(m)
    rng = np.random.default_rng(321 + m)
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    for xy in players.values():
        xy[~mask] = rng.uniform((0.0, 0.0), (10.0, 20.0), size=(int((~mask).sum()), 2))
    return sm_of(mt.t, players)


@pytest.mark.parametrize("m", MATCHES)
def test_sc3_lo_que_pasa_en_la_pausa_no_cambia_nada_del_juego(m):
    mask = scene(m)[3]
    other = tactical_stats(moved_in_the_pauses(m), mask=mask).to_dict()
    assert other == stats(m, "play")
    assert tactical_stats(moved_in_the_pauses(m)).to_dict() != stats(m, "whole")  # la pausa sí cambió


# --------------------------------------------------------------------------------------------- SC4 (b)
def _joint_frames(sm, pid_a: str, pid_b: str, mask) -> np.ndarray:
    va, vb = lateral_velocity(sm, pid_a, mask=mask), lateral_velocity(sm, pid_b, mask=mask)
    return ((va >= 0.5) & (vb >= 0.5)) | ((va <= -0.5) & (vb <= -0.5))


def _sc4(mask) -> dict[str, dict]:
    """Por pareja: error de cada tramo de los puntos, conjuntos fuera de ellos y `joint_s` en fotogramas."""
    sm, play, truth, segments = scene_b()
    rep = tactical_stats(sm, mask=mask)
    out = {}
    for tid, (a, b) in PAIRS.items():
        got = _joint_frames(sm, a, b, mask)
        errors = [abs(int(got[k0:k1].sum()) - int(truth[tid][k0:k1].sum())) for i, k0, k1 in segments if i in (1, 3)]
        total = rep.teams[tid].joint.joint_s / DT
        assert abs(total - got.sum()) <= 1e-6
        out[tid] = {"errors": errors, "outside": int(got[~play].sum()), "total": total,
                    "want": int(truth[tid][play].sum())}
    return out


def test_sc4_la_verdad_de_la_escena_es_la_esperada():
    _, play, truth, segments = scene_b()
    for tid in PAIRS:
        per = [int(truth[tid][k0:k1].sum()) for i, k0, k1 in segments if i in (1, 3)]
        assert sorted(per) == [0] * 6 + [42, 42, 67, 67]
        assert int(truth[tid][play].sum()) == 218 and int(truth[tid].sum()) == 545


def test_sc4_solo_cuentan_los_desplazamientos_de_los_puntos_a_un_fotograma_por_tramo():
    for tid, r in _sc4(scene_b()[1]).items():
        assert max(r["errors"]) <= 1, (tid, r)
        assert r["outside"] == 0
        assert abs(r["total"] - r["want"]) <= 4, (tid, r)  # ±1 por tramo conjunto


# --------------------------------------------------------------------------------------------- SC5 (b, controles)
def test_sc5_control_sin_mascara_la_escena_de_b_falla():
    for tid, r in _sc4(None).items():
        assert r["outside"] > 0, (tid, r)
        assert round(r["total"]) == 545 and abs(r["total"] - r["want"]) > 4


@pytest.mark.parametrize("m", MATCHES)
def test_sc5_control_con_la_velocidad_sin_cortar_la_pausa_cambia_el_juego(m, monkeypatch):
    uncut = tactics.lateral_velocity
    monkeypatch.setattr(tactics, "lateral_velocity", lambda sm, pid, window, mask=None: uncut(sm, pid, window))
    _, sm, _, mask = scene(m)
    assert (tactical_stats(sm, mask=mask).to_dict()
            != tactical_stats(moved_in_the_pauses(m), mask=mask).to_dict())


# --------------------------------------------------------------------------------------------- SC6 (a, b)
def _reference_tracks() -> dict:
    return {"match0": scene(0)[1], "scene_j": hand_truth(scene_j())}


@pytest.mark.parametrize("name", ["match0", "scene_j"])
def test_sc6_sin_mascara_la_salida_es_la_de_origin_main(name):
    reference = json.loads((DATA / "tactics_t321_main.json").read_text(encoding="utf-8"))[name]
    sm = _reference_tracks()[name]
    close(json.loads(json.dumps(tactical_stats(sm).to_dict())), reference)
    close(json.loads(json.dumps(tactical_stats(sm, mask=np.ones(len(sm.times), bool)).to_dict())), reference)


# --------------------------------------------------------------------------------------------- SC7 (a, b)
def _pair(va: float = 0.6, n: int = 50):
    return hand({"P1": line(n, 2.0, va, 7.0), "P2": line(n, 6.0, va, 7.0)})


def _mask(n: int, *runs: tuple[int, int]) -> np.ndarray:
    out = np.zeros(n, bool)
    for a, b in runs:
        out[a : b + 1] = True
    return out


def test_sc7_mask_runs():
    assert mask_runs(_mask(10, (0, 2), (5, 5), (8, 9))) == [(0, 2), (5, 5), (8, 9)]
    assert mask_runs(_mask(10)) == [] and mask_runs(_mask(10, (0, 9))) == [(0, 9)]


def test_sc7_mascara_vacia_es_sin_dato_y_no_cero():
    rep = tactical_stats(_pair(), mask=_mask(50))
    t1 = rep.teams["T1"]
    assert t1.total_s == 0.0 and t1.data_s == 0.0 and t1.no_data_frames == 0
    assert t1.rope.mean_sep_m is None and all(v is None for v in t1.rope.pct.values())
    assert t1.joint.pct is None and t1.joint.no_velocity_frames == 0
    assert all(v is None for v in rep.players["P1"].pct.values())
    json.dumps(rep.to_dict(), allow_nan=False)


def test_sc7_racha_de_un_fotograma_no_tiene_velocidad():
    sm = _pair()
    t1 = tactical_stats(sm, mask=_mask(50, (5, 5))).teams["T1"]
    assert t1.joint.no_velocity_frames == 1 and t1.joint.data_s == 0.0 and t1.joint.pct is None
    assert abs(t1.total_s - DT) <= 1e-9 and abs(t1.rope.mean_sep_m - 4.0) <= 1e-9
    assert np.isnan(lateral_velocity(sm, "P1", mask=_mask(50, (5, 5)))).all()


def test_sc7_racha_mas_corta_que_la_ventana_usa_la_recta_de_la_racha():
    sm = _pair()
    mask = _mask(50, (10, 13))
    v = lateral_velocity(sm, "P1", mask=mask)
    assert np.isnan(v[~mask]).all() and np.allclose(v[mask], 0.6, atol=1e-9)
    t1 = tactical_stats(sm, mask=mask).teams["T1"]
    assert t1.joint.no_velocity_frames == 0 and abs(t1.joint.joint_s - 4 * DT) <= 1e-9


def test_sc7_hueco_del_jugador_dentro_del_punto():
    pos = {"P1": line(50, 2.0, 0.6, 7.0), "P2": line(50, 6.0, 0.6, 7.0)}
    rep = tactical_stats(hand(pos, segs={"P2": [(0, 9), (20, 49)]}), mask=_mask(50, (0, 39)))
    t1 = rep.teams["T1"]
    assert t1.no_data_frames == 10 and rep.players["P2"].no_data_frames == 10
    assert rep.players["P1"].no_data_frames == 0
    assert abs(t1.total_s - 40 * DT) <= 1e-9 and abs(t1.joint.joint_s - 30 * DT) <= 1e-9


def test_sc7_dos_puntos_pegados_son_una_sola_racha():
    sm = _pair()
    both = _mask(50, (10, 24), (25, 39))
    assert mask_runs(both) == [(10, 39)]
    a = lateral_velocity(sm, "P1", mask=both)
    assert np.allclose(a[10:40], 0.6, atol=1e-9) and np.isnan(a[:10]).all() and np.isnan(a[40:]).all()


@pytest.mark.parametrize("bad", [np.ones(49, bool), np.ones((50, 1), bool), np.ones(50, int), [True] * 51])
def test_sc7_mascara_de_otra_forma_o_tipo_es_valueerror(bad):
    sm = hand({"P1": const(50, 3.0, 7.0)})
    with pytest.raises(ValueError):
        tactical_stats(sm, mask=bad)
    with pytest.raises(ValueError):
        lateral_velocity(sm, "P1", mask=bad)
    with pytest.raises(ValueError):
        lateral_velocity(sm, "P2", mask=bad)  # también sin posición


# --------------------------------------------------------------------------------------------- SC8 (c)
LIMITS = {"near_m": 2.25, "far_m": 5.5, "rope_min_m": 2.75, "rope_max_m": 5.5, "joint_speed": 0.5,
          "vel_window_s": 0.4}


def missing_of(rep: dict) -> dict[str, str]:
    return {e["path"]: e["reason"] for e in rep["missing"]}


@pytest.mark.parametrize("m", MATCHES)
def test_sc8_el_informe_copia_tactical_stats_tal_cual(m):
    rep = json.loads(match_views(m)["marks"])
    validate_report(rep)
    assert rep["schema_version"] == "1.4"
    assert rep["meta"]["params"]["tactics"] == LIMITS
    for scope in ("whole", "play"):
        want = stats(m, scope)
        own = (lambda node: node["play"]) if scope == "play" else (lambda node: node)
        assert {k: v for k, v in want["params"].items() if k != "min_dwell_s"} == rep["meta"]["params"]["tactics"]
        assert want["params"]["min_dwell_s"] == rep["meta"]["params"]["positioning"]["min_dwell_s"]
        for pid in PIDS:
            assert own(rep["players"][pid])["tactics"] == want["players"][pid]
        for tid in PAIRS:
            team = dict(want["teams"][tid])
            mode = team.pop("mode")
            assert own(rep["teams"][tid])["tactics"] == team
            assert own(rep["teams"][tid])["positioning"] == json.loads(json.dumps(mode))  # `mode` ya está


def test_sc8_sin_puntos_no_hay_tactica_de_juego():
    rep = json.loads(match_views(0)["sin puntos"])
    assert all(rep["teams"][t]["play"] is None for t in PAIRS)
    for pid in PIDS:
        assert rep["players"][pid]["play"]["tactics"] is None
        assert missing_of(rep)[f"/players/{pid}/play/tactics"] == "no_points"
        assert rep["players"][pid]["tactics"] is not None
    no_ball = match_report(scene(0)[1])
    assert all(no_ball["players"][p]["play"] is None for p in PIDS)
    assert all(no_ball["teams"][t]["tactics"] is not None for t in PAIRS)


# --------------------------------------------------------------------------------------------- SC13 (d), en el JSON
@cache
def absent_report() -> str:
    mt, _, marks, _ = scene(0)
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    players["P2"][:] = np.nan
    return report_json(match_report(sm_of(mt.t, players), play=PlayPoints("marks", marks)))


@cache
def isolated_frames_report() -> str:
    """P2 sólo se ve en fotogramas sueltos (uno sí y uno no): la pareja coincide, pero sin velocidad de los dos."""
    mt = scene(0)[0]
    players = {p: mt.players_xy[p][:750].copy() for p in PIDS}
    players["P2"][1::2] = np.nan
    return report_json(match_report(sm_of(mt.t[:750], players), play=PlayPoints("marks", ((0.0, 10.0),))))


def test_sc13_jugador_ausente():
    rep = json.loads(absent_report())
    why = missing_of(rep)
    assert rep["players"]["P2"]["tactics"] is None and why["/players/P2/tactics"] == "player_absent"
    assert rep["teams"]["T1"]["tactics"] is None and why["/teams/T1/tactics"] == "player_absent"
    assert rep["players"]["P2"]["play"] is None and why["/players/P2/play"] == "player_absent"
    assert rep["teams"]["T1"]["play"] is None and why["/teams/T1/play"] == "player_absent"
    assert rep["teams"]["T2"]["tactics"] is not None


def test_sc13_sin_posicion_de_juego():
    rep = json.loads(report_text("J0P2"))
    assert rep["players"]["P2"]["play"]["tactics"] is None
    assert missing_of(rep)["/players/P2/play/tactics"] == "no_play_position"
    assert rep["players"]["P2"]["tactics"]["data_s"] > 0


def test_sc13_pareja_que_nunca_coincide():
    rep = json.loads(never_together_report())
    validate_report(rep)
    team = rep["teams"]["T1"]["play"]["tactics"]
    base = "/teams/T1/play/tactics"
    why = missing_of(rep)
    assert team["rope"]["mean_sep_m"] is None and why[f"{base}/rope/mean_sep_m"] == "no_common_frames"
    for state in ("narrow", "on_rope", "wide"):
        assert team["rope"]["pct"][state] is None and why[f"{base}/rope/pct/{state}"] == "no_pair_data"
    assert team["joint"]["pct"] is None and why[f"{base}/joint/pct"] == "no_pair_velocity"


def test_sc13_pareja_que_solo_coincide_en_fotogramas_sueltos():
    rep = json.loads(isolated_frames_report())
    for node, base in ((rep["teams"]["T1"]["tactics"], "/teams/T1/tactics"),
                       (rep["teams"]["T1"]["play"]["tactics"], "/teams/T1/play/tactics")):
        assert node["rope"]["mean_sep_m"] > 0 and node["joint"]["pct"] is None
        assert node["joint"]["no_velocity_frames"] > 0 and node["joint"]["data_s"] == 0.0
        assert missing_of(rep)[f"{base}/joint/pct"] == "no_pair_velocity"


# --------------------------------------------------------------------------------------------- SC17/SC18: versiones
def test_sc18_un_1_3_valida_y_no_admite_la_tactica():
    rep = json.loads(match_views(0)["marks"])
    old = to_v13(json.loads(match_views(0)["marks"]))
    validate_report(old)
    for mutate in (lambda d: d["players"]["P1"].__setitem__("tactics", rep["players"]["P1"]["tactics"]),
                   lambda d: d["meta"]["params"].__setitem__("tactics", LIMITS),
                   lambda d: d.__setitem__("missing", [{"path": "/x", "reason": "no_pair_velocity"}])):
        bad = json.loads(json.dumps(old))
        mutate(bad)
        with pytest.raises(ValueError):
            validate_report(bad)
