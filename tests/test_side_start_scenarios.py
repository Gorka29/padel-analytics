"""T-315: los escenarios forzados (`side_start_scenarios`) y lo que `sides_eval.py` hace con ellos.

No genera ni mide las semillas 600–619 ni las 8200–8219."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from side_scenarios import side_match
from side_start_scenarios import FORCED, crossed, force, instants, long_match

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import sides_eval

from padel.tracking.players import PlayerTrack
from padel.tracking.sides import SideDecision
from padel.types import PLAYER_IDS, TEAMS

FPS = 10.0
_HOME = {"P1": (2.5, 7.0), "P2": (7.5, 3.0), "P3": (2.5, 13.0), "P4": (7.5, 17.0)}  # cada uno en su lado natural


def _track(seconds: float = 620.0):
    """Cuatro quietos en su sitio y T1 cruzada de verdad (para sacar) de 6 a 12 s: `(track, origen)`."""
    t = np.arange(round(seconds * FPS)) / FPS
    pos = {p: np.tile(np.array(_HOME[p]), (len(t), 1)) for p in PLAYER_IDS}
    serve = (t >= 6.0) & (t < 12.0)
    pos["P1"][serve, 0], pos["P2"][serve, 0] = 7.5, 2.5
    boxes = {p: np.c_[v, v + 1.0] for p, v in pos.items()}
    track = PlayerTrack(times=t, frames=np.arange(len(t)), positions=pos, side_changes=[], bboxes=boxes)
    return track, {p: np.full(len(t), i) for i, p in enumerate(PLAYER_IDS)}


def _copy(track, origin):
    return ({p: track.positions[p].copy() for p in PLAYER_IDS}, {p: track.bboxes[p].copy() for p in PLAYER_IDS},
            {p: origin[p].copy() for p in PLAYER_IDS})


def _changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    same = (a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind == "f" else a == b
    return ~(same if a.ndim == 1 else same.all(axis=1))


def _between(t, a: float, b: float = np.inf) -> np.ndarray:
    return (t >= a) & (t < b)


def _expected(name: str, i: dict, t: np.ndarray):
    """`(ocultos, nombres cambiados, fotogramas con el cruce)` según la tabla del diseño."""
    no = np.zeros(len(t), bool)
    if name in ("start_seen", "start_doubt"):
        hidden = _between(t, i["z"] - 1.5, i["z"])
        if name == "start_doubt":
            hidden |= _between(t, i["a"] - 1.5, i["a"])
        return hidden, _between(t, i["a"], i["z"]), no
    if name in ("start_play", "lim_short", "lim_long_start", "lim_near", "lim_play_a", "lim_short_a"):
        return _between(t, i["z"], i["z"] + 1.5), no, t < i["x"] + 2.0
    if name in ("lim_hidden", "lim_hidden_as_study", "lim_short_hidden"):
        return _between(t, i["x"], i["x"] + 1.5), no, t < i["x"]
    if name == "lim_real_error":
        return _between(t, i["z"] - 1.5, i["z"]), _between(t, i["z"]), t > i["c"]
    if name == "lim_end":
        return _between(t, i["z"] - 8.5, i["z"] - 7.0), no, t > i["z"] - 2.0
    hidden = _between(t, i["a"] - 8.5, i["a"] - 7.0) | _between(t, i["b"] + 7.0, i["b"] + 8.5)
    return hidden, no, (t > i["a"] - 2.0) & (t < i["b"] + 2.0)


@pytest.mark.parametrize("team", list(TEAMS))
@pytest.mark.parametrize("name", list(FORCED))
def test_force_changes_only_the_pair_at_the_instants_asked(name, team):
    track, origin = _track()
    before = _copy(track, origin)
    out, who = force(name, 3, team, track, origin)
    for got, want in zip(_copy(track, origin), before, strict=True):  # la entrada no se muta
        for p in PLAYER_IDS:
            np.testing.assert_array_equal(got[p], want[p])
    hidden, renamed, moved = _expected(name, instants(name, 3, team, float(track.times[-1])), track.times)
    p, q = TEAMS[team]
    for other in set(PLAYER_IDS) - {p, q}:
        np.testing.assert_array_equal(out.positions[other], track.positions[other])
        np.testing.assert_array_equal(out.bboxes[other], track.bboxes[other])
        np.testing.assert_array_equal(who[other], origin[other])
    for pid, mate in ((p, q), (q, p)):
        assert np.isnan(out.positions[pid][hidden]).all() and np.isnan(out.bboxes[pid][hidden]).all()
        assert (who[pid][hidden] == -1).all() and np.isfinite(out.positions[pid][~hidden]).all()
        src = renamed & ~hidden  # con el nombre cambiado, caja y origen son los del compañero
        np.testing.assert_array_equal(who[pid][src], origin[mate][src])
        np.testing.assert_array_equal(out.bboxes[pid][src], track.bboxes[mate][src])
        kept = ~renamed & ~hidden  # el cruce no toca ni cajas ni origen, ni la profundidad
        np.testing.assert_array_equal(who[pid][kept], origin[pid][kept])
        np.testing.assert_array_equal(out.bboxes[pid][kept], track.bboxes[pid][kept])
        np.testing.assert_array_equal(out.positions[pid][kept, 1], track.positions[pid][kept, 1])
        assert not _changed(out.positions[pid][kept & ~moved], track.positions[pid][kept & ~moved]).any()
    if moved.any():  # el cruce no es vacío
        assert _changed(out.positions[p][moved & ~hidden], track.positions[p][moved & ~hidden]).any()


@pytest.mark.parametrize("team", list(TEAMS))
def test_start_play_leaves_the_pair_crossed_all_the_start(team):
    """También en T1, que ya estaba cruzada de 6 a 12 s: ahí no se refleja (se volvería a su sitio)."""
    track, origin = _track()
    for name, always in (("start_play", False), ("lim_hidden", False), ("lim_hidden_as_study", True),
                         ("lim_short", False)):
        out, _ = force(name, 5, team, track, origin)
        start = track.times < instants(name, 5, team, float(track.times[-1]))["x"]
        got = crossed(out.positions, team)[start]
        if always and team == "T1":
            assert not got.all()  # la construcción del estudio devuelve a su sitio a la que ya estaba cruzada
        else:
            assert got.all(), name


def test_each_case_and_pair_draws_its_own_instants():
    assert instants("start_play", 0, "T1", 600.0) != instants("start_play", 0, "T2", 600.0)
    assert instants("lim_hidden", 7, "T2", 600.0) == instants("lim_hidden_as_study", 7, "T2", 600.0)
    for seed in range(20):
        for team in TEAMS:
            a = instants("start_seen", seed, team, 600.0)
            assert 10 <= a["a"] <= 40 and 60 <= a["z"] <= 300
            b = instants("start_play", seed, team, 600.0)
            assert 12 <= b["x"] <= 20 and 5 <= b["z"] - b["x"] <= 12
            assert 5 <= instants("lim_short", seed, team, 600.0)["x"] <= 12
    rng = np.random.default_rng((4, 315, 2, 1))
    x = rng.uniform(12, 20)
    assert instants("start_play", 4, "T2", 600.0) == {"x": x, "z": x + 2 + rng.uniform(3, 10)}


def test_long_match_chains_matches_turning_the_odd_ones():
    first, second = side_match(19, "b"), side_match(0, "b")
    m = long_match(19, "bb")
    n, walk = len(first.t), 150
    assert len(m.t) == n + walk + len(second.t)
    np.testing.assert_allclose(np.diff(m.t), 1 / 30)
    for p in PLAYER_IDS:
        np.testing.assert_array_equal(m.truth[p][:n], first.truth[p])
        np.testing.assert_allclose(m.truth[p][n + walk:], [10.0, 20.0] - second.truth[p])
        path = m.truth[p][n - 1: n + walk + 1]
        steps = np.diff(path, axis=0)
        np.testing.assert_allclose(steps, np.broadcast_to(steps[0], steps.shape), atol=1e-9)  # línea recta
        assert np.linalg.norm(steps[0]) * 30 < 8.0
    start = (n + walk) / 30
    assert m.points[24] == pytest.approx((second.points[0][0] + start, second.points[0][1] + start))
    assert long_match(19, "bbbbb").t[-1] >= 50 * 60


def test_forced_jobs_and_long_jobs(monkeypatch):
    jobs = sides_eval.jobs_for(["start_seen", "lim_end", "long"], range(2))
    assert ("start_seen", 1, 0.0) in jobs and ("lim_end", 0, 2.0) in jobs
    assert [j for j in jobs if j[0] == "long"] == [("long", k, s, 2.0) for k in ("bbbbb", "aaaaa", "abcba", "acbca")
                                                   for s in (0, 1)]
    assert sides_eval.START == ("start_seen", "start_doubt", "start_play")
    assert set(sides_eval.EXTRA) >= {n for n in FORCED if n.startswith("lim_")} | {"long"}
    seen = []
    monkeypatch.setattr(sides_eval, "forced_job", seen.append)
    monkeypatch.setattr(sides_eval, "long_job", seen.append)
    sides_eval.run_job(("lim_end", 0, 2.0))
    sides_eval.run_job(("long", "bbbbb", 0, 2.0))
    assert [j[0] for j in seen] == ["lim_end", "long"]


@pytest.mark.parametrize("seeds", [range(600, 601), range(619, 621), [0, 610]])
def test_the_spent_seeds_are_rejected_when_jobs_are_made(seeds):
    for scenarios in (["a"], ["long"], ["start_seen"]):
        with pytest.raises(ValueError, match="600"):
            sides_eval.jobs_for(scenarios, seeds)


def _decisions(team: str, *kinds: str) -> list[SideDecision]:
    return [SideDecision(team, k, 0, None, 1.0) for k in kinds]


def test_a_silent_pair_must_be_noted_once_and_leave_its_names():
    track, _ = _track(30.0)
    other, _ = _track(30.0)
    other.positions["P3"][0] += 1.0  # corrección en la OTRA pareja: no estorba
    check = sides_eval.check_silent
    assert check(track, other, _decisions("T1", "unclear_start", "manual")) == 1
    assert check(track, other, _decisions("T2", "assumed")) == 0
    for kinds in (("unclear_start", "assumed"), ("unclear_start", "unclear_start"), ("unclear_start", "real")):
        with pytest.raises(RuntimeError):
            check(track, track, _decisions("T1", *kinds))
    with pytest.raises(RuntimeError):
        check(track, other, _decisions("T2", "unclear_start"))


def _summary_of(heat, kinds=((), ())):
    return {"heat": list(heat), "seconds": [100.0] * 4, "kinds": {"T1": list(kinds[0]), "T2": list(kinds[1])},
            "same": False, "wrong": {"T1": 0, "T2": 0}, "rivals": 0}


def _case(team, main, new, kinds=((), ())):
    return {"team": team, "main": _summary_of(main), "new": _summary_of(new, kinds)}


def test_forced_lines_count_the_cases_that_get_worse():
    worse = _case("T1", (0, 0, 0, 0), (6, 0, 0, 0))
    fixed = _case("T2", (0, 0, 40, 40), (0, 5, 0, 2), ((), ("unclear_start",)))
    res = [{"job": ("start_seen", 0, 2.0), "cases": [worse, fixed]}]
    line = sides_eval.report_forced("start_seen", 2.0, res)
    assert "SC3: empeoran 1/2 NO CUMPLE" in line  # el jugador 2 sube 5,0: no es «más de 5»
    assert "<= 5 % en 1/2" in line and "comienzo dudoso 1/2" in line and "peor subida +6.0" in line
    assert "calor medio 2.0 % (main 20.0 %), máximo 6.0 % (main 40.0 %)" in line
    assert "cumple (tope 3)" in sides_eval.report_forced("lim_short", 2.0, res)
    assert "cumple" not in sides_eval.report_forced("lim_short", 0.0, res).lower()
    assert "cumple" not in sides_eval.report_forced("lim_end", 2.0, res).lower()
    lines = sides_eval.report(["start_seen"], res)
    assert any(line.startswith("  start_seen s0 2px T1:") for line in lines)


def test_long_lines_say_how_many_pairs_stay_silent_and_why():
    res = [{"job": ("long", "abcba", s, 2.0), "minutes": 61.0, "before": _summary_of((30, 0, 0, 0)),
            "after": _summary_of((0, 0, 9, 0), (("unknown",), ("unclear_start",) if s else ("assumed",)))}
           for s in (0, 1)]
    (line,) = sides_eval.report_long(res)
    assert "long abcba 2 px SC10: 61–61 min" in line and "comienzo dudoso 1/4, «no se sabe» 2/4" in line
    assert "correcciones 1" in line and "calor máximo 9.0 % (main 30.0 %)" in line


def test_a_forced_job_runs_the_tracker_once_for_both_pairs(monkeypatch):
    track, origin = _track(620.0)
    calls = []
    match = SimpleNamespace(t=track.times, observed=None, points=[(20.0, 600.0)])
    monkeypatch.setattr(sides_eval, "side_match", lambda seed, kind: calls.append(kind) or match)
    monkeypatch.setattr(sides_eval, "tracked", lambda *a: calls.append("tracker") or ([], track, []))
    monkeypatch.setattr(sides_eval, "origin_frames", lambda tr, frames: origin)
    monkeypatch.setattr(sides_eval, "review_sides", lambda tr, s, **kw: (tr, []))
    res = sides_eval.run_job(("lim_play_a", 0, 2.0))
    assert calls == ["a", "tracker"] and [c["team"] for c in res["cases"]] == ["T1", "T2"]
    assert all(c["new"]["same"] for c in res["cases"])
