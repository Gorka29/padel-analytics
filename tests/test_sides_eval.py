"""T-312: `sides_eval.py` reparte los trabajos como dice el diseño. Nunca genera ni mide las semillas de reserva: se
sustituye el reparto entre procesos y sólo se miran los trabajos."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from side_scenarios import partner_heat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import sides_eval

from padel.tracking.clothing import ClothingDecision
from padel.tracking.players import PlayerTrack
from padel.tracking.sides import SideDecision
from padel.types import PLAYER_IDS


def _jobs(monkeypatch, argv: list[str]) -> list[tuple]:
    seen: list[tuple] = []
    monkeypatch.setattr(sides_eval, "run", lambda jobs, workers: seen.extend(jobs) or [])
    monkeypatch.setattr(sides_eval, "report", lambda scenarios, results: [])
    sides_eval.main(argv)
    return seen


def test_dev_runs_the_criterion_scenarios_on_seeds_0_to_19(monkeypatch):
    jobs = _jobs(monkeypatch, ["dev"])
    assert {j[0] for j in jobs} == set(sides_eval.CRITERION)
    assert {j[1] for j in jobs} == set(range(20)) and {j[2] for j in jobs} == {0.0, 2.0}
    assert len(jobs) == len(set(jobs)) == 20 * 20 * 2


def test_the_criterion_includes_sc15_and_sc16_and_sc13_has_the_three_scenarios():
    assert {sides_eval.split_name(n) for n in sides_eval.SC15} == {(k, p) for k in ("a", "c", "d1") for p in (2, 5)}
    assert {sides_eval.split_name(n) for n in sides_eval.SC16} == {(k, 5) for k in ("a", "c", "d1")}
    assert [sides_eval.single_percent(n) for n in sides_eval.SC16] == [3, 3, 3]
    assert {sides_eval.single_percent(n) for n in (*sides_eval.SC15, "c_loss", "c_doubt", "mix")} == {None}
    assert {*sides_eval.SC15, *sides_eval.SC16} <= set(sides_eval.CRITERION)
    assert {"a_loss", "c_loss", "d1_loss"} <= set(sides_eval.EXTRA)
    assert sides_eval.split_name("c_loss") == ("c", 10) and sides_eval.split_name("c_doubt") == ("c_doubt", None)


def test_sc16_loses_single_frames_after_the_bursts(monkeypatch):
    n = 20000
    match = SimpleNamespace(t=np.arange(n) / 30.0, observed=None, points=[], manual={})
    monkeypatch.setattr(sides_eval, "side_match", lambda seed, kind, *fps: match)
    monkeypatch.setattr(sides_eval, "burst_losses", lambda *a: {p: np.zeros((n, 2)) for p in PLAYER_IDS})
    seen = []
    monkeypatch.setattr(sides_eval, "tracked", lambda t, observed, seed, noise: seen.append(observed) or (0, 0, []))
    monkeypatch.setattr(sides_eval, "review_sides", lambda track, s, **kw: (track, []))
    monkeypatch.setattr(sides_eval, "_summary", lambda *a: {})
    sides_eval.match_job(("d1_loss5s3", 7, 2.0))
    for i, p in enumerate(PLAYER_IDS):
        want = np.random.default_rng((7, 312, 9, i)).random(n) < 0.03
        np.testing.assert_array_equal(np.isnan(seen[0][p]).all(axis=1), want)
        assert 0.02 < want.mean() < 0.04


def test_sc16_lines():
    broken = _result(new=_side(wrong=(7, 0)))
    for name in ("c_loss5s3", "d1_loss5s3"):
        assert "SC16" in _line(name, [broken]) and _line(name, [broken] * 2).split("mal ")[1].startswith("2 cumple")
        assert _line(name, [broken] * 3).split("mal ")[1].startswith("3 NO CUMPLE")
    line = _line("a_loss5s3", [_result(new=_side(20.0))])  # (a) va sin umbral
    assert "SC16" in line and "0/1, máximo 20.00 %" in line and "cumple" not in line.lower()


def test_fps_is_an_option_of_dev(monkeypatch):
    jobs = _jobs(monkeypatch, ["dev", "--scenario", "a", "--seeds", "0-4", "--fps", "15"])
    assert len(jobs) == 10 and {j[3] for j in jobs} == {15.0}
    for argv in (["dev", "--scenario", "t306", "--fps", "15"], ["reserve", "--fps", "15"]):
        with pytest.raises(SystemExit):
            _jobs(monkeypatch, argv)


@pytest.mark.parametrize(("name", "fraction"), [("c_loss2", 0.02), ("d1_loss5", 0.05), ("a_loss", 0.10), ("c", None)])
def test_a_match_job_loses_what_its_name_says(monkeypatch, name, fraction):
    lost, match = [], SimpleNamespace(t=np.arange(3.0), observed="todo", points=[], manual={})
    monkeypatch.setattr(sides_eval, "side_match", lambda seed, kind, *fps: match)
    monkeypatch.setattr(sides_eval, "burst_losses", lambda observed, t, seed, f: lost.append(f) or "recortado")
    seen = []
    monkeypatch.setattr(sides_eval, "tracked", lambda t, observed, seed, noise: seen.append(observed) or (0, 0, []))
    monkeypatch.setattr(sides_eval, "review_sides", lambda track, s, **kw: (track, []))
    monkeypatch.setattr(sides_eval, "_summary", lambda *a: {})
    sides_eval.match_job((name, 3, 2.0))
    assert lost == ([] if fraction is None else [pytest.approx(fraction)])
    assert seen == ["todo" if fraction is None else "recortado"]


# ---------------------------------------------------------------------------- medidas sobre resultados sintéticos


def _track(n: int = 600):
    t = np.arange(n) / 30.0
    pos = {p: np.tile([2.0 + 2 * i, 5.0 + 4 * i], (n, 1)) for i, p in enumerate(PLAYER_IDS)}
    boxes = {p: np.c_[v, v + 1.0] for p, v in pos.items()}
    return PlayerTrack(times=t, frames=np.arange(n), positions=pos, side_changes=[], bboxes=boxes)


def _origin(n: int = 600):
    out = {p: np.full(n, i) for i, p in enumerate(PLAYER_IDS)}
    out["P1"][: n // 4] = 1  # un cuarto del tiempo, sobre su compañero
    out["P2"][: n // 4] = 0
    out["P3"][-10:] = 3
    return out


def test_wrong_counts_the_frames_on_another_person():
    origin = _origin()
    origin["P4"][:5] = -1  # sin detección no cuenta
    assert sides_eval._wrong(origin, "T1") == 300 and sides_eval._wrong(origin, "T2") == 10


def test_heat_and_seconds_match_the_frozen_heat_and_flag_a_name_without_data():
    track, origin, points = _track(), _origin(), [(2.0, 18.0)]
    heat, seconds = sides_eval._heat_seconds(track, origin, points)
    frozen = partner_heat(track, origin, points, sides_eval.CALIB)
    assert heat == [frozen[p] for p in PLAYER_IDS] and heat[0] > 0.1 and min(seconds) > 15
    track.positions["P4"][:] = np.nan
    heat, seconds = sides_eval._heat_seconds(track, origin, points)
    assert heat[3] == 0.0 and seconds[3] == 0.0


def test_summary_of_a_track(monkeypatch):
    monkeypatch.setattr(sides_eval, "origin_frames", lambda track, frames: _origin())
    base, other = _track(), _track()
    other.positions["P1"][0] += 1.0
    decisions = [SideDecision("T1", "assumed", 0, None, 1.0)]
    got = sides_eval._summary(other, base, [], [(2.0, 18.0)], decisions)
    assert got["kinds"] == {"T1": ["assumed"], "T2": []} and got["same"] is False and got["rivals"] == 0
    assert got["wrong"] == {"T1": 300, "T2": 10} and got["heat"][0] == got["heat"][1] > 10
    assert len(got["seconds"]) == 4 and min(got["seconds"]) > 15
    measured = {"heat": "ya medido"}
    again = sides_eval._summary(base, base, [], [], [], measured)
    assert again == {"heat": "ya medido", "kinds": {"T1": [], "T2": []}, "same": True}


def _side(heat=0.0, wrong=(0, 0), kinds=((), ()), seconds=100.0, same=None):
    heats = list(heat) if isinstance(heat, tuple) else [heat] * 4
    secs = list(seconds) if isinstance(seconds, tuple) else [seconds] * 4
    return {"heat": heats, "seconds": secs, "wrong": {"T1": wrong[0], "T2": wrong[1]},
            "kinds": {"T1": list(kinds[0]), "T2": list(kinds[1])},
            "same": "assumed" not in (*kinds[0], *kinds[1]) if same is None else same, "rivals": 0}


def _result(name="a", seed=0, main=None, new=None, manual=None):
    res = {"job": (name, seed, 0.0), "fixes": 0, "main": main or _side(), "new": new or _side()}
    return res if manual is None else {**res, "manual": manual}


def _line(name, results, k=0, **kw) -> str:
    return sides_eval.report_scenario(name, 0.0, results, **kw)[k]


def test_a_name_without_data_does_not_count_as_fixed():
    empty = _side(seconds=(100.0, 100.0, 100.0, 0.0))
    assert "los cuatro <= 5 %: 0/1" in _line("a", [_result(new=empty)], 1)
    assert "los cuatro <= 5 %: 0/1" in _line("a_loss2", [_result(new=empty)])
    assert "T2 <= 5 %: 0/1" in _line("e_fast", [_result(new=empty)])
    assert "a mano, los cuatro <= 5 %: 0/1" in _line("d2", [_result(manual=empty)], 1)


def test_sc1_to_sc3_lines():
    bad = _result(main=_side(30.0, (5, 0)), new=_side(2.0, kinds=(("assumed",), ())))
    lines = sides_eval.report_scenario("a", 0.0, [bad])
    assert lines[0].endswith("cumple") and "20 %: 1/1" in lines[0]
    assert "<= 5 %: 1/1, máximo 2.00 %; correcciones 1 cumple" in lines[1]
    assert lines[2].endswith("acierta siempre 0, de ellas sin tocar 0 sin casos")
    assert _line("a", [_result()], 2).endswith("sin tocar 1 cumple")
    assert _line("a", [_result(new=_side(kinds=(("assumed",), ())))], 2).endswith("NO CUMPLE")


def test_sc4_to_sc8_lines():
    touched = _result(new=_side(kinds=(("assumed",), ())))
    assert _line("b", [_result()]).endswith("1/1 cumple") and _line("c", [touched]).endswith("0/1 NO CUMPLE")
    assert _line("c_doubt", [touched]).endswith("sin correcciones 0/1 NO CUMPLE")
    assert _line("c_doubt", [_result(main=_side(wrong=(1, 0)))]).endswith("0/0 sin casos")
    real = _side(kinds=(("real",), ("real",)))
    assert _line("d1", [_result(new=real)]).endswith("cumple") and "NO" not in _line("d1", [_result(new=real)])
    assert _line("d1", [_result()]).endswith("NO CUMPLE")
    silent = _result(new=_side(wrong=(3, 0)), manual=_side())
    assert "en silencio 1 NO CUMPLE" in _line("d2", [silent])
    nobody = _result(main=_side(wrong=(1, 1)), manual=_side())
    assert "parejas con main acertando 0/2" in _line("d2", [nobody]) and "sin casos" in _line("d2", [nobody])
    unsided = _result(new=_side(kinds=(("unknown",), ())))
    assert "1/1 cumple; T2 <= 5 %: 1/1" in _line("e_slow", [unsided])


def test_sc15_counts_the_pairs_that_main_had_right():
    broken = _result(new=_side(wrong=(7, 0)))
    already = _result(main=_side(wrong=(1, 1)), new=_side(wrong=(9, 9)))
    assert "bien en main 2/4; de ellas con nombres mal 1 cumple" in _line("c_loss2", [broken, already])
    assert _line("c_loss2", [broken, broken]).split("mal ")[1].startswith("2 NO CUMPLE")
    assert _line("d1_loss5", [broken, broken]).split("mal ")[1].startswith("2 cumple")
    assert _line("d1_loss5", [broken] * 3).split("mal ")[1].startswith("3 NO CUMPLE")
    assert "mal 0 sin casos" in _line("c_loss5", [already])
    good, bad = _result(), _result(new=_side(9.0))
    assert _line("a_loss5", [good] * 18 + [bad] * 2).endswith("18/20, máximo 9.00 % cumple")
    assert _line("a_loss5", [good] * 17 + [bad] * 3).endswith("NO CUMPLE")
    assert _line("a_loss2", [good] * 19 + [_result(new=_side(16.0))]).endswith("NO CUMPLE")


def test_sc13_and_sc14_lines_have_their_own_rules():
    broken = _result(new=_side(wrong=(7, 0)))
    for name in ("a_loss", "c_loss", "d1_loss"):
        lines = sides_eval.report_scenario(name, 0.0, [broken])
        assert all("SC13" in line and "cumple" not in line.lower() for line in lines), name
    assert "de ellas con nombres mal 1" in _line("d1_loss", [broken])
    assert _line("a", [_result()], fps=15.0).endswith("SC14 a 15 fps: los cuatro <= 5 %: 1/1, máximo 0.00 % cumple")
    assert _line("a", [_result(new=_side(6.0))], fps=25.0).endswith("NO CUMPLE")


def test_report_reads_the_fps_from_the_jobs_and_says_the_least_data():
    res = _result(new=_side(seconds=(12.5, 100.0, 100.0, 100.0)))
    res["job"] = ("a", 0, 0.0, 25.0)
    lines = sides_eval.report(["a"], [res])
    assert any("SC14 a 25 fps" in line for line in lines)
    assert lines[-1] == "mapa de juego: el nombre con menos datos tiene 12.5 s; nombres sin datos: 0"


@pytest.mark.parametrize(("blocked", "moved", "verdict"), [(0, 0, "sin casos"), (1, 0, "cumple"),
                                                           (1, 3, "NO CUMPLE")])
def test_sc11_line(blocked, moved, verdict):
    res = {"job": ("clothing", sides_eval.CLOTHING[0], 0, 0.0), "touched": moved, "kinds": ["blocked"] * blocked,
           "secured": 1}
    lines = [line for line in sides_eval.report(["clothing"], [res]) if "comparten None) 0 px" in line]
    assert lines[0].endswith(f"asegurado {moved} {verdict}")


def test_clothing_job_counts_what_changes_inside_the_secured_stretch(monkeypatch):
    dressed, out = _track(100), _track(100)
    out.positions["P1"][15:25] += 1.0  # 5 fotogramas dentro de lo asegurado (20–24)
    out.positions["P3"][20:40] += 1.0  # T2 no está asegurada
    secured = ClothingDecision(20, 20, 24, PLAYER_IDS, True, {"T1": True, "T2": False}, "ok", False)
    match = SimpleNamespace(t=dressed.times, observed=None, truth=None)
    tracker = SimpleNamespace(update=lambda fd: None, result=lambda: None)
    monkeypatch.setattr(sides_eval, "side_match", lambda seed, kind: match)
    monkeypatch.setattr(sides_eval, "mix_frames", lambda *a: [])
    monkeypatch.setattr(sides_eval, "PlayerTracker", lambda *a, **kw: tracker)
    monkeypatch.setattr(sides_eval, "describe_frames", lambda *a, **kw: [])
    monkeypatch.setattr(sides_eval, "review_clothing", lambda *a: (dressed, [secured]))
    monkeypatch.setattr(sides_eval, "review_sides",
                        lambda *a, **kw: (out, [SideDecision("T1", "blocked", 20, None, 1.0)]))
    got = sides_eval.clothing_job(("clothing", (None, "d2"), 0, 0.0))
    assert (got["touched"], got["kinds"], got["secured"]) == (5, ["blocked"], 1)


@pytest.mark.parametrize("seeds", ["600-619", "0-20", "600", "19-600"])
def test_dev_rejects_any_other_seed(monkeypatch, seeds):
    with pytest.raises(SystemExit):
        _jobs(monkeypatch, ["dev", "--seeds", seeds])


def test_reserve_is_the_criterion_on_8200_to_8219_and_takes_no_choice(monkeypatch):
    jobs = _jobs(monkeypatch, ["reserve"])
    assert {j[0] for j in jobs} == set(sides_eval.CRITERION) and {j[1] for j in jobs} == set(range(8200, 8220))
    with pytest.raises(SystemExit):
        _jobs(monkeypatch, ["reserve", "--seeds", "0-1"])


def test_a_scenario_can_be_chosen(monkeypatch):
    jobs = _jobs(monkeypatch, ["dev", "--scenario", "a", "t306", "--seeds", "3-4"])
    assert {j[0] for j in jobs} == {"a", "t306"}
    assert {j[-2] for j in jobs} == {3, 4}
