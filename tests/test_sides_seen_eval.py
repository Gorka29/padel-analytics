"""T-318: las medidas de `sides_eval.py` (las dos reglas, los vídeos medios y largos, `seen` y el rechazo de semillas).
Nunca genera ni mide el ensayo ni las reservas: se sustituyen el reparto entre procesos o los procesos mismos."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_tracking_sides import as_track, both_gone, rename, still
from test_tracking_sides_seen import walk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import sides_eval

from padel.tracking import sides
from padel.tracking.players import PlayerTrack
from padel.tracking.sides import SideDecision
from padel.types import PLAYER_IDS, TEAMS

SHORT = ["a", "a_loss2", "a_loss5", "d1_loss5"]


def _runs(monkeypatch, argv: list[str]) -> list[tuple[list[tuple], range]]:
    calls: list[tuple[list[tuple], range]] = []

    def fake(jobs, workers, allowed=sides_eval.DEV_SEEDS, out=None):
        calls.append((list(jobs), allowed))
        for job in jobs if out is not None else ():
            sides_eval.save(out, job, {"job": job})
        return []

    monkeypatch.setattr(sides_eval, "run", fake)
    monkeypatch.setattr(sides_eval, "report", lambda scenarios, results: [])
    sides_eval.main(argv)
    return calls


def test_seen_dev_is_d1_loss5_on_9600_to_9679(monkeypatch):
    ((jobs, allowed),) = _runs(monkeypatch, ["seen", "dev"])
    assert {j[0] for j in jobs} == {"d1_loss5"} and {j[1] for j in jobs} == set(range(9600, 9680))
    assert {j[2] for j in jobs} == {0.0, 2.0} and len(jobs) == len(set(jobs)) == 160
    assert allowed == range(9600, 9680)


def test_seen_trial_runs_each_half_on_its_own(monkeypatch, tmp_path):
    calls = _runs(monkeypatch, ["seen", "trial", "--out", str(tmp_path)])
    assert [sorted({j[1] for j in jobs}) for jobs, _ in calls] == [list(range(9800, 9820)), list(range(9820, 9840))]
    for jobs, allowed in calls:
        assert {j[0] for j in jobs} == set(SHORT) and len(jobs) == 4 * 20 * 2
        assert {j[1] for j in jobs} <= set(allowed) and set(allowed) <= set(range(9800, 9840))


def test_seen_reserve_is_the_criterion_and_d1_loss_on_9200_to_9219(monkeypatch, tmp_path):
    ((jobs, allowed),) = _runs(monkeypatch, ["seen", "reserve", "--out", str(tmp_path)])
    assert {j[0] for j in jobs} == {*sides_eval.CRITERION, "d1_loss"}
    assert {j[1] for j in jobs} == set(range(9200, 9220)) and allowed == range(9200, 9220)


@pytest.mark.parametrize("argv", [["seen", "dev", "--seeds", "0-1"], ["seen", "trial", "--scenario", "a"],
                                  ["seen", "reserve", "--seeds", "9200-9201"], ["seen", "otra"], ["seen"],
                                  ["seen", "trial"], ["seen", "reserve"], ["seen", "dev", "--out", "x"]])
def test_seen_takes_no_choice_of_seeds_or_scenarios(monkeypatch, argv):
    """Y `--out` es obligatorio en el ensayo y la reserva, y sólo vale en ellos."""
    monkeypatch.setattr(sides_eval, "run", _NoPool)
    with pytest.raises(SystemExit):
        sides_eval.main(argv)


# ------------------------------------------------------------------------------------------- a prueba de cortes


class _InlinePool:
    """El reparto entre procesos, en este mismo proceso y en orden."""

    def __init__(self, workers, initializer=None, initargs=()):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, jobs):
        return map(fn, jobs)


def _fake_matches(monkeypatch, cut_after: int | None = None) -> list[tuple]:
    """Sustituye los partidos y el informe; con `cut_after`, la ejecución se corta tras ese número de partidos. Los
    cortes se prueban con `seen trial`, cuyas semillas ya están gastadas: con partidos simulados no hay rechazo."""
    monkeypatch.setattr(sides_eval, "NEVER", ())
    done: list[tuple] = []

    def job_result(job):
        if cut_after is not None and len(done) == cut_after:
            raise KeyboardInterrupt
        done.append(job)
        return {"job": job}

    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _InlinePool)
    monkeypatch.setattr(sides_eval, "base_source", lambda: "fuente")
    monkeypatch.setattr(sides_eval, "run_job", job_result)
    monkeypatch.setattr(sides_eval, "report",
                        lambda scenarios, results: [f"MEDIDA {len(results)} {results[0]['job']}"])
    return done


def _trial(out) -> None:
    sides_eval.main(["seen", "trial", "--out", str(out), "--workers", "1"])


def test_a_trial_cut_half_way_shows_no_figure_and_resumes_only_what_is_missing(monkeypatch, tmp_path, capsys):
    out = tmp_path / "ensayo"
    first = _fake_matches(monkeypatch, cut_after=170)  # ya dentro de la segunda mitad
    with pytest.raises(KeyboardInterrupt):
        _trial(out)
    shown = capsys.readouterr()
    assert "MEDIDA" not in shown.out + shown.err and "0/320" in shown.err
    assert len(list(out.glob("*.pkl"))) == 170

    second = _fake_matches(monkeypatch)
    _trial(out)
    shown = capsys.readouterr()
    assert "170/320" in shown.err
    assert len(second) == 150 and not set(first) & set(second) and len(set(first) | set(second)) == 320
    lines = [x for x in shown.out.splitlines() if x.startswith(("==", "MEDIDA"))]
    assert lines == ["== seen trial, semillas 9800–9819", "MEDIDA 160 ('d1_loss5', 9800, 0.0)",
                     "== seen trial, semillas 9820–9839", "MEDIDA 160 ('d1_loss5', 9820, 0.0)"]

    third = _fake_matches(monkeypatch)  # con todo guardado, sólo se vuelve a publicar
    _trial(out)
    assert third == [] and capsys.readouterr().out == shown.out


def test_the_stamp_keeps_the_command_the_commit_and_both_sha256(monkeypatch, tmp_path):
    _fake_matches(monkeypatch)
    _trial(tmp_path)
    stamp = json.loads((tmp_path / "orden.json").read_text(encoding="utf-8"))
    assert stamp["orden"] == "seen trial" and len(stamp["commit"]) == 40
    assert stamp["sides_sha256"] == hashlib.sha256(Path(sides.__file__).read_bytes()).hexdigest()
    assert stamp["script_sha256"] == hashlib.sha256(Path(sides_eval.__file__).read_bytes()).hexdigest()


@pytest.mark.parametrize("what", ["sides", "script", "orden"])
def test_another_rule_script_or_command_cannot_reuse_the_directory(monkeypatch, tmp_path, what):
    out = tmp_path / "ensayo"
    _fake_matches(monkeypatch, cut_after=5)
    with pytest.raises(KeyboardInterrupt):
        _trial(out)
    done = _fake_matches(monkeypatch)
    other = tmp_path / "otro.py"
    other.write_text("otro", encoding="utf-8")
    if what == "sides":
        monkeypatch.setattr(sides, "__file__", str(other))
    elif what == "script":
        monkeypatch.setattr(sides_eval, "__file__", str(other))
    with pytest.raises(RuntimeError, match=what):
        sides_eval.main(["seen", "reserve" if what == "orden" else "trial", "--out", str(out)])
    assert done == []


def test_results_without_their_stamp_are_an_error(monkeypatch, tmp_path):
    done = _fake_matches(monkeypatch)
    sides_eval.save(tmp_path, ("a", 9500, 0.0), {"job": ("a", 9500, 0.0)})
    with pytest.raises(RuntimeError, match="orden.json"):
        _trial(tmp_path)
    assert done == []


def test_a_match_cut_while_it_is_saved_is_not_taken_as_done(monkeypatch, tmp_path):
    def cut(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(sides_eval.os, "replace", cut)
    with pytest.raises(KeyboardInterrupt):
        sides_eval.save(tmp_path, ("a", 9500, 0.0), {"job": ("a", 9500, 0.0)})
    assert not list(tmp_path.glob("*.pkl"))


def test_dev_passes_no_other_seeds_to_run(monkeypatch):
    ((jobs, allowed),) = _runs(monkeypatch, ["dev", "--scenario", "a"])
    assert allowed == range(20) and {j[1] for j in jobs} == set(range(20))


def test_the_new_long_scenarios_are_extra_at_2_px_and_the_long_one_only_on_0_to_4(monkeypatch):
    ((jobs, _),) = _runs(monkeypatch, ["dev", "--scenario", "mid_real_loss5", "long_real_loss5"])
    assert {"mid_real_loss5", "long_real_loss5"} <= set(sides_eval.EXTRA)
    mid = [j for j in jobs if j[0] == "mid_real_loss5"]
    long = [j for j in jobs if j[0] == "long_real_loss5"]
    assert sorted(j[1] for j in mid) == list(range(20)) and sorted(j[1] for j in long) == list(range(5))
    assert {j[2] for j in jobs} == {2.0}
    with pytest.raises(SystemExit):
        _runs(monkeypatch, ["dev", "--scenario", "mid_real_loss5", "--fps", "15"])


# ------------------------------------------------------------------------------------------- rechazo de semillas


class _NoPool:
    def __init__(self, *a, **kw):
        raise AssertionError("no debe lanzar ningún proceso")


@pytest.mark.parametrize("job", [("d1_loss5", 8200, 2.0), ("d1_loss5", 9200, 2.0), ("d1_loss5", 9300, 2.0),
                                 ("d1_loss5", 9459, 2.0), ("d1_loss5", 9500, 2.0), ("d1_loss5", 600, 2.0),
                                 ("long", "bbbbb", 8200, 2.0), ("t306", "a1", 9300, 0.0),
                                 ("clothing", (None, "a"), 9200, 0.0)])
def test_run_rejects_a_seed_that_its_command_does_not_admit(monkeypatch, job):
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(sides_eval, "base_source", _NoPool)
    with pytest.raises(ValueError, match="semillas"):
        sides_eval.run([("a", 0, 0.0), job], 1)


@pytest.mark.parametrize(("seed", "allowed"), [(9200, range(9600, 9680)), (9300, range(9200, 9220)),
                                               (9500, range(9600, 9680)), (8200, range(9500, 9540))])
def test_run_rejects_it_also_under_seen(monkeypatch, seed, allowed):
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _NoPool)
    with pytest.raises(ValueError, match="semillas"):
        sides_eval.run([("d1_loss5", seed, 2.0)], 1, allowed=allowed)


@pytest.mark.parametrize("seed", [9500, 9539, 8200, 600, 9300, 9459, 9800, 9839])
def test_a_spent_or_postponed_seed_is_rejected_even_if_the_command_admits_it(monkeypatch, seed):
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(sides_eval, "base_source", _NoPool)
    with pytest.raises(ValueError, match="semillas"):
        sides_eval.run([("d1_loss5", seed, 2.0)], 1, allowed=range(seed, seed + 1))


@pytest.mark.parametrize(("seed", "own"), [(9800, "trial"), (9839, "trial"), (9200, "reserve")])
def test_the_seeds_of_the_trial_and_the_reserve_only_run_under_their_command(monkeypatch, seed, own):
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(sides_eval, "base_source", _NoPool)
    others = [sides_eval.DEV_SEEDS, *(half for name, (_, halves) in sides_eval.SEEN.items() if name != own
                                      for half in halves)]
    for allowed in others:
        with pytest.raises(ValueError, match="semillas"):
            sides_eval.run([("d1_loss5", seed, 2.0)], 1, allowed=allowed)


def test_the_spent_trial_command_does_not_launch_any_process(monkeypatch, tmp_path):
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _NoPool)
    monkeypatch.setattr(sides_eval, "base_source", _NoPool)
    with pytest.raises(ValueError, match="semillas"):
        sides_eval.main(["seen", "trial", "--out", str(tmp_path)])


def test_the_old_reserve_command_is_rejected_by_run(monkeypatch):
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", _NoPool)
    with pytest.raises(ValueError, match="semillas"):
        sides_eval.main(["reserve"])


def test_run_loads_the_previous_rule_once_and_hands_it_to_the_processes(monkeypatch):
    seen = {}

    class Pool:
        def __init__(self, workers, initializer=None, initargs=()):
            seen.update(initializer=initializer, initargs=initargs)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, jobs):
            return [j for j in jobs]

    calls = []
    monkeypatch.setattr(sides_eval, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(sides_eval, "base_source", lambda: calls.append(1) or "fuente")
    assert sides_eval.run([("a", 0, 0.0), ("a", 1, 0.0)], 2) == [("a", 0, 0.0), ("a", 1, 0.0)]
    assert calls == [1] and seen == {"initializer": sides_eval.load_base, "initargs": ("fuente",)}


# ------------------------------------------------------------------------------------------- la regla anterior


def test_the_previous_rule_comes_from_git_show_of_the_base(monkeypatch):
    assert sides_eval.BASE_SHA.startswith("0ce6a09") and len(sides_eval.BASE_SHA) == 40
    asked = []

    def fake(argv, **kw):
        asked.append(argv)
        return SimpleNamespace(returncode=0, stdout="x = 1", stderr="")

    monkeypatch.setattr(sides_eval.subprocess, "run", fake)
    assert sides_eval.base_source() == "x = 1"
    assert asked[0][-2:] == ["show", f"{sides_eval.BASE_SHA}:src/padel/tracking/sides.py"]


def test_an_unreadable_previous_rule_is_an_error():
    with pytest.raises(RuntimeError, match="regla anterior"):
        sides_eval.base_source("0" * 40)


def test_the_previous_rule_is_a_separate_module(monkeypatch):
    monkeypatch.setattr(sides_eval, "_BASE", None)
    sides_eval.load_base(Path(sides.__file__).read_text(encoding="utf-8"))
    assert isinstance(sides_eval._BASE, types.ModuleType) and sides_eval._BASE is not sides
    assert sides_eval._BASE._attribute is not sides._attribute


# ------------------------------------------------------------------------------------------- las duraciones


def _times(frames: int, fps: float = 30.0) -> np.ndarray:
    return np.arange(frames) / fps


@pytest.mark.parametrize(("name", "frames", "ok"), [
    ("mid_real_loss5", 36000, False), ("mid_real_loss5", 36001, True),
    ("mid_real_loss5", 54000, True), ("mid_real_loss5", 54001, False),
    ("long_real_loss5", 161999, False), ("long_real_loss5", 162000, True),
])
def test_a_video_outside_its_group_duration_is_an_error(name, frames, ok):
    if ok:
        assert sides_eval.check_duration(name, _times(frames)) == pytest.approx(frames / 1800)
    else:
        with pytest.raises(RuntimeError, match="dura"):
            sides_eval.check_duration(name, _times(frames))


def test_a_long_job_stops_before_the_tracker_if_the_video_is_too_short(monkeypatch):
    monkeypatch.setattr(sides_eval, "long_match", lambda seed, kinds: SimpleNamespace(t=_times(100)))
    monkeypatch.setattr(sides_eval, "tracked", _NoPool)
    with pytest.raises(RuntimeError, match="dura"):
        sides_eval.run_job(("mid_real_loss5", 0, 2.0))


def _track(n: int = 60):
    t = np.arange(n) / 30.0
    pos = {p: np.tile([2.0 + 2 * i, 5.0 + 4 * i], (n, 1)) for i, p in enumerate(PLAYER_IDS)}
    return PlayerTrack(times=t, frames=np.arange(n), positions=pos, side_changes=[],
                       bboxes={p: np.c_[v, v + 1.0] for p, v in pos.items()})


def test_the_added_doubt_hides_both_players_of_each_pair_after_its_change():
    track = _track(900)
    hidden = sides_eval.add_doubt(track, {"T1": [5.0], "T2": [12.0]})
    for team, at in (("T1", 15.0), ("T2", 22.0)):
        gone = (track.times >= at) & (track.times < at + 1.5)
        for p in TEAMS[team]:
            np.testing.assert_array_equal(np.isnan(hidden.positions[p]).all(axis=1), gone)
            np.testing.assert_array_equal(np.isnan(hidden.bboxes[p]).all(axis=1), gone)
            assert np.isfinite(track.positions[p]).all()  # la entrada no se muta


def test_a_long_job_loses_5_percent_before_the_tracker_and_repeats_with_the_doubt(monkeypatch):
    match = SimpleNamespace(t=_times(36001), observed="todo", changes={"T1": [5.0], "T2": [9.0]})
    lost, reviewed = [], []
    monkeypatch.setattr(sides_eval, "long_match", lambda seed, kinds: lost.append((seed, kinds)) or match)
    monkeypatch.setattr(sides_eval, "burst_losses", lambda o, t, s, f: lost.append((o, s, f)) or "recortado")
    track = _track(900)
    monkeypatch.setattr(sides_eval, "tracked",
                        lambda t, observed, seed, noise: lost.append((observed, noise)) or ([], track, []))
    monkeypatch.setattr(sides_eval, "review_sides", lambda tr, s, **kw: reviewed.append(tr) or (tr, []))
    monkeypatch.setattr(sides_eval, "_BASE", SimpleNamespace(review_sides=lambda tr, s, **kw: (tr, [])))
    monkeypatch.setattr(sides_eval, "would_differ", lambda tr, base: ["T2"] if tr is not track else [])
    monkeypatch.setattr(sides_eval, "change_log", lambda tr, **kw: [tr is track])
    got = sides_eval.run_job(("mid_real_loss5", 3, 2.0))
    assert lost == [(3, ("b", "d1")), ("todo", 3, 0.05), ("recortado", 2.0)]
    assert [(p["added"], p["identical"], p["would"]) for p in got["passes"]] == [(False, True, []), (True, True, ["T2"])]
    assert reviewed[0] is track and np.isnan(reviewed[1].positions["P1"]).any()
    assert [p["changes"] for p in got["passes"]] == [[True], [False]]  # los de cada pasada
    assert dict(sides_eval.LONG_LOSS)["long_real_loss5"][0] == ("b",) * 7 + ("d1",)


def test_identical_needs_the_same_decisions_and_output():
    a, b = _track(), _track()
    one = [SideDecision("T1", "real", 0, None, 1.0)]
    assert sides_eval.identical(a, one, b, [SideDecision("T1", "real", 0, None, 1.0)])
    assert not sides_eval.identical(a, one, b, [SideDecision("T1", "assumed", 0, None, 1.0)])
    b.positions["P3"][0] += 1.0
    assert not sides_eval.identical(a, one, b, one)


def test_long_report_lines():
    passes = [{"added": False, "identical": True, "would": []}, {"added": True, "identical": False, "would": ["T1"]}]
    results = [{"job": ("mid_real_loss5", s, 2.0), "minutes": 23.0 + s, "passes": passes} for s in range(2)]
    lines = sides_eval.report_long_loss("mid_real_loss5", results)
    assert "23–24 min" in lines[0] and "tal cual: idénticos 2/2" in lines[0] and "distinto en 0/4" in lines[0]
    assert "con la duda añadida: idénticos 0/2" in lines[1] and "distinto en 2/4" in lines[1]


# ------------------------------------------------------------------------------------------- comparación


def _side(heat=(0.0,) * 4, wrong=(0, 0), kinds=((), ())):
    return {"heat": [round(v, 2) for v in heat], "heat_raw": list(heat), "seconds": [100.0] * 4,
            "wrong": {"T1": wrong[0], "T2": wrong[1]},
            "kinds": {"T1": list(kinds[0]), "T2": list(kinds[1])}, "same": True, "rivals": 0}


def _case(seed, main=None, old=None, new=None, name="d1_loss5"):
    return {"job": (name, seed, 2.0), "fixes": 0, "main": main or _side(), "old": old or _side(),
            "new": new or _side(), "diffs": []}


def test_the_comparison_counts_broken_pairs_by_block_of_20_with_each_rule():
    broken = _case(9600, old=_side(wrong=(5, 0)))
    other = _case(9625, old=_side(wrong=(5, 5)), new=_side(wrong=(0, 7)))
    already = _case(9601, main=_side(wrong=(1, 1)), old=_side(wrong=(9, 9)), new=_side(wrong=(9, 9)))
    line = sides_eval.report_compare("d1_loss5", 2.0, [broken, other, already])[0]
    assert "bien en main 4/6" in line
    assert "rotas anterior 3 (por bloque 1, 2), nueva 1 (por bloque 0, 1)" in line


def test_the_comparison_counts_what_stops_being_fixed_and_the_new_silences():
    bad = (30.0, 30.0, 0.0, 0.0)
    lost = _case(0, main=_side(bad), old=_side(), new=_side(bad), name="a")
    quiet = _case(1, new=_side(kinds=(("unknown",), ("unclear_start",))), name="a")
    already = _case(2, old=_side(kinds=(("unknown",), ())), new=_side(kinds=(("unknown",), ())), name="a")
    line = sides_eval.report_compare("a", 2.0, [lost, quiet, already])[0]
    assert "dejan de arreglarse 1: s0 T1" in line
    assert "calladas nuevas 2 (no se sabe 1, comienzo dudoso 1)" in line
    assert "main con alguien >= 20 %: 1/3" in line
    assert "los cuatro <= 5 %: anterior 3/3, nueva 2/3" in line


def test_pairs_with_fewer_corrections_than_before_are_listed_apart(monkeypatch):
    """SC6, sin umbral: dejar de dar un `assumed` no es un silencio, pero tampoco queda escondido."""
    fewer = _case(9600, old=_side(kinds=(("assumed", "assumed"), ("assumed",))),
                  new=_side(kinds=(("real", "assumed"), ("assumed",))))
    quiet = _case(9601, old=_side(kinds=((), ("assumed",))), new=_side(kinds=((), ("unknown",))))
    more = _case(9602, old=_side(), new=_side(kinds=(("assumed",), ())))
    lines = sides_eval.report_compare("d1_loss5", 2.0, [fewer, quiet, more])
    assert "con menos `assumed` que con la regla anterior (sin umbral) 2: s9600 T1, s9601 T2" in lines[1]
    assert "(sin umbral) 0" in sides_eval.report_compare("d1_loss5", 2.0, [more])[1]


def _row(team="T1", at=123.0, doubt=110.5, cost=8.8, fault=None, kept=True):
    return {"team": team, "at": at, "doubt": doubt, "cost": cost, "previous": 120.0, "fault": fault, "kept": kept}


def test_each_different_decision_is_listed_with_its_cost_and_whether_the_old_fix_was_good():
    case = _case(9608, main=_side(wrong=(100, 0)), old=_side(wrong=(0, 0)), new=_side(wrong=(100, 0)))
    case["diffs"] = [{"team": "T1", "old": ["assumed"], "new": ["real"], "changes": [_row()],
                      "wrong": (100, 0, 100)}]
    text = "\n".join(sides_eval.report_compare("d1_loss5", 2.0, [case]))
    assert "decisiones distintas 1" in text
    assert "s9608 2px T1: assumed -> real" in text and "123.0 s" in text and "110.5 s" in text
    assert "coste 8.8 s, tramo anterior 120.0 s, cruce visto, conservado como visto" in text
    assert "100/0/100" in text and "anterior buena: sí" in text


# ------------------------------------------------------------------------------------------- SC14


def test_a_name_changed_outside_a_doubt_is_an_error():
    t = _times(300, 10.0)
    pos = {p: np.tile([2.5 + 5 * (i % 2), 5.0 + 8 * (i // 2)], (300, 1)) for i, p in enumerate(PLAYER_IDS)}
    track = PlayerTrack(times=t, frames=np.arange(300), positions=pos, side_changes=[],
                        bboxes={p: np.c_[v, v + 1.0] for p, v in pos.items()})
    for p in TEAMS["T1"]:
        track.positions[p][80:100] = np.nan  # los dos sin ver: duda en el fotograma 100
    sides_eval.check_swaps(track, track, [])
    out = PlayerTrack(times=t, frames=track.frames, positions={p: v.copy() for p, v in track.positions.items()},
                      side_changes=[], bboxes=track.bboxes)
    out.positions["P1"][100:] = track.positions["P2"][100:]
    out.positions["P2"][100:] = track.positions["P1"][100:]
    sides_eval.check_swaps(track, out, [SideDecision("T1", "assumed", 100, None, 1.0)])
    with pytest.raises(RuntimeError, match="fuera"):
        sides_eval.check_swaps(track, out, [])
    with pytest.raises(RuntimeError, match="duda"):
        sides_eval.check_swaps(track, out, [SideDecision("T1", "assumed", 99, None, 1.0)])


# --------------------------------------------------------------------------- segunda ronda: nadie peor, recuento, máximo


def _compare(name, cases):
    return "\n".join(sides_eval.report_compare(name, 2.0, cases))


def _heat_case(seed, old, new, name="a", **kw):
    return _case(seed, old=_side((old, 0.0, 0.0, 0.0), **kw), new=_side((new, 0.0, 0.0, 0.0), **kw), name=name)


def test_summary_keeps_the_heat_unrounded():
    track = _track(900)
    got = sides_eval._summary(track, track, [], [], [])
    assert got["heat"] == [round(v, 2) for v in got["heat_raw"]] and len(got["heat_raw"]) == 4


def test_a_rise_of_0_001_points_is_worse_and_the_same_figure_is_not():
    worse = _compare("a", [_heat_case(3, 4.0, 4.001), _heat_case(4, 4.0, 4.0)])
    assert "jugadores con más calor 1 NO CUMPLE: s3 P1 (4.0 -> 4.001)" in worse
    assert "cambios de a s3 2px T1 (peor): sin cambios de estado" in worse and "s4 2px" not in worse
    assert "jugadores con más calor 0 cumple" in _compare("a", [_heat_case(4, 4.0, 4.0), _heat_case(5, 9.0, 3.0)])


@pytest.mark.parametrize(("name", "counted"), [("a_loss2", 1), ("a_loss5", 1), ("e_fast", 0), ("e_slow", 0),
                                               ("d1_loss5", None)])
def test_nobody_worse_counts_the_four_in_a_and_only_p3_and_p4_in_e(name, counted):
    text = _compare(name, [_heat_case(0, 1.0, 2.0, name=name)])
    assert ("nadie peor" not in text) if counted is None else f"jugadores con más calor {counted} " in text


def _a_results(bad_new: int, bad_old: int, n: int = 20, heat: float = 9.0) -> list[dict]:
    return [_case(s, old=_side((heat if s < bad_old else 0.0,) * 4), new=_side((heat if s < bad_new else 0.0,) * 4),
                  name="a") for s in range(n)]


@pytest.mark.parametrize("name", ["a", "a_loss5"])
@pytest.mark.parametrize(("bad_new", "bad_old", "ok"), [(3, 3, False), (2, 1, False), (2, 2, True), (0, 2, True)])
def test_the_count_needs_18_of_20_and_no_fewer_than_the_previous_rule(name, bad_new, bad_old, ok):
    lines = sides_eval.report_scenario(name, 2.0, _a_results(bad_new, bad_old))
    (line,) = [x for x in lines if "<= 5 %" in x]
    assert f"{20 - bad_new}/20 (anterior {20 - bad_old}/20)" in line
    assert line.endswith(" cumple" if ok else "NO CUMPLE") and "máximo" not in line


@pytest.mark.parametrize("name", ["a", "a_loss2", "e_fast"])
def test_a_maximum_of_99_is_pending_and_does_not_change_the_verdict(name):
    results = _a_results(1, 1, heat=99.0)
    for x in results:
        x["new"]["kinds"]["T1"] = ["unknown"] if name == "e_fast" else []
    if name == "e_fast":
        for x in results:  # el calor, en T2
            for key in ("old", "new"):
                x[key]["heat"] = x[key]["heat"][::-1]
    lines = sides_eval.report_scenario(name, 2.0, results)
    (count,) = [x for x in lines if "<= 5 %" in x]
    (worst,) = [x for x in lines if "máximo" in x]
    assert count.endswith(" cumple") and "NO CUMPLE" not in count
    assert "máximo 99.00 % (pasa del 15 %)" in worst and "con la regla anterior 99.00 %" in worst
    assert "INCUMPLIDO y pendiente (T-314); no decide T-318" in worst and not worst.endswith("cumple")


def test_a_maximum_under_15_is_published_without_a_verdict():
    lines = sides_eval.report_scenario("a", 2.0, _a_results(0, 0))
    (worst,) = [x for x in lines if "máximo" in x]
    assert "máximo 0.00 %; con la regla anterior 0.00 %" in worst and "cumple" not in worst.lower()


# ------------------------------------------------------------------------- segunda ronda: todos los cambios de estado


def _changes(pos_of, **kw):
    t, pos = still(300.0, 10.0)
    pos_of(t, pos)
    return sides_eval.change_log(as_track(t, pos), **kw)


def _no_doubt(t, pos):
    walk(t, pos, 150.0)


def _cheap(t, pos):
    walk(t, pos, 150.0)
    both_gone(t, pos, 155.5)


def _jump(t, pos):
    rename(t, pos, 100.0, 300.0)
    both_gone(t, pos, 110.0)


def test_every_change_is_saved_with_its_reason():
    (seen,) = _changes(_no_doubt)
    assert (seen["team"], seen["doubt"], seen["cost"], seen["fault"], seen["kept"]) == ("T1", None, None, None, False)
    assert seen["at"] == pytest.approx(151.0) and seen["previous"] > 100
    (cheap,) = _changes(_cheap)
    assert cheap["doubt"] == pytest.approx(155.5) and 0 < cheap["cost"] < 5
    assert (cheap["fault"], cheap["kept"]) == (None, False)
    (jump,) = _changes(_jump)
    assert jump["doubt"] == pytest.approx(110.0) and jump["cost"] >= 5
    assert (jump["fault"], jump["kept"]) == ("salto", False)
    (kept,) = _changes(lambda t, pos: (walk(t, pos, 150.0), both_gone(t, pos, 162.5)))
    assert kept["doubt"] == pytest.approx(162.5) and kept["kept"]


def test_the_log_uses_what_was_told_by_hand():
    def told(t, pos):
        both_gone(t, pos, 162.5)

    (row,) = _changes(told, manual={"T1": [150.0]})
    assert (row["fault"], row["kept"]) == ("manual", False)  # R2: el signo gira porque lo dice el usuario


def test_a_long_video_saves_its_changes_and_keeps_none():
    t = np.arange(13000) / 10.0
    _, short = still(1.0, 10.0)
    pos = {p: np.tile(short[p][0], (len(t), 1)) for p in PLAYER_IDS}
    walk(t, pos, 600.0)
    both_gone(t, pos, 612.5)
    (row,) = sides_eval.change_log(as_track(t, pos))
    assert row["doubt"] == pytest.approx(612.5) and row["fault"] is None and not row["kept"]


def test_broken_pairs_list_their_changes_and_d1_counts_the_real_crossings():
    case = _case(9600, new=_side(wrong=(9, 0)))
    case["changes"] = [_row(fault="salto", kept=False), _row(at=200.0, doubt=None, cost=None, kept=False),
                       _row(team="T2", at=151.0, doubt=None, cost=None, kept=False)]
    case["real"] = {"T1": [125.0], "T2": [150.0]}
    text = _compare("d1_loss5", [case])
    assert "cruces reales reconocidos 1/2" in text
    assert ("cambios de d1_loss5 s9600 2px T1 (rota): cambio 123.0 s, duda 110.5 s, coste 8.8 s, tramo anterior "
            "120.0 s, cruce no visto (salto), va a la duda; cambio 200.0 s, sin duda, tramo anterior") in text
    assert "9600 2px T2" not in text


# ------------------------------------------------------- el tope de (b) en el ensayo y la reserva: tareas 9 y 12

TRIAL_1, TRIAL_2, RESERVE = range(9800, 9820), range(9820, 9840), range(9200, 9220)
LIMIT_NOTE = "; más de 2: límite conocido, casos en «cambios de d1_loss5»"


def _broken_line(name: str, seeds, new: int, old: int | None, main: int = 0, noise: float = 2.0) -> str:
    """Línea SC15/SC16 de resultados a mano: en las primeras `new` (y `old`) semillas, T1 acaba con nombres mal con la
    regla nueva (y con la anterior); con `old=None`, sin regla anterior. `main` son los fotogramas mal de `main`."""
    results = []
    for i, seed in enumerate(seeds):
        case = _case(seed, main=_side(wrong=(main, main)), old=_side(wrong=(int(i < (old or 0)), 0)),
                     new=_side(wrong=(int(i < new), 0)), name=name)
        case["job"] = (name, seed, noise)
        if old is None:
            del case["old"]
        results.append(case)
    (line,) = sides_eval.report_scenario(name, noise, results)
    return line


def _check_note(line: str, new: int) -> None:
    assert line.endswith(LIMIT_NOTE) if new > 2 else "límite conocido" not in line


@pytest.mark.parametrize("noise", [0.0, 2.0])
@pytest.mark.parametrize(("new", "old", "ok"), [(3, 4, True), (3, 3, True), (2, 3, True), (0, 1, True), (0, 0, True),
                                                (4, 4, False), (4, 5, False), (5, 4, False), (2, 1, False),
                                                (1, 0, False)])
def test_in_the_reserve_d1_loss5_is_no_worse_than_before_and_at_most_3(noise, new, old, ok):
    line = _broken_line("d1_loss5", RESERVE, new, old, noise=noise)
    verdict = "cumple" if ok else "NO CUMPLE"
    assert f"de ellas con nombres mal {new} (anterior {old}; tope 3) {verdict}; correcciones 0" in line
    _check_note(line, new)


@pytest.mark.parametrize("noise", [0.0, 2.0])
@pytest.mark.parametrize("seeds", [TRIAL_1, TRIAL_2])
@pytest.mark.parametrize(("new", "old", "ok"), [(3, 4, True), (4, 4, True), (4, 5, True), (2, 3, True), (0, 1, True),
                                                (2, 1, False), (1, 0, False), (5, 4, False)])
def test_in_the_trial_d1_loss5_is_only_compared_with_the_previous_rule(noise, seeds, new, old, ok):
    line = _broken_line("d1_loss5", seeds, new, old, noise=noise)
    verdict = "cumple" if ok else "NO CUMPLE"
    assert f"de ellas con nombres mal {new} (anterior {old}) {verdict}; correcciones 0" in line
    assert "tope" not in line
    _check_note(line, new)


def test_one_seed_of_the_reserve_is_enough_for_the_limit_of_3():
    line = _broken_line("d1_loss5", [*TRIAL_1[:-1], RESERVE[0]], 4, 4)
    assert "nombres mal 4 (anterior 4; tope 3) NO CUMPLE" in line


def test_a_reserve_cut_before_its_last_match_prints_no_figure(monkeypatch, tmp_path, capsys):
    done = _fake_matches(monkeypatch, cut_after=839)  # partidos simulados: no genera ni mide ninguna semilla
    with pytest.raises(KeyboardInterrupt):
        sides_eval.main(["seen", "reserve", "--out", str(tmp_path), "--workers", "1"])
    shown = capsys.readouterr()
    assert len(done) == len(list(tmp_path.glob("*.pkl"))) == 839 and "0/840" in shown.err
    assert "==" not in shown.out + shown.err and "MEDIDA" not in shown.out + shown.err


@pytest.mark.parametrize("seeds", [range(20), range(9600, 9620)])
def test_on_the_development_seeds_d1_loss5_keeps_its_limit_of_2(seeds):
    line = _broken_line("d1_loss5", seeds, 3, 4)
    assert "nombres mal 3 NO CUMPLE" in line and "anterior" not in line and "límite" not in line


@pytest.mark.parametrize(("name", "new", "old"), [("d1_loss2", 2, 3), ("c_loss2", 2, 3), ("c_loss5", 3, 4),
                                                  ("c_loss5s3", 3, 4), ("d1_loss5s3", 3, 4)])
def test_the_other_limits_of_broken_pairs_do_not_change_in_the_reserve(name, new, old):
    line = _broken_line(name, RESERVE, new, old)
    assert f"nombres mal {new} NO CUMPLE" in line and "anterior" not in line


@pytest.mark.parametrize(("seeds", "old"), [(RESERVE, None), ([0, *RESERVE[1:]], 4), ([*RESERVE[:-1], 9600], 4)])
def test_without_the_previous_rule_or_with_another_seed_there_is_no_relaxation(seeds, old):
    line = _broken_line("d1_loss5", seeds, 3, old)
    assert "nombres mal 3 NO CUMPLE" in line and "anterior" not in line


def test_d1_loss5_with_no_right_pair_in_main_has_no_cases():
    line = _broken_line("d1_loss5", RESERVE, 0, 0, main=5)
    assert "bien en main 0/40" in line and "sin casos" in line and "cumple" not in line.lower()


@pytest.mark.parametrize("kind", ["a", "d1"])
def test_a_match_job_saves_the_changes_of_every_match(monkeypatch, kind):
    match = SimpleNamespace(t=np.arange(3.0), observed="todo", points=[], manual={}, changes={"T1": [1.0], "T2": []})
    track = _track(900)
    monkeypatch.setattr(sides_eval, "side_match", lambda seed, k, *fps: match)
    monkeypatch.setattr(sides_eval, "tracked", lambda *a: ([], track, []))
    monkeypatch.setattr(sides_eval, "review_sides", lambda tr, s, **kw: (tr, []))
    monkeypatch.setattr(sides_eval, "_summary", lambda *a: {})
    monkeypatch.setattr(sides_eval, "_BASE", SimpleNamespace(review_sides=lambda tr, s, **kw: (tr, [])))
    monkeypatch.setattr(sides_eval, "change_log", lambda tr, **kw: ["filas"])
    res = sides_eval.match_job((kind, 0, 2.0))
    assert res["changes"] == ["filas"] and res["diffs"] == []  # sin decisiones distintas, también
    assert res.get("real") == (match.changes if kind == "d1" else None)
