"""T-312: `sides_eval.py` reparte los trabajos como dice el diseño. Nunca genera ni mide las semillas 600–619: se
sustituye el reparto entre procesos y sólo se miran los trabajos."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import sides_eval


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
    assert len(jobs) == len(set(jobs)) == 8 * 20 * 2


@pytest.mark.parametrize("seeds", ["600-619", "0-20", "600", "19-600"])
def test_dev_rejects_any_other_seed(monkeypatch, seeds):
    with pytest.raises(SystemExit):
        _jobs(monkeypatch, ["dev", "--seeds", seeds])


def test_reserve_is_the_criterion_on_600_to_619_and_takes_no_choice(monkeypatch):
    jobs = _jobs(monkeypatch, ["reserve"])
    assert {j[0] for j in jobs} == set(sides_eval.CRITERION) and {j[1] for j in jobs} == set(range(600, 620))
    with pytest.raises(SystemExit):
        _jobs(monkeypatch, ["reserve", "--seeds", "0-1"])


def test_a_scenario_can_be_chosen(monkeypatch):
    jobs = _jobs(monkeypatch, ["dev", "--scenario", "a", "t306", "--seeds", "3-4"])
    assert {j[0] for j in jobs} == {"a", "t306"}
    assert {j[-2] for j in jobs} == {3, 4}
