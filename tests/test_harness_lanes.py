"""Tests del repartidor de carriles (`scripts/harness/lanes.py`) y de su `claude` simulado."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from harness_fakes import FAKE_CLAUDE


def _run_fake(tmp_path, item: str, extra: str = "") -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["FAKE_CLAUDE_SCENARIO"] = str(tmp_path / "scenario.json")
    env["FAKE_CLAUDE_STATE"] = str(tmp_path / "state")
    prompt = f"/sprint next --item {item} --row 21 {extra}".strip()
    return subprocess.run(
        [sys.executable, str(FAKE_CLAUDE), "-p", prompt],
        env=env, cwd=tmp_path, capture_output=True, text=True, check=False,
    )


def test_fake_claude_keyed_scenario(tmp_path):
    """Guion por elemento: cada `--item` consume su propia lista; `sleep_s` y `start`/`end` quedan registrados."""
    scenario = {
        "T-1": [{"result": "uno-a"}, {"result": "uno-b"}],
        "T-2": [{"result": "dos-a", "sleep_s": 0.2}],
        "T-3,T-4": [{"result": "par"}],
    }
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))

    def result_of(p):
        evs = [json.loads(line) for line in p.stdout.splitlines()]
        return next(e["result"] for e in evs if e["type"] == "result")

    assert result_of(_run_fake(tmp_path, "T-1")) == "uno-a"
    assert result_of(_run_fake(tmp_path, "T-2", "--allow gpu")) == "dos-a"
    assert result_of(_run_fake(tmp_path, "T-1")) == "uno-b"
    assert result_of(_run_fake(tmp_path, "T-3,T-4")) == "par"
    # T-2 sólo tenía un paso: la segunda llamada se agota (99), sin tocar el contador de T-1.
    assert _run_fake(tmp_path, "T-2").returncode == 99

    state = tmp_path / "state"
    assert (state / "counter-T-1").read_text() == "2"
    assert (state / "counter-T-2").read_text() == "2"
    assert (state / "counter-T-3_T-4").read_text() == "1"

    calls = [json.loads(line) for line in (state / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 5
    assert all({"argv", "cwd", "start", "end"} <= set(c) for c in calls)
    t2 = calls[1]
    assert t2["end"] - t2["start"] >= 0.2
