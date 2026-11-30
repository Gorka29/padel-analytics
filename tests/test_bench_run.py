"""Tests de `padel bench run` (T-137, SC1-SC12)."""

from __future__ import annotations

import json

import pytest

from padel.bench import suite as suitem


def suite_dict(**over):
    d = {"schema": suitem.SUITE_SCHEMA, "name": "S0-ball", "version": "v1",
         "dataset": "S0-synthetic@v1", "manifest": "../manifests/S0-synthetic@v1.json",
         "spec": "../specs/S0-synthetic@v1.json", "split": "test",
         "components": ["ball", "tracking", "latency"],
         "tolerances": {"ball_px": [4, 8, 15], "event_frames": 2, "track_similarity": 0.5},
         "latency": {"warmup_s": 0.0}, "seed": 0}
    d.update(over)
    return d


def write_suite(tmp_path, **over):
    p = tmp_path / "suites" / "S0-ball@v1.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(suite_dict(**over)))
    return p


def test_load_suite_ok(tmp_path):
    s = suitem.load_suite(write_suite(tmp_path))
    assert s.id == "S0-ball@v1" and s.split == "test" and s.seed == 0
    assert s.manifest == tmp_path / "suites" / "../manifests/S0-synthetic@v1.json"
    assert s.components == ("ball", "tracking", "latency") and s.warmup_s == 0.0


@pytest.mark.parametrize("over", [
    {"tolerances": {"ball_px": [5]}},
    {"tolerances": {"event_frames": 3}},
    {"tolerances": {"nueva": 1}},
    {"componets": 1},
    {"components": []},
    {"components": ["ball", "ball"]},
    {"components": ["otro"]},
    {"name": "a b"},
    {"version": "1"},
    {"seed": -1},
    {"latency": {"warmup_s": -1}},
    {"latency": {"repetitions": 5}},
    {"split": "dev"},
])
def test_load_suite_rejects(tmp_path, over):
    with pytest.raises(suitem.SuiteError):
        suitem.load_suite(write_suite(tmp_path, **over))


def test_resolve_suite_path(tmp_path, monkeypatch):
    p = write_suite(tmp_path)
    assert suitem.resolve_suite_path(p) == p
    monkeypatch.chdir(tmp_path)
    (tmp_path / "benchmarks" / "suites").mkdir(parents=True)
    (tmp_path / "benchmarks/suites/X@v1.json").write_text("{}")
    assert suitem.resolve_suite_path("X@v1").name == "X@v1.json"
    with pytest.raises(suitem.SuiteError):
        suitem.resolve_suite_path("nope@v1")
