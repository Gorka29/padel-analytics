"""Tests de `padel bench run` (T-137, SC1-SC12)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from padel.bench import env as envm
from padel.bench import suite as suitem
from padel.detection.runtime import runtime_versions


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


# ----------------------------------------------------------------- entorno (SC6, SC7)

def fake_probes(gpu=None, runtime=None, deps="default"):
    d = {"source": "t", "sha256": "a" * 64} if deps == "default" else deps
    return envm.EnvProbes(gpu=lambda: gpu, runtime=lambda: runtime or {}, deps=lambda repo: d)


def git_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    for cmd in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *cmd], cwd=path, check=True)
    (path / "a.txt").write_text("a")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=path, check=True)
    return path


def test_env_without_gpu_has_explicit_nulls_and_no_other_queries(tmp_path):
    called = []
    p = envm.EnvProbes(gpu=lambda: None, runtime=lambda: called.append(1) or {"cuda": "12"},
                       deps=lambda r: {"source": "t", "sha256": "b" * 64})
    env, host, git, missing = envm.capture("mac", git_repo(tmp_path / "r"), p, {"suite": 0})
    assert not called and missing == []
    assert host == {"name": "mac", "gpu": None, "driver": None, "cuda": None, "cudnn": None, "trt": None}
    assert git["dirty"] is False and len(git["sha"]) == 40
    assert env["seeds"] == {"suite": 0} and env["deps"]["sha256"] == "b" * 64


def test_env_gpu_without_tensorrt_is_not_incomplete(tmp_path):
    p = fake_probes({"gpu": "RTX 3080", "driver": "550.1"}, {"cuda": "12.1", "cudnn": "8902", "trt": None})
    _, host, _, missing = envm.capture("pc3080", git_repo(tmp_path / "r"), p)
    assert missing == [] and host["trt"] is None and host["cuda"] == "12.1" and host["gpu"] == "RTX 3080"


def test_env_gpu_without_driver_is_missing(tmp_path):
    p = fake_probes({"gpu": "RTX", "driver": None}, {})
    _, _, _, missing = envm.capture("pc3080", git_repo(tmp_path / "r"), p)
    assert missing == ["host.driver"]


def test_env_missing_deps_and_git(tmp_path):
    (tmp_path / "nogit").mkdir()
    _, _, git, missing = envm.capture("mac", tmp_path / "nogit", fake_probes(deps=None))
    assert git["sha"] is None and missing == ["git.sha", "deps.sha256"]


def test_nvidia_smi_absent_means_no_gpu(monkeypatch):
    monkeypatch.setattr(envm.shutil, "which", lambda _: None)
    assert envm._gpu_nvidia_smi() is None


def test_deps_pip_freeze_and_lockfile(tmp_path):
    d = envm._deps(tmp_path)
    assert d["source"] == "pip-freeze" and len(d["sha256"]) == 64 and d["count"] > 3
    assert envm._deps(tmp_path) == d  # determinista
    (tmp_path / "uv.lock").write_text("x")
    assert envm._deps(tmp_path) == {"source": "lockfile:uv.lock",
                                    "sha256": hashlib.sha256(b"x").hexdigest()}


def test_runtime_versions_without_torch_is_null(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    assert runtime_versions() == {"cuda": None, "cudnn": None, "trt": None}
