"""Tests de `padel bench run` (T-137, SC1-SC12)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest
from bench_run_fixtures import Fx, build, git

from padel.bench import adapters as ad
from padel.bench import env as envm
from padel.bench import run as runm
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


# ----------------------------------------------------------------- SC1 - SC5, SC8

NOGPU = fake_probes()


@pytest.fixture
def fx(tmp_path) -> Fx:
    return build(tmp_path)


def run(fx, model="sim-reference", **kw):
    kw.setdefault("probes", NOGPU)
    s = suitem.load_suite(fx.suite)
    return runm.run_suite(s, ad.resolve(model), host="mac", data_root=fx.data,
                          out_dir=fx.repo / "benchmarks/results", repo=fx.repo, **kw)


def test_reference_adapter_is_perfect(fx):
    path, res = run(fx)
    m = res["metrics"]
    assert res["status"] == "valid", res["notes"]
    assert m["ball_f1@4px"]["value"] == 1.0 and m["track_IDF1"]["value"] == 1.0
    assert path.name.endswith("_S0-ball-v1_sim-reference_mac.json")
    assert json.loads(path.read_text())["schema"] == "padel-bench-result/v1"
    assert "descartados: GT 2" in res["notes"]  # los 2 fotogramas de t1 fuera de rango


def test_noisy_adapter_is_imperfect_deterministic_and_has_gaps(fx, tmp_path):
    _, a = run(fx, "sim-reference-noisy", work_dir=tmp_path / "w1")
    _, b = run(fx, "sim-reference-noisy", work_dir=tmp_path / "w2")
    ma, mb = ({k: v for k, v in r["metrics"].items() if k != "latency_ms"} for r in (a, b))
    assert ma == mb
    assert (tmp_path / "w1/pred.jsonl").read_bytes() == (tmp_path / "w2/pred.jsonl").read_bytes()
    f4, f15 = (a["metrics"][f"ball_f1@{t}px"]["value"] for t in (4, 15))
    assert 0 < f4 < 1 and f4 <= f15
    assert a["metrics"]["track_IDF1"]["value"] > 0.9
    _, frames = ad.read_detections(tmp_path / "w1/pred.jsonl")
    assert any(f.ball is None for f in frames)  # huecos explícitos, nunca (0, 0)
    assert all(f.ball is None or (f.ball.u, f.ball.v) != (0.0, 0.0) for f in frames)


def test_noisy_adapter_seed_changes_output(fx):
    clip = ad.ClipInput("t1", fx.data / "videos/t1.mp4", (fx.data / "labels/t1.jsonl",), (100, 159), 0)
    other = ad.ClipInput("t1", clip.video, clip.labels, clip.frames, 1)
    n = ad.SimReferenceNoisy()
    a = [f.ball for f in n.open(clip)[1]]
    assert a == [f.ball for f in n.open(clip)[1]]
    assert a != [f.ball for f in n.open(other)[1]]


def test_reference_adapter_reproduces_gt_in_range(fx):
    clip = ad.ClipInput("t1", fx.data / "videos/t1.mp4", (fx.data / "labels/t1.jsonl",), (100, 159), 0)
    header, it = ad.SimReference().open(clip)
    got = list(it)
    _, gt = ad.read_detections(clip.labels[0])
    assert [f.frame for f in got] == list(range(100, 160)) and len(gt) == 62
    assert all(g.ball is None or (g.ball.u, g.ball.v) == (f.ball.u, f.ball.v)
               for f, g in zip(got, gt, strict=False))
    assert {p.track_id for p in got[0].players} == {101, 102, 103, 104}


def test_resolve_unknown_model_lists_refs():
    with pytest.raises(KeyError, match="sim-reference"):
        ad.resolve("nope")


def test_tampered_video_is_invalid_manifest(fx):
    v = fx.data / "videos/t2.mp4"
    b = bytearray(v.read_bytes())
    b[0] ^= 1
    v.write_bytes(bytes(b))
    _, res = run(fx)
    assert res["status"] == "invalid_manifest"
    assert "t2" in res["notes"] and "SHA-256" in res["notes"]
    assert res["manifest"]["sha256"]


def test_leak_is_invalid_leak(tmp_path):
    fx = build(tmp_path, leak=True)
    _, res = run(fx)
    assert res["status"] == "invalid_leak" and "fuga" in res["notes"]


def test_dirty_tree_is_invalid_environment(fx):
    (fx.repo / "extra.txt").write_text("sin commit")
    _, res = run(fx)
    assert res["status"] == "invalid_environment" and res["git"]["dirty"] is True
    assert "cambios sin commit" in res["notes"]


def test_results_dir_does_not_dirty_the_tree(fx):
    run(fx)
    _, res = run(fx)  # el primer resultado ya está escrito en benchmarks/results
    assert res["status"] == "valid" and res["git"]["dirty"] is False


def test_missing_deps_hash_is_incomplete(fx):
    _, res = run(fx, probes=fake_probes(deps=None))
    assert res["status"] == "incomplete" and res["env"]["deps"]["sha256"] is None
    assert "deps.sha256" in res["notes"]


def test_dataset_mismatch_is_invalid_manifest(tmp_path):
    fx = build(tmp_path, dataset="Otro@v1")
    _, res = run(fx)
    assert res["status"] == "invalid_manifest" and "Otro@v1" in res["notes"]


def test_leak_has_priority_over_dirty_and_manifest(tmp_path):
    fx = build(tmp_path, leak=True)
    (fx.repo / "extra.txt").write_text("x")
    _, res = run(fx, probes=fake_probes(deps=None))
    assert res["status"] == "invalid_leak"
    assert "cambios sin commit" in res["notes"] and "deps.sha256" in res["notes"]


def test_manifest_without_phash_is_incomplete(tmp_path):
    fx = build(tmp_path, commit=False)
    man = json.loads(fx.manifest.read_text())
    man["phash"] = None
    fx.manifest.write_text(json.dumps(man))
    git(fx.repo, "add", ".")
    git(fx.repo, "commit", "-qm", "init")
    _, res = run(fx)
    assert res["status"] == "incomplete" and "pHash" in res["notes"]


def test_result_records_environment(fx):
    path, res = run(fx)
    assert res["manifest"] == {"path": "../manifests/S0-synthetic@v1.json",
                               "sha256": hashlib.sha256(fx.manifest.read_bytes()).hexdigest()}
    assert res["git"]["sha"] == git(fx.repo, "rev-parse", "HEAD") and res["git"]["dirty"] is False
    assert len(res["env"]["deps"]["sha256"]) == 64
    assert res["env"]["seeds"] == {"suite": 0, "bootstrap": 0, "adapter": 0}
    assert res["model"]["weights_sha256"] is None and res["model"]["name"] == "sim-reference"
    assert res["status"] == "valid" and res["mlflow"] is None


def test_host_without_gpu_has_five_nulls(fx, monkeypatch):
    monkeypatch.setattr(envm.shutil, "which", lambda _: None)
    probes = envm.EnvProbes(deps=lambda r: {"source": "t", "sha256": "c" * 64})
    _, res = run(fx, probes=probes)
    assert {k: res["host"][k] for k in ("gpu", "driver", "cuda", "cudnn", "trt")} == dict.fromkeys(
        ("gpu", "driver", "cuda", "cudnn", "trt"))
    assert res["status"] == "valid"


# ----------------------------------------------------------------- SC9 latencia


class FakeClock:
    def __init__(self):
        self.ns = 0

    def __call__(self):
        return self.ns


class TimedAdapter(ad.SimReference):
    """Fotograma k de la repetición r: tarda (k + 1 + 10 r) ms en el reloj falso (sólo el clip t1)."""

    name = "timed"

    def __init__(self, clock):
        self.clock, self.rep = clock, -1

    def open(self, clip):
        header, _ = super().open(clip)
        if clip.id == "t1":
            self.rep += 1
        rep, n = self.rep, 101 if clip.id == "t1" else 0

        def gen():
            for k in range(n):
                self.clock.ns += (k + 1 + 10 * rep) * 1_000_000
                yield ad.FrameDetections(100 + k, (100 + k) / 30.0)
        return header, gen()


def test_latency_percentiles_exact_with_fake_clock(fx):
    clock = FakeClock()
    s = suitem.load_suite(fx.suite)
    res = runm.run_suite(s, TimedAdapter(clock), host="mac", data_root=fx.data,
                         out_dir=fx.repo / "benchmarks/results", repo=fx.repo, probes=NOGPU,
                         clock=clock)[1]
    lat = res["metrics"]["latency_ms"]
    # por repetición: p50 = 51 + 10 r, p95 = 96 + 10 r, p99 = 100 + 10 r; mediana de las 3
    assert (lat["p50"], lat["p95"], lat["p99"]) == (61.0, 106.0, 110.0)
    assert lat["repetitions"] == 3 and lat["n_samples"] == 101


def test_nondeterministic_adapter_is_flagged(fx):
    class Flaky(ad.SimReference):
        name = "flaky"
        n = -1

        def open(self, clip):
            header, it = super().open(clip)
            if clip.id == "t1":
                Flaky.n += 1
            shift = 5.0 if Flaky.n == 1 else 0.0

            def gen():
                for fd in it:
                    if fd.ball is not None:
                        fd.ball.u += shift
                    yield fd
            return header, gen()

    res = runm.run_suite(suitem.load_suite(fx.suite), Flaky(), host="mac", data_root=fx.data,
                         out_dir=fx.repo / "benchmarks/results", repo=fx.repo, probes=NOGPU)[1]
    assert "adaptador no determinista" in res["notes"]
