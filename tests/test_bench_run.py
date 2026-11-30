"""Tests de `padel bench run` (T-137, SC1-SC12)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import bench_run_fixtures as brf
import pytest
from bench_run_fixtures import FakeAdapter, Fx, build, git, write_weights
from bench_run_fixtures import suite_dict as suite_dict_for

from padel.bench import adapters as ad
from padel.bench import env as envm
from padel.bench import result as resm
from padel.bench import run as runm
from padel.bench import suite as suitem
from padel.cli import main
from padel.detection.runtime import runtime_versions
from padel.types import BallDetection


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
    p = fake_probes({"gpu": "RTX 3080", "driver": "550.1"}, {"cuda": "12.1", "cudnn": "8.9.2", "trt": None})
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
    _, it = ad.SimReference().open(clip)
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
    _, res = run(fx)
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


# ----------------------------------------------------------------- CLI: SC1, SC2, SC10-SC12


@pytest.fixture
def cli(fx, monkeypatch):
    monkeypatch.chdir(fx.repo)
    monkeypatch.setattr(envm.shutil, "which", lambda _: None)  # sin GPU, ocurra lo que ocurra en el host
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    def call(*extra, model="sim-reference", suite="S0-ball@v1"):
        return main(["bench", "run", "--suite", suite, "--model", model, "--host", "mac",
                     "--data-root", str(fx.data), "--out", "benchmarks/results", *extra])
    return call


def results(fx):
    return sorted((fx.repo / "benchmarks/results").glob("*.json"))


def test_cli_reference_run_is_perfect(fx, cli, capsys):
    assert cli() == 0
    (path,) = results(fx)
    printed = capsys.readouterr().out.strip()
    assert printed == "benchmarks/results/" + path.name
    want = resm.result_path("benchmarks/results", {"suite": "S0-ball@v1", "model": {"name": "sim-reference"},
                                                  "host": {"name": "mac"}}).name.split("_", 1)[1]
    assert path.name.split("_", 1)[1] == want == "S0-ball-v1_sim-reference_mac.json"
    res = json.loads(path.read_text())
    assert res["schema"] == "padel-bench-result/v1" and res["status"] == "valid"
    assert res["suite"] == "S0-ball@v1"
    assert res["metrics"]["ball_f1@4px"]["value"] == 1.0 and res["metrics"]["track_IDF1"]["value"] == 1.0
    assert cli() == 0 and len(results(fx)) == 2  # nunca sobrescribe


def test_cli_noisy_run_matches_bench_score_to_1e9(fx, cli):
    work = fx.repo.parent / "work"
    assert cli("--keep-work", str(work), model="sim-reference-noisy") == 0
    res = json.loads(results(fx)[0].read_text())
    out2 = fx.repo.parent / "score"
    rc = main(["bench", "score", "--gt", str(work / "gt.jsonl"), "--pred", str(work / "pred.jsonl"),
               "--suite", "S0-ball@v1", "--dataset", "S0-synthetic@v1", "--model", "x", "--host", "mac",
               "--components", "ball,tracking", "--seed", "0", "--out", str(out2)])
    assert rc == 0
    ref = json.loads(next(out2.iterdir()).read_text())["metrics"]
    got = {k: v for k, v in res["metrics"].items() if k != "latency_ms"}
    assert set(got) == set(ref) and len(got) > 20
    for k, v in got.items():
        assert v["value"] == pytest.approx(ref[k]["value"], abs=1e-9)
        assert (v["ci95"] is None) == (ref[k]["ci95"] is None)
        if v["ci95"]:
            assert v["ci95"] == pytest.approx(ref[k]["ci95"], abs=1e-9)
    assert 0 < got["ball_f1@4px"]["value"] < 1 and got["ball_f1@4px"]["value"] <= got["ball_f1@15px"]["value"]
    assert got["ball_f1@4px"]["ci95"] is not None  # 4 rallies por split: hay bootstrap


def test_cli_exit_code_one_when_not_valid(fx, cli):
    v = fx.data / "videos/t1.mp4"
    v.write_bytes(v.read_bytes()[:-1] + b"\x00\x01")
    assert cli() == 1
    assert json.loads(results(fx)[0].read_text())["status"] == "invalid_manifest"


@pytest.mark.parametrize("what", ["tolerance", "typo", "model", "split", "fps"])
def test_cli_input_errors_exit_2_without_result(fx, cli, what, capsys, monkeypatch):
    kw = {}
    if what == "tolerance":
        fx.suite.write_text(json.dumps(suite_dict_for(tolerances={"ball_px": [5]})))
    elif what == "typo":
        fx.suite.write_text(json.dumps(suite_dict_for(componets=["ball"])))
    elif what == "model":
        kw["model"] = "nope"
    elif what == "split":
        fx.suite.write_text(json.dumps(suite_dict_for(split="val")))
    else:  # la predicción a otro fps que el GT
        class Slow(ad.SimReference):
            name = "slow"

            def open(self, clip):
                h, it = super().open(clip)
                h.fps = 25.0
                return h, it
        monkeypatch.setitem(ad.ADAPTERS, "slow", Slow)
        kw["model"] = "slow"
    assert cli(**kw) == 2
    assert "error" in capsys.readouterr().err
    assert results(fx) == []


def test_metric_name_sanitising():
    assert runm.mlflow_metric_name("ball_f1@4px") == "ball_f1_at_4px"
    assert runm.mlflow_metric_name("event_f1[all]") == "event_f1_all_"
    flat = runm.flatten_metrics({"a@1": {"value": 0.5, "ci95": None}, "b": {"value": None, "ci95": None},
                                 "latency_ms": {"p50": 3.0, "repetitions": 3}})
    assert flat == {"a_at_1": 0.5, "latency_ms.p50": 3.0, "latency_ms.repetitions": 3.0}


def test_cli_without_mlflow_installed_still_works(fx, cli, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert cli("--mlflow-uri", f"file:{fx.repo.parent / 'mlruns'}") == 0
    res = json.loads(results(fx)[0].read_text())
    assert "MLflow no instalado" in res["notes"] and res["mlflow"] is None and res["status"] == "valid"
    assert not (fx.repo.parent / "mlruns").exists()


def test_cli_without_uri_does_not_register(fx, cli):
    assert cli() == 0
    res = json.loads(results(fx)[0].read_text())
    assert "sin URI" in res["notes"] and res["mlflow"] is None
    assert not (fx.repo / "mlruns").exists()


def test_cli_registers_run_in_mlflow(fx, cli, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow ≥ 3.x exige optar por el file store
    from mlflow.tracking import MlflowClient

    uri = f"file:{fx.repo.parent / 'mlruns'}"
    assert cli("--mlflow-uri", uri) == 0
    path = results(fx)[0]
    res = json.loads(path.read_text())
    assert res["mlflow"]["experiment"] == "S0-ball@v1"
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(res["mlflow"]["run_id"])
    assert run.data.params["suite"] == "S0-ball@v1" and run.data.params["model"] == "sim-reference"
    assert run.data.params["manifest_sha256"] == res["manifest"]["sha256"]
    assert run.data.metrics["ball_f1_at_4px"] == res["metrics"]["ball_f1@4px"]["value"]
    assert run.data.tags["mlflow.source.git.commit"] == res["git"]["sha"]
    arts = [a.path for a in client.list_artifacts(run.info.run_id)]
    assert arts == [path.name]
    local = client.download_artifacts(run.info.run_id, path.name, str(fx.repo.parent / "dl"))
    assert Path(local).read_text() == path.read_text()


def test_cli_mlflow_failure_is_noted_and_result_still_written(fx, cli, monkeypatch):
    class Boom:
        def set_tracking_uri(self, uri):
            raise RuntimeError("backend caído")

    monkeypatch.setitem(sys.modules, "mlflow", Boom())
    assert cli("--mlflow-uri", "file:/nada") == 0
    res = json.loads(results(fx)[0].read_text())
    assert "MLflow no disponible" in res["notes"] and "backend caído" in res["notes"]
    assert res["mlflow"] is None and res["status"] == "valid"


# ----------------------------------------------------------------- ronda de revisión 1

def _fake_mod(name, **attrs):
    import types
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def test_runtime_versions_with_healthy_torch_and_tensorrt(monkeypatch):
    import types
    torch = _fake_mod("torch", version=types.SimpleNamespace(cuda="12.4"),
                      backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: 90100)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "tensorrt", _fake_mod("tensorrt", __version__="10.3.0"))
    assert runtime_versions() == {"cuda": "12.4", "cudnn": "9.1.0", "trt": "10.3.0"}


@pytest.mark.parametrize("exc", [OSError("libcudart.so"), RuntimeError("x"), AttributeError("y")])
def test_runtime_versions_with_broken_libs_is_null(monkeypatch, exc):
    class Broken:
        def __getattr__(self, n):
            raise exc

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "tensorrt", raising=False)

    import importlib.abc
    import importlib.machinery

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name in ("torch", "tensorrt"):
                return importlib.machinery.ModuleSpec(name, Loader())
            return None

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise exc

    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    assert runtime_versions() == {"cuda": None, "cudnn": None, "trt": None}


def test_noisy_adapter_fp_loop_is_bounded(monkeypatch):
    import numpy as np

    from padel.types import BallDetection, FrameDetections
    monkeypatch.setattr(ad, "BALL_FP_RATE", 1.0)
    a = ad.SimReferenceNoisy()
    fd = FrameDetections(0, 0.0, [], BallDetection(5.0, 5.0, 1.0))
    out = a._perturb(fd, np.random.default_rng(0), (10, 10))  # imagen < FP_MIN_DIST_PX: no hay punto lejano
    assert out.ball is not None


def test_write_result_failure_closes_mlflow_run_as_failed(fx, monkeypatch):
    calls = []

    class FakeML:
        def end_run(self, status=None):
            calls.append(status)

    class Run:
        class info:
            run_id = "r1"

    monkeypatch.setattr(runm, "_mlflow_start", lambda *a, **k: (FakeML(), Run()))

    def boom(*a, **k):
        raise OSError("disco lleno")

    monkeypatch.setattr(resm, "write_result", boom)
    with pytest.raises(OSError):
        run(fx, mlflow_uri="file:/x")
    assert calls == ["FAILED"]


# ----------------------------------------------------------------- T-207 (ADR-018)

def runa(fx, adapter, host="mac", probes=NOGPU, **kw):
    return runm.run_suite(suitem.load_suite(fx.suite), adapter, host=host, data_root=fx.data,
                          out_dir=fx.repo / "benchmarks/results", repo=fx.repo, probes=probes, **kw)[1]


@pytest.mark.parametrize("trained,also_t2", [(("t1",), False), (("match-B",), True),
                                             (("S0-synthetic@v1",), True),
                                             (("S0-synthetic@v1:test",), True)])
def test_sc1_trained_on_overlap_is_invalid_leak(fx, trained, also_t2):
    res = runa(fx, FakeAdapter(trained_on=trained))
    assert res["status"] == "invalid_leak"
    assert "t1" in res["notes"] and ("t2" in res["notes"]) == also_t2
    assert res["model"]["trained_on"] == list(trained)


def test_sc1_video_sha_in_trained_on_is_leak(fx):
    man = json.loads(fx.manifest.read_text())
    sha = next(c["video"]["sha256"] for c in man["clips"] if c["id"] == "t2")
    res = runa(fx, FakeAdapter(trained_on=(sha,)))
    assert res["status"] == "invalid_leak" and "t2" in res["notes"] and "t1" not in res["notes"]


def test_sc2_trained_on_without_overlap_stays_valid(fx):
    other = ("a1", "match-A", "S0-synthetic@v1:train", "PT100-F")
    assert runa(fx, FakeAdapter(trained_on=other))["status"] == "valid"
    assert runa(fx, ad.resolve("sim-reference"))["status"] == "valid"


def test_sc3_reference_adapters_are_not_baseline_eligible(fx):
    for name in ("sim-reference", "sim-reference-noisy"):
        res = runa(fx, ad.resolve(name))
        assert res["status"] == "valid" and res["model"]["kind"] == "reference"
        assert res["checks"]["baseline_eligible"] is False


def test_sc4_model_kind_is_eligible_and_inconsistent_ones_fail(fx):
    res = runa(fx, FakeAdapter(kind="model"))
    assert res["status"] == "valid" and res["model"]["kind"] == "model"
    assert res["checks"]["baseline_eligible"] is True
    with pytest.raises(ValueError, match="sim-reference"):
        runa(fx, FakeAdapter(name="sim-reference-x", kind="model"))
    with pytest.raises(ValueError, match="kind"):
        runa(fx, FakeAdapter(kind="otro"))
    bad = json.loads(json.dumps(res))
    bad["model"]["kind"] = "reference"
    with pytest.raises(ValueError, match="baseline_eligible"):
        resm.validate_result(bad)
    bad = json.loads(json.dumps(res))
    bad["status"] = "incomplete"
    with pytest.raises(ValueError, match="baseline_eligible"):
        resm.validate_result(bad)


@pytest.mark.parametrize("host,status", [("pc3080", "incomplete"), ("runpod", "incomplete"),
                                         ("mac", "valid")])
def test_sc5_gpu_host_without_gpu(fx, monkeypatch, host, status):
    monkeypatch.setattr(envm.shutil, "which", lambda _: None)
    res = runa(fx, ad.resolve("sim-reference"), host=host, probes=envm.DEFAULT_PROBES)
    assert res["status"] == status
    if status == "incomplete":
        assert "nvidia-smi" in res["notes"] and f"--host {host}" in res["notes"]
        assert res["host"]["gpu"] is None and res["host"]["cudnn"] is None


@pytest.mark.parametrize("split", ["train", "val"])
def test_sc6_split_other_than_test_is_never_valid(tmp_path, monkeypatch, split):
    monkeypatch.setattr(brf, "CLIPS", (*brf.CLIPS, ("v1", "match-C", "val", 500)))
    fx = build(tmp_path, split=split)
    res = runa(fx, ad.resolve("sim-reference"))
    assert res["status"] == "incomplete" and f"split {split!r}" in res["notes"]


def test_sc7_weights_vs_card(fx, tmp_path):
    w = write_weights(tmp_path / "w1", card_sha="0" * 64)
    res = runa(fx, FakeAdapter(weights_path=w))
    assert res["status"] == "invalid_environment" and "pesos" in res["notes"]
    assert res["model"]["weights_sha256"] == hashlib.sha256(w.read_bytes()).hexdigest()
    w = write_weights(tmp_path / "w2")
    res = runa(fx, FakeAdapter(weights_path=w, declared_sha="1" * 64))
    assert res["status"] == "invalid_environment" and "el adaptador declara" in res["notes"]
    w = write_weights(tmp_path / "w3", card=False)
    res = runa(fx, FakeAdapter(weights_path=w))
    assert res["status"] == "incomplete" and "pesos sin ficha" in res["notes"]
    assert res["model"]["weights_sha256"] == hashlib.sha256(w.read_bytes()).hexdigest()
    res = runa(fx, FakeAdapter(weights_path=tmp_path / "no.onnx"))
    assert res["status"] == "incomplete" and "no existe" in res["notes"]


def test_sc8_coherent_weights_and_card_is_valid(fx, tmp_path):
    w = write_weights(tmp_path / "w")
    sha = hashlib.sha256(w.read_bytes()).hexdigest()
    for declared in (None, sha):
        res = runa(fx, FakeAdapter(weights_path=w, declared_sha=declared))
        assert res["status"] == "valid" and res["model"]["weights_sha256"] == sha


def _break(kind):
    def tf(fd, rep):
        if fd.frame != 110:
            return fd
        if kind == "bbox":
            fd.players[0].bbox = (float("nan"), *fd.players[0].bbox[1:])
        elif kind == "bbox-none":
            fd.players[0].bbox = (None, *fd.players[0].bbox[1:])
        elif kind == "ball-str":
            fd.ball = BallDetection("12.0", 5.0, 0.9)
        elif kind == "ball-none":
            fd.ball = BallDetection(None, 5.0, 0.9)
        else:
            fd.ball = BallDetection(float(kind), 5.0, 0.9)
        return fd
    return tf


@pytest.mark.parametrize("kind", ["nan", "inf", "-inf", "bbox", "bbox-none", "ball-str", "ball-none"])
def test_sc9_non_finite_coordinates_abort(fx, cli, monkeypatch, capsys, kind):
    with pytest.raises(ValueError, match=r"clip t1, fotograma 110"):
        runa(fx, FakeAdapter(transform=_break(kind)))
    assert results(fx) == []
    monkeypatch.setitem(ad.ADAPTERS, "bad", lambda: FakeAdapter(name="bad", transform=_break(kind)))
    assert cli(model="bad") == 2
    assert "fotograma 110" in capsys.readouterr().err and results(fx) == []


def test_sc10_nondeterminism_only_warns(fx):
    def tf(fd, rep):
        if rep >= 1 and fd.ball is not None:
            fd.ball = BallDetection(fd.ball.u + 1.0, fd.ball.v, fd.ball.conf)
        return fd
    res = runa(fx, FakeAdapter(transform=tf))
    assert res["checks"]["deterministic"] is False and "no determinista" in res["notes"]
    assert res["status"] == "valid"
    assert runa(fx, FakeAdapter())["checks"]["deterministic"] is True


def test_sc11_cudnn_normalisation(monkeypatch):
    import types
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    for raw, want in ((90100, "9.1.0"), (8902, "8.9.2"), (0, None), ("x", None), (True, None),
                     (765, None), (999, None), (1000, "1.0.0"), (10**7, None)):
        torch = _fake_mod("torch", version=types.SimpleNamespace(cuda="12.4"),
                          backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda r=raw: r)))
        monkeypatch.setitem(sys.modules, "torch", torch)
        assert runtime_versions()["cudnn"] == want


def test_sc12_manifest_sha_is_of_bytes_read(fx, monkeypatch):
    original = fx.manifest.read_bytes()
    real = runm.manm.verify_loaded

    def tampering(man, spec, root):
        fx.manifest.write_bytes(original + b" ")
        return real(man, spec, root)
    monkeypatch.setattr(runm.manm, "verify_loaded", tampering)
    res = runa(fx, ad.resolve("sim-reference"))
    assert res["manifest"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert res["manifest"]["sha256"] != hashlib.sha256(fx.manifest.read_bytes()).hexdigest()


@pytest.mark.parametrize("empty", [(), ("",), ("  ",), ("", " \t")])
def test_model_without_trained_on_is_incomplete_and_not_eligible(fx, empty):
    res = runa(fx, FakeAdapter(trained_on=empty))
    assert res["status"] == "incomplete" and "trained_on vacío" in res["notes"]
    assert res["checks"]["baseline_eligible"] is False
    assert runa(fx, ad.resolve("sim-reference"))["status"] == "valid"  # la referencia no entrena


@pytest.mark.parametrize("bad", ["t1", None, ("a", 1), 5])
def test_trained_on_must_be_a_sequence_of_str(fx, bad):
    with pytest.raises(ValueError, match="trained_on"):
        runa(fx, FakeAdapter(trained_on=bad))


@pytest.mark.parametrize("host", ["pc3080-2", "pc308", "", "MAC"])
def test_unknown_host_is_never_valid(fx, host):
    res = runa(fx, ad.resolve("sim-reference"), host=host)
    assert res["status"] == "incomplete" and "no reconocido" in res["notes"]


# ------------------------------------------- T-210: `bench score` = `bench run` ante el mismo motivo


def _run_and_score(fx, cli, *, gt=None, manifest=False):
    """Mismo repo, mismo motivo: `bench run` y `bench score`. Devuelve (resultado run, resultado score)."""
    work = fx.repo.parent / "work"
    out2 = fx.repo.parent / "score"
    cli("--keep-work", str(work))
    run_res = json.loads(results(fx)[0].read_text())
    gt = gt or work / "gt.jsonl"
    argv = ["bench", "score", "--gt", str(gt), "--pred", str(gt if manifest else work / "pred.jsonl"),
            "--suite", "S0-ball@v1", "--dataset", "S0-synthetic@v1", "--model", "sim-reference",
            "--host", "mac", "--components", "ball", "--out", str(out2)]
    if manifest:
        argv += ["--manifest", str(fx.manifest), "--spec", str(fx.spec), "--data-root", str(fx.data)]
    main(argv)
    return run_res, json.loads(next(out2.iterdir()).read_text())


def test_sc1_dirty_tree_same_state_in_run_and_score(fx, cli):
    (fx.repo / "extra.txt").write_text("sin commit")
    a, b = _run_and_score(fx, cli)
    assert a["status"] == b["status"] == "invalid_environment"
    assert resm.REASON_DIRTY in a["notes"] and resm.REASON_DIRTY in b["notes"]
    assert a["git"]["dirty"] is True and b["git"]["dirty"] is True


def test_sc2_no_git_same_state_in_run_and_score(fx, cli, monkeypatch):
    import shutil
    shutil.rmtree(fx.repo / ".git")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(fx.repo.parent))
    a, b = _run_and_score(fx, cli)
    assert a["status"] == b["status"] == "incomplete"
    assert resm.REASON_NO_GIT in a["notes"] and resm.REASON_NO_GIT in b["notes"]
    assert a["git"]["sha"] is None and b["git"]["sha"] is None


def _tamper_t1(fx):
    v = fx.data / "videos/t1.mp4"
    v.write_bytes(v.read_bytes()[:-1] + b"\x00\x01")
    return "clip t1: SHA-256 de videos/t1.mp4 no coincide (vídeo modificado)"


def test_sc3_unverified_manifest_same_state_in_run_and_score(fx, cli):
    msg = _tamper_t1(fx)
    a, b = _run_and_score(fx, cli, gt=fx.data / "labels/t1.jsonl", manifest=True)
    assert a["status"] == b["status"] == "invalid_manifest"
    assert msg in a["notes"] and msg in b["notes"]


def test_sc4_priority_invalid_manifest_over_dirty_in_both(fx, cli):
    msg = _tamper_t1(fx)
    (fx.repo / "extra.txt").write_text("sin commit")
    a, b = _run_and_score(fx, cli, gt=fx.data / "labels/t1.jsonl", manifest=True)
    assert a["status"] == b["status"] == "invalid_manifest"
    assert msg in a["notes"] and msg in b["notes"]
    assert resm.REASON_DIRTY in a["notes"] and resm.REASON_DIRTY in b["notes"]
