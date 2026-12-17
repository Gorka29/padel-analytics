"""`padel bench env` (T-272, SC9): expone `envm.capture` para comprobar el entorno de un host."""

from __future__ import annotations

import json
from pathlib import Path

from padel import cli
from padel.bench import env as envm

GPU = {"gpu": "NVIDIA GeForce RTX 3080", "driver": "555.1"}
RT = {"cuda": "12.4", "cudnn": "9", "trt": None}


def _probes(gpu):
    return envm.EnvProbes(gpu=lambda: gpu, runtime=lambda: RT,
                          deps=lambda repo: {"source": "pip-freeze", "sha256": "ab" * 32, "count": 3})


def test_sc9_env_with_gpu(monkeypatch, capsys):
    monkeypatch.setattr(envm, "DEFAULT_PROBES", _probes(GPU))
    rc = cli.main(["bench", "env", "--host", "pc3080", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["host"]["gpu"] == "NVIDIA GeForce RTX 3080"
    assert out["host"]["cuda"] == "12.4"
    assert out["missing"] == []
    assert set(out) == {"host", "env", "git", "missing"}
    assert str(Path.cwd()) not in json.dumps(out)


def test_sc9_env_without_gpu_on_gpu_host_fails(monkeypatch, capsys):
    monkeypatch.setattr(envm, "DEFAULT_PROBES", _probes(None))
    rc = cli.main(["bench", "env", "--host", "pc3080", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert "host.gpu" in out["missing"]


def test_sc9_env_mac_without_gpu_is_ok(monkeypatch, capsys):
    monkeypatch.setattr(envm, "DEFAULT_PROBES", _probes(None))
    rc = cli.main(["bench", "env", "--host", "mac"])
    text = capsys.readouterr().out
    assert rc == 0
    assert "missing" in text
    assert str(Path.cwd()) not in text


def test_sc9_env_rejects_unknown_host(capsys):
    try:
        cli.main(["bench", "env", "--host", "otro"])
    except SystemExit as e:
        assert e.code == 2
    else:  # pragma: no cover
        raise AssertionError("debía rechazar el host")
