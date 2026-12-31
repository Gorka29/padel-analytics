"""Medidas largas de CPU en el Linux del PC (T-319): sin red ni PC, con `ssh`/`scp`/`wsl` falsos y el agente real.

El `sides_eval.py` que miden los tests es de prueba y va versionado en un repositorio temporal; qué hace cada
medida se elige con `--scenario`. No interviene `padel.sim`: no es una tarea de algoritmo.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FAKES = REPO / "tests" / "fakes"
PIPELINE = REPO / "scripts" / "pipeline"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, PIPELINE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cpu = _load("pc3080_cpu_under_test", "pc3080_cpu.py")
agent = cpu.agent

HOST = "pc-secreto-xyz"
USER = "Ana María de la Peña"
SCRIPT = "scripts/experiments/sides_eval.py"

# Medida de prueba: cada nombre de `--scenario` es un comportamiento.
MEASURE = '''import os, sys
print("MARCA-SOLO-EN-ESTE-COMMIT", flush=True)
'''


def _git(repo: Path, *args: str) -> str:
    cfg = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *cfg, "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Repositorio con `origin` y un commit final que no está subido."""
    top = tmp_path_factory.mktemp("plantilla")
    repo, origin = top / "repo", top / "origin.git"
    (repo / "scripts" / "experiments").mkdir(parents=True)
    (repo / "src" / "padel").mkdir(parents=True)
    (repo / "src" / "padel" / "__init__.py").write_text("")
    (repo / ".gitignore").write_text("runs/\n")
    (repo / SCRIPT).write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "origin", "HEAD")
    (repo / SCRIPT).write_text(MEASURE)
    _git(repo, "commit", "-q", "-am", "medida sin subir")
    return repo


class PC:
    def __init__(self, tmp: Path, template: Path, monkeypatch, capsys):
        self.tmp, self.mp, self.capsys = tmp, monkeypatch, capsys
        self.dir = tmp / "pcdisk-seco"
        self.python = tmp / "pcpy-seco" / "python"
        self.home = tmp / "casa-linux"
        self.root = tmp / "localrepo"
        self.log = tmp / "calls.jsonl"
        (tmp / "tmpdir").mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(tmp / "tmpdir"))
        shutil.copytree(template, self.root)
        self.sha = _git(self.root, "rev-parse", "HEAD")
        bindir = tmp / "bin"
        bindir.mkdir()
        for tool, fake in (("ssh", "fake_ssh_pc.py"), ("scp", "fake_scp.py"), ("wsl.exe", "fake_wsl.py")):
            (bindir / tool).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKES / fake}" "$@"\n')
            (bindir / tool).chmod(0o755)
        venv = self.home / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (venv / "python").chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("FAKE_LOG", str(self.log))
        monkeypatch.setenv("FAKE_PC_PYTHON", str(self.python))
        monkeypatch.setenv("FAKE_WSL_HOME", str(self.home))
        for k in ("FAKE_SSH_MODE", "FAKE_SCP_MODE", "FAKE_WSL_DELAY", "FAKE_WSL_ABSENT"):
            monkeypatch.delenv(k, raising=False)
        self.envfile = tmp / "remote.env"
        monkeypatch.setenv("PADEL_REMOTE_ENV", str(self.envfile))
        self.write_env()

    def write_env(self, **over):
        vals = {"PC3080_HOST": HOST, "PC3080_USER": USER, "PC3080_DIR": str(self.dir),
                "PC3080_PYTHON": str(self.python), "PC3080_WSL_PYTHON": "venv/bin/python", **over}
        self.envfile.write_text("".join(f"{k}='{v}'\n" for k, v in vals.items() if v is not None),
                                encoding="utf-8")

    def go(self, *args: str, **kw):
        rc = cpu.main(list(args), root=self.root, **kw)
        cap = self.capsys.readouterr()
        return rc, cap.out, cap.err

    def launch(self, *opts: str, minutes: str | None = "5", cmd: list[str] | None = None, **kw):
        head = ["launch"] if minutes is None else ["launch", "--minutes", minutes]
        return self.go(*head, "--", *(cmd if cmd is not None else [SCRIPT, "dev", *opts]), **kw)

    def calls(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(x) for x in self.log.read_text().splitlines()]


@pytest.fixture
def pc(tmp_path, template, monkeypatch, capsys):
    return PC(tmp_path, template, monkeypatch, capsys)


# --- tarea 1: lista cerrada, duración y árbol limpio ------------------------------------------------------

REJECTED = [
    [SCRIPT, "reserve"], [SCRIPT, "cpu"], [SCRIPT, "dev", "--seeds", "8200-8219"], [SCRIPT, "dev", "--seeds", "0-20"],
    [SCRIPT, "dev", "--seed", "1"], [SCRIPT, "dev", "--seeds=0"], [SCRIPT, "dev", "--workers", "17"],
    ["scripts/experiments/otro.py", "dev"], ["padel", "bench", "env"], [SCRIPT], [],
    [SCRIPT, "dev", "--seeds", "5-2"], [SCRIPT, "dev", "--seeds", "0", "--seeds", "1"],
    [SCRIPT, "dev", "--scenario"], [SCRIPT, "dev", "--scenario", "../x"], [SCRIPT, "dev", "--fps", "0"],
    [SCRIPT, "dev", "--fps", "nan"], [SCRIPT, "dev", "--workers", "0"], [SCRIPT, "dev", "suelto"],
    [SCRIPT, "dev", "--seeds", "1", "2"], [SCRIPT, "dev", "--seeds", "١"],
]


def test_sc12_the_list_accepts_only_development_measures():
    for cmd in ([SCRIPT, "dev"], [SCRIPT, "dev", "--scenario", "a", "d1_loss5", "--seeds", "0-1"],
                [SCRIPT, "dev", "--seeds", "19", "--fps", "12.5", "--workers", "16"]):
        assert agent.check_measure(cmd) == cmd
    for cmd in REJECTED:
        with pytest.raises(agent.Reject):
            agent.check_measure(cmd)


def test_sc12_rejected_orders_never_connect(pc):
    for cmd in REJECTED:
        rc, _, err = pc.launch(cmd=cmd)
        assert rc == 78, (cmd, err)
    assert pc.calls() == []


def test_sc19_launch_needs_a_whole_number_of_minutes(pc):
    for minutes in (None, "0", "-5", "1.5", "mucho", ""):
        rc, _, err = pc.launch(minutes=minutes)
        assert rc == 78 and "--minutes" in err, (minutes, err)
    assert pc.go("launch", "--minutes")[0] == 78
    assert pc.calls() == []


@pytest.mark.parametrize("name", ["a.txt-nuevo", SCRIPT])
def test_sc2_dirty_tree_never_connects(pc, name):
    (pc.root / name).write_text("sin commit\n")
    rc, _, err = pc.launch()
    assert rc == 78 and "sin commit" in err
    assert pc.calls() == []


def test_wsl_python_is_required_and_relative(pc):
    for value in (None, "/usr/bin/python3", "../venv/python", "venv/../../x", "con espacio/python"):
        pc.write_env(PC3080_WSL_PYTHON=value)
        rc, _out, err = pc.launch()
        assert rc == 78 and "PC3080_WSL_PYTHON" in err, (value, err)
    assert pc.calls() == []
