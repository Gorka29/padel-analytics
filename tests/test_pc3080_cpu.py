"""Medidas largas de CPU en el Linux del PC (T-319): sin red ni PC, con `ssh`/`scp`/`wsl` falsos y el agente real.

El `sides_eval.py` que miden los tests es de prueba y va versionado en un repositorio temporal; qué hace cada
medida se elige con `--scenario`. No interviene `padel.sim`: no es una tarea de algoritmo.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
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
MEASURE = '''import json, os, socket, subprocess, sys, time
from pathlib import Path

import padel

print("MARCA-SOLO-EN-ESTE-COMMIT", flush=True)
home = Path(os.environ["HOME"])
args = sys.argv[2:]
names = args[args.index("--scenario") + 1:] if "--scenario" in args else []
rc = 0
for name in names:
    if name.startswith("rc"):
        sys.stdout.buffer.write(b"normal \\xff\\r\\nsin fin")
        sys.stderr.buffer.write(b"error \\xfe\\n")
        rc = int(name[2:])
    elif name == "env":
        print(json.dumps({"keys": sorted(os.environ), "padel": padel.__file__, "cwd": os.getcwd(),
                          "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}))
    elif name == "private":
        text = " ".join([str(home), os.getcwd(), socket.gethostname(), (home / "private.txt").read_text()])
        print(text)
        print("fallo en " + text, file=sys.stderr)
        rc = 1
    elif name == "dirty":
        Path("sucio.txt").write_text("x")
    elif name == "count":
        with open(home / "count", "a") as fh:
            fh.write("x")
    elif name == "wait":
        while not (home / "go").exists():
            time.sleep(0.02)
    elif name == "sleep":
        nap = [sys.executable, "-c", "import time; time.sleep(60)"]
        kids = [subprocess.Popen(nap), subprocess.Popen(nap)]
        if sys.platform == "linux":  # sólo /proc encuentra al que cambia de grupo
            kids.append(subprocess.Popen(nap, start_new_session=True))
        print("PIDS", os.getpid(), *[k.pid for k in kids], flush=True)
        time.sleep(60)
sys.exit(rc)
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


# --- tarea 2: ayudante de Linux y sweep -----------------------------------------------------------------


class Run:
    """Carpeta de una ejecución ya subida al «PC»: la que el Mac deja antes de llamar al agente."""

    def __init__(self, pc: PC, *opts: str, **over):
        self.pc = pc
        self.id = cpu.pc.new_run_id()
        self.dir = pc.dir / "runs" / self.id
        self.dir.mkdir(parents=True)
        for f in ("pc3080_cpu_agent.py", "pc3080_agent.py"):
            shutil.copy(PIPELINE / f, self.dir / f)
        _git(pc.root, "bundle", "create", str(self.dir / "repo.bundle"), "HEAD")
        job = {"run_id": self.id, "nonce": "ab" * 8, "run_dir": str(self.dir), "base_dir": str(pc.dir),
               "wsl_python": "venv/bin/python", "sha": _git(pc.root, "rev-parse", "HEAD"),
               "cmd": [SCRIPT, "dev", *opts], "limit_s": 60, "versions": agent.versions(), **over}
        self.job = self.dir / "job.json"
        self.job.write_text(json.dumps({k: v for k, v in job.items() if v is not None}), encoding="utf-8")

    def argv(self, action: str) -> list[str]:
        return ["wsl.exe", "--cd", "~", "--exec", "venv/bin/python", str(self.dir / "pc3080_cpu_agent.py"),
                action, str(self.job)]

    def helper(self) -> list[dict]:
        """Ejecuta el ayudante de Linux con la entrada abierta y devuelve sus mensajes."""
        with subprocess.Popen(self.argv("linux"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as p:
            events = [json.loads(x) for x in p.stdout]
            assert p.wait() == 0, p.stderr.read()
        return events

    def sweep(self) -> int:
        out = subprocess.run(self.argv("sweep"), capture_output=True, text=True, check=True).stdout
        return json.loads(out)["leftover"]

    def out(self, name: str) -> bytes:
        return (self.dir / "out" / name).read_bytes()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait(cond, seconds: float = 10.0):
    end = time.monotonic() + seconds
    while not (got := cond()):
        assert time.monotonic() < end, "no llegó a tiempo"
        time.sleep(0.02)
    return got


def test_sc1_runs_the_exact_head_from_its_own_copy(pc):
    absent = subprocess.run(["git", "-C", str(pc.tmp), "--git-dir", _git(pc.root, "remote", "get-url", "origin"),
                             "cat-file", "-e", pc.sha], capture_output=True, check=False)
    assert absent.returncode != 0  # el commit no está en `origin`
    run = Run(pc, "--scenario", "env")
    started, done = run.helper()
    copy = pc.home / ".padel-cpu" / "repo"
    assert (started["event"], done["event"]) == ("started", "finished")
    assert started["sha"] == done["sha"] == pc.sha == _git(copy, "rev-parse", "HEAD")
    assert done["rc"] == 0 and done["changed"] is False and done["versions"] == agent.versions()
    lines = run.out("stdout.txt").decode().splitlines()
    assert lines[0] == "MARCA-SOLO-EN-ESTE-COMMIT"
    seen = json.loads(lines[1].replace("<HOME>", str(pc.home)))
    assert seen["gpu"] == "" and Path(seen["cwd"]).resolve() == copy.resolve()
    assert Path(seen["padel"]).resolve() == (copy / "src" / "padel" / "__init__.py").resolve()
    extra = set(seen["keys"]) - {"__CF_USER_TEXT_ENCODING", "LC_CTYPE"}  # las pone el sistema
    assert extra == {"PATH", "HOME", "LANG", "PYTHONUTF8", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
                     "PYTHONPYCACHEPREFIX", "PADEL_CPU_RUN", "PADEL_CPU_BASE"}


@pytest.mark.parametrize("code", [0, 3, 200])
def test_sc3_both_outputs_byte_for_byte_and_the_real_code(pc, code):
    run = Run(pc, "--scenario", f"rc{code}")
    done = run.helper()[-1]
    assert done["rc"] == code
    assert run.out("stdout.txt") == b"MARCA-SOLO-EN-ESTE-COMMIT\nnormal \xff\r\nsin fin"
    assert run.out("stderr.txt") == b"error \xfe\n"
    for name, meta in done["outputs"].items():
        assert meta == {"bytes": len(run.out(name)), "sha256": hashlib.sha256(run.out(name)).hexdigest(),
                        "redactions": 0}


def test_sc11_different_versions_do_not_run(pc, monkeypatch):
    here = agent.versions()
    major, minor, patch = here["python"].split(".", 2)
    cases = {"python": {**here, "python": f"{major}.{minor}.{int(patch) + 1}"},
             "scipy": {**here, "scipy": "0.0.1"}, "numpy": here}
    for name, mac in cases.items():
        monkeypatch.setenv("FAKE_WSL_ABSENT", "numpy" if name == "numpy" else "")
        run = Run(pc, versions=mac)
        event, = run.helper()
        assert event["event"] == "versions"
        assert [d.split(":")[0] for d in event["diff"]] == [name], event["diff"]
        assert mac[name] in event["diff"][0] and ("ausente" in event["diff"][0]) == (name == "numpy")
        assert not (run.dir / "out").exists() and not (run.dir / "raw").exists()


def test_sc11_the_compared_libraries_cover_what_the_measure_loads():
    probe = ("import importlib.metadata as m, json, runpy, sys\n"
             "runpy.run_path(sys.argv[1], run_name='sonda')\n"
             "dists = m.packages_distributions()\n"
             "std = sys.stdlib_module_names\n"
             "print(json.dumps(sorted({d for n in list(sys.modules) if n not in std and '.' not in n\n"
             "                         for d in dists.get(n, [])})))\n")
    out = subprocess.run([sys.executable, "-c", probe, str(REPO / SCRIPT)], capture_output=True, text=True,
                         check=True).stdout
    loaded = {d.lower() for d in json.loads(out.splitlines()[-1])} - {"padel-analytics"}
    assert {"numpy"} <= loaded <= set(agent.LIBS), loaded


def test_sc13_nothing_private_in_the_outputs(pc):
    run = Run(pc, "--scenario", "private")
    pc.home.joinpath("private.txt").write_text(
        f"{run.dir} {pc.dir} /mnt/c/Users/Secreto/x pingu_linux pingu_linuxero")
    done = run.helper()[-1]
    assert done["rc"] == 1
    for name in ("stdout.txt", "stderr.txt"):
        text = run.out(name).decode()
        for private in (str(pc.home), str(pc.dir), socket.gethostname(), "pingu_linux ", "Secreto"):
            assert private not in text, (name, private, text)
        assert "pingu_linuxero" in text  # sólo como palabra suelta
        assert done["outputs"][name]["redactions"] >= 5
        assert str(pc.home) in (run.dir / "raw" / name).read_text()  # el original se queda en el PC


def test_sweep_kills_the_whole_group(pc):
    run = Run(pc)
    nap = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        (run.dir / "pgid").write_text(str(nap.pid))
        threading.Thread(target=nap.wait, daemon=True).start()
        assert run.sweep() == 0
        _wait(lambda: nap.poll() is not None, 5)
    finally:
        nap.kill()
