"""Medidas largas de CPU en el Linux del PC (T-319): sin red ni PC, con `ssh`/`scp`/`wsl` falsos y el agente real.

El `sides_eval.py` que miden los tests es de prueba y va versionado en un repositorio temporal; qué hace cada
medida se elige con `--scenario`. No interviene `padel.sim`: no es una tarea de algoritmo.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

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
    _git(repo, "bundle", "create", str(top / "repo.bundle"), "HEAD")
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
        self.bundle = template.parent / "repo.bundle"
        self.sha = _git(self.root, "rev-parse", "HEAD")
        bindir = tmp / "bin"
        bindir.mkdir()
        for tool, fake in (("ssh", "fake_ssh_pc.py"), ("scp", "fake_scp.py"), ("wsl.exe", "fake_wsl.py")):
            # `-S`: los falsos sólo usan la biblioteca estándar y así arrancan antes (SC14)
            (bindir / tool).write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "{FAKES / fake}" "$@"\n')
            (bindir / tool).chmod(0o755)
        venv = self.home / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (venv / "python").chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("FAKE_LOG", str(self.log))
        monkeypatch.setenv("FAKE_PC_PYTHON", str(self.python))
        monkeypatch.setenv("FAKE_WSL_HOME", str(self.home))
        (tmp / "proc").mkdir()  # el `/proc` que ve `diag` (en un Mac no lo hay)
        monkeypatch.setenv("FAKE_PROC", str(tmp / "proc"))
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
    box = PC(tmp_path, template, monkeypatch, capsys)
    yield box
    _no_process_left(box)


def _no_process_left(box: PC) -> None:
    """Ningún supervisor ni medida puede sobrevivir a su test."""
    if box.home.exists():
        (box.home / "go").touch()
    left = []
    for name, group in (("supervisor.pid", False), ("pgid", True)):
        for f in box.dir.glob(f"runs/*/{name}"):
            pid = int(f.read_text())
            kill = os.killpg if group else os.kill
            end = time.monotonic() + 10
            while _signal(kill, pid, 0):
                if time.monotonic() >= end:
                    _signal(kill, pid, signal.SIGKILL)
                    left.append((name, pid))
                    break
                time.sleep(0.02)
    assert not left, f"procesos vivos tras el test: {left}"


def _signal(kill, pid: int, sig: int) -> bool:
    try:
        kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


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
        shutil.copy(pc.bundle, self.dir / "repo.bundle")
        job = {"run_id": self.id, "nonce": "ab" * 8, "run_dir": str(self.dir), "base_dir": str(pc.dir),
               "wsl_python": "venv/bin/python", "sha": pc.sha,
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

    def agent(self, action: str, arg: str | None = None) -> dict:
        """Lo que hace `ssh`: el agente subido, hasta su línea final."""
        # `-S`: en el PC el agente sólo usa la biblioteca estándar (SC14)
        out = subprocess.run([sys.executable, "-S", str(self.dir / "pc3080_cpu_agent.py"), action,
                              arg or str(self.job)],
                             capture_output=True, text=True, check=True, timeout=120).stdout
        got, = [m for x in out.splitlines() if (m := cpu.pc.parse_marker(x, "ab" * 8))]
        return got

    def status(self) -> str:
        return self.agent("status", "ab" * 8)["status"]["state"]

    def result(self, seconds: float = 30.0) -> dict:
        """Espera el resultado mirando sólo el disco del «PC»: ninguna llamada."""
        path = self.dir / "result.json"
        _wait(path.exists, seconds)
        return json.loads(path.read_text(encoding="utf-8"))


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
    # `before`: lo que el intérprete ya trae al arrancar (en 3.11, un `.pth` de setuptools) no lo carga la medida
    probe = ("import sys\n"
             "before = set(sys.modules)\n"
             "import importlib.metadata as m, json, runpy\n"
             "runpy.run_path(sys.argv[1], run_name='sonda')\n"
             "dists = m.packages_distributions()\n"
             "skip = before | sys.stdlib_module_names\n"
             "print(json.dumps(sorted({d for n in list(sys.modules) if n not in skip and '.' not in n\n"
             "                         for d in dists.get(n, [])})))\n")
    out = subprocess.run([sys.executable, "-c", probe, str(REPO / SCRIPT)], capture_output=True, text=True,
                         check=True).stdout
    # charset-normalizer: `numpy.f2py` la importa si está instalada, sólo para leer Fortran; no toca las cifras
    loaded = {d.lower() for d in json.loads(out.splitlines()[-1])} - {"padel-analytics", "charset-normalizer"}
    assert {"numpy"} <= loaded <= set(agent.LIBS), loaded


def test_sweep_kills_the_whole_group(pc):
    run = Run(pc)
    nap = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True,
                           env={**os.environ, "PADEL_CPU_RUN": run.id})
    try:
        (run.dir / "pgid").write_text(str(nap.pid))
        threading.Thread(target=nap.wait, daemon=True).start()
        assert run.sweep() == 0
        _wait(lambda: nap.poll() is not None, 5)
    finally:
        nap.kill()


# --- tarea 3: lanzador, supervisor y estado --------------------------------------------------------------


def _printed_pids(run: Run) -> list[int] | None:
    raw = run.dir / "raw" / "stdout.txt"
    lines = raw.read_text().splitlines() if raw.exists() else []
    return next(([int(p) for p in x.split()[1:]] for x in lines if x.startswith("PIDS ")), None)


def _measure_pids(run: Run) -> list[int]:
    return _wait(lambda: _printed_pids(run))


def test_sc9_the_pc_cuts_at_the_declared_limit_on_its_own(pc, monkeypatch):
    # Reloj inyectado y parado: el límite no lo gasta la preparación, por cargada que esté la máquina, y sólo avanza
    # cuando el test quiere. El ayudante, la medida y el corte son los de verdad; el Mac no llama.
    now = [0.0]
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep, time=time.time))
    monkeypatch.setattr(agent, "POLL_S", 0.05)
    run = Run(pc, "--scenario", "sleep", limit_s=600)
    worker = threading.Thread(target=agent.supervise, args=(run.job,), daemon=True)
    worker.start()
    try:
        pids = _wait(lambda: _printed_pids(run), 60)
        now[0] = 590.0
        time.sleep(4 * agent.POLL_S)  # el bucle ha mirado el reloj con 10 s por delante
        assert not (run.dir / "result.json").exists() and all(map(_alive, pids))  # antes del límite no corta
        now[0] = 600.0
        result = run.result(10)
        assert result["state"] == "cut" and result["leftover"] == 0, result
        assert result["duration_s"] >= 600
        assert "outputs" not in result and not (run.dir / "out").exists()
        for pid in pids:
            _wait(lambda pid=pid: not _alive(pid), 5)
        assert not (pc.home / ".padel-cpu" / "pycache" / run.id).exists()
    finally:
        now[0] = 600.0
        worker.join(30)
        (run.dir / "supervisor.pid").unlink(missing_ok=True)  # es el propio pytest: la limpieza no debe matarlo


@pytest.mark.parametrize("over", [{"limit_s": None}, {"limit_s": 0}, {"limit_s": -5}, {"limit_s": 1.5},
                                  {"limit_s": "60"}, {"limit_s": True}, {"cmd": [SCRIPT, "reserve"]},
                                  {"cmd": [SCRIPT, "dev", "--seeds", "8200-8219"]}],
                         ids=lambda o: json.dumps(o))
def test_sc19_sc12_the_agent_checks_the_job_again(pc, over):
    run = Run(pc, **over)
    assert run.agent("launch")["code"] == 78
    assert not (run.dir / "launch.json").exists() and not (run.dir / "raw").exists()
    assert not (pc.home / ".padel-cpu").exists()


def test_sc19_the_supervisor_checks_on_its_own(pc):
    run = Run(pc, limit_s=0)
    subprocess.run([sys.executable, str(run.dir / "pc3080_cpu_agent.py"), "supervise", str(run.job)], check=True,
                   timeout=60)
    assert json.loads((run.dir / "launch.json").read_text())["code"] == 78
    assert not (run.dir / "raw").exists()


def test_sc19_limit_spent_during_preparation_does_not_run(pc, monkeypatch):
    monkeypatch.setenv("FAKE_WSL_DELAY", "30")
    run = Run(pc, limit_s=1)
    reply = run.agent("launch")
    assert reply["code"] == 70 and "agotó antes de arrancar" in reply["reason"], reply
    assert run.result()["state"] == "prepare" and not (run.dir / "raw").exists()


def test_sc5_truncated_half_written_or_dirtied_is_never_done(pc):
    run = Run(pc, "--scenario", "dirty")
    assert run.agent("launch")["code"] == 0
    assert run.result()["state"] == "incomplete" and run.status() == "incomplete"
    run = Run(pc, "--scenario", "count")
    assert run.agent("launch")["code"] == 0
    good = run.result()
    assert good["state"] == "done" and good["rc"] == 0 and good["leftover"] == 0
    assert good["sha"] == pc.sha and good["versions"] == agent.versions() and good["duration_s"] >= 0
    assert run.status() == "done"
    out = run.dir / "out" / "stdout.txt"
    out.write_bytes(out.read_bytes()[:-3])
    assert run.status() == "broken"
    rc, shown, _err = pc.go("status", run.id)
    assert rc == 82 and "aviso" not in shown  # los procesos sí se comprobaron
    (run.dir / "result.json").write_text('{"state": "done", "rc"')
    rc, out_, err = pc.go("fetch", run.id)
    assert rc == 82 and "no se reanuda" in out_ + err
    assert not (pc.root / "runs" / "pc3080-cpu" / run.id / "stdout.txt").exists()


def test_status_without_a_start_is_unknown(pc):
    assert Run(pc).status() == "unknown"


def test_sc10_sc21_a_dead_supervisor_takes_the_measure_with_it(pc):
    run = Run(pc, "--scenario", "sleep")
    assert run.agent("launch")["code"] == 0
    assert run.status() == "running"
    assert (run.dir / "launcher.bye").exists() and (run.dir / "supervisor.err").exists()
    pids = _measure_pids(run)
    other = Run(pc, "--scenario", "count")
    assert other.agent("launch")["code"] == 76 and not (other.dir / "raw").exists()
    # el latido sigue después de que el lanzador se vaya (va después del 76: así la espera al latido no suma aparte)
    _wait(lambda: (run.dir / "beat").exists()
          and (run.dir / "beat").stat().st_mtime > (run.dir / "launcher.bye").stat().st_mtime, 5)
    os.kill(int((run.dir / "supervisor.pid").read_text()), signal.SIGKILL)
    _wait(lambda: not _alive(pids[0]), 5)
    assert run.status() == "broken"  # arrancada y sin resultado
    # SC21: traza sin cierre; el 82 dice que no hay resultado y `diag` la enseña
    assert _marks(run.dir) == ["boot", "locks", "started"] and _trace(run.dir)[0]["mode"] == "popen"
    rc, out, _err = pc.go("status", run.id)
    assert rc == 82 and "no hay resultado" in out
    _fake_boot(pc.tmp / "proc", run.dir)
    shown = _diag_of(pc, run)
    assert "traza: " in shown and '"m": "started"' in shown and "beat: " in shown
    again = Run(pc, "--scenario", "count")
    assert again.agent("launch")["code"] == 0
    assert again.result()["state"] == "done"
    for pid in pids[1:]:  # los hijos de la medida: mismo grupo
        _wait(lambda pid=pid: not _alive(pid), 5)


def test_cut_kills_wsl_if_it_does_not_leave():
    deaf = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE)
    agent._cut(deaf, 0.2)
    assert deaf.poll() is not None


def test_wsl_paths_and_errors():
    assert agent.to_wsl(r"C:\inventada\runs\x") == "/mnt/c/inventada/runs/x"
    assert agent.to_wsl("/tmp/x") == "/tmp/x"
    noise = "fallo en /home/pepe/x y C:\\Users\\Ana Maria\\y".encode("utf-16-le")
    text = agent._wsl_noise(noise, Path(PC_RUN), PC_DIR)
    assert "pepe" not in text and "Ana Maria" not in text and "fallo en" in text


PC_DIR = r"C:\datos\disco-seco"
PC_RUN = PC_DIR + r"\runs\20260101T000000-0000abcd"


@pytest.mark.parametrize("line", [
    "python: can't open file '/mnt/c/datos/disco-seco/runs/20260101T000000-0000abcd/pc3080_cpu_agent.py'",
    "fatal: /mnt/c/datos/disco-seco/repo.bundle",
    r"OSError: 'C:\\datos\\disco-seco\\agent.lock'",
    "en C:/Datos/Disco-Seco/x",
    "en /mnt/c/Users/Nombre Apellido/AppData",
    "no existe /mnt/c/Users/Nombre Apellido",
    r"en C:\Users\Nombre Apellido\y",
    "en C:/Users/Nombre Apellido/y",
    r"en 'C:\\Users\\Nombre Apellido\\y'",
])
def test_h1_wsl_errors_never_name_the_pc_folders(line):
    text = agent._wsl_noise(line.encode(), Path(PC_RUN), PC_DIR)
    assert "seco" not in text.lower() and "Apellido" not in text and "<PC_" in text, text


def test_h1_outputs_hide_a_windows_user_with_spaces(tmp_path):
    data = rb"a /mnt/c/Users/Nombre Apellido/x b C:\Users\Nombre Apellido\y c C:/Users/Nombre Apellido/z fin"
    text, n = agent.redact(data, agent.private_rules(tmp_path, str(tmp_path)))
    assert n == 3 and b"Apellido" not in text and text.endswith(b"/z fin"), text


def _fake_helper(monkeypatch, tmp_path, code: str, **over) -> tuple[dict, Path]:
    """Supervisor en el propio proceso, con `code` haciendo de `wsl.exe` y su ayudante."""
    job = {"run_id": "x", "sha": "a" * 40, "versions": {}, "limit_s": 60, "base_dir": str(tmp_path),
           "cmd": [SCRIPT, "dev"], **over}
    jobf = tmp_path / "job.json"
    jobf.write_text(json.dumps(job), encoding="utf-8")
    monkeypatch.setattr(agent, "_wsl_argv", lambda *_: [sys.executable, "-S", "-c", code])
    monkeypatch.setattr(agent, "_remote_sweep", lambda *_: 0)
    return job, jobf


def _says(rc: int) -> str:
    """Un ayudante que arranca y termina con `rc`."""
    done = {"event": "finished", "rc": rc, "sha": "a" * 40, "changed": False, "versions": {}, "outputs": {}}
    events = [{"event": "started", "sha": "a" * 40}, done]
    return "".join(f"print({json.dumps(e)!r}, flush=True);" for e in events)


def test_h1_a_helper_that_dies_before_speaking_is_redacted(monkeypatch, tmp_path):
    code = "import sys; sys.exit(\"can't open file '/mnt/c/datos/disco-seco/runs/x/agente.py'\")"
    job, jobf = _fake_helper(monkeypatch, tmp_path, code, base_dir=PC_DIR)
    result = agent._drive(job, jobf)
    assert result["state"] == "prepare" and "can't open file '<PC_DIR>/runs" in result["reason"], result


def test_m2_a_measure_killed_by_a_signal_is_broken_without_output(monkeypatch, tmp_path):
    job, jobf = _fake_helper(monkeypatch, tmp_path, _says(-9))
    result = agent._drive(job, jobf)
    assert result["state"] == "broken" and "outputs" not in result and "señal 9" in result["reason"], result
    assert cpu.report(result)[0] == 82


def test_l1_a_finished_measure_is_not_cut_by_the_clock(monkeypatch, tmp_path):
    skew = [0.0]
    write = agent._write_json

    def slow_write(path, doc):  # mientras se anota el arranque, la medida acaba y vence el plazo
        write(path, doc)
        time.sleep(0.3)
        skew[0] = 100.0

    job, jobf = _fake_helper(monkeypatch, tmp_path, _says(0))
    monkeypatch.setattr(agent, "_write_json", slow_write)
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + skew[0],
                                                       sleep=time.sleep, time=time.time))
    assert agent._drive(job, jobf)["state"] == "done"


def test_l3_a_failing_supervisor_still_cuts_and_sweeps(monkeypatch, tmp_path):
    seen = tmp_path / "eof"
    started = json.dumps({"event": "started", "sha": "a" * 40})
    code = f"import sys, pathlib; print({started!r}, flush=True); sys.stdin.read(); pathlib.Path({str(seen)!r}).touch()"
    _job, jobf = _fake_helper(monkeypatch, tmp_path, code)
    monkeypatch.setattr(agent, "_remote_sweep", lambda *_: 3)
    write = agent._write_json

    def full_disk(path, doc):
        if doc.get("code") == 0:
            raise OSError("disco lleno")
        write(path, doc)

    monkeypatch.setattr(agent, "_write_json", full_disk)
    agent.supervise(jobf)
    assert seen.exists()  # se cerró su entrada y salió
    assert json.loads((tmp_path / "result.json").read_text())["leftover"] == 3


def test_m1_status_speaks_utf8_whatever_the_console(pc):
    run = Run(pc)
    doc = {"state": "prepare", "reason": "falló \u2192 ñ", "leftover": 0}
    (run.dir / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    out = subprocess.run([sys.executable, str(run.dir / "pc3080_cpu_agent.py"), "status", "ab" * 8], check=True,
                         capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"}).stdout
    line, = [x for x in out.decode("utf-8").splitlines() if x]
    assert cpu.pc.parse_marker(line, "ab" * 8)["status"] == doc


def test_m3_leftovers_of_a_dead_run_do_not_block_the_next(pc):
    assert Run(pc).helper()[-1]["event"] == "finished"
    base = pc.home / ".padel-cpu"
    (base / "repo" / ".git" / "index.lock").write_text("")
    (base / "pycache" / "vieja").mkdir(parents=True)
    events = Run(pc).helper()
    assert events[-1]["event"] == "finished" and events[-1]["changed"] is False, events
    assert not (base / "pycache" / "vieja").exists()


def test_l2_sweep_only_kills_a_group_that_is_its_own(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    proc.mkdir()
    monkeypatch.setattr(agent, "PROC", proc)
    monkeypatch.setenv("HOME", str(tmp_path))
    nap = subprocess.Popen([sys.executable, "-S", "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        (tmp_path / "pgid").write_text(str(nap.pid))  # número reutilizado: el grupo ya es de otro
        assert agent.sweep(tmp_path, "rid") == 0 and nap.poll() is None
        (proc / str(nap.pid)).mkdir()
        (proc / str(nap.pid) / "environ").write_bytes(b"A=1\0PADEL_CPU_RUN=rid\0")
        threading.Thread(target=nap.wait, daemon=True).start()
        threading.Timer(0.2, shutil.rmtree, [proc / str(nap.pid)]).start()
        assert agent.sweep(tmp_path, "rid") == 0
        _wait(lambda: nap.poll() is not None, 5)
    finally:
        nap.kill()


# --- tarea 4: la orden del Mac ----------------------------------------------------------------------------

MAC_HINT = "puedes hacerla en el Mac"
AGAIN = "no se reanuda: hay que repetirla entera con otro launch"


def _run_id(out: str) -> str:
    found, = [x for x in out.split() if cpu.pc.RUN_ID.fullmatch(x)]
    return found


def _finish(pc: PC, run_id: str) -> None:
    _wait((pc.dir / "runs" / run_id / "result.json").exists, 30)


def _fetched(pc: PC, run_id: str) -> Path:
    return pc.root / "runs" / "pc3080-cpu" / run_id


def test_sc4_survives_a_cut_connection_and_is_never_relaunched(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_MODE", "drop")
    rc, out, err = pc.launch("--scenario", "count", "wait", "rc0")
    run_id = _run_id(out)
    assert rc == 75 and "no se sabe si arrancó" in err and f"status {run_id}" in err
    assert err.strip().endswith(MAC_HINT)
    local = json.loads((_fetched(pc, run_id) / "launch.json").read_text())
    assert local == {"run_id": run_id, "sha": pc.sha, "minutes": 5,
                     "cmd": [SCRIPT, "dev", "--scenario", "count", "wait", "rc0"]}
    monkeypatch.delenv("FAKE_SSH_MODE")
    assert pc.go("status", run_id)[0] == 81
    assert pc.go("fetch", run_id)[0] == 81 and not (_fetched(pc, run_id) / "stdout.txt").exists()
    (pc.home / "go").touch()
    _finish(pc, run_id)
    assert pc.go("status", run_id)[0] == 0
    seen = []
    for _ in range(2):
        rc, _out, err = pc.go("fetch", run_id)
        assert rc == 0, err
        seen.append({n: (_fetched(pc, run_id) / n).read_bytes() for n in agent.OUTPUTS})
    assert seen[0] == seen[1]
    # el texto del commit sin subir (SC1) y, con código 0, las dos salidas byte a byte (SC3)
    assert seen[0] == {"stdout.txt": b"MARCA-SOLO-EN-ESTE-COMMIT\nnormal \xff\r\nsin fin",
                       "stderr.txt": b"error \xfe\n"}
    result = json.loads((_fetched(pc, run_id) / "result.json").read_text())
    assert result["sha"] == pc.sha and result["state"] == "done"
    assert (pc.home / "count").read_text() == "x"  # se ejecutó una vez


def test_sc3_both_outputs_byte_for_byte_and_the_real_code(pc, monkeypatch):
    for real, expected in ((3, 3), (200, 1)):  # el 0 lo recorre SC4
        rc, out, err = pc.launch("--scenario", f"rc{real}")
        assert rc == 0, err
        run_id = _run_id(out)
        _finish(pc, run_id)
        rc, out, err = pc.go("fetch", run_id)
        assert rc == expected and str(real) in out + err, (real, out, err)
        got = _fetched(pc, run_id)
        assert (got / "stdout.txt").read_bytes() == b"MARCA-SOLO-EN-ESTE-COMMIT\nnormal \xff\r\nsin fin"
        assert (got / "stderr.txt").read_bytes() == b"error \xfe\n"
    # L1: si el `scp` de `fetch` agota su plazo, se dice que se puede repetir o hacer en el Mac
    monkeypatch.setenv("FAKE_SCP_MODE", "hang")
    rc, _out, err = pc.go("fetch", run_id, transfer_timeout=0.2)
    assert rc == 75 and f"fetch {run_id}" in err and err.strip().endswith(MAC_HINT), err


def test_sc13_nothing_private_on_screen_or_in_runs(pc):
    pc.home.mkdir(exist_ok=True)
    (pc.home / "private.txt").write_text(
        f"{pc.dir} /mnt/c/Users/Secreto/x C:\\Users\\Ana\\x {HOST} {USER} pingu_linux pingu_linuxero")
    rc, out, err = pc.launch("--scenario", "private")
    assert rc == 0, err
    run_id = _run_id(out)
    _finish(pc, run_id)
    shown = out + err
    rc, out, err = pc.go("fetch", run_id)
    shown += out + err
    assert rc == 1 and "no es idéntico byte a byte" in err
    kept = "".join(f.read_text(encoding="utf-8") for f in _fetched(pc, run_id).iterdir())
    for private in (HOST, USER, str(pc.home), str(pc.dir), str(pc.python), socket.gethostname(), "pingu_linux ",
                    "Secreto", "Users\\Ana"):
        assert private not in shown and private not in kept, private
    assert "pingu_linuxero" in kept  # sólo como palabra suelta
    raw = pc.dir / "runs" / run_id / "raw" / "stdout.txt"
    assert str(pc.home) in raw.read_text()  # el original se queda en el PC


def test_sc6_one_thing_at_a_time_both_ways(pc):
    pc.dir.mkdir()
    with open(pc.dir / "agent.lock", "a+b") as held:  # el runner de T-272 con un trabajo
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        rc, _out, err = pc.launch("--scenario", "count")
    assert rc == 76 and "ocupado" in err and err.strip().endswith(MAC_HINT)
    rc, _out, err = pc.launch("--scenario", "wait")
    assert rc == 0, err
    rc, _out, err = pc.launch("--scenario", "count")
    assert rc == 76 and err.strip().endswith(MAC_HINT)
    assert cpu.pc.main(["run", "--", "padel", "bench", "env"], root=pc.root) == 75
    assert "ocupado" in pc.capsys.readouterr().err
    assert not (pc.home / "count").exists()


@pytest.mark.parametrize("mode", ["down", "hang"])
def test_sc10_unreachable_pc_one_call_no_retry(pc, monkeypatch, mode):
    assert cpu.CONTROL_TIMEOUT_S <= 60
    monkeypatch.setenv("FAKE_SSH_MODE", mode)
    for n, argv in enumerate((["launch"], ["status"]), start=1):
        begin = time.monotonic()
        if argv == ["launch"]:
            rc, out, err = pc.launch(control_timeout=0.3)
        else:
            rc, out, err = pc.go("status", _run_id(out), control_timeout=0.3)
        assert rc == 75 and err.strip().endswith(MAC_HINT), err
        assert len(pc.calls()) == n and time.monotonic() - begin < 10
        assert HOST not in out + err


def test_sc11_launch_names_the_difference(pc, monkeypatch):
    mac = {**agent.versions(), "scipy": "0.0.1"}
    monkeypatch.setattr(agent, "versions", lambda: mac)
    rc, _out, err = pc.launch("--scenario", "count")
    assert rc == 79 and "scipy: Mac 0.0.1" in err and err.strip().endswith(MAC_HINT), err
    assert not (pc.home / "count").exists()


def test_exit_codes_and_messages():
    cases = [({"state": "done", "rc": 0}, 0, ""), ({"state": "done", "rc": 69}, 69, ""),
             ({"state": "done", "rc": 70}, 1, "70"), ({"state": "broken", "rc": -9}, 82, AGAIN),
             ({"state": "done", "rc": 0, "leftover": 2}, 0, "puede quedar"),
             ({"state": "running"}, 81, "en curso"), ({"state": "cut", "leftover": 0}, 80, AGAIN),
             ({"state": "cut", "leftover": None}, 80, "puede quedar"), ({"state": "broken"}, 82, AGAIN),
             ({"state": "incomplete"}, 82, AGAIN), ({"state": "unknown"}, 82, AGAIN),
             ({"state": "prepare", "reason": "git falló"}, 70, "git falló"),
             ({"state": "versions", "diff": ["numpy: Mac 1, PC 2"]}, 79, MAC_HINT)]
    for doc, code, text in cases:
        got, message = cpu.report({"leftover": 0, **doc})
        assert got == code and text in message, (doc, got, message)
    # sin `leftover` (supervisor muerto) no se ha comprobado nada: se dice
    for state in ("broken", "cut"):
        assert "no se ha comprobado" in cpu.report({"state": state})[1]
    assert "comprobado" not in cpu.report({"state": "running"})[1] + cpu.report({"state": "unknown"})[1]


# --- tarea 6: diagnóstico de sólo lectura y motivo del 82 -------------------------------------------------


def _snapshot(folder: Path) -> dict:
    return {str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(folder.rglob("*")) if f.is_file()}


def _diag(pc: PC, run: Run) -> str:
    """`diag` de la orden del Mac; comprueba que la carpeta consultada no cambia y que no se mide nada."""
    before = _snapshot(run.dir)
    rc, out, err = pc.go("diag", run.id)
    assert rc == 0, err
    assert _snapshot(run.dir) == before and not (pc.home / ".padel-cpu").exists()
    return out


def test_sc20_diag_tells_the_cases_apart_without_touching_the_run(pc):
    run = Run(pc)
    (run.dir / "launch.json").write_text(json.dumps({"code": 0, "sha": pc.sha}))
    (run.dir / "run.lock").write_text("")
    _fake_boot(pc.tmp / "proc", run.dir)  # en el PC la deja el ayudante; aquí no hay `/proc`
    out = _diag(pc, run)
    assert "launch.json: 0" in out and "result.json: ausente" in out and "run.lock: libre" in out
    with open(run.dir / "run.lock", "a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        assert "run.lock: tomado" in _diag(pc, run)
    (run.dir / "result.json").write_text('{"state": "done", "rc"')
    assert "result.json: ilegible" in _diag(pc, run)
    private = f"{pc.dir} /home/nombrelinux/x {socket.gethostname()} C:\\Users\\Nombre Apellido\\x"
    (run.dir / "result.json").write_text(json.dumps({"state": "broken", "reason": f"wsl falló en {private}"}))
    (run.dir / "wsl.err").write_bytes(f"primera\nultima de wsl {private}\n".encode("utf-16-le"))
    out = _diag(pc, run)
    assert "result.json: broken" in out and "motivo: wsl falló" in out and "ultima de wsl" in out
    assert "primera" not in out and "wsl.err: " in out and "bytes" in out
    for hidden in (str(pc.dir), "nombrelinux", socket.gethostname(), "Apellido", HOST, USER):
        assert hidden not in out, hidden
    (run.dir / "out").mkdir()
    for name in agent.OUTPUTS:
        (run.dir / "out" / name).write_bytes(b"corta")
    outputs = {n: {"bytes": 9, "sha256": "0" * 64} for n in agent.OUTPUTS}
    (run.dir / "result.json").write_text(json.dumps({"state": "done", "rc": 0, "outputs": outputs}))
    out = _diag(pc, run)
    assert "result.json: done" in out and "salidas casan: no" in out and "out/stdout.txt: 5 bytes" in out


def test_sc20_diag_of_an_unknown_run_or_a_bad_id(pc):
    rc, out, err = pc.go("diag", "20260101T000000-0000abcd")
    assert rc == 82 and "no existe" in out + err
    before = len(pc.calls())
    assert pc.go("diag", "../x")[0] == 78 and len(pc.calls()) == before
    # el PC vuelve a validar el identificador
    bad = subprocess.run([sys.executable, str(PIPELINE / "pc3080_cpu_agent.py"), "diag", "..", "ab" * 8],
                         capture_output=True, text=True, check=True).stdout
    line, = [x for x in bad.splitlines() if x]
    assert cpu.pc.parse_marker(line, "ab" * 8)["code"] == 78


def test_the_82_says_whether_there_is_a_result_and_why(pc):
    run = Run(pc)
    (run.dir / "launch.json").write_text(json.dumps({"code": 0}))
    rc, out, _err = pc.go("status", run.id)
    assert rc == 82 and "no hay resultado" in out
    (run.dir / "result.json").write_text(json.dumps({"state": "broken", "reason": "se cerró la tubería"}))
    for cmd in ("status", "fetch"):
        rc, out, err = pc.go(cmd, run.id)
        assert rc == 82 and "se cerró la tubería" in out + err and "no hay resultado" not in out + err
    outputs = {n: {"bytes": 9, "sha256": "0" * 64} for n in agent.OUTPUTS}
    (run.dir / "result.json").write_text(json.dumps({"state": "done", "rc": 0, "outputs": outputs}))
    rc, out, _err = pc.go("status", run.id)
    assert rc == 82 and "las salidas no casan" in out


# --- tarea 7: traza del supervisor y arranque fuera del job ------------------------------------------------


def _trace(folder: Path) -> list[dict]:
    path = folder / "trace.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _marks(folder: Path) -> list[str]:
    return [step["m"] for step in _trace(folder)]


def _diag_of(pc: PC, run: Run) -> str:
    rc, out, err = pc.go("diag", run.id)
    assert rc == 0, err
    return out


def test_sc21_a_dead_helper_leaves_helper_end_and_a_result(pc):
    run = Run(pc, "--scenario", "sleep")
    assert run.agent("launch")["code"] == 0
    measure = _measure_pids(run)[0]
    helper = int(subprocess.run(["ps", "-o", "ppid=", "-p", str(measure)], capture_output=True, text=True,
                                check=True).stdout)
    env = _initial_env(helper)  # `sweep` lo encuentra también durante la preparación
    assert f"PADEL_CPU_RUN={run.id}" in env and "PADEL_CPU_BASE=" in env
    os.kill(helper, signal.SIGKILL)
    assert run.result()["state"] == "broken"
    _wait(lambda: "result" in _marks(run.dir), 5)
    steps = {step["m"]: step for step in _trace(run.dir)}
    assert list(steps) == ["boot", "locks", "started", "helper_end", "swept", "result"]
    assert steps["helper_end"]["code"] == -signal.SIGKILL and steps["result"]["state"] == "broken"
    rc, out, _err = pc.go("status", run.id)
    assert rc == 82 and "motivo: " in out and "no hay resultado" not in out


def test_sc21_a_supervisor_exception_is_noted(monkeypatch, tmp_path):
    _job, jobf = _fake_helper(monkeypatch, tmp_path, _says(0))

    def fail(*_):
        raise RuntimeError("roto a propósito")

    monkeypatch.setattr(agent, "_drive", fail)
    agent.supervise(jobf)
    steps = {step["m"]: step for step in _trace(tmp_path)}
    assert "roto a propósito" in steps["error"]["reason"] and steps["result"]["state"] == "prepare"


def test_the_trace_never_stops_the_measure(monkeypatch, tmp_path):
    (tmp_path / "trace.jsonl").mkdir()  # no se puede escribir
    _job, jobf = _fake_helper(monkeypatch, tmp_path, _says(0))
    agent.supervise(jobf)
    assert json.loads((tmp_path / "result.json").read_text())["state"] == "done"


class _Popen:
    def __init__(self, *errors: OSError):
        self.calls, self.errors = [], list(errors)

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if self.errors:
            raise self.errors.pop(0)
        return "proceso"


NO_WINDOW, NEW_GROUP, BREAKAWAY = 0x08000000, 0x00000200, 0x01000000


def test_sc22_windows_start_leaves_the_session_job(tmp_path):
    base = os.path.join(sys.base_prefix, "python.exe")
    popen = _Popen()
    with open(tmp_path / "supervisor.err", "ab") as log:
        assert agent.spawn_supervisor(tmp_path / "job.json", log, "win32", popen) == "proceso"
    (argv, kw), = popen.calls
    assert argv[0] == base and argv[2:] == ["supervise", str(tmp_path / "job.json"), "popen-breakaway"]
    assert kw["creationflags"] == NO_WINDOW | NEW_GROUP | BREAKAWAY and kw["close_fds"] is True
    assert kw["stdin"] == kw["stdout"] == subprocess.DEVNULL and kw["stderr"] is log


def test_sc22_a_denied_breakaway_is_retried_once_without_it(tmp_path):
    popen = _Popen(PermissionError(13, "denegado"))
    assert agent.spawn_supervisor(tmp_path / "job.json", None, "win32", popen) == "proceso"
    first, second = popen.calls
    assert first[1]["creationflags"] & BREAKAWAY and second[1]["creationflags"] == NO_WINDOW | NEW_GROUP
    assert second[0][-1] == "popen"
    for errors in ((PermissionError(13, "x"), PermissionError(13, "x")), (FileNotFoundError(2, "x"),)):
        popen = _Popen(*errors)
        with pytest.raises(OSError):
            agent.spawn_supervisor(tmp_path / "job.json", None, "win32", popen)
        assert len(popen.calls) == len(errors)


def test_sc22_inside_a_kill_on_close_job_nothing_is_measured(monkeypatch, tmp_path):
    _job, jobf = _fake_helper(monkeypatch, tmp_path, _says(0))
    monkeypatch.setattr(agent, "job_info", lambda: {"in_job": True, "kill_on_close": True})
    monkeypatch.setattr(agent, "_drive", lambda *_: pytest.fail("no se mide"))
    agent.supervise(jobf)
    note = json.loads((tmp_path / "launch.json").read_text())
    assert note["code"] == 70 and "job" in note["reason"]
    assert not (tmp_path / "result.json").exists() and not (tmp_path / "agent.lock").exists()
    assert not (tmp_path / "run.lock").exists() and _marks(tmp_path) == ["boot"]


def test_sc22_the_windows_job_structure_has_its_documented_size():
    import ctypes
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(agent._job_limits_type()) == 144


# --- hallazgos de la revisión sobre b4d02ad ---------------------------------------------------------------


def test_m1_diag_without_connection_does_not_say_it_was_not_launched(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_MODE", "down")
    rc, out, err = pc.go("diag", "20260101T000000-0000abcd")
    assert rc == 75 and "no se ha lanzado" not in out + err and "puede seguir viva" in err
    assert err.strip().endswith(MAC_HINT)


def test_m2_a_killed_ssh_after_the_upload_does_not_claim_it_was_not_launched(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_MODE", "killed")
    # `mkdir` sale antes del punto en que muere: sólo muere la llamada que ejecuta el agente
    rc, out, err = pc.launch("--scenario", "count")
    run_id = _run_id(out)
    assert rc == 75 and "no se sabe si arrancó" in err and f"status {run_id}" in err, err
    _finish(pc, run_id)
    monkeypatch.delenv("FAKE_SSH_MODE")
    assert pc.go("status", run_id)[0] == 0  # sí había arrancado


def test_m2_an_agent_that_never_ran_is_a_preparation_error(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_MODE", "noagent")
    rc, _out, err = pc.launch("--scenario", "count")
    assert rc == 70 and "no se ha lanzado" in err, err


def _initial_env(pid: int) -> str:
    """El entorno con el que arrancó el proceso, que es lo que mira `sweep` (no lo cambia `os.environ`)."""
    proc = Path(f"/proc/{pid}/environ")
    if proc.exists():
        return proc.read_bytes().replace(b"\0", b" ").decode(errors="replace")
    return subprocess.run(["ps", "eww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                          check=True).stdout


# --- SC23: segunda consulta de procesos -------------------------------------------------------------------


def _fake_proc(proc: Path, pid: int, environ: bytes | None) -> Path:
    (proc / str(pid)).mkdir(parents=True)
    if environ is not None:
        (proc / str(pid) / "environ").write_bytes(environ)
    return proc / str(pid)


def _stat(entry: Path, ticks: int, name: str = "x") -> None:
    """`stat` con el `starttime` (campo 22) en `ticks`."""
    (entry / "stat").write_text(f"1 ({name}) S {'0 ' * 18}{ticks} 0\n")


def _fake_boot(proc: Path, run: Path | None, helper: int = 500) -> None:
    """Arranque del Linux simulado y, en `run`, la referencia que deja el ayudante."""
    (proc / "sys" / "kernel" / "random").mkdir(parents=True, exist_ok=True)
    (proc / "sys" / "kernel" / "random" / "boot_id").write_text("arranque-1\n")
    (proc / "1").mkdir(exist_ok=True)
    _stat(proc / "1", 7)
    if run is not None:
        (run / "linux.json").write_text(json.dumps({"boot_id": "arranque-1", "init": 7, "helper": helper}))


def _unreadable_proc(proc: Path, pid: int, ticks: int | None, comm: str = "systemd") -> Path:
    """Proceso propio cuyo entorno no se deja leer; `ticks` None deja el `stat` sin crear."""
    entry = _fake_proc(proc, pid, b"")
    (entry / "environ").chmod(0)
    (entry / "comm").write_text(comm + "\n")
    if ticks is not None:
        _stat(entry, ticks, comm)
    return entry


def _count_dirs(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    proc, run = tmp_path / "proc", tmp_path / "rid"
    proc.mkdir()
    run.mkdir()
    monkeypatch.setattr(agent, "PROC", proc)
    monkeypatch.setattr(agent, "REREAD_S", 0, raising=False)  # sin esperas entre relecturas (T-320)
    _fake_boot(proc, run)
    for send in ("kill", "killpg"):  # `count` es sólo lectura: ninguna señal
        monkeypatch.setattr(agent.os, send, lambda *a, send=send: pytest.fail(f"count envió una señal: {send}{a}"))
    return proc, run


def test_sc23_count_sees_only_the_marked_processes(tmp_path, monkeypatch):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    for pid, env in enumerate((b"A=1\0PADEL_CPU_RUN=rid\0", b"PADEL_CPU_RUN=rid\0", b"PADEL_CPU_RUN=rid2\0",
                               b"A=1\0"), start=101):
        _fake_proc(proc, pid, env)
    with pytest.raises(agent.Uncountable, match="propio proceso"):  # L2: un `/proc` que no lo lista todo
        agent.count_processes(run)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    assert agent.count_processes(run) == 2
    _fake_proc(proc, 999999, None)  # desapareció entre la lista y la lectura
    assert agent.count_processes(run) == 2
    monkeypatch.setattr(agent, "PROC", tmp_path / "no-hay")
    with pytest.raises(agent.Uncountable, match="no hay /proc"):
        agent.count_processes(run)


def test_sc23_unreadable_processes_only_pass_if_older_than_the_helper(tmp_path, monkeypatch):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    _unreadable_proc(proc, 201, 499, "(sd-pam)")  # anterior: se ignora, también si no hay marcados
    assert agent.count_processes(run) == 0
    _fake_proc(proc, 101, b"PADEL_CPU_RUN=rid\0")
    assert agent.count_processes(run) == 1
    _unreadable_proc(proc, 202, None)  # desapareció antes de leer su `stat`
    assert agent.count_processes(run) == 1
    bad = _unreadable_proc(proc, 203, 500, "programa de Ana (x)")
    for ticks in (500, 501):  # el mismo tic no es anterior; con otro anterior al lado sigue sin poderse
        _stat(bad, ticks, "programa de Ana (x)")
        with pytest.raises(agent.Uncountable) as caught:
            agent.count_processes(run)
        text = str(caught.value)
        assert "ilegibles" in text and ": 1 " in text and "otro" in text and "Ana" not in text, text
    _stat(bad, 499, "programa de Ana (x)")  # nombre con espacios y paréntesis: se lee bien
    assert agent.count_processes(run) == 1
    (bad / "comm").write_text("systemd\n")
    _stat(bad, 501, "systemd")  # el nombre no decide nada
    with pytest.raises(agent.Uncountable, match="systemd"):
        agent.count_processes(run)
    for broken in ("basura", "1 (x) S 0 0", "1 x S " + "0 " * 30):
        (bad / "stat").write_text(broken)
        with pytest.raises(agent.Uncountable):
            agent.count_processes(run)
    (bad / "stat").chmod(0)
    with pytest.raises(agent.Uncountable):
        agent.count_processes(run)


def test_sc23_without_a_trusted_reference_nothing_is_counted(tmp_path, monkeypatch):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")  # ningún ilegible: aun así, sin referencia no se cuenta
    good = {"boot_id": "arranque-1", "init": 7, "helper": 500}
    for text in (None, '{"boot_id": "arr', "[1]", json.dumps({**good, "init": "7"}), json.dumps({**good, "init": True}),
                 json.dumps({**good, "helper": 1.5}), json.dumps({**good, "boot_id": ""}),
                 json.dumps({"boot_id": "arranque-1", "init": 7})):
        (run / "linux.json").unlink(missing_ok=True)
        if text is not None:
            (run / "linux.json").write_text(text)
        with pytest.raises(agent.Uncountable, match="linux.json"):
            agent.count_processes(run)
    for other in ({**good, "boot_id": "arranque-secreto"}, {**good, "init": 8}):
        (run / "linux.json").write_text(json.dumps(other))
        with pytest.raises(agent.Uncountable, match="se reinició") as caught:
            agent.count_processes(run)
        assert "arranque-" not in str(caught.value)


def test_sc23_the_helper_notes_its_reference_before_the_first_git(tmp_path, monkeypatch):
    proc, run, home = tmp_path / "proc", tmp_path / "rid", tmp_path / "casa"
    for folder in (proc, run, home):
        folder.mkdir()
    _fake_boot(proc, None)
    _stat(_fake_proc(proc, os.getpid(), None), 500)
    job = {"run_id": run.name, "base_dir": str(tmp_path), "sha": "a" * 40, "versions": agent.versions()}
    (run / "job.json").write_text(json.dumps(job))
    monkeypatch.setattr(agent, "PROC", proc)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(agent.RUN_VAR, run.name)  # ya marcado: no se vuelve a ejecutar
    monkeypatch.setenv(agent.BASE_VAR, str(home / ".padel-cpu"))
    monkeypatch.setattr(agent._Helper, "watch", lambda _self: None)
    seen = []

    def sync(_sync_job):
        seen.append(agent._read_json(run / "linux.json"))
        raise agent.pa.Prepare("hasta aquí")

    monkeypatch.setattr(agent, "_sync", sync)
    assert agent.linux(run / "job.json") == 0
    assert seen[0] == {"boot_id": "arranque-1", "init": 7, "helper": 500}

    def full_disk(*_):
        raise OSError("disco lleno")

    monkeypatch.setattr(agent, "_write_json", full_disk)
    (run / "linux.json").unlink()
    seen.clear()
    assert agent.linux(run / "job.json") == 0 and seen and seen[0] is None  # la medida sigue


def test_sc23_reference_and_count_against_the_real_proc(tmp_path, capsys):
    run = tmp_path / "20260101T000000-0000abcd"
    run.mkdir()
    agent._note_linux(run)
    if not Path("/proc/self/environ").exists():  # sin `/proc` (macOS): «no se pudo comprobar», nunca un número
        assert not (run / "linux.json").exists()
        assert agent.main(["count", str(run)]) == 3
        shown = capsys.readouterr()
        assert shown.out == "" and "no hay /proc" in shown.err
        return
    note = json.loads((run / "linux.json").read_text())
    assert note["boot_id"] and type(note["init"]) is int and note["helper"] >= note["init"]
    nap = subprocess.Popen([sys.executable, "-S", "-c", "import time; print('ya', flush=True); time.sleep(60)"],
                           env={**os.environ, agent.RUN_VAR: run.name}, stdout=subprocess.PIPE)
    try:
        assert nap.stdout.readline() == b"ya\n"  # en marcha: su `exec` ha terminado y su entorno ya es el suyo (T-320)
        assert agent.count_processes(run) == 1 and nap.poll() is None
    finally:
        nap.kill()
        nap.wait()
        nap.stdout.close()
    assert agent.count_processes(run) == 0


# --- T-320: el error dice qué proceso no se dejó leer -----------------------------------------------------


def _full_stat(entry: Path, ticks: int, state: str = "S", flags: int = 0) -> None:
    """Como `_stat`, con el estado (campo 3) y los indicadores del núcleo (campo 9)."""
    (entry / "stat").write_text(f"1 (x) {state} {'0 ' * 5}{flags} {'0 ' * 12}{ticks} 0\n")


def _why(run: Path) -> str:
    with pytest.raises(agent.Uncountable) as caught:
        agent.count_processes(run)
    return str(caught.value)


def test_t320_sc5_the_error_says_errno_start_and_whether_it_is_still_there(tmp_path, monkeypatch):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    bad = _unreadable_proc(proc, 201, 500, "programa")
    head = "entornos ilegibles de procesos no anteriores al ayudante: 1 (nombres: otro; EACCES, "
    assert _why(run) == head + "arrancó en el mismo tic, sigue: estado S)"
    _full_stat(bad, 1312, "Z")
    assert _why(run) == head + "arrancó 812 tics después, sigue: estado Z)"
    _full_stat(bad, 1312, "R", flags=0x404)  # con la marca de salida
    assert _why(run) == head + "arrancó 812 tics después, sigue: estado R saliendo)"
    (bad / "stat").write_text("basura")
    assert _why(run) == head + "arranque desconocido, no se pudo releer)"
    _full_stat(bad, 1312)
    (bad / "stat").chmod(0)
    assert _why(run) == head + "arranque desconocido, no se pudo releer)"
    (bad / "stat").chmod(0o600)

    message = agent._unreadable
    after = {"gone": lambda: (bad / "stat").unlink(), "reused": lambda: _full_stat(bad, 9999)}
    for change in after.values():  # cambia entre la lectura que falló y el mensaje
        _full_stat(bad, 1312)
        monkeypatch.setattr(agent, "_unreadable", lambda *a, change=change: (change(), message(*a))[1])
        assert _why(run) == head + "arrancó 812 tics después, ya no existe)"


def test_t320_sc6_the_error_never_says_anything_private_and_fits(tmp_path, monkeypatch, capsys):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    run = run.rename(tmp_path / "20260101T000000-0000abcd")  # `count` sólo acepta identificadores de ejecución
    _fake_proc(proc, os.getpid(), b"A=1\0")
    secrets =["programa de Ana", "/home/ana/priv", "CLAVE=hunter2", str(tmp_path)]
    names = ["programa de Ana", "ana-secreta", "/home/ana/priv", "CLAVE=hunter2", "otro de Ana"]
    pids = range(48213, 48218)
    for pid, name in zip(pids, names, strict=True):
        entry = _fake_proc(proc, pid, b"CLAVE=hunter2\0HOME=/home/ana/priv\0")
        (entry / "environ").chmod(0)
        (entry / "comm").write_text(name + "\n")
        _stat(entry, 900, name)
    assert agent.main(["count", str(run)]) == 3
    shown = capsys.readouterr().err.strip()
    assert shown.startswith("count: ") and ": 5 (nombres: otro; " in shown and shown.endswith("; y 3 más)"), shown
    assert shown.count("EACCES") == 2, shown
    for private in [*secrets, "Ana", "hunter2", *map(str, pids)]:
        assert private not in shown, shown

    # El peor caso de longitud: todos los nombres del sistema, los estados más largos y muchos tics.
    for number, name in enumerate(agent.SYSTEM_NAMES, start=48300):
        _unreadable_proc(proc, number, 900, name)
    for entry in proc.glob("48*"):
        _full_stat(entry, 99_999_999, "Z", flags=agent.PF_EXITING)
    assert agent.main(["count", str(run)]) == 3
    shown = capsys.readouterr().err.strip()
    assert all(name in shown for name in agent.SYSTEM_NAMES) and "otro" in shown, shown
    assert shown.count("sigue: estado Z saliendo") == 2, shown
    assert len(shown) <= 300, (len(shown), shown)
    assert agent._wsl_noise(shown.encode(), run, str(tmp_path)) == shown


# --- T-320: releer los ilegibles un número fijo de veces ---------------------------------------------------


def _on_wait(monkeypatch, *actions) -> list[float]:
    """La espera n de `count_processes` ejecuta `actions[n - 1]`; las demás esperan de verdad. Devuelve las pedidas."""
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) > 100:  # relecturas sin tope
            pytest.fail("count relee sin límite")
        if len(waits) <= len(actions):
            actions[len(waits) - 1]()
        else:
            time.sleep(seconds)

    monkeypatch.setattr(agent, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic))
    return waits


def _zombie() -> subprocess.Popen:
    """Un hijo que termina sin que nadie lo recoja: estado `Z` y entorno que no se deja leer. Sólo con `/proc`."""
    child = subprocess.Popen([sys.executable, "-S", "-c", "pass"])
    proc = Path(f"/proc/{child.pid}")
    _wait(lambda: (proc / "stat").read_text().rpartition(")")[2].split()[0] == "Z")
    with pytest.raises(PermissionError):  # la condición que se quiere forzar (EACCES)
        (proc / "environ").read_bytes()
    return child


def test_t320_sc1_a_zombie_that_gets_reaped_is_reread(tmp_path, monkeypatch):
    if not Path("/proc/self/environ").exists():  # sin `/proc` (macOS) no hay nada que forzar
        return
    run = tmp_path / "20260101T000000-320a0001"
    run.mkdir()
    agent._note_linux(run)
    child = _zombie()
    try:
        waits = _on_wait(monkeypatch, child.wait)
        assert agent.count_processes(run) == 0 and waits
    finally:
        child.wait()


@pytest.mark.parametrize(("change", "counted"), [("gone", 1), ("marked", 2), ("unmarked", 1)])
def test_t320_sc2_an_unreadable_process_is_resolved_by_rereading(tmp_path, monkeypatch, change, counted):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    _fake_proc(proc, 101, b"PADEL_CPU_RUN=rid\0")  # marcado y legible: no se cuenta dos veces
    bad = _unreadable_proc(proc, 201, 600)

    def resolve() -> None:
        if change == "gone":
            shutil.rmtree(bad)
            return
        (bad / "environ").chmod(0o600)
        (bad / "environ").write_bytes(b"PADEL_CPU_RUN=rid\0" if change == "marked" else b"A=1\0")  # vacío sería ilegible

    waits = _on_wait(monkeypatch, resolve)
    assert agent.count_processes(run) == counted and len(waits) == 1


@pytest.mark.parametrize(("state", "comm"), [("S", "systemd"), ("Z", "systemd"), ("S", "otro-programa"),
                                             ("Z", "otro-programa")])
def test_t320_sc3_still_unreadable_is_an_error_after_a_fixed_number_of_reads(tmp_path, monkeypatch, state, comm):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    bad = _unreadable_proc(proc, 201, 600, comm)
    _full_stat(bad, 600, state)
    waits = _on_wait(monkeypatch, lambda: None)
    reads, read_bytes = [], Path.read_bytes

    def counting(path: Path) -> bytes:
        if path == bad / "environ":
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counting)
    with pytest.raises(agent.Uncountable, match=f"estado {state}"):
        agent.count_processes(run)
    assert len(reads) == agent.REREADS + 1 == 21 and len(waits) == agent.REREADS


def test_t320_sc4_a_zombie_nobody_reaps_is_still_an_error(tmp_path, monkeypatch):
    if not Path("/proc/self/environ").exists():
        return
    run = tmp_path / "20260101T000000-320a0004"
    run.mkdir()
    agent._note_linux(run)
    monkeypatch.setattr(agent, "REREAD_S", 0)
    monkeypatch.setattr(agent, "DETAILED", 10**6)  # con otros ilegibles delante, el zombi no queda en «y N más»
    child = _zombie()
    try:
        with pytest.raises(agent.Uncountable) as caught:
            agent.count_processes(run)
        assert "EACCES" in str(caught.value) and "estado Z" in str(caught.value), str(caught.value)
    finally:
        child.wait()


def _count_listings(monkeypatch, proc: Path) -> list[str]:
    """Anota cada vez que se lista `proc`."""
    listings, glob = [], Path.glob

    def counting(path: Path, pattern: str):
        if path == proc:
            listings.append(pattern)
        return glob(path, pattern)

    monkeypatch.setattr(Path, "glob", counting)
    return listings


@pytest.mark.parametrize("case", ["born", "born-unreadable", "born-never-readable", "reused", "dies"])
def test_t320_sc13_after_an_unreadable_process_the_whole_pass_is_repeated(tmp_path, monkeypatch, case):
    """Entre pasadas nacen, mueren y cambian de número procesos: sólo vale lo que se ve en la última."""
    marked = b"PADEL_CPU_RUN=rid\0"
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    other = _fake_proc(proc, 101, marked if case == "dies" else b"A=1\0")
    zombie = _unreadable_proc(proc, 201, 600)  # A: posterior al ayudante y en estado `Z`
    _full_stat(zombie, 600, "Z")

    def first() -> None:
        shutil.rmtree(zombie)  # A desaparece
        if case == "born":
            _fake_proc(proc, 202, marked)  # B, su hijo marcado
        elif case.startswith("born-"):
            _unreadable_proc(proc, 202, 600)
        elif case == "reused":
            (other / "environ").write_bytes(marked)  # el número de uno ya leído lo tiene ahora uno marcado
        else:
            shutil.rmtree(other)  # muere un marcado

    def second() -> None:
        if case == "born-unreadable":
            (proc / "202" / "environ").chmod(0o600)
            (proc / "202" / "environ").write_bytes(marked)

    waits = _on_wait(monkeypatch, first, second)
    listings = _count_listings(monkeypatch, proc)
    if case == "born-never-readable":
        with pytest.raises(agent.Uncountable, match="ilegibles"):
            agent.count_processes(run)
        assert len(listings) == 21 and len(waits) == 20
        return
    assert agent.count_processes(run) == (0 if case == "dies" else 1)
    assert len(waits) == (2 if case == "born-unreadable" else 1)


# --- T-320: un entorno vacío no es una lectura válida -----------------------------------------------------


@pytest.mark.parametrize("case", ["marked", "unmarked", "gone", "later", "same-tick", "no-stat"])
def test_t320_sc14_an_empty_environ_is_not_a_valid_read(tmp_path, monkeypatch, case):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    empty = _fake_proc(proc, 201, b"")
    (empty / "comm").write_text("programa\n")
    _stat(empty, 500 if case == "same-tick" else 600)
    if case == "no-stat":
        (empty / "stat").chmod(0)

    def first() -> None:
        if case == "gone":
            shutil.rmtree(empty)
        elif case in ("marked", "unmarked"):
            (empty / "environ").write_bytes(b"PADEL_CPU_RUN=rid\0" if case == "marked" else b"A=1\0")

    waits = _on_wait(monkeypatch, first)
    listings = _count_listings(monkeypatch, proc)
    if case in ("marked", "unmarked", "gone"):
        assert agent.count_processes(run) == (1 if case == "marked" else 0) and len(waits) == 1
        return
    why = _why(run)
    assert "ilegibles" in why and ": 1 (nombres: otro; vacío, " in why, why
    assert len(listings) == 21 and len(waits) == 20


def test_t320_sc15_a_real_process_with_an_empty_environ_is_an_error(tmp_path, monkeypatch):
    if not Path("/proc/self/environ").exists():  # sin `/proc` (macOS) no hay nada que forzar
        return
    run = tmp_path / "20260101T000000-320a000f"
    run.mkdir()
    agent._note_linux(run)
    monkeypatch.setattr(agent, "REREAD_S", 0)  # mientras viva es un vacío para los demás procesos de la suite
    monkeypatch.setattr(agent, "DETAILED", 10**6)
    child = subprocess.Popen(["sleep", "60"], env={})  # no Python, que puede necesitar `LD_LIBRARY_PATH`
    try:
        proc = Path(f"/proc/{child.pid}")
        _wait(lambda: (proc / "stat").read_text().rpartition(")")[2].split()[0] == "S")
        assert (proc / "environ").read_bytes() == b""  # la condición que se quiere forzar
        with pytest.raises(agent.Uncountable, match="vacío"):
            agent.count_processes(run)
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize("counted", [1, 0])
def test_t320_sc16_an_empty_environ_older_than_the_helper_is_ignored(tmp_path, monkeypatch, counted):
    proc, run = _count_dirs(tmp_path, monkeypatch)
    _fake_proc(proc, os.getpid(), b"A=1\0")
    _stat(_fake_proc(proc, 201, b""), 499)
    if counted:
        _fake_proc(proc, 101, b"PADEL_CPU_RUN=rid\0")
    waits = _on_wait(monkeypatch)
    assert agent.count_processes(run) == counted and not waits


NOT_INT = "la respuesta no es un entero >= 0"


@pytest.mark.parametrize(("code", "why"), [
    ("raise SystemExit(1)", "código 1 de wsl.exe"), ("print(0); raise SystemExit(3)", "código 3 de wsl.exe"),
    ("import sys; sys.exit('count: error PermissionError en C:/datos/disco-seco/x')", "count: error PermissionError"),
    ("import time; time.sleep(30)", "venció el plazo"), ("pass", NOT_INT), ("print('cero')", NOT_INT),
    ("print('null')", NOT_INT), ("print('true')", NOT_INT), ("print(-1)", NOT_INT), ("print(1.5)", NOT_INT)])
def test_sc23_a_count_that_cannot_be_trusted_is_never_zero(monkeypatch, code, why):
    monkeypatch.setattr(agent, "COUNT_TIMEOUT_S", 0.3 if "sleep" in code else 30)
    monkeypatch.setattr(agent, "_wsl_argv", lambda *_: [sys.executable, "-S", "-c", code])
    job = {"run_id": "rid", "wsl_python": "venv/bin/python", "base_dir": PC_DIR}
    found, reason = agent._remote_count(job, Path(PC_RUN))
    assert found is None and why in reason and "seco" not in reason, reason
    assert cpu._diag_lines({"processes": None})[-1] == "procesos en Linux: no se pudo comprobar"
    line = cpu._diag_lines({"processes": None, "processes_reason": reason})[-1]
    assert line == f"procesos en Linux: no se pudo comprobar (motivo: {reason})"


def test_sc23_diag_reports_the_processes_and_exits_70_when_it_cannot(pc):
    run = Run(pc)
    proc = pc.tmp / "proc"
    _fake_boot(proc, run.dir)
    assert "procesos en Linux: 0" in _diag(pc, run)
    _fake_proc(proc, 101, f"PADEL_CPU_RUN={run.id}\0".encode())
    assert "procesos en Linux: 1" in _diag(pc, run)
    other = Run(pc)  # su `job.json` no casa con la carpeta: no se consulta
    job = json.loads(other.job.read_text())
    other.job.write_text(json.dumps({**job, "run_id": run.id}))
    for broken in (other, run):
        if broken is run:
            shutil.rmtree(proc)
        before = _snapshot(broken.dir)
        rc, out, err = pc.go("diag", broken.id)
        assert rc == 70 and "procesos en Linux: no se pudo comprobar (motivo: " in out, out + err
        assert ("job.json" if broken is other else "no hay /proc") in out
        assert "launch.json: " in out and _snapshot(broken.dir) == before


def test_l3_the_diag_deadline_covers_the_count(pc, monkeypatch):
    seen = []

    def call(_self, argv, timeout):
        seen.append(timeout)
        raise cpu.pc.Fail(cpu.pc.EXIT_BLOCKED, "blocked: nada") if " diag " in " ".join(argv) else AssertionError

    monkeypatch.setattr(cpu, "_upload", lambda *a, **k: None)
    monkeypatch.setattr(cpu.pc.Session, "call", call)
    assert pc.go("diag", "20260101T000000-0000abcd")[0] == 75
    # los 30 s de `count` más el arranque de Python, de `wsl.exe` y la conexión, sin pasar del minuto
    assert agent.COUNT_TIMEOUT_S + 20 <= seen[-1] <= 60


def test_status_of_something_never_launched_and_bad_ids(pc):
    rc, out, err = pc.go("status", "20260101T000000-0000abcd")
    assert rc == 82 and AGAIN in out + err
    before = len(pc.calls())
    for bad in ("../x", "20260101T000000-0000abcd x", "; rm"):
        assert pc.go("status", bad)[0] == 78
        assert pc.go("fetch", bad)[0] == 78
    assert len(pc.calls()) == before
