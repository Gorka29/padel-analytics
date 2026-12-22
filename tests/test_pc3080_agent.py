"""Agente del PC `pc3080` (T-272): SC7 (sincronización/instalación), SC8 (lista cerrada) y SC10 (descarga).

Corre el agente real en proceso con un repo git de prueba; `padel` y `pip` son guiones falsos.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

AGENT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "pipeline" / "pc3080_agent.py"
NONCE = "0123456789abcdef"


def _load():
    spec = importlib.util.spec_from_file_location("pc3080_agent_under_test", AGENT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


agent = _load()


def git(repo: Path, *args: str) -> str:
    cfg = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *cfg, "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def make_repo(root: Path, pyproject: str = "[project]\nname='x'\n") -> tuple[str, Path]:
    src = root / "src_repo"
    src.mkdir(exist_ok=True)
    if not (src / ".git").exists():
        git(src, "init", "-q")
    (src / "pyproject.toml").write_text(pyproject)
    (src / "a.txt").write_text("uno\n")
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "c")
    bundle = root / "repo.bundle"
    bundle.unlink(missing_ok=True)
    git(src, "bundle", "create", str(bundle), "HEAD")
    return git(src, "rev-parse", "HEAD"), bundle


FAKE_PADEL = """import json, sys
print("ARGV:" + json.dumps(sys.argv[1:]))
"""
FAKE_PIP = """import json, os, sys
with open(os.environ["FAKE_PIP_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
"""


class Env:
    def __init__(self, tmp: Path, monkeypatch):
        self.tmp = tmp
        self.base = tmp / "pc dir"
        self.data = tmp / "datos con espacio"
        self.run_dir = tmp / "runs" / "r1"
        self.run_dir.mkdir(parents=True)
        padel, pip = tmp / "fake_padel.py", tmp / "fake_pip.py"
        padel.write_text(FAKE_PADEL)
        pip.write_text(FAKE_PIP)
        self.padel, self.pip = [sys.executable, str(padel)], [sys.executable, str(pip)]
        self.pip_log = tmp / "pip.log"
        monkeypatch.setenv("FAKE_PIP_LOG", str(self.pip_log))

    def pip_calls(self) -> list[list[str]]:
        if not self.pip_log.exists():
            return []
        return [json.loads(x) for x in self.pip_log.read_text().splitlines()]

    def run(self, capfd, bundle: Path | None = None, **job) -> tuple[dict, str]:
        opener = job.pop("_opener", None)
        job = {"action": "run", "nonce": NONCE, "run_dir": str(self.run_dir), "base_dir": str(self.base),
               "python": str(self.tmp / "venv" / "python"), "data": str(self.data), "git": "git", **job}
        if bundle is not None:
            (self.run_dir / "repo.bundle").write_bytes(bundle.read_bytes())
        jf = self.tmp / "job.json"
        jf.write_text(json.dumps(job))
        capfd.readouterr()
        rc = agent.main([str(jf)], padel_cmd=self.padel, pip_cmd=self.pip, opener=opener)
        out = capfd.readouterr().out
        assert rc == 0
        lines = [ln for ln in out.splitlines() if ln.startswith(f"{agent.MARKER} {NONCE} ")]
        assert len(lines) == 1, out
        return json.loads(lines[0].split(" ", 2)[2]), out


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


CMD = ["padel", "bench", "env", "--host", "pc3080"]


def test_sc7_empty_pc_syncs_installs_and_runs(env, capfd):
    sha, bundle = make_repo(env.tmp)
    marker, out = env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    repo = env.base / "repo"
    assert marker == {"phase": "done", "rc": 0}
    assert git(repo, "rev-parse", "HEAD") == sha
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "config", "core.autocrlf") == "false"
    assert not (env.run_dir / "repo.bundle").exists()
    calls = env.pip_calls()
    assert calls == [["install", "-e", f"{repo}[gpu,mlops]"]]
    assert "--upgrade" not in calls[0]
    state = json.loads((env.base / "installed.json").read_text())
    assert state["pyproject_sha256"] == hashlib.sha256((repo / "pyproject.toml").read_bytes()).hexdigest()
    assert 'ARGV:["bench", "env", "--host", "pc3080"]' in out


def test_sc7_dirty_existing_repo_is_cleaned(env, capfd):
    sha, bundle = make_repo(env.tmp)
    env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    repo = env.base / "repo"
    (repo / "a.txt").write_text("modificado\n")
    (repo / "sin_versionar.txt").write_text("x")
    marker, _ = env.run(capfd, bundle, sha=sha, cmd=CMD)  # sin --install: pyproject igual al instalado
    assert marker == {"phase": "done", "rc": 0}
    assert git(repo, "status", "--porcelain") == ""
    assert (repo / "a.txt").read_text() == "uno\n"
    assert not (repo / "sin_versionar.txt").exists()
    assert len(env.pip_calls()) == 1  # no se reinstaló solo


def test_sc7_sha_not_in_bundle_does_not_run(env, capfd):
    _, bundle = make_repo(env.tmp)
    marker, out = env.run(capfd, bundle, sha="0" * 40, install=True, cmd=CMD)
    assert marker["phase"] == "prepare" and "SHA" in marker["reason"]
    assert "ARGV:" not in out
    assert env.pip_calls() == []


def test_t272_r5_data_inside_repo_is_rejected_before_git_clean(env, capfd):
    sha, bundle = make_repo(env.tmp)
    precious = env.base / "repo" / "datos" / "v.mp4"
    precious.parent.mkdir(parents=True)
    precious.write_bytes(b"video")
    marker, _ = env.run(capfd, bundle, sha=sha, install=True, cmd=CMD, data=str(env.base / "repo" / "datos"))
    assert marker["phase"] == "prepare" and "PC3080_DATA" in marker["reason"]
    assert precious.read_bytes() == b"video" and env.pip_calls() == []


def test_sc7_pyproject_changed_without_install_fails_closed(env, capfd):
    sha, bundle = make_repo(env.tmp)
    env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    sha2, bundle2 = make_repo(env.tmp, pyproject="[project]\nname='x'\nversion='2'\n")
    marker, out = env.run(capfd, bundle2, sha=sha2, cmd=CMD)
    assert marker["phase"] == "prepare" and "--install" in marker["reason"]
    assert "ARGV:" not in out
    assert len(env.pip_calls()) == 1
    marker, _ = env.run(capfd, bundle2, sha=sha2, install=True, cmd=CMD)
    assert marker == {"phase": "done", "rc": 0}
    assert len(env.pip_calls()) == 2


def test_t140_old_install_without_extras_asks_for_install(env, capfd):
    sha, bundle = make_repo(env.tmp)
    env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    state = env.base / "installed.json"
    saved = json.loads(state.read_text())
    assert saved["extras"] == "gpu,mlops"
    del saved["extras"]  # instalación hecha por T-272, sólo con [gpu]
    state.write_text(json.dumps(saved))
    marker, out = env.run(capfd, bundle, sha=sha, cmd=CMD)
    assert marker["phase"] == "prepare" and "--install" in marker["reason"] and "extras" in marker["reason"]
    assert "ARGV:" not in out
    assert len(env.pip_calls()) == 1


def test_sc7_no_installed_state_fails_closed(env, capfd):
    sha, bundle = make_repo(env.tmp)
    marker, out = env.run(capfd, bundle, sha=sha, cmd=CMD)
    assert marker["phase"] == "prepare" and "--install" in marker["reason"]
    assert "ARGV:" not in out


def test_sc7_lock_taken_is_busy(env, capfd):
    sha, bundle = make_repo(env.tmp)
    env.base.mkdir(parents=True)
    with open(env.base / "agent.lock", "a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker, out = env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    assert marker == {"phase": "busy"}
    assert "ARGV:" not in out and env.pip_calls() == []
    marker, _ = env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)  # soltado: ya entra
    assert marker == {"phase": "done", "rc": 0}


def test_sc7_command_exit_code_is_reported(env, capfd):
    sha, bundle = make_repo(env.tmp)
    failing = env.tmp / "fail_padel.py"
    failing.write_text("import sys; sys.exit(7)\n")
    env.padel = [sys.executable, str(failing)]
    marker, _ = env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    assert marker == {"phase": "done", "rc": 7}


@pytest.mark.parametrize("cmd", [
    ["python", "-c", "print(1)"], ["pip", "install", "x"], ["padel", "calib", "frame"], ["padel"], [], None,
    ["padel", "profile", "x"]])
def test_sc8_agent_rejects_commands_outside_the_list(env, capfd, cmd):
    sha, bundle = make_repo(env.tmp)
    marker, out = env.run(capfd, bundle, sha=sha, install=True, cmd=cmd)
    assert marker["phase"] == "prepare" and "no permitida" in marker["reason"]
    assert "ARGV:" not in out and env.pip_calls() == []


def test_sc8_placeholders_only_in_tokens_that_contain_them(env, capfd):
    sha, bundle = make_repo(env.tmp)
    cmd = ["padel", "bench", "run", "--out", "{out}", "--data-root", "{data}/padelvic", "{x}", "tal-cual"]
    marker, out = env.run(capfd, bundle, sha=sha, install=True, cmd=cmd)
    argv = json.loads(next(ln for ln in out.splitlines() if ln.startswith("ARGV:"))[5:])
    assert marker["phase"] == "done"
    assert argv == ["bench", "run", "--out", str(env.run_dir / "out"),
                    "--data-root", f"{env.data}/padelvic", "{x}", "tal-cual"]
    assert (env.run_dir / "out").is_dir()


# --- SC10: fetch-data -----------------------------------------------------------------------------------


class FakeResp:
    def __init__(self, data: bytes, ctype: str = "application/octet-stream"):
        self._b = io.BytesIO(data)
        self.headers = {"Content-Type": ctype}

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Opener:
    def __init__(self, data: bytes, ctype: str = "application/octet-stream"):
        self.data, self.ctype, self.calls = data, ctype, []

    def __call__(self, url):
        self.calls.append(url)
        return FakeResp(self.data, self.ctype)


def fetch(env, capfd, opener, **job):
    return env.run(capfd, action="fetch-data", _opener=opener, **job)


def parts(env):
    return [p for p in env.data.rglob("*.part")]


def test_sc10_download_hashes_while_streaming(env, capfd):
    blob = os.urandom(3 * (1 << 20))
    op = Opener(blob)
    marker, out = fetch(env, capfd, op, dest="padelvic/main/v.mp4", url="https://example.invalid/v.mp4?dl=1")
    want = f"{hashlib.sha256(blob).hexdigest()}  {len(blob)}  padelvic/main/v.mp4"
    assert marker == {"phase": "done", "rc": 0}
    assert want in out.splitlines()
    assert (env.data / "padelvic" / "main" / "v.mp4").read_bytes() == blob
    assert parts(env) == [] and len(op.calls) == 1


def test_sc10_existing_dest_is_only_hashed(env, capfd):
    blob = os.urandom(1000)
    dest = env.data / "padelvic" / "main" / "v.mp4"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(blob)
    op = Opener(b"otra cosa")
    marker, out = fetch(env, capfd, op, dest="padelvic/main/v.mp4", url="https://example.invalid/v.mp4")
    assert marker["phase"] == "done" and op.calls == []
    assert f"{hashlib.sha256(blob).hexdigest()}  1000  padelvic/main/v.mp4" in out.splitlines()
    assert dest.read_bytes() == blob


def test_sc10_html_response_leaves_nothing(env, capfd):
    marker, _ = fetch(env, capfd, Opener(b"<html>", "text/html; charset=utf-8"), dest="p/v.mp4",
                      url="https://example.invalid/v")
    assert marker["phase"] == "prepare" and "dl=1" in marker["reason"]
    assert not (env.data / "p" / "v.mp4").exists() and parts(env) == []


def test_sc10_failure_midway_removes_part(env, capfd):
    class Broken(FakeResp):
        def read(self, n=-1):
            if self._b.tell() > 0:
                raise OSError("corte")
            return self._b.read(100)

    marker, _ = fetch(env, capfd, lambda url: Broken(b"x" * 1000), dest="p/v.mp4",
                      url="https://example.invalid/v")
    assert marker["phase"] == "prepare" and "descarga fallida" in marker["reason"]
    assert not (env.data / "p" / "v.mp4").exists() and parts(env) == []


def test_t272_r5_default_opener_has_a_socket_timeout(env, capfd, monkeypatch):
    import urllib.request
    seen = {}

    def stalled(url, *args, **kw):
        seen["timeout"] = kw.get("timeout")
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", stalled)
    marker, _ = fetch(env, capfd, None, dest="p/v.mp4", url="https://example.invalid/v")
    assert seen["timeout"] == agent.DOWNLOAD_TIMEOUT_S and 0 < seen["timeout"] <= 120
    assert marker["phase"] == "prepare" and "descarga fallida" in marker["reason"]
    assert parts(env) == [] and not (env.data / "p" / "v.mp4").exists()
    held = agent._lock(env.base / "agent.lock")
    assert held is not None  # el cerrojo se soltó
    agent._unlock(held)


@pytest.mark.parametrize("dest", ["../x.bin", "a/../../x.bin", "/abs/x.bin", "C:\\x\\y.bin", "\\x.bin", ""])
def test_sc10_bad_dest_is_rejected(env, capfd, dest):
    op = Opener(b"datos")
    marker, _ = fetch(env, capfd, op, dest=dest, url="https://example.invalid/v")
    assert marker["phase"] == "prepare" and op.calls == []
    assert not env.data.exists() or not any(env.data.rglob("*"))
    assert not (env.tmp / "x.bin").exists()


def test_sc10_url_must_be_https(env, capfd):
    op = Opener(b"datos")
    marker, _ = fetch(env, capfd, op, dest="p/v.bin", url="http://example.invalid/v")
    assert marker["phase"] == "prepare" and op.calls == []


def _zip(path: Path, names: dict[str, bytes]):
    with zipfile.ZipFile(path, "w") as z:
        for n, b in names.items():
            z.writestr(n, b)


def test_sc10_unzip_hashes_each_extracted_file(env, capfd):
    zbuf = env.tmp / "a.zip"
    _zip(zbuf, {"d/uno.txt": b"uno", "dos.txt": b"dos"})
    op = Opener(zbuf.read_bytes())
    marker, out = fetch(env, capfd, op, dest="p/a.zip", url="https://example.invalid/a.zip", unzip=True)
    lines = out.splitlines()
    assert marker["phase"] == "done"
    assert f"{hashlib.sha256(b'uno').hexdigest()}  3  p/a/d/uno.txt" in lines
    assert f"{hashlib.sha256(b'dos').hexdigest()}  3  p/a/dos.txt" in lines


def test_sc10_zip_with_dotdot_extracts_nothing(env, capfd):
    zbuf = env.tmp / "mala.zip"
    _zip(zbuf, {"bien.txt": b"ok", "../x": b"escapa"})
    marker, _ = fetch(env, capfd, Opener(zbuf.read_bytes()), dest="p/mala.zip",
                      url="https://example.invalid/a.zip", unzip=True)
    assert marker["phase"] == "prepare"
    assert not (env.data / "p" / "mala").exists()
    assert not (env.data / "x").exists() and not (env.data / "p" / "x").exists()


def test_t272_r1_truncated_download_is_not_kept(env, capfd):
    """Una conexión cortada antes de Content-Length acaba en EOF sin excepción: no puede quedar como completo."""
    class Short(FakeResp):
        def __init__(self):
            super().__init__(b"x" * 500)
            self.headers["Content-Length"] = "1000"

    marker, _ = fetch(env, capfd, lambda url: Short(), dest="p/v.mp4", url="https://example.invalid/v")
    assert marker["phase"] == "prepare" and "1000" in marker["reason"]
    assert not (env.data / "p" / "v.mp4").exists() and parts(env) == []


def test_t272_r1_matching_content_length_is_fine(env, capfd):
    class Exact(FakeResp):
        def __init__(self):
            super().__init__(b"x" * 1000)
            self.headers["Content-Length"] = "1000"

    marker, _ = fetch(env, capfd, lambda url: Exact(), dest="p/v.mp4", url="https://example.invalid/v")
    assert marker["phase"] == "done" and (env.data / "p" / "v.mp4").stat().st_size == 1000


def test_t272_r1_redirect_to_http_is_rejected(env, capfd):
    class Redirected(FakeResp):
        def geturl(self):
            return "http://example.invalid/v"

    marker, _ = fetch(env, capfd, lambda url: Redirected(b"datos"), dest="p/v.mp4",
                      url="https://example.invalid/v")
    assert marker["phase"] == "prepare" and "https" in marker["reason"]
    assert not (env.data / "p" / "v.mp4").exists() and parts(env) == []


def test_t272_r3_marker_goes_on_its_own_line(env, capfd, tmp_path):
    """Si la orden acaba sin salto de línea, el marcador no puede quedar pegado a su última línea."""
    sha, bundle = make_repo(env.tmp)
    partial = tmp_path / "partial_padel.py"
    partial.write_text("import sys; sys.stdout.write('sin salto'); sys.stdout.flush()\n")
    env.padel = [sys.executable, str(partial)]
    marker, out = env.run(capfd, bundle, sha=sha, install=True, cmd=CMD)
    assert marker == {"phase": "done", "rc": 0}
    assert any(ln == "sin salto" for ln in out.splitlines())
