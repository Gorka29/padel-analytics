"""Runner del PC `pc3080` (T-272): SC1-SC6 y SC8 en el Mac, con `ssh`/`scp` falsos y el agente real.

Ningún test toca la red ni un PC: `fake_ssh_pc.py` interpreta la orden remota «como Windows» (falla si una ficha
no es segura) y ejecuta el agente subido.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from padel.gpuq.remote import parse_env_file

REPO = Path(__file__).resolve().parents[1]
FAKES = REPO / "tests" / "fakes"
spec = importlib.util.spec_from_file_location("pc3080_under_test", REPO / "scripts" / "pipeline" / "pc3080.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner  # los dataclasses con `from __future__ import annotations` lo exigen
spec.loader.exec_module(runner)

HOST = "pc-secreto-xyz"
USER = "Ana María de la Peña"
SAFE_LINE = re.compile(r"^[A-Za-z0-9_.:\\/=+@-]+( [A-Za-z0-9_.:\\/=+@-]+)*$")


def _git(repo: Path, *args: str) -> str:
    cfg = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *cfg, "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


class PC:
    def __init__(self, tmp: Path, monkeypatch, capsys):
        self.tmp, self.mp, self.capsys = tmp, monkeypatch, capsys
        self.dir = tmp / "pcdisk-seco"
        self.python = tmp / "pcpy-seco" / "python"
        self.data = tmp / "datos del pc"
        self.key = tmp / "llave-seca" / "id"
        self.root = tmp / "localrepo"
        self.log = tmp / "calls.jsonl"
        self.tmpdir = tmp / "tmpdir"
        self.tmpdir.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(self.tmpdir))
        self.root.mkdir()
        _git(self.root, "init", "-q")
        (self.root / "pyproject.toml").write_text("[project]\nname='x'\n")
        (self.root / "a.txt").write_text("uno\n")
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", "c")
        self.sha = _git(self.root, "rev-parse", "HEAD")
        bindir = tmp / "bin"
        bindir.mkdir()
        for tool in ("ssh", "scp"):
            fake = "fake_ssh_pc.py" if tool == "ssh" else "fake_scp.py"
            (bindir / tool).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKES / fake}" "$@"\n')
            (bindir / tool).chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("FAKE_LOG", str(self.log))
        monkeypatch.setenv("FAKE_PC_PYTHON", str(self.python))
        monkeypatch.setenv("FAKE_PC_USER", "Ana María")
        for k in ("FAKE_SSH_MODE", "FAKE_SCP_MODE", "FAKE_PADEL_RC", "FAKE_LEAK_FILE", "FAKE_PC_PYVER"):
            monkeypatch.delenv(k, raising=False)
        self.envfile = tmp / "remote.env"
        monkeypatch.setenv("PADEL_REMOTE_ENV", str(self.envfile))
        self.write_env()

    def write_env(self, **over):
        vals = {"PC3080_HOST": HOST, "PC3080_USER": USER, "PC3080_DIR": str(self.dir),
                "PC3080_PYTHON": str(self.python), "PC3080_DATA": str(self.data),
                "PC3080_SSH_KEY": str(self.key), **over}
        self.envfile.write_text("".join(f"{k}='{v}'\n" for k, v in vals.items() if v is not None),
                                encoding="utf-8")

    def go(self, *args: str, **kw):
        rc = runner.main(list(args), root=self.root, **kw)
        cap = self.capsys.readouterr()
        return rc, cap.out, cap.err

    def calls(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(x) for x in self.log.read_text().splitlines()]

    def values(self) -> list[str]:
        return [HOST, USER, str(self.dir), str(self.python), str(self.data), str(self.key)]

    def fetched(self) -> list[Path]:
        return sorted((self.root / "runs" / "pc3080").glob("*/out/result.json"))


@pytest.fixture
def pc(tmp_path, monkeypatch, capsys):
    return PC(tmp_path, monkeypatch, capsys)


RUN = ["run", "--install", "--", "padel", "bench", "run", "--out", "{out}", "--data-root", "{data}/padelvic"]


def _user_opts(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "-o" and argv[i + 1].startswith("User=")]


def test_sc1_sequence_output_and_results(pc):
    rc, out, err = pc.go(*RUN)
    calls = pc.calls()
    assert rc == 0, err
    assert [c["tool"] for c in calls] == ["ssh", "scp", "ssh", "scp"]
    assert calls[0]["argv"][-1].startswith("mkdir ")
    up = [a for a in calls[1]["argv"] if a.endswith(("pc3080_agent.py", "job.json", "repo.bundle"))]
    assert sorted(Path(a).name for a in up) == ["job.json", "pc3080_agent.py", "repo.bundle"]
    assert "-r" in calls[3]["argv"] and "-r" not in calls[1]["argv"]
    lines = out.splitlines()
    assert [ln for ln in lines if ln.startswith("linea")] == ["linea 1", "linea final"]
    assert lines.index("linea 1") < lines.index("linea final")
    assert "PC3080-AGENT" not in out + err
    assert err.strip().splitlines()[-1] == "pc3080: la orden terminó con código 0"
    got, = pc.fetched()
    remote, = (pc.dir / "runs").glob("*/out/result.json")
    assert hashlib.sha256(got.read_bytes()).hexdigest() == hashlib.sha256(remote.read_bytes()).hexdigest()
    repo = pc.dir / "repo"
    assert _git(repo, "rev-parse", "HEAD") == pc.sha and _git(repo, "status", "--porcelain") == ""
    assert re.search(r"bundle de \d+ bytes", err)


def test_sc1_uncommitted_changes_only_warn(pc):
    (pc.root / "a.txt").write_text("sin commit\n")
    rc, _, err = pc.go(*RUN)
    assert rc == 0
    assert "sólo viaja HEAD" in err


def test_sc2_user_with_spaces_and_safe_remote_command(pc):
    rc, _, err = pc.go(*RUN)
    assert rc == 0, err
    for c in pc.calls():
        argv = c["argv"]
        assert _user_opts(argv) == [f'User="{USER}"']
        assert not any(a.startswith(f"{HOST}") and "@" in a for a in argv) and "@" not in HOST
        if c["tool"] == "ssh":
            assert argv[argv.index("--") + 1] == HOST
            assert SAFE_LINE.match(argv[-1]), argv[-1]
        else:
            assert any(a.startswith(f"{HOST}:") for a in argv)


@pytest.mark.parametrize("key, value", [("PC3080_DIR", "/tmp/dir con espacio"),
                                        ("PC3080_PYTHON", "/tmp/py con espacio/python"),
                                        ("PC3080_DIR", "relativa/dir"),
                                        ("PC3080_USER", 'Ana "la" Peña'),
                                        ("PC3080_USER", "Ana\\Peña")])
def test_sc2_invalid_values_are_config_errors(pc, key, value):
    pc.write_env(**{key: value})
    rc, out, err = pc.go(*RUN)
    assert rc == 78 and pc.calls() == []
    assert key in err and value not in out + err


@pytest.mark.parametrize("rc_cmd", [0, 1, 2, 7])
def test_sc3_exit_code_is_propagated_and_results_fetched(pc, monkeypatch, rc_cmd):
    monkeypatch.setenv("FAKE_PADEL_RC", str(rc_cmd))
    rc, _, err = pc.go(*RUN)
    assert rc == rc_cmd
    assert err.strip().splitlines()[-1] == f"pc3080: la orden terminó con código {rc_cmd}"
    assert len(pc.fetched()) == 1


@pytest.mark.parametrize("mode", ["down", "hang"])
def test_sc4_unreachable_pc_is_blocked_without_retry(pc, monkeypatch, mode):
    monkeypatch.setenv("FAKE_SSH_MODE", mode)
    rc, _, err = pc.go(*RUN, control_timeout=0.5)
    assert rc == 75
    last = err.strip().splitlines()[-1]
    assert last.startswith("blocked: pc3080 no responde (")
    assert [c["tool"] for c in pc.calls()] == ["ssh"]
    if mode == "down":
        assert "Connection timed out" in last and HOST not in last


def test_sc4_connection_drop_during_command(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_MODE", "drop")
    rc, _, err = pc.go(*RUN)
    assert rc == 75
    assert [c["tool"] for c in pc.calls()] == ["ssh", "scp", "ssh"]
    last = err.strip().splitlines()[-1]
    assert last.startswith("blocked: pc3080 no responde") and "fetch " in last
    assert pc.fetched() == []


def test_sc4_busy_lock_is_blocked(pc):
    pc.dir.mkdir()
    with open(pc.dir / "agent.lock", "a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rc, _, err = pc.go(*RUN)
    assert rc == 75
    assert err.strip().splitlines()[-1] == "blocked: pc3080 ocupado con otro trabajo"
    assert [c["tool"] for c in pc.calls()] == ["ssh", "scp", "ssh"]


def test_sc4_upload_failure_is_prepare_error(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SCP_MODE", "fail")
    rc, _, err = pc.go(*RUN)
    assert rc == 70 and "preparación" in err
    assert [c["tool"] for c in pc.calls()] == ["ssh", "scp"]


def test_sc4_pyproject_change_without_install_is_prepare_error(pc):
    rc, _, err = pc.go("run", "--", "padel", "bench", "env", "--host", "pc3080")
    assert rc == 70 and "--install" in err
    assert len(pc.fetched()) == 0


def test_sc5_nothing_of_the_pc_in_output_or_disk(pc, monkeypatch):
    monkeypatch.setenv("FAKE_LEAK_FILE", f"ruta {pc.dir}/x")
    monkeypatch.setenv("FAKE_PADEL_RC", "3")
    rc, out, err = pc.go(*RUN)
    text = out + err
    assert rc == 3
    for v in pc.values():
        for variant in (v, v.replace("/", "\\"), v.upper(), v.lower()):
            assert variant not in text, variant
    assert "Ana María" not in text
    assert "<PC3080_DIR>" in text and "<PC_HOME>" in text and "<PC3080_DATA>" in text
    assert "aviso: " in err and "leak.txt contiene un dato del PC" in err
    assert not any(pc.tmpdir.iterdir())  # carpeta temporal borrada
    assert not any(re.search(r"result\.json", ln) and "aviso" in ln for ln in err.splitlines())


def test_t272_r5_logical_host_name_is_not_redacted_nor_a_leak(pc, monkeypatch):
    # PC3080_HOST=pc3080 (el alias de ssh): es el nombre lógico, no un dato del PC.
    pc.write_env(PC3080_HOST="pc3080")
    monkeypatch.setenv("FAKE_LEAK_FILE", "host: pc3080 y nada mas")
    rc, out, err = pc.go(*RUN)
    assert rc == 0, err
    assert err.strip().splitlines()[-1] == "pc3080: la orden terminó con código 0"
    assert "<PC3080_HOST>" not in out + err
    assert "aviso: " not in err.replace("aviso: sólo viaja", "")
    assert "contiene un dato del PC" not in err
    # los demás valores siguen redactándose
    assert "<PC3080_DIR>" in out + err


def test_t272_r5_recovery_command_keeps_its_literal_with_logical_host(pc, monkeypatch):
    pc.write_env(PC3080_HOST="pc3080")
    monkeypatch.setenv("FAKE_SSH_MODE", "drop")
    rc, _, err = pc.go(*RUN)
    assert rc == 75
    assert re.search(r"recupera con: pc3080\.py fetch \d{8}T\d{6}-[0-9a-f]{8}", err), err
    assert "<PC3080_HOST>" not in err


def test_sc5_staging_is_removed_on_error_too(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_MODE", "down")
    rc, out, err = pc.go(*RUN, control_timeout=5)
    assert rc == 75
    assert not any(pc.tmpdir.iterdir())
    for v in pc.values():
        assert v not in out + err


def test_sc5_example_file_has_only_empty_pc3080_keys():
    parsed = parse_env_file(REPO / "configs" / "remote.env.example")
    keys = {k: v for k, v in parsed.items() if k.startswith("PC3080_")}
    # T-319: PC3080_WSL_PYTHON sólo la lee `pc3080_cpu.py`; este runner no la usa
    assert set(keys) == {*runner.KEYS, "PC3080_WSL_PYTHON"}
    assert all(v == "" for v in keys.values())


def test_sc6_missing_keys_and_file(pc):
    for key in ("PC3080_HOST", "PC3080_DIR", "PC3080_PYTHON", "PC3080_USER"):
        pc.write_env(**{key: None})
        rc, _, err = pc.go(*RUN)
        assert rc == 78 and key in err and err.strip().startswith("pc3080: ERROR configuración")
    pc.envfile.unlink()
    rc, _, err = pc.go(*RUN)
    assert rc == 78 and "remote.env" in err
    assert pc.calls() == []


def test_sc6_ssh_not_in_path(pc, monkeypatch):
    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda t, *a, **k: None if t == "ssh" else real(t, *a, **k))
    rc, _, err = pc.go(*RUN)
    assert rc == 78 and "ssh" in err and pc.calls() == []


def test_sc6_quoted_values_are_read_literally(tmp_path):
    f = tmp_path / "r.env"
    f.write_text("PC3080_DATA='C:\\x y\\z'\nPC3080_HOST=h\nPC3080_USER='a b'\nPC3080_DIR=D:\\padel\n"
                 "PC3080_PYTHON=D:\\padel\\venv\\Scripts\\python.exe\n")
    cfg = runner.load_config(parse_env_file(f))
    assert cfg.data == "C:\\x y\\z" and cfg.user == "a b" and cfg.dir == "D:\\padel"


@pytest.mark.parametrize("cmd", [["python", "-c", "print(1)"], ["pip", "install", "x"],
                                 ["padel", "calib", "frame", "x"], ["padel"], []])
def test_sc8_command_outside_the_list_is_config_error(pc, cmd):
    rc, _, err = pc.go("run", "--", *cmd)
    assert rc == 78 and pc.calls() == []
    assert "no permitida" in err


def test_sc8_no_double_dash_command(pc):
    rc, _, _ = pc.go("run")
    assert rc == 78 and pc.calls() == []


def test_sc8_data_placeholder_needs_the_key(pc):
    pc.write_env(PC3080_DATA=None)
    rc, _, err = pc.go(*RUN)
    assert rc == 78 and "PC3080_DATA" in err and pc.calls() == []


def test_remote_cmd_rejects_unsafe_tokens():
    assert runner.remote_cmd("mkdir", "C:\\a\\b") == "mkdir C:\\a\\b"
    for bad in ("a b", "'x'", '"x"', "a;b", "a&b", "a|b", "$x", "", "á"):
        with pytest.raises(ValueError):
            runner.remote_cmd("mkdir", bad)


# --- T-289 · SC-RP7: send-data --------------------------------------------------------------------------------------
def _src(pc, body: bytes = b"pesos\x00\x01" * 1000) -> Path:
    src = pc.tmp / "w.safetensors"
    src.write_bytes(body)
    return src


def _send(pc, src: Path, dest: str = "b03/FM/wasb-576x1024/s0/weights.safetensors", **kw):
    return pc.go("send-data", "--src", str(src), "--dest", dest, **kw)


def _clean_output(pc, text: str) -> None:
    for v in pc.values():
        for variant in (v, v.replace("/", "\\"), v.upper(), v.lower()):
            assert variant not in text, variant


def _no_leftovers(pc) -> None:
    assert not list(pc.data.rglob("*.part")) and not list(pc.dir.rglob("payload.bin"))
    assert not any(pc.tmpdir.iterdir())


def test_sc_rp7_send_data_bueno_llega_igual_byte_a_byte(pc):
    src = _src(pc)
    rc, out, err = _send(pc, src)
    dest = pc.data / "b03/FM/wasb-576x1024/s0/weights.safetensors"
    assert rc == 0, err
    assert dest.read_bytes() == src.read_bytes()
    assert [c["tool"] for c in pc.calls()] == ["ssh", "scp", "ssh"]
    assert hashlib.sha256(src.read_bytes()).hexdigest() in out
    _clean_output(pc, out + err)
    _no_leftovers(pc)


def test_sc_rp7_send_data_alterado_en_el_camino_sale_70_sin_dejar_nada(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SCP_MODE", "corrupt")
    rc, out, err = _send(pc, _src(pc))
    assert rc == 70 and "alterado" in err
    assert not list(pc.data.rglob("weights.safetensors*"))
    _clean_output(pc, out + err)
    _no_leftovers(pc)


def test_sc_rp7_send_data_disco_lleno_sale_70_sin_dejar_nada(pc, monkeypatch):
    monkeypatch.setenv("FAKE_DISK_FULL", "1")
    rc, out, err = _send(pc, _src(pc))
    assert rc == 70 and "OSError" in err
    assert not list(pc.data.rglob("weights.safetensors*"))
    _clean_output(pc, out + err)
    _no_leftovers(pc)


@pytest.mark.parametrize("dest", ["../x", "a/../../x", "/etc/x", "C:\\x", "C:x", "\\\\srv\\x", ""])
def test_sc_rp7_send_data_destino_malo_es_78_sin_ninguna_llamada(pc, dest):
    rc, _, err = _send(pc, _src(pc), dest)
    assert rc == 78 and "--dest" in err and pc.calls() == []


@pytest.mark.parametrize("what", ["no_existe", "carpeta"])
def test_sc_rp7_send_data_src_que_no_es_un_fichero_es_78_sin_ninguna_llamada(pc, what):
    src = pc.tmp / "no" if what == "no_existe" else pc.tmp / "bin"
    rc, _, err = _send(pc, src)
    assert rc == 78 and "--src" in err and pc.calls() == []


@pytest.mark.parametrize("same", [True, False])
def test_sc_rp7_send_data_con_destino_que_ya_existe_nunca_sobrescribe(pc, same):
    src = _src(pc)
    dest = pc.data / "w.safetensors"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(src.read_bytes() if same else b"otro")
    before = dest.stat().st_mtime_ns
    rc, out, err = _send(pc, src, "w.safetensors")
    assert dest.stat().st_mtime_ns == before and dest.read_bytes() == (src.read_bytes() if same else b"otro")
    if same:
        assert rc == 0 and "no se escribe" in out
    else:
        assert rc == 70 and "no se sobrescribe" in err
    _clean_output(pc, out + err)
    _no_leftovers(pc)


@pytest.mark.parametrize("dest", [".", "x/", "a/.", "x\\"])
def test_sc_rp7_send_data_destino_que_no_es_un_fichero_es_78_sin_ninguna_llamada(pc, dest):
    rc, _, err = _send(pc, _src(pc), dest)
    assert rc == 78 and "--dest" in err and pc.calls() == []


@pytest.mark.parametrize("dest", ["../x", "a/../../x", "/etc/x", "C:\\x", ".", "x/", "a/.", "x\\"])
def test_sc_rp7_send_data_del_agente_rechaza_el_destino_sin_escribir(tmp_path, dest):
    spec_ = importlib.util.spec_from_file_location("pc3080_agent_t", REPO / "scripts" / "pipeline" / "pc3080_agent.py")
    agent = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(agent)
    run, data = tmp_path / "run", tmp_path / "data"
    run.mkdir()
    data.mkdir()
    (run / agent.PAYLOAD).write_bytes(b"x")
    job = {"data": str(data), "dest": dest, "run_dir": str(run), "sha256": hashlib.sha256(b"x").hexdigest()}
    with pytest.raises(agent.Prepare):  # `main` lo convierte en código 70
        agent.send_data(job)
    assert list(data.iterdir()) == [] and sorted(p.name for p in tmp_path.iterdir()) == ["data", "run"]


@pytest.mark.parametrize("mode", ["", "corrupt"])
def test_sc_rp7_send_data_no_toca_un_part_ajeno(pc, monkeypatch, mode):
    monkeypatch.setenv("FAKE_SCP_MODE", mode)
    pc.data.mkdir(parents=True)
    other = pc.data / "w.safetensors.part"
    other.write_bytes(b"de otra ejecucion")
    src = _src(pc)
    rc, _, err = _send(pc, src, "w.safetensors")
    assert other.read_bytes() == b"de otra ejecucion"
    assert list(pc.data.glob("*.part")) == [other]  # el propio se borra siempre
    if mode:
        assert rc == 70 and not (pc.data / "w.safetensors").exists()
    else:
        assert rc == 0, err
        assert (pc.data / "w.safetensors").read_bytes() == src.read_bytes()


def test_sc_rp7_send_data_con_el_cerrojo_tomado_es_75(pc):
    pc.dir.mkdir()
    with open(pc.dir / "agent.lock", "a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rc, _, err = _send(pc, _src(pc))
    assert rc == 75 and err.strip().splitlines()[-1] == "blocked: pc3080 ocupado con otro trabajo"
    assert not (pc.data / "b03").exists()
    _no_leftovers(pc)


def test_scp_path_and_marker_nonce():
    assert runner.scp_path("C:\\a\\b") == "C:/a/b"
    n = "0123456789abcdef"
    assert runner.parse_marker(f'PC3080-AGENT {n} {{"phase": "busy"}}', n) == {"phase": "busy"}
    assert runner.parse_marker(f'PC3080-AGENT {"f" * 16} {{"phase": "done", "rc": 0}}', n) is None
    assert runner.parse_marker("PC3080-AGENT x", n) is None


def test_redactor_variants_and_short_values():
    cfg = runner.Config(host="pc-x", user="Ana", dir="D:\\padel", python="D:\\padel\\venv\\python.exe",
                        data="C:", key="")
    red = runner.Redactor(cfg)
    assert red("en d:/PADEL/venv/python.exe y D:\\padel\\x") == "en <PC3080_PYTHON> y <PC3080_DIR>\\x"
    assert red("C:\\Users\\Pepe García\\f") == "<PC_HOME>\\f"
    assert "C:" in red("C: y c:") and "<PC3080_DATA>" not in red("C:")
    assert red("PC-X ANA") == "<PC3080_HOST> <PC3080_USER>"


def test_check_ok_old_python_and_down(pc, monkeypatch):
    rc, _, err = pc.go("check")
    assert rc == 0 and "pc3080: ok (Python 3.12.1)" in err
    monkeypatch.setenv("FAKE_PC_PYVER", "3.9.1")
    rc, _, err = pc.go("check")
    assert rc == 70 and "3.11" in err
    monkeypatch.setenv("FAKE_SSH_MODE", "down")
    rc, _, err = pc.go("check")
    assert rc == 75 and err.strip().splitlines()[-1].startswith("blocked:")


def test_fetch_again_and_bad_run_id(pc, tmp_path):
    rc, _, _ = pc.go(*RUN)
    assert rc == 0
    run_id = next((pc.dir / "runs").iterdir()).name
    dest = tmp_path / "otra"
    rc, _, _ = pc.go("fetch", run_id, "--fetch-to", str(dest))
    assert rc == 0 and (dest / "out" / "result.json").is_file()
    rc, _, _ = pc.go("fetch", "../x")
    assert rc == 78


def test_fetch_data_hashes_the_download(pc, monkeypatch, tmp_path):
    blob = os.urandom(300_000)
    src = tmp_path / "src.bin"
    src.write_bytes(blob)
    monkeypatch.setenv("FAKE_DOWNLOAD_FILE", str(src))
    rc, out, err = pc.go("fetch-data", "--dest", "padelvic/main/v.mp4", "--url", "https://example.invalid/v?dl=1")
    assert rc == 0, err
    assert f"{hashlib.sha256(blob).hexdigest()}  {len(blob)}  padelvic/main/v.mp4" in out.splitlines()
    assert [c["tool"] for c in pc.calls()] == ["ssh", "scp", "ssh"]
    for v in pc.values():
        assert v not in out + err


@pytest.mark.parametrize("args", [["--dest", "../x"], ["--dest", "/abs/x"], ["--dest", "C:\\x"],
                                  ["--dest", "a/b", "--url", "http://example.invalid/x"]])
def test_fetch_data_bad_arguments_are_config_errors(pc, args):
    rc, _, _ = pc.go("fetch-data", *args)
    assert rc == 78 and pc.calls() == []


# --- ronda de revisión (T-272) ------------------------------------------------------------------------------


def test_t272_r2_fetch_to_with_colon_is_a_local_path(pc, tmp_path, monkeypatch):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    rc, _, err = pc.go("run", "--install", "--fetch-to", "evil:dir", "--", "padel", "bench", "run",
                       "--out", "{out}")
    assert rc == 0, err
    last_scp = [c for c in pc.calls() if c["tool"] == "scp"][-1]["argv"]
    assert os.path.isabs(last_scp[-1]) and not last_scp[-1].startswith("evil:")
    assert (work / "evil:dir" / "out" / "result.json").is_file()
    run_id = next((pc.dir / "runs").iterdir()).name
    rc, _, err = pc.go("fetch", run_id, "--fetch-to", "otro:dir")
    assert rc == 0, err
    assert os.path.isabs([c for c in pc.calls() if c["tool"] == "scp"][-1]["argv"][-1])


def test_t272_r3_command_without_final_newline(pc, monkeypatch):
    monkeypatch.setenv("FAKE_NO_EOL", "1")
    rc, out, err = pc.go(*RUN)
    assert rc == 0, err
    assert "linea final" in out.splitlines()
    assert "PC3080-AGENT" not in out + err
    assert len(pc.fetched()) == 1


@pytest.mark.parametrize("remote_rc", [256, 512, -1, 3221225477])
def test_t272_r4_exit_code_outside_0_255_is_never_zero(pc, monkeypatch, remote_rc):
    orig = runner.Session.stream

    def stream(self, argv, nonce):
        rc, marker = orig(self, argv, nonce)
        return rc, {**marker, "rc": remote_rc}

    monkeypatch.setattr(runner.Session, "stream", stream)
    rc, _, err = pc.go(*RUN)
    assert rc not in (0, 75, 78) and 1 <= rc <= 255
    assert err.strip().splitlines()[-1].startswith(f"pc3080: la orden terminó con código {remote_rc}")
    assert len(pc.fetched()) == 1


def test_t272_safe_tokens_reject_trailing_newline():
    with pytest.raises(ValueError):
        runner.remote_cmd("mkdir", "C:\\a\n")
    assert not runner.RUN_ID.fullmatch("20261217T101010-0123abcd\n")


def test_t272_redactor_survives_case_folding_oddities():
    red = runner.Redactor(runner.Config(host="pass-x", user="u" * 3, dir="/a/b", python="/a/b/p"))
    assert red("host paſs-x fin") == "host <PC3080_HOST> fin"


def test_t272_root_drive_dir_keeps_its_separator():
    base = {"PC3080_HOST": "h", "PC3080_USER": "u", "PC3080_PYTHON": "C:\\py\\python.exe"}
    cfg = runner.load_config({**base, "PC3080_DIR": "C:\\"})
    assert cfg.dir == "C:\\"
    assert runner._paths(cfg, "20261217T101010-0123abcd")[0] == "C:\\runs\\20261217T101010-0123abcd"
    cfg2 = runner.load_config({**base, "PC3080_DIR": "D:\\padel\\"})
    assert runner._paths(cfg2, "20261217T101010-0123abcd")[0] == "D:\\padel\\runs\\20261217T101010-0123abcd"


# --- T-294 SC9 (ii): get-data ---------------------------------------------------------------------------------------
BLOB = bytes(range(256)) * 64
BLOB_SHA = hashlib.sha256(BLOB).hexdigest()


def get_data(pc, src="pt100/v.mp4", dest="runs/T-294/v.mp4", sha=BLOB_SHA, extra=(), data="datos"):
    folder = pc.tmp / data
    (folder / "pt100").mkdir(parents=True, exist_ok=True)
    (folder / "pt100" / "v.mp4").write_bytes(BLOB)
    pc.write_env(PC3080_DATA=str(folder))
    return pc.go("get-data", "--src", src, "--dest", dest, "--sha256", sha, *extra)


def leftovers(pc) -> list[str]:
    return sorted(p.name for p in (pc.root / "runs").rglob("*") if p.is_file())


def test_t294_get_data_brings_the_file_with_one_scp(pc):
    rc, out, err = get_data(pc)
    assert rc == 0, err
    assert (pc.root / "runs/T-294/v.mp4").read_bytes() == BLOB and leftovers(pc) == ["v.mp4"]
    call, = pc.calls()
    assert call["tool"] == "scp" and _user_opts(call["argv"]) == [f'User="{USER}"']
    assert call["argv"][-2].startswith(f"{HOST}:") and call["argv"][-1].endswith("v.mp4.part")
    assert BLOB_SHA in out + err and not any(v in out + err for v in pc.values())


def test_t294_get_data_with_a_good_destination_does_not_connect(pc):
    (pc.root / "runs/T-294").mkdir(parents=True)
    (pc.root / "runs/T-294/v.mp4").write_bytes(BLOB)
    rc, _, err = get_data(pc)
    assert rc == 0, err
    assert pc.calls() == []


def test_t294_get_data_never_overwrites_another_file(pc):
    (pc.root / "runs/T-294").mkdir(parents=True)
    (pc.root / "runs/T-294/v.mp4").write_bytes(b"otro")
    rc, _, err = get_data(pc)
    assert rc == 70 and pc.calls() == [], err
    assert (pc.root / "runs/T-294/v.mp4").read_bytes() == b"otro"


@pytest.mark.parametrize("mode, code", [("corrupt", 70), ("fail", 70), ("down", 75)])
def test_t294_get_data_bad_copy_leaves_nothing(pc, monkeypatch, mode, code):
    monkeypatch.setenv("FAKE_SCP_MODE", mode)
    rc, _, err = get_data(pc)
    assert rc == code, err
    assert leftovers(pc) == [] and len(pc.calls()) == 1


def test_t294_get_data_wrong_sha_leaves_nothing(pc):
    rc, _, err = get_data(pc, sha="0" * 64)
    assert rc == 70 and "SHA-256" in err and leftovers(pc) == []


def test_t294_get_data_deadline_is_75(pc, monkeypatch):
    monkeypatch.setenv("FAKE_SCP_MODE", "hang")
    rc, _, err = get_data(pc, extra=("--timeout-s", "1"))
    assert rc == 75 and err.strip().splitlines()[-1].startswith("blocked:")
    assert leftovers(pc) == [] and len(pc.calls()) == 1


def test_t294_get_data_default_deadline_is_1800_s(pc, monkeypatch):
    seen = []

    def call(self, argv, timeout):
        seen.append(timeout)
        return 1, ""

    monkeypatch.setattr(runner.Session, "call", call)
    get_data(pc)
    get_data(pc, extra=("--timeout-s", "7200"))
    assert seen == [1800, 7200]


@pytest.mark.parametrize("kw", [
    {"src": "../v.mp4"}, {"src": "pt100/../../v.mp4"}, {"src": "/etc/passwd"}, {"src": "C:/v.mp4"},
    {"src": "pt100/*.mp4"}, {"src": "pt100/"}, {"dest": "datasets/v.mp4"}, {"dest": "runs/../v.mp4"},
    {"dest": "runs"}, {"sha": "abc"}, {"extra": ("--timeout-s", "7201")}, {"extra": ("--timeout-s", "0")},
    {"data": "datos;otro"}, {"data": "datos'del"}])
def test_t294_get_data_bad_arguments_are_78_without_any_call(pc, kw):
    rc, _, err = get_data(pc, **kw)
    assert rc == 78 and pc.calls() == [], err


def test_t294_get_data_folder_with_spaces_and_accents(pc):
    rc, out, err = get_data(pc, data="datos del pc de María")
    assert rc == 0, err
    assert (pc.root / "runs/T-294/v.mp4").read_bytes() == BLOB
    assert not any(v in out + err for v in pc.values())
