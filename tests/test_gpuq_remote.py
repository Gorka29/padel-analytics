"""T-214: SC1–SC6, transporte `gpuq remote` con `ssh`/`rsync` falsos en PATH (sin red, sin pod)."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from gpuq_helpers import job, make_cfg

from padel.gpuq import Queue, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq import remote as remote_mod
from padel.gpuq.remote import Remote

FAKES = Path(__file__).parent / "fakes"
SHA = "a" * 40
SENTINEL = "rpa_SENTINEL_NO_DEBE_APARECER_9f3"
ID = re.compile(r"^\d{8}T\d{6}-[0-9a-f]{8}$")


@pytest.fixture
def pod(tmp_path, monkeypatch):
    """Cola «remota» en un directorio con espacio + `ssh`/`rsync` falsos delante en PATH."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "rsync"):
        f = bindir / name
        f.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} '
                     f'{shlex.quote(str(FAKES / f"fake_{name}.py"))} "$@"\n')
        f.chmod(0o755)
    log = tmp_path / "fake.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.delenv("FAKE_SSH_MODE", raising=False)
    monkeypatch.delenv("FAKE_RSYNC_MODE", raising=False)
    remote_dir = tmp_path / "pod dir"
    gpuq = f"{shlex.quote(sys.executable)} -m padel.gpuq"
    env_file = tmp_path / "remote.env"
    env_file.write_text(
        "# comentario\nRUNPOD_HOST=padel-gpu            # nombre MagicDNS\nRUNPOD_USER=root\n"
        f'REMOTE_DIR="{remote_dir}"\nRUNPOD_SSH_KEY=~/.ssh/id_x\nREMOTE_GPUQ="{gpuq}"\n'
        f"RUNPOD_API_KEY={SENTINEL}\n")
    monkeypatch.setenv("PADEL_REMOTE_ENV", str(env_file))
    monkeypatch.chdir(tmp_path)
    q = Queue(make_cfg(remote_dir / "queue"))

    class Pod:
        queue = q
        env = env_file
        calls = lambda self: [json.loads(ln) for ln in log.read_text().splitlines()] if (
            log.exists()) else []

    return Pod()


def sh(pod, tool):
    return [c for c in pod.calls() if c["tool"] == tool]


def run(argv, capsys):
    rc = remote_mod.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_sc1_submit_con_rutas_con_espacios_y_comillas(pod, tmp_path, monkeypatch, capsys):
    spec = {"command": ["python", "-c", "print('hola mundo')", "ruta con espacios/x'y"],
            "max_gpu_minutes": 5, "commit": SHA, "env": {"A": "b c'd", "RUTA": "/a b/c"}}
    jf = tmp_path / "job spec.json"
    jf.write_text(json.dumps(spec))
    seen = []
    real = subprocess.run

    def spy(args, *a, **kw):
        seen.append((args, kw))
        return real(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    rc, out, err = run(["submit", str(jf)], capsys)
    assert rc == 0, err
    assert seen and all(isinstance(a, list) and kw.get("shell") is False for a, kw in seen)
    jid = out.strip()
    assert ID.match(jid)
    stored = json.loads((pod.queue.root / "pending" / jid / "job.json").read_text())
    assert {k: stored[k] for k in spec} == spec  # igualdad exacta campo a campo


def test_sc2_status_logs_cancel_resume_igual_que_la_cli_local(pod, capsys):
    q = pod.queue
    done = q.submit(job("--lines", "3", minutes=100))
    Worker(q).run_once()
    p1, p2 = q.submit(job()), q.submit(job())
    # status y logs
    gpuq_cli.main(["status", "--root", str(q.root)])
    local_status = capsys.readouterr().out
    rc, out, _ = run(["status"], capsys)
    assert rc == 0 and out == local_status
    gpuq_cli.main(["logs", "--root", str(q.root), done, "-n", "2"])
    local_logs = capsys.readouterr().out
    rc, out, _ = run(["logs", done, "-n", "2"], capsys)
    assert rc == 0 and out == local_logs and "line 3" in out
    # cancel
    gpuq_cli.main(["cancel", "--root", str(q.root), p1])
    local_cancel = capsys.readouterr().out
    rc, out, _ = run(["cancel", p2], capsys)
    assert rc == 0 and out == local_cancel == "cancelled\n"
    # resume
    gpuq_cli.main(["resume", "--root", str(q.root), p1])
    n_local = capsys.readouterr().out.strip()
    rc, out, _ = run(["resume", p2], capsys)
    n_remote = out.strip()
    assert rc == 0 and ID.match(n_local) and ID.match(n_remote)
    drop = ("id", "submitted_at", "submitted_ns", "resume_from")
    jl = json.loads((q.root / "pending" / n_local / "job.json").read_text())
    jr = json.loads((q.root / "pending" / n_remote / "job.json").read_text())
    assert {k: v for k, v in jl.items() if k not in drop} == {
        k: v for k, v in jr.items() if k not in drop}
    # el id remoto se valida en local antes de abrir ssh
    n = len(sh(pod, "ssh"))
    with pytest.raises(SystemExit):
        remote_mod.main(["cancel", "../../etc"])
    assert len(sh(pod, "ssh")) == n
    assert any(c["argv"][-1].startswith("'") or " " in c["argv"][-1] for c in sh(pod, "ssh"))


def test_sc3_fetch_idempotente_sin_ckpt_y_running_no_llama_a_rsync(pod, tmp_path, capsys):
    q = pod.queue
    done = q.submit(job("--epochs", "2", "--epoch-s", "0.01", minutes=100))
    Worker(q).run_once()
    assert (q.config.runs / done / "ckpt").is_dir() and any((q.config.runs / done / "ckpt").iterdir())
    dest = tmp_path / "fetched dir"
    rc, _, err = run(["fetch", done, "--dest", str(dest)], capsys)
    assert rc == 0, err
    first = tree(dest)
    rc, _, err = run(["fetch", done, "--dest", str(dest)], capsys)
    assert rc == 0, err
    assert tree(dest) == first
    assert "job/result.json" in first and "out/metrics.json" in first
    assert not any("ckpt" in k for k in first) and not (dest / "ckpt").exists()
    # un trabajo todavía en running
    rid = q.submit(job())
    os.rename(q.root / "pending" / rid, q.root / "running" / rid)
    n = len(sh(pod, "rsync"))
    rc, _, err = run(["fetch", rid, "--dest", str(tmp_path / "x")], capsys)
    assert rc == 1 and "aún no ha terminado (running)" in err
    assert len(sh(pod, "rsync")) == n


@pytest.mark.parametrize("sub", ["status", "logs", "cancel", "resume", "submit", "fetch", "push"])
def test_sc4_host_caido_codigo_3_una_sola_llamada(pod, tmp_path, monkeypatch, capsys, sub):
    monkeypatch.setenv("FAKE_SSH_MODE", "down")
    monkeypatch.setenv("FAKE_RSYNC_MODE", "down")
    jid = "20261202T010101-aabbccdd"
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps({"command": ["x"], "max_gpu_minutes": 1, "commit": SHA}))
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"x")
    argv = {"status": ["status"], "logs": ["logs", jid], "cancel": ["cancel", jid],
            "resume": ["resume", jid], "submit": ["submit", str(jf)], "fetch": ["fetch", jid],
            "push": ["push", str(vid)]}[sub]
    rc, _, err = run(argv, capsys)
    assert rc == 3
    assert "padel-gpu" in err and "no se puede conectar" in err
    assert len(sh(pod, "ssh")) + len(sh(pod, "rsync")) == 1


def test_sc4_ssh_que_no_termina_agota_el_timeout_inyectado(pod, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_SSH_MODE", "hang")
    rc = remote_mod.main(["status"], remote=Remote.load(pod.env, timeout_s=0.5))
    err = capsys.readouterr().err
    assert rc == 3 and "no se puede conectar" in err and "padel-gpu" in err
    assert len(sh(pod, "ssh")) == 1


def test_sc4_sin_binario_ssh_es_codigo_3(pod, monkeypatch, capsys):
    monkeypatch.setenv("PATH", "/nonexistent")
    rc, _, err = run(["status"], capsys)
    assert rc == 3 and "no se puede conectar" in err


@pytest.mark.parametrize("commit", [None, "main", "abc1234", "A" * 40])
def test_sc5_commit_que_no_es_sha_completo_no_abre_ssh(pod, tmp_path, capsys, commit):
    spec = {"command": ["x"], "max_gpu_minutes": 1}
    if commit:
        spec["commit"] = commit
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps(spec))
    rc, _, err = run(["submit", str(jf)], capsys)
    assert rc == 1 and "commit" in err
    assert sh(pod, "ssh") == []


def test_sc6_config_ausente_o_incompleta_es_codigo_4(pod, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PADEL_REMOTE_ENV", str(tmp_path / "no-existe.env"))
    rc, _, err = run(["status"], capsys)
    assert rc == 4 and "no-existe.env" in err
    bad = tmp_path / "bad.env"
    bad.write_text(f"RUNPOD_USER=root\nREMOTE_DIR=/x\nRUNPOD_API_KEY={SENTINEL}\n")
    monkeypatch.setenv("PADEL_REMOTE_ENV", str(bad))
    rc, out, err = run(["status"], capsys)
    assert rc == 4 and "RUNPOD_HOST" in err and SENTINEL not in out + err


def test_sc6_el_secreto_no_sale_por_ningun_canal(pod, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_SSH_MODE", "down")
    rc, out, err = run(["status"], capsys)
    assert rc == 3
    assert SENTINEL not in out + err
    assert SENTINEL not in json.dumps(pod.calls())


def test_parser_de_env_sin_shell(tmp_path):
    f = tmp_path / "e"
    f.write_text("A='x y'\nB=\"p q\"\n  # c\n\nC=~/k  # nota\nD=sin$(rm -rf /)\n")
    env = remote_mod.parse_env_file(f)
    assert env["A"] == "x y" and env["B"] == "p q"
    assert env["C"] == os.path.expanduser("~/k") and env["D"] == "sin$(rm -rf /)"


def test_push_sube_a_data_own_y_registra(pod, tmp_path, monkeypatch, capsys):
    own = tmp_path / "pod dir" / "data" / "own"
    own.mkdir(parents=True)
    # como en el arranque del pod: el entorno se persiste y la sesión SSH (sin GPUQ_*) lo lee del fichero
    from padel.gpuq.config import sync_env_to_file
    sync_env_to_file(pod.queue.root, {"GPUQ_OWN_DATA_DIR": str(own)})
    vid = tmp_path / "mi partido.mp4"
    vid.write_bytes(b"video")
    rc, out, err = run(["push", str(vid)], capsys)
    assert rc == 0, err
    (d,) = list(own.iterdir())
    assert (d / "mi partido.mp4").read_bytes() == b"video" and (d / "upload.json").exists()
    assert out.strip() == f"{tmp_path / 'pod dir'}/data/own/{d.name}/mi partido.mp4"


def test_m5_rsync_con_separador_y_rutas_absolutas(pod, tmp_path, monkeypatch, capsys):
    own = tmp_path / "pod dir" / "data" / "own"
    own.mkdir(parents=True)
    from padel.gpuq.config import sync_env_to_file
    sync_env_to_file(pod.queue.root, {"GPUQ_OWN_DATA_DIR": str(own)})
    odd = tmp_path / "host:vid.mp4"  # con «:» sería un host remoto para rsync
    odd.write_bytes(b"v")
    dash = tmp_path / "-rf.mp4"  # empieza por «-»
    dash.write_bytes(b"w")
    monkeypatch.chdir(tmp_path)
    rc, _, err = run(["push", "host:vid.mp4", "./-rf.mp4"], capsys)
    assert rc == 0, err
    (call,) = sh(pod, "rsync")
    argv = call["argv"]
    k = argv.index("--")
    ops = argv[k + 1:]
    assert ops[:2] == [str(odd), str(dash)] and ops[2].endswith("/")
    assert all(not a.startswith("-") for a in ops)
    (d,) = list(own.iterdir())
    assert (d / "host:vid.mp4").read_bytes() == b"v" and (d / "-rf.mp4").read_bytes() == b"w"


def test_m5_fetch_dest_relativo_con_dos_puntos_va_absoluto(pod, tmp_path, monkeypatch, capsys):
    q = pod.queue
    done = q.submit(job(minutes=100))
    Worker(q).run_once()
    monkeypatch.chdir(tmp_path)
    rc, _, err = run(["fetch", done, "--dest", "a:b"], capsys)
    assert rc == 0, err
    calls = sh(pod, "rsync")
    assert calls
    for call in calls:
        ops = call["argv"][call["argv"].index("--") + 1:]
        assert ops[0].startswith("root@") and ops[-1].startswith(str(tmp_path / "a:b"))
    assert (tmp_path / "a:b" / "job" / "result.json").exists()


def test_nota_push_rechaza_dos_ficheros_con_el_mismo_nombre(pod, tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "v.mp4").write_bytes(b"1")
    (tmp_path / "b" / "v.mp4").write_bytes(b"2")
    rc, _, err = run(["push", str(tmp_path / "a" / "v.mp4"), str(tmp_path / "b" / "v.mp4")], capsys)
    assert rc == 1 and "mismo nombre" in err
    assert sh(pod, "ssh") == [] and sh(pod, "rsync") == []


def test_h3_parser_comentario_en_linea_con_valor_vacio_y_citas(tmp_path):
    f = tmp_path / "e"
    f.write_text("A=      # solo comentario\nB=#pegado\nC=\"x # y\"  # n\nD='p'#q\nE=a#b\nF=v # c\nG=\nH=\t#t\n")
    env = remote_mod.parse_env_file(f)
    # como `source` en bash: `KEY=#x` es valor «#x»; `KEY= #x` y `KEY=<tab>#x` son vacíos
    assert env["A"] == "" and env["B"] == "#pegado" and env["G"] == "" and env["H"] == ""
    assert env["C"] == "x # y" and env["D"] == "p#q"
    assert env["E"] == "a#b" and env["F"] == "v"


def test_h3_ejemplo_real_con_variables_nuevas_vacias_usa_gpuq_por_defecto(tmp_path):
    example = Path(__file__).resolve().parents[1] / "configs" / "remote.env.example"
    env = remote_mod.parse_env_file(example)
    for k in ("REMOTE_GPUQ", "GPUQ_IDLE_STOP_MINUTES", "GPUQ_EUR_PER_GPU_HOUR",
              "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR", "GPUQ_TOTAL_BUDGET_EUR",
              "RUNPOD_API_KEY", "RUNPOD_POD_ID"):
        assert env[k] == "", k
    assert not any(v.startswith("#") for v in env.values())
    assert Remote.load(example).gpuq == ["gpuq"]


# -- T-220: `rsync` incompatible (SC15, SC16) ------------------------------------------------------------
BAD_RSYNC = [
    {"FAKE_RSYNC_VERSION": "openrsync: protocol version 29\nrsync version 2.6.9 compatible"},
    {"FAKE_RSYNC_VERSION": "rsync version 2.6.9 compatible"},
    {"FAKE_RSYNC_VERSION": ""},
    {"FAKE_RSYNC_VERSION": "rsync  version 3.4.1  protocol version 32", "FAKE_RSYNC_VERSION_RC": "1"},
    {"FAKE_RSYNC_VERSION_HANG": "1"},
]


@pytest.mark.parametrize("sub", ["fetch", "push"])
@pytest.mark.parametrize("env", BAD_RSYNC, ids=lambda e: "-".join(f"{k[11:]}={v[:12]}" for k, v in e.items()))
def test_sc15_rsync_incompatible_es_codigo_4_sin_ssh_ni_transferencias(
        pod, tmp_path, monkeypatch, capsys, sub, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(remote_mod, "RSYNC_CHECK_TIMEOUT_S", 0.5)
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"x")
    argv = ["fetch", "20261202T010101-aabbccdd"] if sub == "fetch" else ["push", str(vid)]
    rc, _, err = run(argv, capsys)
    assert rc == 4 and "brew install rsync" in err
    assert sh(pod, "ssh") == [] and sh(pod, "rsync") == []


@pytest.mark.parametrize("version", ["rsync  version 3.4.1  protocol version 32", "rsync version v3.2.3"])
def test_sc16_rsync_moderno_transfiere_como_en_t214(pod, tmp_path, monkeypatch, capsys, version):
    monkeypatch.setenv("FAKE_RSYNC_VERSION", version)
    q = pod.queue
    done = q.submit(job("--lines", "1", minutes=100))
    Worker(q).run_once()
    rc, _, err = run(["fetch", done, "--dest", str(tmp_path / "d")], capsys)
    assert rc == 0, err
    argv = sh(pod, "rsync")[0]["argv"]
    assert argv[:4] == ["-a", "--partial", "--timeout=60", "-s"] and argv[4] == "-e"
    assert argv[6:8] == ["--safe-links", "--"]
    assert "--version" not in [a for c in sh(pod, "rsync") for a in c["argv"]]


def test_sc16_las_demas_ordenes_no_ejecutan_rsync(pod, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_RSYNC_VERSION", "openrsync")  # incompatible: si se consultara, fallaría
    monkeypatch.setattr(remote_mod.Remote, "_check_rsync", lambda self: pytest.fail("no debe consultarse"))
    q = pod.queue
    jid = q.submit(job())
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps({"command": ["x"], "max_gpu_minutes": 1, "commit": SHA}))
    for argv in (["status"], ["logs", jid], ["cancel", jid], ["resume", jid], ["submit", str(jf)]):
        rc, _, err = run(argv, capsys)
        assert rc == 0, (argv, err)


# -- T-218 (b): `--safe-links` sólo en `fetch` (SC6, SC7) ---------------------------------------------------
def test_sc6_fetch_lleva_safe_links_en_sus_dos_llamadas_y_push_no(pod, tmp_path, capsys):
    done = pod.queue.submit(job("--lines", "1", minutes=100))
    Worker(pod.queue).run_once()
    rc, _, err = run(["fetch", done, "--dest", str(tmp_path / "d")], capsys)
    assert rc == 0, err
    calls = sh(pod, "rsync")
    assert len(calls) == 2
    for c in calls:
        a = c["argv"]
        assert "--safe-links" in a and a.index("--safe-links") < a.index("--"), a
    from padel.gpuq.config import sync_env_to_file
    own = tmp_path / "pod dir" / "data" / "own"
    own.mkdir(parents=True)
    sync_env_to_file(pod.queue.root, {"GPUQ_OWN_DATA_DIR": str(own)})
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"x")
    rc, _, err = run(["push", str(vid)], capsys)
    assert rc == 0, err
    assert "--safe-links" not in sh(pod, "rsync")[-1]["argv"]


def _real_rsync() -> str | None:
    """El `rsync` del sistema, resuelto sin el directorio de los falsos (el primero de PATH que pone `pod`)."""
    rest = os.environ["PATH"].split(os.pathsep)[1:]
    return shutil.which("rsync", path=os.pathsep.join(rest))


def test_sc7_fetch_con_rsync_real_no_crea_enlaces_que_salen(pod, tmp_path, monkeypatch, capsys):
    real = _real_rsync()
    ok = False
    if real is not None:
        probe = subprocess.run([real, "--version"], capture_output=True, text=True, check=False)
        m = remote_mod.RSYNC_VERSION_RE.search(probe.stdout)  # la misma regla que `_check_rsync`
        ok = probe.returncode == 0 and m is not None and int(m.group(1)) >= remote_mod.RSYNC_MIN_MAJOR
    done = pod.queue.submit(job("--lines", "1", minutes=100))
    Worker(pod.queue).run_once()
    outside = tmp_path / "fuera.txt"
    outside.write_text("secreto")
    out = pod.queue.config.runs / done / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dentro.txt").write_text("hola")
    (out / "abs_fuera").symlink_to(outside)
    (out / "rel_fuera").symlink_to("../../../../../../../../fuera.txt")
    (out / "rel_dentro").symlink_to("dentro.txt")
    dest = tmp_path / "d"
    if ok:
        bindir = tmp_path / "realbin"
        bindir.mkdir()
        (bindir / "rsync").symlink_to(real)
        (bindir / "ssh").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} '
                                    f'{shlex.quote(str(FAKES / "fake_ssh.py"))} "$@"\n')
        (bindir / "ssh").chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        for _ in range(2):  # repetir da lo mismo
            rc, _, err = run(["fetch", done, "--dest", str(dest)], capsys)
            assert rc == 0, err
            got = (os.path.lexists(dest / "out" / "abs_fuera"), os.path.lexists(dest / "out" / "rel_fuera"),
                   (dest / "out" / "rel_dentro").is_symlink() and (dest / "out" / "rel_dentro").read_text() == "hola",
                   (dest / "out" / "dentro.txt").read_text() == "hola")
            assert got == (False, False, True, True)
    else:
        assert not os.environ.get("CI"), "en CI tiene que haber un rsync >= 3 (T-218 SC7)"
        rc, _, err = run(["fetch", done, "--dest", str(dest)], capsys)
        assert rc in (remote_mod.EXIT_CONN, remote_mod.EXIT_CONFIG), err  # sin binario: 3; incompatible: 4
        assert not os.path.lexists(dest / "out" / "abs_fuera") and not os.path.lexists(dest / "out" / "rel_fuera")


# -- T-225: `status` muestra la última parada solicitada ---------------------------------------------------
AT, WHY = "2027-01-15T08:00:00Z", "inactivo 30 min"
STOP_ROWS = [
    ({"stop_requested_at": AT, "reason": WHY, "idle_minutes": 31.5, "last_error": "boom"},
     f"AVISO: parada solicitada {AT} ({WHY}), con error: boom"),
    ({"stop_requested_at": AT, "reason": WHY, "idle_minutes": 31.5, "stopped_at": "2027-01-15T08:00:05Z"},
     f"parada confirmada: 2027-01-15T08:00:05Z, solicitada {AT} ({WHY})"),
    ({"stop_requested_at": AT, "reason": WHY, "idle_minutes": 31.5},
     f"parada solicitada: {AT} ({WHY}; 31.5 min sin actividad)"),
]


def _status(q, capsys):
    rc = gpuq_cli.main(["status", "--root", str(q.root)])
    return rc, capsys.readouterr().out


@pytest.mark.parametrize(("data", "line"), STOP_ROWS)
def test_t225_sc7_status_muestra_la_parada(pod, capsys, data, line):
    q = pod.queue
    (q.root / "autostop.json").write_text(json.dumps({**data, "disabled": "falta RUNPOD_API_KEY"}))
    rc, out = _status(q, capsys)
    assert rc == 0 and line in out.splitlines()
    assert "AVISO: parada por inactividad desactivada: falta RUNPOD_API_KEY" in out
    rc, rout, _ = run(["status"], capsys)  # el remoto reenvía la orden: idéntico
    assert rc == 0 and rout == out


def test_t225_sc7_solicitada_no_es_un_error(pod, capsys):
    q = pod.queue
    (q.root / "autostop.json").write_text(json.dumps(STOP_ROWS[2][0]))
    _, out = _status(q, capsys)
    assert "AVISO" not in out and "error" not in out


@pytest.mark.parametrize("content", [
    None, "[1, 2]", "{roto", "[" * 100000 + "]" * 100000, '{"reason": "x"}', '{"stop_requested_at": ""}',
    '{"stop_requested_at": 5}', '{"stopped_at": "x", "last_error": "y"}'])
def test_t225_sc7_sin_constancia_no_imprime_nada(pod, capsys, content):
    q = pod.queue
    if content is not None:
        (q.root / "autostop.json").write_text(content)
    rc, out = _status(q, capsys)
    assert rc == 0 and "parada" not in out and "AVISO" not in out


def test_t225_sc7_texto_de_la_api_sin_caracteres_de_control_y_recortado(pod, capsys):
    q = pod.queue
    (q.root / "autostop.json").write_text(json.dumps({
        "stop_requested_at": AT, "reason": WHY, "last_error": "a\nb\x1b[31mc" + "z" * 500}))
    rc, out = _status(q, capsys)
    line, = [ln for ln in out.splitlines() if "parada solicitada" in ln]
    assert rc == 0 and "\x1b" not in out and "\r" not in out
    err = line.split("con error: ")[1]
    assert err.startswith("a b [31mc") and len(err) == 200


def test_t225_sc7_reason_o_idle_de_otro_tipo_se_omite(pod, capsys):
    q = pod.queue
    (q.root / "autostop.json").write_text(json.dumps(
        {"stop_requested_at": AT, "reason": ["x"], "idle_minutes": "mucho"}))
    _, out = _status(q, capsys)
    assert f"parada solicitada: {AT}" in out.splitlines()


@pytest.mark.parametrize("idle", ["1" + "0" * 400, "NaN", "Infinity", "-Infinity"])
def test_t225_sc7_idle_minutes_no_finito_se_omite(pod, capsys, idle):
    q = pod.queue
    (q.root / "autostop.json").write_text(
        f'{{"stop_requested_at": "{AT}", "reason": "{WHY}", "idle_minutes": {idle}}}')
    rc, out = _status(q, capsys)
    assert rc == 0 and f"parada solicitada: {AT} ({WHY})" in out.splitlines()
    assert "nan" not in out.lower() and "inf" not in out.lower() and "sin actividad" not in out
