"""T-206: identidad de proceso antes de señalar a un huérfano, compuerta de arranque (SC1–SC8)."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from gpuq_helpers import FAKE_JOB, alive, job, make_cfg, result, state_of, wait_for

from padel.gpuq import Queue, Worker
from padel.gpuq.procid import check_identity, proc_identity, spawn_gated

FAKES = Path(__file__).parent / "fakes"
FOREIGN, CRASH = str(FAKES / "foreign_proc.py"), str(FAKES / "crash_worker.py")
BACKENDS = [b for b, ok in (("proc", os.path.exists("/proc/self/stat")),
                            ("ps", shutil.which("ps", path="/bin:/usr/bin") is not None)) if ok]  # fmt: skip
DEFAULT = BACKENDS[0]


@pytest.fixture(autouse=True)
def no_nvidia_smi(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty) + os.pathsep + "/bin:/usr/bin")
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
              "GPUQ_TOTAL_BUDGET_EUR"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def q(tmp_path):
    return Queue(make_cfg(tmp_path / "q"))


class Foreign:
    """Proceso vivo en su propia sesión que registra las señales que recibe."""

    def __init__(self, tmp_path, name="f"):
        self.sigfile = tmp_path / f"{name}.sig"
        ready = tmp_path / f"{name}.ready"
        self.p = subprocess.Popen([sys.executable, FOREIGN, str(self.sigfile), str(ready)],
                                  start_new_session=True)  # fmt: skip
        wait_for(ready.exists)

    @property
    def pid(self):
        return self.p.pid

    @property
    def signals(self):
        return self.sigfile.read_text().split() if self.sigfile.exists() else []

    def close(self):
        self.p.kill()
        self.p.wait()


@pytest.fixture
def foreign(tmp_path):
    made = []

    def make(name="f"):
        f = Foreign(tmp_path, name)
        made.append(f)
        return f

    yield make
    for f in made:
        f.close()


def distinct_start_pause():
    time.sleep(1.1 if DEFAULT == "ps" else 0.05)  # lstart tiene resolución de segundo


def stale_identity(tmp_path):
    """Identidad de OTRO proceso ya terminado con la misma cmdline que el ajeno."""
    old = Foreign(tmp_path, "old")
    ident = proc_identity(old.pid)
    old.close()
    distinct_start_pause()
    return ident


def seed_orphan(q, pgid_pid, identity="__omit__", monitor=None, monitor_identity=None, **extra):
    """`running/<id>` con `proc.json` apuntando a `pgid_pid`; started_at hace 6 s, heartbeat hace 2 s."""
    jid = q.submit(job("--epochs", "2"))
    run = q.root / "running" / jid
    os.rename(q.root / "pending" / jid, run)
    now = time.time()
    proc = {"pid": pgid_pid, "pgid": pgid_pid, "monitor_pid": monitor,
            "monitor_identity": monitor_identity, "started_at": now - 6,
            "eur_per_gpu_hour": 0.6} | extra  # fmt: skip
    if identity != "__omit__":
        proc["identity"] = identity
    (run / "proc.json").write_text(json.dumps(proc))
    (run / "heartbeat").touch()
    os.utime(run / "heartbeat", (now - 2, now - 2))
    return jid


def assert_closed_dead_without_signal(q, jid, f, check):
    t0 = time.monotonic()
    assert Worker(q).run_once() is None
    assert time.monotonic() - t0 < q.config.grace_s
    time.sleep(1.0)
    assert not f.sigfile.exists() and f.p.poll() is None and alive(f.pid)
    assert state_of(q, jid) == "failed"
    res = result(q, jid, "failed")
    assert res["reason"] == "interrupted" and res["orphan_check"] == check
    rows = q.ledger.rows()
    assert len(rows) == 1 and rows[0]["source"] == "heartbeat"
    gm = float(rows[0]["gpu_minutes"])
    assert gm * q.config.minute_s == pytest.approx(4.0, abs=0.1)
    assert float(rows[0]["eur"]) == round(gm / 60 * 0.6, 6)


# -- unitarios de identidad ----------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_identidad_mismo_proceso_match_y_otro_mismatch(tmp_path, foreign, backend):
    f = foreign()
    ident = proc_identity(f.pid, backend)
    assert ident["backend"] == backend and isinstance(ident["start"], str) and ident["start"]
    assert "foreign_proc.py" in ident["cmdline"]
    assert check_identity(f.pid, ident) == "match"
    assert check_identity(f.pid, ident | {"start": ident["start"] + "x"}) == "mismatch"
    assert check_identity(1, ident) == "mismatch"  # otro proceso, mucho más antiguo


@pytest.mark.parametrize("backend", BACKENDS)
def test_identidad_pid_inexistente_o_grabacion_malformada_es_unverifiable(foreign, backend):
    dead = subprocess.Popen(["/bin/sleep", "0"])
    dead.wait()
    assert proc_identity(dead.pid, backend) is None
    f = foreign()
    ident = proc_identity(f.pid, backend)
    assert check_identity(dead.pid, ident) == "unverifiable"
    for bad in (None, "x", {}, {"backend": "proc"}, {"backend": "zz", "start": "1"},
                {"backend": backend, "start": 5}):  # fmt: skip
        assert check_identity(f.pid, bad) == "unverifiable"


@pytest.mark.skipif("proc" not in BACKENDS, reason="sin /proc")
def test_identidad_proc_distingue_boot_id_y_no_decide_por_cmdline(foreign):
    f = foreign()
    ident = proc_identity(f.pid, "proc")
    assert ident["boot_id"]
    assert check_identity(f.pid, ident | {"boot_id": "otro-arranque"}) == "mismatch"
    assert check_identity(f.pid, ident | {"cmdline": "otra cosa"}) == "match"


@pytest.mark.skipif("proc" not in BACKENDS, reason="sin /proc")
def test_identidad_proc_con_parentesis_y_espacios_en_el_nombre(tmp_path):
    exe = tmp_path / "a) (b c"
    shutil.copy("/bin/sleep", exe)
    p = subprocess.Popen([str(exe), "30"])
    try:
        ident = wait_for(lambda: proc_identity(p.pid, "proc"))
        assert ident["start"].isdigit() and check_identity(p.pid, ident) == "match"
    finally:
        p.kill()
        p.wait()


# -- SC1–SC4: huérfano con pgid reutilizado por un ajeno -------------------------
def test_sc1_pgid_reutilizado_por_un_ajeno_no_recibe_ninguna_senal(q, tmp_path, foreign):
    stale = stale_identity(tmp_path)
    f = foreign()
    jid = seed_orphan(q, f.pid, identity=stale)
    assert_closed_dead_without_signal(q, jid, f, "mismatch")


@pytest.mark.parametrize("variant", ["start", "boot_id"])
def test_sc2_start_o_boot_id_distintos_no_se_senala(q, tmp_path, foreign, variant):
    f = foreign()
    ident = proc_identity(f.pid)
    if variant == "start":
        ident = ident | {"start": ident["start"] + "0"}
    elif DEFAULT == "proc":
        ident = ident | {"boot_id": "otro-arranque"}
    else:
        pytest.skip("boot_id sólo en el backend proc")
    jid = seed_orphan(q, f.pid, identity=ident)
    assert_closed_dead_without_signal(q, jid, f, "mismatch")


@pytest.mark.parametrize("ident", ["__omit__", "x", {}, {"backend": "proc", "start": 3}])
def test_sc3_sin_identidad_o_malformada_no_se_senala_y_se_avisa(q, foreign, capsys, ident):
    f = foreign()
    jid = seed_orphan(q, f.pid, identity=ident)
    assert_closed_dead_without_signal(q, jid, f, "unverifiable")
    err = capsys.readouterr().err
    assert "AVISO" in err and "no se señala" in err and jid in err


def test_sc4_monitor_ajeno_con_identidad_distinta_no_se_senala(q, foreign):
    f = foreign()
    dead = subprocess.Popen(["/bin/sleep", "0"], start_new_session=True)
    dead.wait()
    other = proc_identity(f.pid)
    jid = seed_orphan(q, dead.pid, identity=None, monitor=f.pid,
                      monitor_identity=other | {"start": other["start"] + "0"})  # fmt: skip
    assert Worker(q).run_once() is None
    time.sleep(0.5)
    assert not f.sigfile.exists() and alive(f.pid)
    assert result(q, jid, "failed")["orphan_check"] == "dead"


def test_sc4b_monitor_con_identidad_coincidente_si_se_para(q, foreign):
    f = foreign()
    dead = subprocess.Popen(["/bin/sleep", "0"], start_new_session=True)
    dead.wait()
    seed_orphan(q, dead.pid, identity=None, monitor=f.pid, monitor_identity=proc_identity(f.pid))
    Worker(q).run_once()
    wait_for(lambda: f.sigfile.exists() and "SIGTERM" in f.signals)  # lo señaló nuestro código


# -- SC6: extremo a extremo con exec dentro del trabajo ------------------------------
def test_sc6_worker_matado_trabajo_con_exec_se_recupera_y_se_mata(tmp_path):
    root = tmp_path / "q"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "eur_per_gpu_hour": 0.6, "daily_budget_eur": 4, "total_budget_eur": 1000, "minute_s": 0.1,
        "grace_s": 0.5, "poll_s": 0.02}))  # fmt: skip
    q = Queue(make_cfg(root))
    jid = q.submit({"command": ["sh", "-c", f"exec {sys.executable} {FAKE_JOB} --sleep 60"],
                    "max_gpu_minutes": 100})  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ_")}
    w = subprocess.Popen([sys.executable, "-m", "padel.gpuq", "worker", "--drain", "--root",
                          str(root)], env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)  # fmt: skip
    log = root / "running" / jid / "log.txt"
    wait_for(lambda: log.exists() and "ready" in log.read_text())
    pid = json.loads((root / "running" / jid / "proc.json").read_text())["pid"]
    w.kill()
    w.wait()
    assert alive(pid)
    assert Worker(q).run_once() is None
    wait_for(lambda: not alive(pid), timeout=2)
    res = result(q, jid, "failed")
    assert res["reason"] == "interrupted" and res["orphan_check"] == "match"
    rows = q.ledger.rows()
    assert len(rows) == 1 and rows[0]["source"] == "orphan_kill"


# -- SC7: worker muerto entre Popen y proc.json / release --------------------------
@pytest.mark.parametrize("mode", ["before_proc", "after_proc"])
def test_sc7_worker_muerto_en_el_arranque_no_deja_trabajo_ni_proceso(tmp_path, mode):
    root = tmp_path / "q"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "eur_per_gpu_hour": 0.6, "daily_budget_eur": 4, "total_budget_eur": 1000, "minute_s": 0.1,
        "grace_s": 0.5, "poll_s": 0.02}))  # fmt: skip
    q = Queue(make_cfg(root))
    rec, pidfile = tmp_path / "rec.jsonl", tmp_path / "pid"
    jid = q.submit(job("--record", str(rec), "--sleep", "30"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ_")}
    r = subprocess.run([sys.executable, CRASH, str(root), mode, str(pidfile)], env=env,
                       timeout=20, capture_output=True, check=False)  # fmt: skip
    assert r.returncode == -signal.SIGKILL, r.stderr
    pid = int(pidfile.read_text())
    assert state_of(q, jid) == "running"
    assert Worker(q).run_once() is None
    assert list((root / "running").iterdir()) == []
    wait_for(lambda: not alive(pid), timeout=2)
    assert state_of(q, jid) == "failed" and result(q, jid, "failed")["reason"] == "interrupted"
    time.sleep(0.3)
    assert not rec.exists()
    rows = q.ledger.rows()
    assert len(rows) <= 1
    assert all(float(x["gpu_minutes"]) * q.config.minute_s < 1 for x in rows)


# -- SC8: compuerta ----------------------------------------------------------------
def test_sc8_comando_inexistente_release_devuelve_el_error():
    g = spawn_gated(["/no/existe/nada"])
    msg = g.release()
    assert msg and "/no/existe/nada" in msg
    assert g.popen.wait(5) == 127


def test_compuerta_abort_no_ejecuta_el_comando(tmp_path):
    marca = tmp_path / "marca"
    g = spawn_gated([sys.executable, "-c", f"open({str(marca)!r}, 'w').close()"])
    g.abort()
    assert g.popen.wait(5) == 0
    assert not marca.exists()


def test_compuerta_release_ejecuta_con_mismo_pid_y_en_su_sesion(tmp_path):
    out = tmp_path / "out"
    g = spawn_gated([sys.executable, "-c",
                     f"import os;open({str(out)!r},'w').write(f'{{os.getpid()}} {{os.getpgrp()}}')"])
    pid = g.pid
    assert g.release() is None
    assert g.popen.wait(5) == 0
    assert out.read_text() == f"{pid} {pid}"
