"""T-239: `stop_group` no aborta con `EPERM` de `killpg` ni da por parado un grupo vivo.

Los trabajos son el simulado `tests/fakes/fake_gpu_job.py`. La inyección sustituye `os.killpg` por una función
que lanza `PermissionError(EPERM)` según el escenario y, si no, delega en el `os.killpg` real.
"""

import errno
import json
import os
import signal
import subprocess
import threading
import time

import pytest
from gpuq_helpers import alive, job, make_cfg, result, state_of, wait_for

import padel.gpuq.worker as worker_mod
from padel.gpuq import Queue, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.procid import proc_identity

REAL_KILLPG = os.killpg


@pytest.fixture(autouse=True)
def no_nvidia_smi(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
              "GPUQ_TOTAL_BUDGET_EUR"):
        monkeypatch.delenv(k, raising=False)


def eperm() -> PermissionError:
    return PermissionError(errno.EPERM, "Operation not permitted")


def inject_killpg(monkeypatch, *, fail_first_term=False, fail_all_signals=False, fail_always=False,
                  kill_esrch=False, einval=False):  # fmt: skip
    """Sustituye `os.killpg`; devuelve la lista de `(pgid, sig)` intentados."""
    calls: list[tuple[int, int]] = []
    state = {"term_failed": False}

    def fake(pgid, sig):
        calls.append((pgid, sig))
        if einval and sig != 0:
            raise OSError(errno.EINVAL, "Invalid argument")
        if kill_esrch:  # TERM y sondeo dan EPERM; el KILL ve que el grupo ya no existe
            if sig == signal.SIGKILL:
                raise ProcessLookupError(errno.ESRCH, "No such process")
            raise eperm()
        if fail_always:
            raise eperm()
        if fail_all_signals and sig != 0:
            raise eperm()
        if fail_first_term and sig == signal.SIGTERM and not state["term_failed"]:
            state["term_failed"] = True
            raise eperm()
        return REAL_KILLPG(pgid, sig)

    monkeypatch.setattr(os, "killpg", fake)
    return calls


def drain_cli(root, monkeypatch, **cfg):
    base = {"eur_per_gpu_hour": 0.6, "daily_budget_eur": 4, "total_budget_eur": 1000, "minute_s": 0.1,
            "grace_s": 0.5, "poll_s": 0.02}
    base.update(cfg)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(base))
    monkeypatch.chdir(root.parent)
    return gpuq_cli.main(["worker", "--drain", "--root", str(root)])


def leader_pid(q, jid, state="failed"):
    return json.loads((q.root / state / jid / "proc.json").read_text())["pid"]


def test_sc2_eperm_en_el_primer_term_el_trabajo_termina_en_failed_budget(tmp_path, monkeypatch):
    root = tmp_path / "q"
    root.mkdir()
    q = Queue(make_cfg(root))
    jid = q.submit(job("--sleep", "30", minutes=2, retries=0))
    inject_killpg(monkeypatch, fail_first_term=True)
    rc = drain_cli(root, monkeypatch)
    assert rc == 0
    assert state_of(q, jid) == "failed"
    res = result(q, jid, "failed")
    assert res["reason"] == "budget" and res["signal"] == "SIGKILL"
    c = q.config
    assert 2 <= res["gpu_minutes"] <= 2 + (c.poll_s + c.grace_s + 0.5) / c.minute_s
    rows = q.ledger.rows()
    assert len(rows) == 1 and rows[0]["job_id"] == jid and float(rows[0]["eur"]) == res["eur"]
    assert [p for p in (root / "running").iterdir() if not p.name.startswith(".")] == []
    assert not alive(leader_pid(q, jid))


def test_sc3_eperm_con_el_lider_zombi_no_aborta_y_se_cobra_hasta_que_muere(tmp_path, monkeypatch):
    root = tmp_path / "q"
    root.mkdir()
    # El tope (2 min x 0,1 s = 0,2 s) vence con el trabajo vivo (1,0 s): >= 0,8 s de margen ante máquina cargada.
    q = Queue(make_cfg(root, grace_s=20))
    jid = q.submit(job("--sleep", "1.0", minutes=2, retries=0))
    inject_killpg(monkeypatch, fail_all_signals=True)  # killpg(pgid, 0) real: el bucle ve el grupo vacío
    rc = drain_cli(root, monkeypatch, grace_s=20)
    assert rc == 0
    res = result(q, jid, "failed")
    assert res["reason"] == "budget"
    assert res["gpu_minutes"] >= 10  # vivió >= 1,0 s: se cobra hasta que el grupo muere de verdad
    assert res["gpu_minutes"] < (0.2 + 20 + 2.0) / 0.1  # volvió al ver el grupo vacío, no al agotar la gracia
    assert len(q.ledger.rows()) == 1
    assert not alive(leader_pid(q, jid))


def test_sc4_grupo_que_no_se_puede_senalar_no_se_da_por_parado(monkeypatch):
    calls = inject_killpg(monkeypatch, fail_always=True)
    monkeypatch.setattr(worker_mod, "KILL_WAIT_S", 0.05, raising=False)
    assert worker_mod.stop_group(999999, None, 0.05) is False
    sigs = [s for _, s in calls if s != 0]
    assert signal.SIGTERM in sigs and signal.SIGKILL in sigs
    assert sigs.index(signal.SIGTERM) < sigs.index(signal.SIGKILL)


def test_sc5_aviso_si_el_grupo_sigue_vivo(tmp_path, monkeypatch):
    q = Queue(make_cfg(tmp_path / "q"))
    jid = q.submit(job("--sleep", "30", minutes=2, retries=0))
    real = worker_mod.stop_group

    def wrapper(pgid, proc, grace_s):
        real(pgid, proc, grace_s)
        return False

    monkeypatch.setattr(worker_mod, "stop_group", wrapper)
    assert Worker(q).run_once() == jid
    res = result(q, jid, "failed")
    assert res["reason"] == "budget"
    assert any("sigue vivo" in ln for ln in res["log_tail"])
    assert len(q.ledger.rows()) == 1


def test_sc6_huerfano_con_eperm_en_el_term_se_mata_y_se_cobra(tmp_path, monkeypatch):
    q = Queue(make_cfg(tmp_path / "q"))
    jid = q.submit(job("--epochs", "2"))
    run = q.root / "running" / jid
    os.rename(q.root / "pending" / jid, run)
    orphan = subprocess.Popen(["/bin/sleep", "60"], start_new_session=True)
    threading.Thread(target=orphan.wait, daemon=True).start()  # cosecha al zombi
    now = time.time()
    (run / "proc.json").write_text(json.dumps({"pid": orphan.pid, "pgid": orphan.pid,
                                               "identity": proc_identity(orphan.pid),
                                               "monitor_pid": None, "started_at": now - 3,
                                               "eur_per_gpu_hour": 0.6}))  # fmt: skip
    (run / "heartbeat").touch()
    inject_killpg(monkeypatch, fail_first_term=True)
    assert Worker(q).run_once() is None
    wait_for(lambda: orphan.poll() is not None, timeout=2 + q.config.grace_s + 1)
    res = result(q, jid, "failed")
    assert res["reason"] == "interrupted" and res["orphan_check"] == "match"
    rows = q.ledger.rows()
    assert len(rows) == 1 and rows[0]["source"] == "orphan_kill"


def test_otro_oserror_en_killpg_sigue_subiendo(monkeypatch):
    inject_killpg(monkeypatch, einval=True)
    with pytest.raises(OSError) as exc:
        worker_mod.stop_group(999999, None, 0.05)
    assert exc.value.errno == errno.EINVAL and not isinstance(exc.value, PermissionError)


def test_esrch_en_sigkill_se_da_por_parado(monkeypatch):
    calls = inject_killpg(monkeypatch, kill_esrch=True)
    monkeypatch.setattr(worker_mod, "KILL_WAIT_S", 0.05, raising=False)
    assert worker_mod.stop_group(999999, None, 0.05) is True
    sigs = [s for _, s in calls if s != 0]
    assert sigs == [signal.SIGTERM, signal.SIGKILL]


def test_huerfano_que_no_se_puede_parar_avisa_y_no_aborta(tmp_path, monkeypatch, capsys):
    q = Queue(make_cfg(tmp_path / "q", grace_s=0.1))
    jid = q.submit(job("--epochs", "2"))
    run = q.root / "running" / jid
    os.rename(q.root / "pending" / jid, run)
    orphan = subprocess.Popen(["/bin/sleep", "60"], start_new_session=True)
    threading.Thread(target=orphan.wait, daemon=True).start()
    try:
        (run / "proc.json").write_text(json.dumps({"pid": orphan.pid, "pgid": orphan.pid,
                                                   "identity": proc_identity(orphan.pid),
                                                   "monitor_pid": None, "started_at": time.time() - 3,
                                                   "eur_per_gpu_hour": 0.6}))  # fmt: skip
        (run / "heartbeat").touch()
        inject_killpg(monkeypatch, fail_all_signals=True)  # ninguna señal llega: el grupo sigue vivo
        monkeypatch.setattr(worker_mod, "KILL_WAIT_S", 0.05, raising=False)
        assert Worker(q).run_once() is None
        err = capsys.readouterr().err
        assert f"{jid}: el grupo {orphan.pid} sigue vivo tras SIGKILL" in err
        assert orphan.poll() is None
        res = result(q, jid, "failed")
        assert res["reason"] == "interrupted" and res["orphan_check"] == "match"
    finally:
        REAL_KILLPG(orphan.pid, signal.SIGKILL)
