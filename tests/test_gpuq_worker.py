"""T-161: escenarios SC1–SC3, SC5–SC10, SC12–SC14 con procesos reales (trabajos simulados)."""

import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from gpuq_helpers import (
    FAKE_SMI,
    alive,
    job,
    lanzamiento_lento,
    make_cfg,
    reloj_adelantado,
    result,
    state_of,
    wait_for,
)

from padel.gpuq import Queue, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.ledger import Ledger, make_row
from padel.gpuq.procid import proc_identity


@pytest.fixture(autouse=True)
def no_nvidia_smi(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    for k in ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
              "GPUQ_TOTAL_BUDGET_EUR"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def q(tmp_path):
    return Queue(make_cfg(tmp_path / "q"))


def in_thread(fn):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


def run_job(q, spec) -> str:
    jid = q.submit(spec)
    assert Worker(q).run_once() == jid
    return jid


def subproc_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ_")}
    env.update(extra or {})
    return env


def worker_cli(root, env=None, *args):
    return subprocess.Popen([sys.executable, "-m", "padel.gpuq", "worker", "--drain",
                             "--root", str(root), *args], env=subproc_env(env),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # fmt: skip


# -- SC1 ---------------------------------------------------------------------
def test_sc1_un_trabajo_a_la_vez_y_orden_de_prioridad(tmp_path):
    root = tmp_path / "q"
    q = Queue(make_cfg(root))
    rec = tmp_path / "intervals.jsonl"
    ids = {p: q.submit(job("--sleep", "0.4", "--record", str(rec), minutes=1, priority=p))
           for p in (1, 5, 3)}  # fmt: skip
    (root / "config.json").write_text(json.dumps({"poll_s": 0.05, "grace_s": 0.5}))
    env = {"GPUQ_EUR_PER_GPU_HOUR": "0.6", "GPUQ_DAILY_BUDGET_EUR": "4",
           "GPUQ_TOTAL_BUDGET_EUR": "1000"}
    t0 = time.monotonic()
    ws = [worker_cli(root, env), worker_cli(root, env)]
    for w in ws:
        _, err = w.communicate(timeout=30)
        assert w.returncode == 0, err
    assert time.monotonic() - t0 < 10
    rows = sorted((json.loads(ln) for ln in rec.read_text().splitlines()), key=lambda r: r["start"])
    assert len(rows) == 3
    for a, b in itertools.pairwise(rows):
        assert a["end"] <= b["start"], "dos trabajos solapados"
    assert [r["id"] for r in rows] == [ids[5], ids[3], ids[1]]
    assert sorted(p.name for p in (root / "done").iterdir()) == sorted(ids.values())
    assert list((root / "running").iterdir()) == []
    assert all(result(q, i, "done")["reason"] == "ok" for i in ids.values())


# -- SC2 / SC3 ---------------------------------------------------------------
def start_running(q, spec, ready_text="ready"):
    jid = q.submit(spec)
    t = in_thread(lambda: Worker(q).run_once())
    log = q.root / "running" / jid / "log.txt"
    wait_for(lambda: log.exists() and ready_text in log.read_text())
    return jid, t


def test_sc2_cancelar_mata_lider_e_hijo(q, tmp_path):
    pidfile = tmp_path / "pids"
    jid, t = start_running(q, job("--spawn-child", str(pidfile), "--sleep", "60"))
    wait_for(pidfile.exists)
    wait_for(lambda: len(pidfile.read_text().split()) == 2)
    leader, child = map(int, pidfile.read_text().split())
    assert alive(leader) and alive(child)
    assert q.cancel(jid) == "cancelling"
    t.join(10)
    assert not t.is_alive()
    res = result(q, jid, "cancelled")
    assert res["reason"] == "cancelled" and (q.root / "cancelled" / jid / "log.txt").exists()
    wait_for(lambda: not alive(leader) and not alive(child), timeout=2)


def test_sc3_ignora_sigterm_muere_por_sigkill_tras_la_gracia(q):
    jid, t = start_running(q, job("--ignore-term", "--sleep", "60"))
    leader = json.loads((q.root / "running" / jid / "proc.json").read_text())["pid"]
    t0 = time.monotonic()
    q.cancel(jid)
    t.join(10)
    dt = time.monotonic() - t0
    res = result(q, jid, "cancelled")
    assert res["signal"] == "SIGKILL" and res["exit_code"] is None
    assert 0.5 <= dt < 1.5, dt
    assert not alive(leader)


# -- SC5 ---------------------------------------------------------------------
# SC5 prueba la reanudación, no la duración del trabajo (T-278): el tope (`minutes x minute_s` = 30 s) lleva margen
# sobre lo que acota (lanzamiento incluido; invariante «Topes de reloj real con margen»). Con 100 (tope 10 s, ~7×
# lo medido con 4 procesos al 100 %) el test podía fallar bajo carga.
SC5_ARGS = ("--epochs", "8", "--epoch-s", "0.15")
SC5_MINUTES = 300  # 922abba: 100  (tope = minutes x minute_s = 30 s)


def test_sc5_resiste_un_lanzamiento_lento(q, monkeypatch):
    # Reproducción determinista (T-278): cada lanzamiento adelanta 10 s el reloj del worker, sin esperar.
    reloj_adelantado(monkeypatch, lag_s=10.0)
    ref = run_job(q, job(*SC5_ARGS, minutes=SC5_MINUTES))
    assert state_of(q, ref) == "done", result(q, ref, state_of(q, ref))


def test_sc5_reanudar_continua_en_k_mas_1_con_el_mismo_resultado(q):
    args = SC5_ARGS
    ref = run_job(q, job(*args, minutes=SC5_MINUTES))
    expected = json.loads((q.config.runs / ref / "out" / "metrics.json").read_text())
    assert expected["epochs"] == 8

    jid = q.submit(job(*args, minutes=SC5_MINUTES))
    t = in_thread(lambda: Worker(q).run_once())
    wait_for(lambda: (q.config.runs / jid / "ckpt" / "epoch-3.json").exists())
    q.cancel(jid)
    t.join(10)
    assert state_of(q, jid) == "cancelled"
    last_k = max(int(p.stem.split("-")[1]) for p in (q.config.runs / jid / "ckpt").glob("epoch-*"))
    assert 3 <= last_k < 8

    new = q.resume(jid)
    assert q.read_job(new)["resume_from"] == jid
    assert Worker(q).run_once() == new
    log = (q.root / "done" / new / "log.txt").read_text().splitlines()
    epochs = [int(ln.split()[1]) for ln in log if ln.startswith("epoch ")]
    assert epochs[0] == last_k + 1 and epochs[-1] == 8
    got = json.loads((q.config.runs / new / "out" / "metrics.json").read_text())
    assert got == expected


# -- SC6 ---------------------------------------------------------------------
def test_sc6_supera_max_gpu_minutes_falla_por_budget(q):
    jid = run_job(q, job("--sleep", "30", minutes=2))
    res = result(q, jid, "failed")
    q_cfg = q.config
    assert res["reason"] == "budget"
    assert 2 <= res["gpu_minutes"] <= 2 + (q_cfg.poll_s + q_cfg.grace_s + 0.5) / q_cfg.minute_s
    assert res["eur"] == round(res["gpu_minutes"] / 60 * 0.6, 6)
    leader = json.loads((q.root / "failed" / jid / "proc.json").read_text())["pid"]
    assert not alive(leader)


# -- SC7 ---------------------------------------------------------------------
def seed(q, eur, started, jid="old"):
    q.ledger.append(make_row(jid, started, started + 1, 1.0, 0.6, "done", "monotonic", eur))


def drain_cli(root, monkeypatch, capsys):
    monkeypatch.chdir(root.parent)
    rc = gpuq_cli.main(["worker", "--drain", "--root", str(root)])
    return rc, capsys.readouterr()


def cfg_file(root, **kw):
    base = {"eur_per_gpu_hour": 0.6, "daily_budget_eur": 4, "total_budget_eur": 1000,
            "minute_s": 0.1, "grace_s": 0.5,
            "poll_s": 0.02}  # fmt: skip
    base.update(kw)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(base))


def test_sc7a_presupuesto_diario_agotado_deja_pendiente_con_motivo(tmp_path, monkeypatch, capsys):
    root = tmp_path / "q"
    cfg_file(root)
    q = Queue(make_cfg(root))
    seed(q, 3.99, time.time())
    jid = q.submit(job("--sleep", "0.1", minutes=2))
    rc, out = drain_cli(root, monkeypatch, capsys)
    assert rc == 0 and "presupuesto" in out.out
    assert state_of(q, jid) == "pending"
    blocked = json.loads((root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "daily_budget" and blocked["spent_eur"] == pytest.approx(3.99)
    assert blocked["budget_eur"] == 4
    assert [s.reason for s in q.status()] == ["daily_budget"]
    assert len(Ledger(root / "ledger.csv").rows()) == 1


# SC7b prueba la ventana del día del ledger, no la duración del trabajo (T-232): el trabajo sale al arrancar y el
# tope (`minutes x minute_s` = 10 s) lleva margen sobre lo que acota (lanzamiento incluido; invariante «Topes de
# reloj real con margen»). Con `--sleep 0.1` y `minutes=2` (tope 0,2 s) el test fallaba al azar bajo carga.
SC7B_ARGS: tuple[str, ...] = ()  # 7994af8: ("--sleep", "0.1")
SC7B_MINUTES = 100  # 7994af8: 2  (tope = minutes x minute_s = 10 s)


def sc7b(tmp_path, monkeypatch, capsys, *, seeded_at, args=SC7B_ARGS, minutes=SC7B_MINUTES):
    """Escenario SC7b: 3,99 EUR sembrados en `seeded_at`, un trabajo, drenado por la CLI. Devuelve (rc, q, jid)."""
    root = tmp_path / "q"
    cfg_file(root)
    q = Queue(make_cfg(root))
    seed(q, 3.99, seeded_at)
    jid = q.submit(job(*args, minutes=minutes, retries=0))
    rc, _ = drain_cli(root, monkeypatch, capsys)
    return rc, q, jid


def test_sc7b_filas_de_ayer_no_cuentan(tmp_path, monkeypatch, capsys):
    rc, q, jid = sc7b(tmp_path, monkeypatch, capsys, seeded_at=time.time() - 2 * 86400)
    assert rc == 0 and state_of(q, jid) == "done"


def test_sc7b_resiste_un_lanzamiento_lento(tmp_path, monkeypatch, capsys):
    # Reproducción determinista (T-232): `spawn_gated` tarda >= 0,3 s (cota inferior, no depende de la carga).
    lanzamiento_lento(monkeypatch, lag_s=0.3)
    rc, q, jid = sc7b(tmp_path, monkeypatch, capsys, seeded_at=time.time() - 2 * 86400)
    assert rc == 0 and state_of(q, jid) == "done", result(q, jid, state_of(q, jid))


def test_sc7b_control_fila_de_hoy_bloquea(tmp_path, monkeypatch, capsys):
    # Discriminación: con la misma especificación, la fila de 3,99 EUR de hoy sí cuenta y bloquea el trabajo.
    rc, q, jid = sc7b(tmp_path, monkeypatch, capsys, seeded_at=time.time())
    assert rc == 0 and state_of(q, jid) == "pending"
    blocked = json.loads((q.root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "daily_budget" and blocked["spent_eur"] == pytest.approx(3.99)


def test_sc7c_limite_semanal_con_reloj_inyectado(tmp_path):
    from datetime import UTC, datetime
    wed = datetime(2026, 12, 2, 12, tzinfo=UTC).timestamp()
    q = Queue(make_cfg(tmp_path / "q", weekly_budget_eur=10.0), now=lambda: wed)
    seed(q, 5.0, wed - 2 * 86400, "l")  # lunes 30/11
    seed(q, 4.99, wed - 86400, "m")  # martes 1/12 (misma semana ISO)
    jid = q.submit(job(minutes=2))
    assert Worker(q).run_once() is None
    assert json.loads((q.root / "pending" / jid / "blocked.json").read_text())["reason"] == (
        "weekly_budget")  # fmt: skip


# -- SC8 ---------------------------------------------------------------------
def test_sc8_el_ledger_suma_exactamente_el_gasto(q):
    a = run_job(q, job("--sleep", "0.2", retries=0))
    b = run_job(q, job("--exit", "3", retries=0))
    ra, rb = result(q, a, "done"), result(q, b, "failed")
    rows = q.ledger.rows()
    assert [r["job_id"] for r in rows] == [a, b]
    assert sum(float(r["gpu_minutes"]) for r in rows) == ra["gpu_minutes"] + rb["gpu_minutes"]
    assert sum(float(r["eur"]) for r in rows) == pytest.approx(ra["eur"] + rb["eur"], abs=1e-12)
    assert {float(r["eur_per_gpu_hour"]) for r in rows} == {0.6}
    assert [float(r["eur"]) for r in rows] == [ra["eur"], rb["eur"]]
    assert ra["eur"] == round(ra["gpu_minutes"] / 60 * 0.6, 6)


# -- SC9 ---------------------------------------------------------------------
def test_sc9_errores_log_tail_y_un_solo_reintento(q):
    a = run_job(q, job("--lines", "500", "--exit", "3", retries=1))
    ra = result(q, a, "failed")
    assert ra["exit_code"] == 3 and ra["reason"] == "exit_code"
    assert ra["log_tail"] == [f"line {i}" for i in range(301, 501)]
    assert ra["retry_job"] and q.read_job(ra["retry_job"])["retry_of"] == a
    assert Worker(q).run_once() == ra["retry_job"]
    rr = result(q, ra["retry_job"], "failed")
    assert rr["reason"] == "exit_code" and rr["retry_job"] is None and rr["attempt"] == 2
    assert Worker(q).run_once() is None  # ningún tercer intento
    assert len(q.status()) == 2


def test_sc9_oom_se_clasifica_y_no_se_reintenta(q):
    jid = run_job(q, job("--oom", retries=1))
    res = result(q, jid, "failed")
    assert res["reason"] == "oom" and res["suggestion"] and res["retry_job"] is None
    assert Worker(q).run_once() is None


def test_comando_inexistente_es_spawn_error_sin_reintento_ni_ledger(q):
    jid = run_job(q, {"command": ["/no/existe/nada"], "max_gpu_minutes": 1})
    assert result(q, jid, "failed")["reason"] == "spawn_error"
    assert q.ledger.rows() == [] and Worker(q).run_once() is None


# -- SC10 --------------------------------------------------------------------
# SC10 prueba la monitorización de GPU, no la duración del trabajo (T-278): el tope (`minutes x minute_s` = 60 s)
# lleva margen sobre lo que acota (lanzamiento incluido; invariante «Topes de reloj real con margen»). Con 100 (tope
# 10 s, ~4× lo medido con 4 procesos al 100 %) el test podía fallar bajo carga. 60 s no caben en el presupuesto
# por defecto de `make_cfg` (4 EUR a 0,6 EUR/h), así que la cola propia lleva 10 EUR; SC10 no asevera presupuesto.
SC10_MINUTES = 600  # 922abba: 100  (tope = minutes x minute_s = 60 s)


def sc10_cola(tmp_path) -> Queue:
    return Queue(make_cfg(tmp_path / "q10", daily_budget_eur=10.0))


def sc10_trabajos(q, tmp_path, monkeypatch, minutes=SC10_MINUTES) -> tuple[str, str]:
    """Escenario SC10: un trabajo sin nvidia-smi en el PATH y otro con el falso. Devuelve sus ids."""
    first = run_job(q, job("--sleep", "0.2", minutes=minutes))  # sin nvidia-smi en PATH
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "nvidia-smi"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_SMI}" "$@"\n')
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    return first, run_job(q, job("--sleep", "2.5", minutes=minutes))


def test_sc10_resiste_un_lanzamiento_lento(tmp_path, monkeypatch):
    # Reproducción determinista (T-278): cada lanzamiento adelanta 10 s el reloj del worker, sin esperar.
    reloj_adelantado(monkeypatch, lag_s=10.0)
    q = sc10_cola(tmp_path)
    for jid in sc10_trabajos(q, tmp_path, monkeypatch):
        assert state_of(q, jid) == "done", result(q, jid, state_of(q, jid))


def test_sc10_monitorizacion_con_y_sin_nvidia_smi(tmp_path, monkeypatch):
    q = sc10_cola(tmp_path)
    first, jid = sc10_trabajos(q, tmp_path, monkeypatch)
    res = result(q, first, "done")
    assert res["gpu_monitor"] == "unavailable"
    assert "AVISO: nvidia-smi no disponible" in (q.root / "done" / first / "log.txt").read_text()

    res = result(q, jid, "done")
    assert res["gpu_monitor"] == "ok"
    dur = res["gpu_minutes"] * q.config.minute_s
    rows = (q.root / "done" / jid / "gpu.csv").read_text().splitlines()
    assert rows[0].startswith("timestamp,index")
    assert len(rows) - 1 >= int(dur) >= 2
    mon = json.loads((q.root / "done" / jid / "proc.json").read_text())["monitor_pid"]
    wait_for(lambda: not alive(mon), timeout=2)


# -- SC12 --------------------------------------------------------------------
def test_sc12a_huerfano_vivo_se_mata_y_se_cobra_hasta_el_kill(q):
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
    os.utime(run / "heartbeat", (now - 1, now - 1))
    assert Worker(q).run_once() is None
    wait_for(lambda: orphan.poll() is not None, timeout=2)
    res = result(q, jid, "failed")
    assert res["reason"] == "interrupted" and res["orphan_check"] == "match"
    rows = q.ledger.rows()
    assert len(rows) == 1 and rows[0]["source"] == "orphan_kill"
    secs = float(rows[0]["gpu_minutes"]) * q.config.minute_s
    assert 2.9 <= secs <= 3 + q.config.grace_s + 0.5
    assert float(rows[0]["eur"]) == round(float(rows[0]["gpu_minutes"]) / 60 * 0.6, 6)
    assert q.resume(jid)  # reanudable


def test_sc12b_huerfano_con_grupo_muerto_se_cobra_hasta_la_ultima_senal_de_vida(q):
    jid = q.submit(job())
    run = q.root / "running" / jid
    os.rename(q.root / "pending" / jid, run)
    now = time.time()
    dead = subprocess.Popen(["/bin/sleep", "0"], start_new_session=True)
    dead.wait()  # grupo ya inexistente
    (run / "proc.json").write_text(json.dumps({"pid": dead.pid, "pgid": dead.pid,
                                               "monitor_pid": None, "started_at": now - 6,
                                               "eur_per_gpu_hour": 0.6}))  # fmt: skip
    (run / "heartbeat").touch()
    os.utime(run / "heartbeat", (now - 5, now - 5))
    (run / "log.txt").write_text("salida\n")
    os.utime(run / "log.txt", (now - 2, now - 2))
    assert Worker(q).run_once() is None
    assert result(q, jid, "failed")["reason"] == "interrupted"
    rows = q.ledger.rows()
    assert len(rows) == 1 and rows[0]["source"] == "heartbeat"
    assert float(rows[0]["gpu_minutes"]) * q.config.minute_s == pytest.approx(4.0, abs=0.1)


# -- SC13 --------------------------------------------------------------------
BAD = ["0", "-1", '"abc"', '""', "NaN", "Infinity", "true"]


@pytest.mark.parametrize("raw", BAD)
@pytest.mark.parametrize("key", ["eur_per_gpu_hour", "daily_budget_eur"])
def test_sc13_valor_invalido_no_ejecuta_nada_y_sale_con_2(tmp_path, monkeypatch, capsys, key, raw):
    root = tmp_path / "q"
    cfg_file(root)
    cfg = json.loads((root / "config.json").read_text())
    cfg.pop(key)
    body = json.dumps(cfg)[:-1] + f', "{key}": {raw}}}'
    (root / "config.json").write_text(body)
    q = Queue(make_cfg(root))
    rec = tmp_path / "intervals.jsonl"
    jid = q.submit(job("--record", str(rec)))
    rc, out = drain_cli(root, monkeypatch, capsys)
    assert rc == 2 and "ERROR" in out.err
    blocked = json.loads((root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "budget_not_configured" and key in blocked["invalid"]
    assert not rec.exists() and not (root / "ledger.csv").exists()


@pytest.mark.parametrize("drop", ["eur_per_gpu_hour", "daily_budget_eur"])
def test_sc13_falta_la_clave_sale_con_2_en_subproceso(tmp_path, drop):
    root = tmp_path / "q"
    cfg_file(root)
    cfg = json.loads((root / "config.json").read_text())
    cfg.pop(drop)
    (root / "config.json").write_text(json.dumps(cfg))
    q = Queue(make_cfg(root))
    rec = tmp_path / "intervals.jsonl"
    jid = q.submit(job("--record", str(rec)))
    w = worker_cli(root)
    _, err = w.communicate(timeout=20)
    assert w.returncode == 2 and drop in err
    assert json.loads((root / "pending" / jid / "blocked.json").read_text())["missing"] == [drop]
    assert not rec.exists()


def test_sc13_presupuesto_por_entorno_sin_fichero_funciona(tmp_path):
    root = tmp_path / "q"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"poll_s": 0.02}))
    q = Queue(make_cfg(root))
    jid = q.submit(job("--sleep", "0.1", minutes=1))
    w = worker_cli(root, {"GPUQ_EUR_PER_GPU_HOUR": "0.6", "GPUQ_DAILY_BUDGET_EUR": "4",
                          "GPUQ_TOTAL_BUDGET_EUR": "1000"})
    _, err = w.communicate(timeout=20)
    assert w.returncode == 0, err
    assert state_of(q, jid) == "done"
    # el trabajo no ve el presupuesto del worker
    assert "GPUQ_DAILY_BUDGET_EUR" not in json.dumps(result(q, jid, "done")["log_tail"])


# El test prueba el entorno del trabajo, no su duración (T-278): el tope (`minutes x minute_s` = 10 s) lleva margen
# sobre lo que acota (lanzamiento incluido; invariante «Topes de reloj real con margen»). Con `max_gpu_minutes: 1`
# (tope 0,1 s) el test fallaba al azar bajo carga.
NO_HEREDA_MINUTES = 100  # 922abba: 1  (tope = minutes x minute_s = 10 s)


def no_hereda(q, monkeypatch, minutes=NO_HEREDA_MINUTES) -> str:
    """Escenario: `GPUQ_DAILY_BUDGET_EUR` en el entorno del worker y un trabajo que imprime sus `GPUQ_*`."""
    monkeypatch.setenv("GPUQ_DAILY_BUDGET_EUR", "4")
    return run_job(q, {"command": [sys.executable, "-c",
                                   ("import os;print(sorted(k for k in os.environ if "
                                    "k.startswith('GPUQ_')))")], "max_gpu_minutes": minutes})  # fmt: skip


def test_el_trabajo_no_hereda_tarifa_ni_presupuesto(q, monkeypatch):
    jid = no_hereda(q, monkeypatch)
    tail = result(q, jid, "done")["log_tail"][-1]
    assert "GPUQ_DAILY_BUDGET_EUR" not in tail and "GPUQ_JOB_ID" in tail


def test_el_trabajo_no_hereda_resiste_un_lanzamiento_lento(q, monkeypatch):
    # Reproducción determinista (T-278): `spawn_gated` tarda >= 0,3 s (cota inferior, no depende de la carga).
    lanzamiento_lento(monkeypatch, lag_s=0.3)
    jid = no_hereda(q, monkeypatch)
    assert state_of(q, jid) == "done", result(q, jid, state_of(q, jid))
    tail = result(q, jid, "done")["log_tail"][-1]
    assert "GPUQ_DAILY_BUDGET_EUR" not in tail and "GPUQ_JOB_ID" in tail


# -- SC14 --------------------------------------------------------------------
# SC14 prueba la admisión por coste máximo, no la duración de `b` (T-238): `b` sale al arrancar y su tope
# (`minutes x minute_s` = 10 s) lleva margen sobre lo que acota (lanzamiento incluido; invariante «Topes de reloj
# real con margen»). Con `--sleep 0.1` y `minutes=3` (tope 0,3 s) el test fallaba al azar bajo carga. Un tope de 10 s
# no cabe en 0,05 € a 0,6 €/h, así que se baja la tarifa (0,025 €/h) y se conserva el presupuesto y sus aserciones.
SC14_EUR_PER_GPU_HOUR = 0.025  # 5cb8d8d: 0.6 (valor por defecto de make_cfg)
SC14_A_MINUTES = 200  # 5cb8d8d: 10
SC14_B_ARGS: tuple[str, ...] = ()  # 5cb8d8d: ("--sleep", "0.1")
SC14_B_MINUTES = 100  # 5cb8d8d: 3  (tope = minutes x minute_s = 10 s)


def sc14(tmp_path, *, budget=0.05, submit_a=True) -> tuple[Queue, str | None, str]:
    """Escenario SC14: cola con presupuesto `budget`, `a` (prioridad 5) y `b` (prioridad 1), drenada en proceso."""
    q = Queue(make_cfg(tmp_path / "q", daily_budget_eur=budget, grace_s=0.05,
                       eur_per_gpu_hour=SC14_EUR_PER_GPU_HOUR))  # fmt: skip
    a = q.submit(job(minutes=SC14_A_MINUTES, priority=5)) if submit_a else None  # reserva > 0.05 €
    b = q.submit(job(*SC14_B_ARGS, minutes=SC14_B_MINUTES, priority=1))  # reserva 0.041958 € <= 0.05
    Worker(q).run(drain=True)
    return q, a, b


def test_sc14_admision_por_coste_maximo(tmp_path):
    q, a, b = sc14(tmp_path)
    assert state_of(q, a) == "pending" and state_of(q, b) == "done"
    reason = json.loads((q.root / "pending" / a / "blocked.json").read_text())["reason"]
    assert reason == "exceeds_daily_budget"
    assert sum(float(r["eur"]) for r in q.ledger.rows()) <= 0.05


def test_sc14_resiste_un_lanzamiento_lento(tmp_path, monkeypatch):
    # Reproducción determinista (T-238): `spawn_gated` tarda >= 0,3 s (cota inferior, no depende de la carga).
    lanzamiento_lento(monkeypatch, lag_s=0.3)
    q, a, b = sc14(tmp_path)
    assert state_of(q, b) == "done", result(q, b, state_of(q, b))
    assert state_of(q, a) == "pending"


def test_sc14_control_b_por_encima_del_presupuesto(tmp_path):
    # Discriminación: el tope grande de `b` entra en la admisión; con 0,04 € no cabe (reserva 0,041958 €).
    q, _, b = sc14(tmp_path, budget=0.04, submit_a=False)
    assert state_of(q, b) == "pending"
    blocked = json.loads((q.root / "pending" / b / "blocked.json").read_text())
    assert blocked["reason"] == "exceeds_daily_budget"
    assert blocked["max_eur"] == pytest.approx(0.041958, abs=1e-6)
    assert q.ledger.rows() == []


def test_sc14_variante_con_gasto_previo(tmp_path):
    q = Queue(make_cfg(tmp_path / "q", daily_budget_eur=0.05, grace_s=0.05))
    seed(q, 0.03, time.time())
    rec = tmp_path / "rec.jsonl"
    b = q.submit(job("--record", str(rec), minutes=3))
    Worker(q).run(drain=True)
    assert state_of(q, b) == "pending" and not rec.exists()
    assert json.loads((q.root / "pending" / b / "blocked.json").read_text())["reason"] == (
        "daily_budget")  # fmt: skip


# -- parada por señal del worker ---------------------------------------------
def test_sigterm_al_worker_cierra_el_trabajo_como_interrupted(tmp_path):
    root = tmp_path / "q"
    cfg_file(root, minute_s=60)
    q = Queue(make_cfg(root, minute_s=60))
    jid = q.submit(job("--sleep", "60", minutes=5))
    w = worker_cli(root, {"PATH": os.environ["PATH"]})
    log = root / "running" / jid / "log.txt"
    wait_for(lambda: log.exists() and "ready" in log.read_text())
    w.send_signal(signal.SIGTERM)
    w.communicate(timeout=20)
    res = result(q, jid, "failed")
    assert res["reason"] == "interrupted"
    assert len(q.ledger.rows()) == 1
    assert not alive(json.loads((root / "failed" / jid / "proc.json").read_text())["pid"])


def test_gpu_lock_es_un_fichero_por_cola(q):
    Worker(q).run_once()
    assert Path(q.root / "gpu.lock").exists()


@pytest.mark.parametrize("contenido", [None, "esto no es json"])
def test_submit_con_fichero_inexistente_o_no_json_sale_con_1_sin_traceback(
    tmp_path, capsys, contenido
):
    root = tmp_path / "queue"
    cfg_file(root)
    job_file = tmp_path / "job.json"
    if contenido is not None:
        job_file.write_text(contenido)
    rc = gpuq_cli.main(["submit", str(job_file), "--root", str(root)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "gpuq: ERROR" in err and "Traceback" not in err
