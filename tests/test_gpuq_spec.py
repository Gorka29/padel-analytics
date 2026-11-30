"""T-161: validación, configuración, ledger, admisión, cola y `top` (sin procesos, rápidos)."""

import json
import math
import os
import time
from datetime import UTC, datetime

import pytest
from gpuq_helpers import job, make_cfg

from padel.gpuq import BudgetNotConfigured, JobError, Queue, QueueConfig, Worker
from padel.gpuq.config import fs_warning
from padel.gpuq.ledger import Ledger, LedgerError, Spent, day_of, fits, make_row, week_of
from padel.gpuq.monitor import HEADER, top
from padel.gpuq.queue import tail_lines


def ts(y, m, d, h=12):
    return datetime(y, m, d, h, tzinfo=UTC).timestamp()


# -- job.json -----------------------------------------------------------------
@pytest.mark.parametrize("bad,field", [
    ({"max_gpu_minutes": 1}, "command"),
    ({"command": [], "max_gpu_minutes": 1}, "command"),
    ({"command": "echo hi", "max_gpu_minutes": 1}, "command"),
    ({"command": ["x"]}, "max_gpu_minutes"),
    ({"command": ["x"], "max_gpu_minutes": 0}, "max_gpu_minutes"),
    ({"command": ["x"], "max_gpu_minutes": math.nan}, "max_gpu_minutes"),
    ({"command": ["x"], "max_gpu_minutes": True}, "max_gpu_minutes"),
    ({"command": ["x"], "max_gpu_minutes": 1, "priority": "high"}, "priority"),
    ({"command": ["x"], "max_gpu_minutes": 1, "retries": 2}, "retries"),
    ({"command": ["x"], "max_gpu_minutes": 1, "env": {"GPUQ_JOB_ID": "x"}}, "GPUQ_"),
    ({"command": ["x"], "max_gpu_minutes": 1, "env": {"A": 1}}, "env"),
    ({"command": ["x"], "max_gpu_minutes": 1, "shell": True}, "shell"),
])  # fmt: skip
def test_submit_rechaza_job_invalido_nombrando_el_campo(tmp_path, bad, field):
    q = Queue(make_cfg(tmp_path))
    with pytest.raises(JobError, match=field):
        q.submit(bad)
    assert list((tmp_path / "pending").iterdir()) == []


def test_submit_funciona_sin_presupuesto_y_ordena_por_prioridad(tmp_path):
    q = Queue(QueueConfig(root=tmp_path))  # sin tarifa ni presupuesto: encolar no gasta
    a = q.submit(job(priority=1))
    b = q.submit(job(priority=5))
    c = q.submit(job(priority=3))
    d = q.submit(job(priority=5))
    assert [i for i, _ in q.pending_sorted()] == [b, d, c, a]  # empate → el enviado antes
    assert "T" in a and len(a.split("-")[1]) == 8


# -- configuración (fallo cerrado) ---------------------------------------------
def write_cfg(root, text):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(text)


@pytest.mark.parametrize("raw", ["0", "-1", '"abc"', '""', "NaN", "Infinity", "true", "null", "[]"])
@pytest.mark.parametrize("key", ["eur_per_gpu_hour", "daily_budget_eur"])
def test_config_valor_invalido_es_invalido_no_por_defecto(tmp_path, key, raw):
    other = "daily_budget_eur" if key == "eur_per_gpu_hour" else "eur_per_gpu_hour"
    write_cfg(tmp_path, f'{{"{key}": {raw}, "{other}": 1}}')
    cfg = QueueConfig.load(tmp_path, environ={})
    missing, invalid = cfg.budget_problems()
    assert key in invalid and key not in missing
    assert getattr(cfg, key) is None


def test_config_falta_clave_y_entorno_manda_sobre_fichero(tmp_path):
    write_cfg(tmp_path, '{"daily_budget_eur": 4}')
    missing, invalid = QueueConfig.load(tmp_path, environ={}).budget_problems()
    assert missing == ["eur_per_gpu_hour"] and invalid == {}
    cfg = QueueConfig.load(tmp_path, environ={"GPUQ_EUR_PER_GPU_HOUR": "0.7",
                                              "GPUQ_DAILY_BUDGET_EUR": "2"})  # fmt: skip
    assert (cfg.eur_per_gpu_hour, cfg.daily_budget_eur) == (0.7, 2.0)
    assert cfg.budget_problems() == ([], {})
    bad = QueueConfig.load(tmp_path, environ={"GPUQ_EUR_PER_GPU_HOUR": ""})
    assert "eur_per_gpu_hour" in bad.budget_problems()[1]  # variable vacía ≠ sin límite
    assert "daily_budget_eur" in QueueConfig.load(
        tmp_path, environ={"GPUQ_DAILY_BUDGET_EUR": "nan"}).budget_problems()[1]  # fmt: skip


def test_config_json_roto_es_invalido(tmp_path):
    write_cfg(tmp_path, "{no json")
    assert "config.json" in QueueConfig.load(tmp_path, environ={}).budget_problems()[1]


def test_fs_warning_detecta_red(tmp_path):
    mounts = tmp_path / "mounts"
    mounts.write_text(f"/dev/sda1 / ext4 rw 0 0\nserver:/x {tmp_path} nfs4 rw 0 0\n")
    assert "nfs4" in fs_warning(tmp_path / "q", str(mounts))
    mounts.write_text("/dev/sda1 / ext4 rw 0 0\n")
    assert fs_warning(tmp_path / "q", str(mounts)) is None
    assert fs_warning(tmp_path, str(tmp_path / "no-existe")) is None


# -- ledger -------------------------------------------------------------------
def test_dia_y_semana_utc():
    t = datetime(2026, 11, 30, 23, 59, tzinfo=UTC).timestamp()  # lunes
    assert day_of(t) == "2026-11-30" and week_of(t) == "2026-W49"
    assert day_of(t + 120) == "2026-12-01" and week_of(t + 120) == "2026-W49"
    assert week_of(datetime(2026, 12, 7, tzinfo=UTC).timestamp()) == "2026-W50"


def test_ledger_suma_por_dia_y_semana(tmp_path):
    led = Ledger(tmp_path / "ledger.csv")
    now = ts(2026, 12, 2)  # miércoles W49
    for jid, t, eur in [("a", now, 1.0), ("b", ts(2026, 12, 1), 2.0),
                        ("c", ts(2026, 11, 20), 4.0)]:  # fmt: skip
        led.append(make_row(jid, t, t + 1, 1.0, 0.6, "done", "monotonic", eur))
    sp = led.spent(now)
    assert sp.day == pytest.approx(1.0) and sp.week == pytest.approx(3.0)


def test_admision_por_coste_maximo(tmp_path):
    cfg = make_cfg(tmp_path, daily_budget_eur=4.0, weekly_budget_eur=10.0)
    assert fits(0.02, Spent(3.97, 5), cfg) is None  # 3.97 + 0.02 <= 4
    b = fits(0.02, Spent(3.99, 5), cfg)
    assert b["reason"] == "daily_budget" and b["spent_eur"] == 3.99
    assert fits(5.0, Spent(0, 0), cfg)["reason"] == "exceeds_daily_budget"
    assert fits(0.02, Spent(1, 9.99), cfg)["reason"] == "weekly_budget"


def test_ledger_corrupto_falla_cerrado(tmp_path):
    led = Ledger(tmp_path / "ledger.csv")
    led.append(make_row("a", 1000.0, 1001.0, 1.0, 0.6, "done", "monotonic"))
    with open(led.path, "a") as f:
        f.write("b,2026-11-30,2026-W49,x")  # fila a medias
    with pytest.raises(LedgerError):
        led.rows()
    q = Queue(make_cfg(tmp_path))
    q.submit(job())
    assert "ledger" in q.budget().invalid and not q.budget().configured
    with pytest.raises(BudgetNotConfigured) as e:
        Worker(q).run_once()
    assert "ledger" in e.value.invalid
    pid = q.pending_sorted()[0][0]
    blocked = json.loads((tmp_path / "pending" / pid / "blocked.json").read_text())
    assert blocked["reason"] == "budget_not_configured" and "ledger" in blocked["invalid"]


# -- cola: cancelar, reanudar, status ----------------------------------------
def test_sc4_cancelar_pendiente_no_gasta_ni_se_ejecuta(tmp_path):
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job("--sleep", "0.1"))
    assert q.cancel(jid) == "cancelled"
    res = json.loads((tmp_path / "cancelled" / jid / "result.json").read_text())
    assert (res["reason"], res["gpu_minutes"], res["eur"]) == ("cancelled", 0, 0)
    assert not (tmp_path / "ledger.csv").exists()
    assert Worker(q).run_once() is None
    assert (tmp_path / "cancelled" / jid).is_dir()
    with pytest.raises(JobError, match="ya terminado"):
        q.cancel(jid)
    with pytest.raises(JobError, match="inexistente"):
        q.cancel("nope")


def test_cancelar_en_ejecucion_solo_crea_peticion(tmp_path):
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job())
    os.rename(tmp_path / "pending" / jid, tmp_path / "running" / jid)
    assert q.cancel(jid) == "cancelling"
    assert (tmp_path / "running" / jid / "cancel").exists()


def test_cancelar_carrera_con_reclamo_devuelve_estado_final(tmp_path, monkeypatch):
    """El directorio desaparece de pending/ entre `find` y `rename`: gana el rename del worker."""
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job())
    real_find = q.find
    calls = []

    def find(job_id):
        if not calls:
            calls.append(1)
            os.rename(tmp_path / "pending" / jid, tmp_path / "running" / jid)
            return "pending", tmp_path / "pending" / jid
        return real_find(job_id)

    monkeypatch.setattr(q, "find", find)
    assert q.cancel(jid) == "cancelling"


def test_resume_sigue_la_cadena_hasta_el_ultimo_checkpoint(tmp_path, capsys):
    q = Queue(make_cfg(tmp_path))
    a = q.submit(job("--epochs", "3"))
    os.rename(tmp_path / "pending" / a, tmp_path / "failed" / a)
    with pytest.raises(JobError, match="sólo se reanuda"):
        q.resume(q.submit(job()))
    b = q.resume(a)  # sin checkpoints en ningún sitio: empieza de cero y avisa
    assert q.read_job(b)["resume_from"] == a and "AVISO" in capsys.readouterr().err
    ck = tmp_path / "runs" / a / "ckpt"
    ck.mkdir(parents=True)
    (ck / "epoch-2.json").write_text("{}")
    os.rename(tmp_path / "pending" / b, tmp_path / "cancelled" / b)  # cancelado antes de su ckpt
    c = q.resume(b)
    assert q.read_job(c)["resume_from"] == a  # el origen efectivo no se pierde


def test_status_y_linea_de_presupuesto(tmp_path):
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job(priority=2))
    st = q.status()
    assert [(s.id, s.state, s.priority) for s in st] == [(jid, "pending", 2)]
    b = q.budget()
    assert b.configured and b.spent_day_eur == 0 and b.daily_budget_eur == 4.0


# -- utilidades ---------------------------------------------------------------
def test_tail_lines_lee_desde_el_final(tmp_path):
    f = tmp_path / "log"
    f.write_text("\n".join(f"l{i}" for i in range(1, 100001)) + "\n")
    assert tail_lines(f, 3) == ["l99998", "l99999", "l100000"]
    f.write_text("a\nb")
    assert tail_lines(f, 200) == ["a", "b"]
    assert tail_lines(tmp_path / "nada") == []


def test_top_ignora_na_y_usa_los_ultimos_60s(tmp_path):
    f = tmp_path / "gpu.csv"
    rows = [HEADER]
    for s in range(100):  # 100 s de datos; los primeros 40 con util 0, el resto 50
        util = 0 if s < 40 else 50
        rows.append(f"2026/11/30 12:{s // 60:02d}:{s % 60:02d}.000, 0, 1000, 24000, {util}, 50, 100.0")
    rows.append("2026/11/30 12:01:40.000, 0, [N/A], 24000, [N/A], 50, [N/A]")
    f.write_text("\n".join(rows) + "\n")
    out = top(f)
    assert out["util_pct"]["max"] == 50 and out["util_pct"]["mean"] == pytest.approx(50)
    assert out["memory_mib"]["mean"] == pytest.approx(1000)
    assert top(tmp_path / "no.csv") is None


# -- revisión adversarial: ledger y huérfanos ----------------------------------
def _ledger_with(tmp_path, **over):
    q = Queue(make_cfg(tmp_path))
    row = make_row("x", time.time(), time.time() + 1, 1.0, 0.6, "done", "monotonic", 0.01)
    row.update(over)
    q.ledger.append(row)
    return q


@pytest.mark.parametrize("field", ["eur", "gpu_minutes", "eur_per_gpu_hour"])
@pytest.mark.parametrize("val", ["nan", "-1", "inf", "-100"])
def test_ledger_valores_no_finitos_o_negativos_fallan_cerrado(tmp_path, field, val):
    q = _ledger_with(tmp_path, **{field: val})
    with pytest.raises(LedgerError):
        q.ledger.rows()
    jid = q.submit(job())
    with pytest.raises(BudgetNotConfigured):
        Worker(q).run_once()
    assert q.find(jid)[0] == "pending"


@pytest.mark.parametrize("over", [
    {"day": "garbage"}, {"week": "garbage"}, {"day": "2000-01-01"}, {"week": "2000-W01"},
    {"started_at": "ayer"},
])  # fmt: skip
def test_ledger_dia_semana_incoherentes_fallan_cerrado(tmp_path, over):
    q = _ledger_with(tmp_path, eur=99, **over)
    with pytest.raises(LedgerError):
        q.ledger.rows()


def test_fits_con_gasto_no_finito_bloquea(tmp_path):
    cfg = make_cfg(tmp_path)
    assert fits(0.01, Spent(math.nan, 0), cfg)["reason"] == "ledger_invalid"


@pytest.mark.parametrize("pgid", [True, 0, 1, -5, 1.5, "7"])
def test_huerfano_con_pgid_o_monitor_invalido_no_se_senala(tmp_path, monkeypatch, pgid):
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job())
    run = tmp_path / "running" / jid
    os.rename(tmp_path / "pending" / jid, run)
    (run / "proc.json").write_text(json.dumps({"pid": 5, "pgid": pgid, "monitor_pid": pgid,
                                               "started_at": time.time() - 1,
                                               "eur_per_gpu_hour": 0.6}))  # fmt: skip
    sent = []
    monkeypatch.setattr(os, "killpg", lambda *a: sent.append(a))
    monkeypatch.setattr(os, "kill", lambda *a: sent.append(a))
    Worker(q).run_once()
    assert sent == []
    assert (tmp_path / "failed" / jid).is_dir()


def test_huerfano_con_pgid_del_propio_worker_no_se_senala(tmp_path, monkeypatch):
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job())
    os.rename(tmp_path / "pending" / jid, tmp_path / "running" / jid)
    run = tmp_path / "running" / jid
    (run / "proc.json").write_text(json.dumps({"pid": 5, "pgid": os.getpgrp(), "monitor_pid": os.getpid(),
                                               "started_at": time.time() - 5,
                                               "eur_per_gpu_hour": 0.6}))  # fmt: skip
    sent = []
    monkeypatch.setattr(os, "killpg", lambda *a: sent.append(a))
    monkeypatch.setattr(os, "kill", lambda *a: sent.append(a))
    Worker(q).run_once()
    assert sent == []


# Tope del tercer trabajo (T-209). Con `minute_s=0.1` son 10 s de pared frente a ~0.1 s de duración real: el
# test no prueba el tope, así que lleva margen (invariante «Topes de reloj real con margen»). Con 1 (0.1 s)
# dependía de la velocidad de la máquina.
C_MAX_GPU_MINUTES = 100


def _lanzamiento_lento(monkeypatch, lag_s=0.3):
    """Simula una máquina lenta: `spawn_gated` tarda `lag_s` s antes de devolver la compuerta."""
    import padel.gpuq.worker as w

    real = w.spawn_gated

    def lento(*a, **kw):
        gate = real(*a, **kw)
        time.sleep(lag_s)
        return gate

    monkeypatch.setattr(w, "spawn_gated", lento)


def _huerfano_roto_y_spec_nan(tmp_path):
    q = Queue(make_cfg(tmp_path))
    a = q.submit(job())
    os.rename(tmp_path / "pending" / a, tmp_path / "running" / a)
    (tmp_path / "running" / a / "job.json").write_text("{roto")
    b = q.submit(job())
    p = tmp_path / "pending" / b / "job.json"
    data = json.loads(p.read_text())
    data["max_gpu_minutes"] = float("nan")  # json.dumps emite NaN
    p.write_text(json.dumps(data))
    c = q.submit(job("--sleep", "0.05", minutes=C_MAX_GPU_MINUTES, priority=-1))
    assert Worker(q).run_once() == c  # ni el huérfano roto ni la spec NaN envenenan la cola
    assert (tmp_path / "failed" / a).is_dir()
    res = json.loads((tmp_path / "failed" / b / "result.json").read_text())
    assert res["reason"] == "invalid_spec"
    assert (tmp_path / "done" / c).is_dir()
    assert [r["job_id"] for r in q.ledger.rows()] == [c]


def test_job_json_ilegible_en_huerfano_y_spec_invalida_al_reclamar(tmp_path):
    _huerfano_roto_y_spec_nan(tmp_path)


def test_t209_huerfano_y_spec_nan_resisten_un_lanzamiento_lento(tmp_path, monkeypatch):
    _lanzamiento_lento(monkeypatch)
    _huerfano_roto_y_spec_nan(tmp_path)


def test_t209_tope_cuenta_desde_antes_del_lanzamiento(tmp_path, monkeypatch):
    # Contrato (ADR-016): el arranque ocupa la GPU reservada y cuenta para el tope y el cobro.
    _lanzamiento_lento(monkeypatch)
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job("--sleep", "0.05", minutes=1))
    assert Worker(q).run_once() == jid
    assert (tmp_path / "failed" / jid).is_dir()
    res = json.loads((tmp_path / "failed" / jid / "result.json").read_text())
    assert res["reason"] == "budget"
    rows = q.ledger.rows()
    assert len(rows) == 1 and float(rows[0]["gpu_minutes"]) >= 3


def test_huerfano_con_peticion_de_cancelar_queda_cancelled(tmp_path):
    q = Queue(make_cfg(tmp_path))
    jid = q.submit(job())
    run = tmp_path / "running" / jid
    os.rename(tmp_path / "pending" / jid, run)
    (run / "cancel").touch()
    Worker(q).run_once()
    assert (tmp_path / "cancelled" / jid).is_dir()


def test_block_all_tolera_cancelacion_concurrente(tmp_path, monkeypatch):
    q = Queue(make_cfg(tmp_path, eur_per_gpu_hour=None))
    jid = q.submit(job())
    import padel.gpuq.worker as w

    real = w.write_json

    def racing(path, obj):
        if path.name == "blocked.json":
            os.rename(tmp_path / "pending" / jid, tmp_path / "cancelled" / jid)
        return real(path, obj)

    monkeypatch.setattr(w, "write_json", racing)
    with pytest.raises(BudgetNotConfigured):
        Worker(q).run_once()


# -- T-206: reserva con gracia (SC10) y `top` (SC11, SC12) ---------------------
def test_t206_sc10_reserva_incluye_sondeo_y_gracia_y_decide_la_admision(tmp_path):
    from padel.gpuq.ledger import reserved_minutes

    cfg = make_cfg(tmp_path, daily_budget_eur=0.05)  # minute_s=0.1, grace 0.5, poll 0.02
    assert reserved_minutes(4, cfg) == pytest.approx(9.2, abs=1e-9)
    spent = Spent(day=0.0, week=0.0)
    assert fits(4 / 60 * 0.6, spent, cfg) is None  # sin gracia cabría
    assert fits(reserved_minutes(4, cfg) / 60 * 0.6, spent, cfg)["reason"] == (
        "exceeds_daily_budget")  # fmt: skip
    cfg = make_cfg(tmp_path, daily_budget_eur=0.1)
    prev = Spent(day=0.05, week=0.05)
    assert fits(4 / 60 * 0.6, prev, cfg) is None  # 0.04: cabe sin gracia
    assert fits(reserved_minutes(4, cfg) / 60 * 0.6, prev, cfg)["reason"] == "daily_budget"
    small = make_cfg(tmp_path, daily_budget_eur=0.1, grace_s=0.05)
    assert fits(reserved_minutes(4, small) / 60 * 0.6, prev, small) is None


def test_t206_sc9_trabajo_que_solo_cabe_sin_gracia_queda_pendiente_con_el_motivo(tmp_path):
    q = Queue(make_cfg(tmp_path / "q", daily_budget_eur=0.05))
    rec = tmp_path / "rec.jsonl"
    jid = q.submit(job("--record", str(rec), minutes=4))
    assert Worker(q).run_once() is None
    b = json.loads((q.root / "pending" / jid / "blocked.json").read_text())
    assert b["reason"] == "exceeds_daily_budget"
    assert b["reserved_gpu_minutes"] == pytest.approx(9.2, abs=1e-9)
    assert b["max_eur"] == pytest.approx(0.092, abs=1e-9) and b["grace_s"] == 0.5
    assert not rec.exists()


def _finished(q, jid, state, ended, mtime=None):
    d = q.root / state / jid
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps(job()))
    (d / "result.json").write_text(json.dumps({"id": jid, "ended_at": ended}))
    (d / "gpu.csv").write_text(HEADER + "\n2026/11/30 10:00:00.000, 0, 1000, 24564, 50, 55, 100\n")
    if mtime is not None:
        os.utime(d / "result.json", (mtime, mtime))


def test_t206_sc11_top_sin_running_muestra_el_terminado_mas_reciente(tmp_path, capsys):
    from padel.gpuq import cli

    q = Queue(make_cfg(tmp_path / "q"))
    _finished(q, "A", "done", "2026-11-30T12:00:00Z")
    _finished(q, "B", "cancelled", "2026-11-30T11:59:00Z")
    _finished(q, "C", "failed", "2026-11-30T11:58:00Z")
    assert cli.main(["top", "--root", str(q.root)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "A (done)"


def test_t206_sc12_empate_de_ended_at_lo_decide_el_mtime(tmp_path):
    from padel.gpuq.queue import latest_finished

    q = Queue(make_cfg(tmp_path / "q"))
    _finished(q, "Z", "done", "2026-11-30T12:00:00Z", mtime=1000)
    _finished(q, "A", "failed", "2026-11-30T12:00:00Z", mtime=2000)
    assert latest_finished(q).id == "A"
    assert latest_finished(Queue(make_cfg(tmp_path / "vacia"))) is None
