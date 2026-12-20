"""T-285: tope TOTAL de gasto obligatorio en `gpuq` (SC1–SC8, SC10, SC11) y ledger perdido.

Colas sintéticas en `tmp_path` con el trabajo falso `fake_gpu_job.py`. Los topes de reloj real llevan margen
(>= 10x lo que acotan; invariante «Topes de reloj real con margen»): los trabajos salen al arrancar.
"""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime

import pytest
from gpuq_helpers import job, make_cfg, result, state_of

from padel.gpuq import Queue, QueueConfig, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.ledger import Spent, fits, make_row, summarize
from padel.gpuq.worker import SECRET_ENV

GPUQ_ENV = ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
            "GPUQ_TOTAL_BUDGET_EUR")


@pytest.fixture(autouse=True)
def entorno_limpio(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))  # sin nvidia-smi
    for k in GPUQ_ENV:
        monkeypatch.delenv(k, raising=False)


def utc(y, m, d, h=12) -> float:
    return datetime(y, m, d, h, tzinfo=UTC).timestamp()


WED = utc(2026, 12, 16)  # miércoles de la semana ISO 51


def seed(q, eur, started, jid="old"):
    q.ledger.append(make_row(jid, started, started + 1, 1.0, 0.6, "done", "monotonic", eur))


def cfg_file(root, drop=None, **kw):
    base = {"eur_per_gpu_hour": 0.6, "daily_budget_eur": 4, "total_budget_eur": 1000,
            "minute_s": 0.1, "grace_s": 0.5, "poll_s": 0.02}  # fmt: skip
    base.update(kw)
    if drop:
        base.pop(drop)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(base))


def drain_cli(root, monkeypatch, capsys):
    monkeypatch.chdir(root.parent)
    rc = gpuq_cli.main(["worker", "--drain", "--root", str(root)])
    return rc, capsys.readouterr()


def subproc_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ_")}
    env.update(extra or {})
    return env


# -- SC1 ---------------------------------------------------------------------
@pytest.mark.parametrize("raw", ["0", "-1", '"abc"', '""', "NaN", "Infinity", "true", "null", "[]"])
def test_sc1_total_invalido_en_el_fichero_no_ejecuta_nada_y_sale_con_2(tmp_path, monkeypatch, capsys, raw):
    root = tmp_path / "q"
    cfg_file(root, drop="total_budget_eur")
    body = (root / "config.json").read_text()[:-1] + f', "total_budget_eur": {raw}}}'
    (root / "config.json").write_text(body)
    q = Queue(make_cfg(root))
    rec = tmp_path / "intervals.jsonl"
    jid = q.submit(job("--record", str(rec)))
    rc, out = drain_cli(root, monkeypatch, capsys)
    assert rc == 2 and "ERROR" in out.err
    blocked = json.loads((root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "budget_not_configured" and "total_budget_eur" in blocked["invalid"]
    assert not rec.exists() and not (root / "ledger.csv").exists()


@pytest.mark.parametrize("raw", ["", "0", "-1", "abc", "nan", "inf", "-inf"])
def test_sc1_total_invalido_en_el_entorno_no_ejecuta_nada_y_sale_con_2(tmp_path, monkeypatch, capsys, raw):
    root = tmp_path / "q"
    cfg_file(root)  # el fichero es válido: manda el entorno, y una variable vacía es inválida
    monkeypatch.setenv("GPUQ_TOTAL_BUDGET_EUR", raw)
    q = Queue(make_cfg(root))
    rec = tmp_path / "intervals.jsonl"
    jid = q.submit(job("--record", str(rec)))
    rc, out = drain_cli(root, monkeypatch, capsys)
    assert rc == 2 and "ERROR" in out.err
    blocked = json.loads((root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "budget_not_configured" and "total_budget_eur" in blocked["invalid"]
    assert not rec.exists() and not (root / "ledger.csv").exists()


def test_sc1_falta_el_total_sale_con_2_en_subproceso(tmp_path):
    root = tmp_path / "q"
    cfg_file(root, drop="total_budget_eur")
    q = Queue(make_cfg(root))
    rec = tmp_path / "intervals.jsonl"
    jid = q.submit(job("--record", str(rec)))
    w = subprocess.run([sys.executable, "-m", "padel.gpuq", "worker", "--drain", "--root", str(root)],
                       env=subproc_env(), capture_output=True, text=True, timeout=60, check=False)
    assert w.returncode == 2 and "total_budget_eur" in w.stderr and "ERROR" in w.stderr
    blocked = json.loads((root / "pending" / jid / "blocked.json").read_text())
    assert blocked["reason"] == "budget_not_configured"
    assert blocked["missing"] == ["total_budget_eur"]
    assert not rec.exists() and not (root / "ledger.csv").exists()


# -- SC2 ---------------------------------------------------------------------
def test_sc2_el_total_no_tiene_valor_por_defecto(tmp_path):
    assert QueueConfig(root=tmp_path).total_budget_eur is None
    cfg_file(tmp_path, drop="total_budget_eur")
    cfg = QueueConfig.load(tmp_path, environ={})
    assert cfg.total_budget_eur is None
    assert cfg.budget_problems() == (["total_budget_eur"], {})


def test_sc2_el_entorno_manda_sobre_el_fichero(tmp_path):
    cfg_file(tmp_path, total_budget_eur=9)
    assert QueueConfig.load(tmp_path, environ={}).total_budget_eur == 9.0
    cfg = QueueConfig.load(tmp_path, environ={"GPUQ_TOTAL_BUDGET_EUR": "35"})
    assert cfg.total_budget_eur == 35.0 and cfg.budget_problems() == ([], {})


# -- SC10 --------------------------------------------------------------------
def test_sc10_el_trabajo_no_hereda_el_tope_total(tmp_path, monkeypatch):
    assert "GPUQ_TOTAL_BUDGET_EUR" in SECRET_ENV
    for k, v in (("GPUQ_EUR_PER_GPU_HOUR", "0.6"), ("GPUQ_DAILY_BUDGET_EUR", "4"),
                 ("GPUQ_TOTAL_BUDGET_EUR", "1000")):
        monkeypatch.setenv(k, v)
    q = Queue(make_cfg(tmp_path / "q"))
    jid = q.submit({"command": [sys.executable, "-c",
                                "import os;print(sorted(k for k in os.environ if k.startswith('GPUQ_')))"],
                    "max_gpu_minutes": 100})  # fmt: skip
    assert Worker(q).run_once() == jid
    tail = result(q, jid, "done")["log_tail"][-1]
    assert "GPUQ_TOTAL_BUDGET_EUR" not in tail and "GPUQ_JOB_ID" in tail


# -- SC3-SC6: admisión por el tope total ---------------------------------------
# Tarifa 0,1 EUR/h; la reserva suma 5,2 min al `max_gpu_minutes` (poll 0,02 + gracia 0,5 con minute_s 0,1).
A_MINUTES = 894.8  # reserva 900 min -> 1,5 EUR; tope de reloj 89 s (> 10x lo que tarda al salir)
B_MINUTES = 294.8  # reserva 300 min -> 0,5 EUR; tope de reloj 29,5 s
PREVIOUS = [(utc(2026, 12, 1), 10.0), (utc(2026, 12, 3), 7.0), (utc(2026, 12, 8), 10.0),
            (utc(2026, 12, 10), 7.0)]  # 34 EUR en W49 y W50


def total_queue(tmp_path, seeded=PREVIOUS, **kw) -> Queue:
    cfg = make_cfg(tmp_path / "q", eur_per_gpu_hour=0.1, daily_budget_eur=14.0, total_budget_eur=35.0, **kw)
    q = Queue(cfg, now=lambda: WED)
    for i, (t, eur) in enumerate(seeded):
        seed(q, eur, t, jid=f"old{i}")
    return q


def blocked_of(q, jid) -> dict:
    return json.loads((q.root / "pending" / jid / "blocked.json").read_text())


def test_sc3_el_total_bloquea_la_reserva_de_1_5_y_deja_pasar_la_de_0_5(tmp_path):
    q = total_queue(tmp_path)
    a = q.submit(job(minutes=A_MINUTES, priority=5))
    b = q.submit(job(minutes=B_MINUTES, priority=1))
    assert Worker(q).run_once() == b
    assert state_of(q, b) == "done" and state_of(q, a) == "pending"
    blocked = blocked_of(q, a)
    assert blocked["reason"] == "total_budget" and blocked["period"] == "total"
    assert blocked["spent_eur"] == pytest.approx(34.0, abs=1e-9)
    assert blocked["max_eur"] == pytest.approx(1.5, abs=1e-6)
    assert blocked["budget_eur"] == 35
    assert sum(float(r["eur"]) for r in q.ledger.rows()) <= 35


def test_sc4_control_con_33_eur_el_mismo_trabajo_se_ejecuta(tmp_path):
    previous = [*PREVIOUS[:3], (utc(2026, 12, 10), 6.0)]  # 10 + 7 + 10 + 6
    q = total_queue(tmp_path, seeded=previous)
    a = q.submit(job(minutes=A_MINUTES, priority=5))
    assert Worker(q).run_once() == a
    assert state_of(q, a) == "done"


def test_sc5_un_trabajo_que_por_si_solo_supera_el_total(tmp_path):
    q = Queue(make_cfg(tmp_path / "q", eur_per_gpu_hour=0.1, daily_budget_eur=14.0, total_budget_eur=1.0))
    a = q.submit(job(minutes=A_MINUTES))
    assert Worker(q).run_once() is None
    blocked = blocked_of(q, a)
    assert blocked["reason"] == "exceeds_total_budget" and blocked["period"] == "total"
    assert not (q.root / "ledger.csv").exists()


def test_sc6_precedencia_y_topes_de_siempre(tmp_path):
    # (i) el total va primero aunque el diario también bloquee: 34 EUR hoy, diario 14, total 35
    q = total_queue(tmp_path, seeded=[(WED, 34.0)])
    a = q.submit(job(minutes=A_MINUTES))
    assert Worker(q).run_once() is None
    assert blocked_of(q, a)["reason"] == "total_budget"
    # (ii) diario: el total (1000) no decide
    cfg = make_cfg(tmp_path / "x", daily_budget_eur=4.0)
    assert fits(0.02, Spent(3.99, 3.99, 3.99), cfg)["reason"] == "daily_budget"
    # (iii) semanal
    cfg = make_cfg(tmp_path / "y", weekly_budget_eur=10.0)
    assert fits(0.02, Spent(1.0, 9.99, 9.99), cfg)["reason"] == "weekly_budget"
    assert fits(0.02, Spent(1.0, 9.0, 9.0), cfg) is None


def test_el_total_cuenta_el_eur_de_cada_fila_sin_reinicio(tmp_path):
    q = total_queue(tmp_path)
    sp = summarize(q.ledger.rows(), WED)
    assert (sp.day, sp.week) == (0, 0) and sp.total == pytest.approx(34.0, abs=1e-9)
    assert q.ledger.spent(WED) == sp


def test_spent_exige_los_tres_acumulados():
    with pytest.raises(TypeError):
        Spent(day=0.0, week=0.0)  # type: ignore[call-arg]


def test_fits_con_total_no_finito_falla_cerrado(tmp_path):
    cfg = make_cfg(tmp_path)
    assert fits(0.01, Spent(0.0, 0.0, float("nan")), cfg)["reason"] == "ledger_invalid"
