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
from gpuq_helpers import job, make_cfg, result

from padel.gpuq import Queue, QueueConfig, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.ledger import make_row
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
