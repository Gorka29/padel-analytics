"""T-285: tope TOTAL de gasto obligatorio en `gpuq` (SC1–SC8, SC10, SC11) y ledger perdido.

Colas sintéticas en `tmp_path` con el trabajo falso `fake_gpu_job.py`. Los topes de reloj real llevan margen
(>= 10x lo que acotan; invariante «Topes de reloj real con margen»): los trabajos salen al arrancar.
"""

import json
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime

import pytest
from gpuq_helpers import job, make_cfg, result, state_of, wait_for

from padel.gpuq import Queue, QueueConfig, Worker
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.config import BudgetNotConfigured
from padel.gpuq.ledger import FIELDS, LedgerError, Spent, fits, make_row, summarize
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


# -- SC15: documentación --------------------------------------------------------
def test_sc15_la_documentacion_recoge_el_total_el_ledger_perdido_y_el_pod_ocioso():
    from pathlib import Path

    docs = Path(__file__).resolve().parents[1] / "docs"
    inv = (docs / "INVARIANTS.md").read_text(encoding="utf-8")
    adr = (docs / "architecture" / "DECISIONS.md").read_text(encoding="utf-8")
    gpu = (docs / "architecture" / "GPU_EXECUTION.md").read_text(encoding="utf-8")
    for text in (inv, adr):
        assert "GPUQ_TOTAL_BUDGET_EUR" in text and "ledger.csv" in text
    assert "T-285" in adr
    assert "no cuenta el tiempo ocioso del pod" in gpu
    assert "14" in gpu and "35" in gpu and "15" in gpu and "40" in gpu
    assert "histórico" in gpu and "GPUQ_TOTAL_BUDGET_EUR" in gpu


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


def test_sc11_status_muestra_gasto_y_tope_totales_en_texto_y_json(tmp_path, capsys):
    q = total_queue(tmp_path)
    cfg_file(q.root, eur_per_gpu_hour=0.1, daily_budget_eur=14, total_budget_eur=35)
    q.submit(job(minutes=A_MINUTES, priority=5))
    b = q.submit(job(minutes=B_MINUTES, priority=1))
    assert Worker(q).run_once() == b
    eur_b = float(q.ledger.rows()[-1]["eur"])
    assert gpuq_cli.main(["status", "--root", str(q.root)]) == 0
    text = capsys.readouterr().out
    assert "total: 34." in text and "/ 35 EUR" in text
    assert gpuq_cli.main(["status", "--json", "--root", str(q.root)]) == 0
    budget = json.loads(capsys.readouterr().out)["budget"]
    assert budget["total_budget_eur"] == 35
    assert budget["spent_total_eur"] == pytest.approx(34.0 + eur_b, abs=1e-9)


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


# -- SC7 / SC8: ledger perdido --------------------------------------------------
def spoil_ledger(q, form):
    path = q.root / "ledger.csv"
    if form == "ausente":
        path.unlink()
    elif form == "vacio":
        path.write_text("")
    else:
        path.write_text(",".join(FIELDS) + "\n")
    assert q.ledger.rows() == []


def finish_real_job(q, state):
    """Un trabajo real que termina en `state` y deja gasto (`gpu_minutes` > 0) en su `result.json`."""
    if state == "done":
        jid = q.submit(job(minutes=100, retries=0))
        assert Worker(q).run_once() == jid
    elif state == "failed":
        jid = q.submit(job("--exit", "3", minutes=100, retries=0))
        assert Worker(q).run_once() == jid
    else:
        jid = q.submit(job("--sleep", "30", minutes=100, retries=0))
        t = threading.Thread(target=Worker(q).run_once, daemon=True)
        t.start()
        wait_for(lambda: state_of(q, jid) == "running")
        q.cancel(jid)
        t.join(60)
        assert not t.is_alive()
    assert state_of(q, jid) == state
    assert result(q, jid, state)["gpu_minutes"] > 0
    return jid


def assert_ledger_lost(q, tmp_path, monkeypatch, capsys):
    rec = tmp_path / "intervals.jsonl"
    new = q.submit(job("--record", str(rec)))
    with pytest.raises(BudgetNotConfigured) as ei:
        Worker(q).run_once()
    assert "ledger" in ei.value.invalid and "ledger.csv" in str(ei.value)
    assert blocked_of(q, new)["reason"] == "budget_not_configured"
    assert state_of(q, new) == "pending" and not rec.exists()
    cfg_file(q.root)  # la CLI carga la configuración del fichero
    rc, out = drain_cli(q.root, monkeypatch, capsys)
    assert rc == 2 and "ledger" in out.err
    capsys.readouterr()
    assert gpuq_cli.main(["status", "--json", "--root", str(q.root)]) == 0
    budget = json.loads(capsys.readouterr().out)["budget"]
    assert budget["configured"] is False and "ledger" in budget["invalid"]


@pytest.mark.parametrize("form", ["ausente", "vacio", "cabecera"])
@pytest.mark.parametrize("state", ["done", "failed", "cancelled"])
def test_sc7_ledger_perdido_con_gasto_previo_no_reclama_nada(tmp_path, monkeypatch, capsys, state, form):
    q = Queue(make_cfg(tmp_path / "q"))
    finish_real_job(q, state)
    assert len(q.ledger.rows()) == 1  # el trabajo real sí dejó su fila
    spoil_ledger(q, form)
    assert_ledger_lost(q, tmp_path, monkeypatch, capsys)


RESULTS = {
    "sin_result": None, "roto": "{roto", "gpu_null": '{"gpu_minutes": null}',
    "gpu_cadena": '{"gpu_minutes": "1"}', "gpu_nan": '{"gpu_minutes": NaN}',
    "gpu_bool": '{"gpu_minutes": true}', "gpu_negativo": '{"gpu_minutes": -1}', "sin_clave": "{}",
    "no_objeto": "[]", "gpu_positivo": '{"gpu_minutes": 0.5}', "anidado": "[" * 200_000,
    "entero_enorme": '{"gpu_minutes": ' + "9" * 400 + "}",
    "entero_enorme_negativo": '{"gpu_minutes": -' + "9" * 400 + "}",
}


@pytest.mark.parametrize("kind", list(RESULTS))
def test_sc7_resultado_dudoso_sin_ledger_cuenta_como_posible_gasto(tmp_path, monkeypatch, capsys, kind):
    q = Queue(make_cfg(tmp_path / "q"))
    d = q.root / "done" / "X1"
    d.mkdir()
    if RESULTS[kind] is not None:
        (d / "result.json").write_text(RESULTS[kind])
    assert q.unledgered_spend() == ["X1"]
    assert_ledger_lost(q, tmp_path, monkeypatch, capsys)


def test_sc7_el_error_nombra_el_ledger_los_trabajos_y_corta_a_cinco_ids(tmp_path):
    q = Queue(make_cfg(tmp_path / "q"))
    for i in range(7):
        (q.root / "failed" / f"J{i}").mkdir()
    with pytest.raises(LedgerError) as ei:
        q.spent()
    msg = str(ei.value)
    assert "ledger.csv" in msg and "7" in msg and "J0" in msg and "J4" in msg and "J6" not in msg


# -- SC8: controles ------------------------------------------------------------
def test_sc8_cola_nueva_sin_ledger_arranca(tmp_path):
    q = Queue(make_cfg(tmp_path / "q"))
    assert q.unledgered_spend() == []
    new = q.submit(job(minutes=100))
    assert Worker(q).run_once() == new
    assert state_of(q, new) == "done" and len(q.ledger.rows()) == 1


@pytest.mark.parametrize("form", ["ausente", "vacio", "cabecera"])
def test_sc8_trabajos_que_no_gastaron_no_cuentan_como_ledger_perdido(tmp_path, form):
    q = Queue(make_cfg(tmp_path / "q"))
    cancelled = q.submit(job())
    assert q.cancel(cancelled) == "cancelled"
    bad = q.submit(job())
    p = q.root / "pending" / bad / "job.json"
    data = json.loads(p.read_text())
    data["max_gpu_minutes"] = float("nan")
    p.write_text(json.dumps(data))
    spawn = q.submit({"command": ["/no/existe/nada"], "max_gpu_minutes": 1})
    assert Worker(q).run_once() == spawn
    assert result(q, spawn, "failed")["reason"] == "spawn_error"
    assert result(q, bad, "failed")["reason"] == "invalid_spec"
    for name, text in (("Z0", '{"gpu_minutes": 0}'), ("Z1", '{"gpu_minutes": 0.0}')):
        (q.root / "done" / name).mkdir()
        (q.root / "done" / name / "result.json").write_text(text)
    (q.root / "done" / ".oculto").mkdir()  # directorios ocultos y ficheros sueltos se ignoran
    (q.root / "done" / "suelto.txt").write_text("x")
    if form != "ausente":
        (q.root / "ledger.csv").write_text("" if form == "vacio" else ",".join(FIELDS) + "\n")
    assert q.unledgered_spend() == []
    new = q.submit(job(minutes=100))
    assert Worker(q).run_once() == new
    assert state_of(q, new) == "done" and len(q.ledger.rows()) == 1
