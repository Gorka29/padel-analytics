"""T-214 ronda 1 (H1): `gpuq config-sync` persiste en `config.json` lo que el pod recibe por entorno, para
que las órdenes por SSH (sin ese entorno) vean la misma configuración."""

import json

from padel.gpuq import QueueConfig
from padel.gpuq import cli as gpuq_cli
from padel.gpuq.config import sync_env_to_file

ENV = {"GPUQ_OWN_DATA_DIR": "/w/data/own", "GPUQ_REPO": "/w/repo", "GPUQ_EUR_PER_GPU_HOUR": "0.5",
       "GPUQ_DAILY_BUDGET_EUR": "3", "GPUQ_TOTAL_BUDGET_EUR": "30", "GPUQ_IDLE_STOP_MINUTES": "20",
       "RUNPOD_API_KEY": "rpa_SECRETO", "TS_AUTHKEY": "tskey-SECRETO", "RUNPOD_POD_ID": "p1"}


def read(root):
    return json.loads((root / "config.json").read_text())


def test_persiste_rutas_y_presupuesto_del_entorno_sin_secretos(tmp_path):
    sync_env_to_file(tmp_path, ENV)
    data = read(tmp_path)
    assert data["own_data_dir"] == "/w/data/own" and data["repo"] == "/w/repo"
    assert data["eur_per_gpu_hour"] == 0.5 and data["daily_budget_eur"] == 3.0
    assert data["idle_stop_minutes"] == 20.0
    assert "SECRETO" not in json.dumps(data) and "weekly_budget_eur" not in data
    cfg = QueueConfig.load(tmp_path, environ={})  # sin entorno: lo ve igual
    assert str(cfg.own_data_dir) == "/w/data/own" and cfg.daily_budget_eur == 3.0


def test_sin_presupuesto_en_el_entorno_no_inventa_valores(tmp_path):
    sync_env_to_file(tmp_path, {"GPUQ_OWN_DATA_DIR": "/w/o"})
    assert read(tmp_path) == {"own_data_dir": "/w/o"}
    assert QueueConfig.load(tmp_path, environ={}).budget_problems()[0]  # sigue «sin configurar»


def test_no_pisa_lo_editado_a_mano_y_conserva_otras_claves(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"daily_budget_eur": 9, "poll_s": 2,
                                                      "nota": "x"}))
    sync_env_to_file(tmp_path, ENV)
    data = read(tmp_path)
    assert data["daily_budget_eur"] == 9 and data["poll_s"] == 2 and data["nota"] == "x"
    assert data["eur_per_gpu_hour"] == 0.5


def test_valores_invalidos_no_se_persisten_y_config_corrupto_no_se_toca(tmp_path):
    sync_env_to_file(tmp_path, {"GPUQ_DAILY_BUDGET_EUR": "abc", "GPUQ_EUR_PER_GPU_HOUR": "-1",
                                "GPUQ_IDLE_STOP_MINUTES": "0"})
    assert not (tmp_path / "config.json").exists()
    (tmp_path / "config.json").write_text("{no es json")
    sync_env_to_file(tmp_path, ENV)
    assert (tmp_path / "config.json").read_text() == "{no es json"


def test_sc9_el_tope_total_se_persiste_si_es_valido_y_no_pisa_el_del_fichero(tmp_path):
    """T-285 SC9: `sync_env_to_file` lleva `GPUQ_TOTAL_BUDGET_EUR` a `config.json`."""
    ok = tmp_path / "ok"
    assert "total_budget_eur" in sync_env_to_file(ok, {"GPUQ_TOTAL_BUDGET_EUR": "35"})
    assert read(ok)["total_budget_eur"] == 35.0
    assert QueueConfig.load(ok, environ={}).total_budget_eur == 35.0
    for bad in ("abc", "0", "-1", "nan", "", "inf"):
        root = tmp_path / f"bad-{bad or 'vacio'}"
        assert sync_env_to_file(root, {"GPUQ_TOTAL_BUDGET_EUR": bad}) == []
        assert not (root / "config.json").exists(), bad
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "config.json").write_text(json.dumps({"total_budget_eur": 20}))
    sync_env_to_file(kept, {"GPUQ_TOTAL_BUDGET_EUR": "35"})
    assert read(kept)["total_budget_eur"] == 20


def test_cli_config_sync(tmp_path, monkeypatch, capsys):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    assert gpuq_cli.main(["config-sync", "--root", str(tmp_path)]) == 0
    assert read(tmp_path)["own_data_dir"] == "/w/data/own"
    assert "SECRETO" not in capsys.readouterr().out
