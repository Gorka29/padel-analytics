"""T-140 · RP4 · SC-RP6: `b03.forecast` (función pura) y `padel bench b03 forecast`."""

from __future__ import annotations

import json
import math

import pytest

from padel import cli
from padel.bench import b03


@pytest.mark.parametrize(
    ("s", "verdict"),
    [(1440, "seguir"), (1441, "preguntar"), (2880, "preguntar"), (2881, "parar"), (None, "parar")],
)
def test_sc_rp6_veredicto_en_los_bordes(s, verdict):
    assert b03.forecast(s)["verdict"] == verdict


def test_sc_rp6_treinta_epocas_a_1440_s_son_12_horas_y_10_20_euros():
    r = b03.forecast(1440)
    assert r["epochs_predicted"] == 30 and r["hours_remaining"] == 12.0
    assert r["eur_remaining"] == 10.20 and r["eur_total"] == 10.20
    assert r["epochs_predicted_with_overrun"] == 30


def test_sc_rp6_el_gasto_que_pasa_de_35_euros_para_aunque_s_sea_bueno():
    stop = b03.forecast(1440, spent_eur=24.81)  # 24,81 + 10,20 = 35,01 €
    assert stop["verdict"] == "parar" and stop["eur_total"] == 35.01 and "35" in stop["reason"]
    ok = b03.forecast(1440, spent_eur=24.80)  # 35,00 € exactos: no pasa
    assert ok["verdict"] == "seguir" and ok["eur_total"] == 35.0
    ask = b03.forecast(2000, spent_eur=30.0)  # preguntar también se convierte en parar
    assert ask["verdict"] == "parar"


def test_sc_rp6_sin_epoca_no_hay_prevision():
    r = b03.forecast(None)
    assert r["verdict"] == "parar" and r["epochs_predicted"] is None and r["eur_remaining"] is None


def test_sc_rp6_epocas_ya_hechas_restan_de_lo_previsto():
    r = b03.forecast(1440, epochs_done=10)
    assert r["epochs_predicted"] == 30 and r["hours_remaining"] == 8.0 and r["eur_remaining"] == 6.80


def test_sc_rp6_preguntar_da_el_coste_de_las_dos_opciones():
    r = b03.forecast(2100)  # 12 h dan 20 épocas completas (y una más si el tope se pasa); las 30 serían 17,5 h
    assert r["verdict"] == "preguntar" and r["epochs_predicted"] == 20 and r["epochs_predicted_with_overrun"] == 21
    assert r["eur_remaining"] == round(20 * 2100 / 3600 * 0.85, 2) == 9.92
    assert r["eur_if_max_epochs"] == round(30 * 2100 / 3600 * 0.85, 2) == 14.88
    assert "9.92" in r["reason"] and "14.88" in r["reason"]


@pytest.mark.parametrize("bad", [0, -5, math.nan, math.inf])
def test_sc_rp6_segundos_invalidos_son_un_error(bad):
    with pytest.raises(ValueError, match="segundos"):
        b03.forecast(bad)


def test_sc_rp6_la_orden_lee_los_segundos_y_las_epocas_de_train_status(tmp_path, capsys):
    st = tmp_path / "train_status.json"
    st.write_text(json.dumps({"epochs_done": 3, "curves": [{"seconds": 2000.0}, {"seconds": 1500.0}, {"seconds": 1400.0}]}))
    assert cli.main(["bench", "b03", "forecast", "--train-status", str(st), "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["verdict"] == "seguir" and r["seconds_per_epoch"] == 1400.0 and r["epochs_done"] == 3
    assert r["epochs_predicted"] == 30 and r["eur_remaining"] == round(27 * 1400 / 3600 * 0.85, 2)
    assert cli.main(["bench", "b03", "forecast", "--seconds", "3000"]) == 0
    assert capsys.readouterr().out.startswith("veredicto: parar")
    st.write_text(json.dumps({"epochs_done": 0, "curves": []}))
    assert cli.main(["bench", "b03", "forecast", "--train-status", str(st)]) == 0
    assert capsys.readouterr().out.startswith("veredicto: parar")


def test_sc_rp6_la_orden_sin_datos_es_un_error(capsys):
    assert cli.main(["bench", "b03", "forecast"]) == 2
    assert cli.main(["bench", "b03", "forecast", "--no-epoch"]) == 0
    assert capsys.readouterr().out.count("parar") >= 1
