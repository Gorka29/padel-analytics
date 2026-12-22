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
    assert cli.main(["bench", "b03", "forecast", "--train-status", str(st), "--spent-eur", "0", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["verdict"] == "seguir" and r["seconds_per_epoch"] == 1400.0 and r["epochs_done"] == 3
    assert r["epochs_predicted"] == 30 and r["eur_remaining"] == round(27 * 1400 / 3600 * 0.85, 2)
    assert cli.main(["bench", "b03", "forecast", "--seconds", "3000", "--spent-eur", "0", "--cap-h", "12"]) == 0
    assert capsys.readouterr().out.startswith("veredicto: parar")
    st.write_text(json.dumps({"epochs_done": 0, "curves": []}))
    assert cli.main(["bench", "b03", "forecast", "--train-status", str(st), "--spent-eur", "0"]) == 0
    assert capsys.readouterr().out.startswith("veredicto: parar")


def test_sc_rp6_la_orden_sin_datos_es_un_error(capsys):
    assert cli.main(["bench", "b03", "forecast", "--spent-eur", "0"]) == 2
    assert cli.main(["bench", "b03", "forecast", "--no-epoch", "--spent-eur", "0"]) == 0
    assert capsys.readouterr().out.count("parar") >= 1


def test_medium4_spent_eur_es_obligatorio_en_la_orden(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["bench", "b03", "forecast", "--seconds", "1400"])
    assert e.value.code == 2 and "--spent-eur" in capsys.readouterr().err


@pytest.mark.parametrize("flag,val", [("--spent-eur", "nan"), ("--spent-eur", "inf"), ("--spent-eur", "-0.01"),
                                      ("--spent-eur", "1e308"), ("--rate", "nan"), ("--rate", "inf"), ("--rate", "0"),
                                      ("--rate", "-1"), ("--rate", "1e308")])
def test_medium4_gasto_y_tarifa_invalidos_salen_con_2(flag, val):
    argv = ["bench", "b03", "forecast", "--seconds", "1400", "--spent-eur", "0"]
    if flag in argv:
        argv[argv.index(flag) + 1] = val
    else:
        argv += [flag, val]
    assert cli.main(argv) == 2


def test_medium4_epocas_hechas_negativas_son_un_error():
    with pytest.raises(ValueError, match="epochs_done"):
        b03.forecast(1400, epochs_done=-1)
    assert cli.main(["bench", "b03", "forecast", "--seconds", "1400", "--spent-eur", "0", "--epochs-done", "-1"]) == 2


def test_medium4_el_total_incluye_la_epoca_que_pasa_del_tope():
    # S = 1500: 12 h dan 28 épocas completas y una más si el tope se pasa (29): 9,92 € y 10,27 €
    r = b03.forecast(1500, spent_eur=24.74)
    assert r["epochs_predicted"] == 28 and r["epochs_predicted_with_overrun"] == 29
    assert r["eur_total"] == 34.66 and r["eur_total_with_overrun"] == 35.01  # sólo con la época de más pasa de 35 €
    assert r["verdict"] == "parar" and "35.01" in r["reason"]
    ok = b03.forecast(1500, spent_eur=24.73)  # 24,73 + 10,27 = 35,00: no pasa
    assert ok["verdict"] == "preguntar" and ok["eur_total_with_overrun"] == 35.0


def test_medium4_la_salida_muestra_el_total_con_la_epoca_de_mas(capsys):
    assert cli.main(["bench", "b03", "forecast", "--seconds", "1400", "--spent-eur", "1"]) == 0
    assert "si el tope de reloj se pasa en una época" in capsys.readouterr().out


# --- SC-RP10 · SC-RP11 (sexta enmienda: tope de reloj por modelo) ----------------------------------------------------
H = 3600
W576 = "wasb@576x1024"


def test_sc_rp10_tope_por_pliegue_y_modelo():
    assert b03.wall_cap_h("FM", W576) == 26.0
    for fold, model in (("MF", W576), ("FM", "tracknetv2@288x512"), ("FM", "wasb@288x512")):
        assert b03.wall_cap_h(fold, model) == 12.0
    assert b03.wall_cap_exceeded(26 * H, "FM", W576) is None
    assert b03.wall_cap_exceeded(13 * H, "FM", W576) is None
    assert "26 h" in b03.wall_cap_exceeded(26 * H + 1, "FM", W576)
    for fold, model in (("MF", W576), ("FM", "tracknetv2@288x512"), ("FM", "wasb@288x512")):
        assert b03.wall_cap_exceeded(12 * H, fold, model) is None
        assert "12 h" in b03.wall_cap_exceeded(12 * H + 1, fold, model)
        assert "12 h" in b03.wall_cap_exceeded(13 * H, fold, model)
    assert b03.wall_cap_facts("FM", W576)["wall_cap_reason"]
    assert b03.wall_cap_facts("FM", W576)["wall_cap_h"] == 26.0
    assert b03.wall_cap_facts("FM", W576)["wall_cap_default_h"] == 12.0
    other = b03.wall_cap_facts("MF", W576)
    assert other == {"wall_cap_h": 12.0, "wall_cap_default_h": 12.0, "wall_cap_reason": None}


def test_sc_rp10_ball_train_ya_no_define_max_wall_h():
    from padel.detection import ball_train

    assert not hasattr(ball_train, "MAX_WALL_H")


def test_sc_rp11_forecast_con_26_h():
    r = b03.forecast(2867.7, epochs_done=1, spent_eur=1.61, cap_h=26)
    assert r["verdict"] == "seguir" and r["epochs_predicted"] == 30
    assert r["eur_remaining"] == 19.64 and r["eur_total"] == 21.25
    assert b03.forecast(3120, cap_h=26)["verdict"] == "seguir"
    assert b03.forecast(3121, cap_h=26)["verdict"] == "preguntar"
    assert b03.forecast(6240, cap_h=26)["verdict"] == "preguntar"
    assert b03.forecast(6241, cap_h=26)["verdict"] == "parar"
    # el corte por 35 € va primero: 35,01 € en total
    base = b03.forecast(2867.7, epochs_done=1, spent_eur=0.0, cap_h=26)["eur_total"]
    over = b03.forecast(2867.7, epochs_done=1, spent_eur=round(35.01 - base, 2), cap_h=26)
    assert over["verdict"] == "parar" and "35" in over["reason"]


def test_sc_rp11_la_orden_usa_26_h_por_defecto(capsys):
    assert cli.main(["bench", "b03", "forecast", "--seconds", "2867.7", "--spent-eur", "1.61"]) == 0
    out = capsys.readouterr().out
    assert "26 h" in out and out.startswith("veredicto: seguir")
    assert cli.main(["bench", "b03", "forecast", "--seconds", "2867.7", "--spent-eur", "1.61", "--cap-h", "12"]) == 0
    assert capsys.readouterr().out.startswith("veredicto: preguntar")
