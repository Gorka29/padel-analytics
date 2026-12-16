"""Juez de línea del saque (T-263): SC6 (geometría y decisión a mano), SC7 («sin datos») y las importaciones."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from serve_scenarios import Metrics, evaluate, judge_truth, make_calib, measure_bands, score, series

from padel.analytics import serve_judge
from padel.analytics.serve_judge import (
    LABELS_ES,
    SERVE_BANDS_NOISE1,
    SERVE_BANDS_NOISE2,
    ServeBands,
    judge_bounce,
    judge_serve,
    serve_report,
)
from padel.court import CourtCalibration, ServiceBox
from padel.sim import Camera, simulate_ball, simulate_serve

CAM = Camera.default()
CALIB = make_calib(CAM)
B5 = ServeBands(0.05, 0.05, 0.05, 0.05)  # bandas de prueba de 5 cm en las cuatro
FAR_BOX = ServiceBox.for_server((2.0, 1.5))  # cuadro lejano x en [5, 10], y en [10; 16,95]
NEAR_BOX = ServiceBox.for_server((8.0, 18.5))  # cuadro cercano x en [0, 5], y en [3,05; 10]


def _judge_at(box, xy, bands=B5):
    return judge_bounce(CAM.project(np.array([*xy, 0.0]))[0], CALIB, box, bands)


# --------------------------------------------------------------------------------------------- SC6 (d)
@pytest.mark.parametrize("box, xy, line, cm, decision", [
    (FAR_BOX, (7.0, 16.85), "service", 10.0, "in"),
    (FAR_BOX, (7.0, 16.91), "service", 4.0, "doubtful"),
    (FAR_BOX, (7.0, 17.04), "service", -9.0, "out"),
    (FAR_BOX, (7.0, 16.99), "service", -4.0, "doubtful"),
    (FAR_BOX, (4.9, 12.0), "center", -10.0, "out"),
    (FAR_BOX, (5.0, 12.0), "center", 0.0, "doubtful"),
    (FAR_BOX, (4.90, 16.975), "center", -10.0, "out"),  # la de saque (−2,5 cm) no basta para dudar
    (FAR_BOX, (4.98, 16.97), "service", -2.0, "doubtful"),  # empate: gana `service`
    (NEAR_BOX, (2.0, 2.98), "service", -7.0, "out"),
    (NEAR_BOX, (5.03, 6.0), "center", -3.0, "doubtful"),
])
def test_sc6_linea_distancia_y_decision_a_mano(box, xy, line, cm, decision):
    c = _judge_at(box, xy)
    assert (c.decision, c.line) == (decision, line)
    assert c.signed_distance_m == pytest.approx(cm / 100.0, abs=1e-6)
    assert c.band_m == pytest.approx(0.05)
    assert c.bounce_xy == pytest.approx(xy, abs=1e-6)


@pytest.mark.parametrize("box, xy", [(FAR_BOX, (7.0, 9.5)), (NEAR_BOX, (2.0, 10.2))])
def test_sc6_bote_en_la_mitad_del_sacador_es_red(box, xy):
    c = _judge_at(box, xy)
    assert c.decision == "net" and c.line is None and c.signed_distance_m is None and c.band_m is None
    assert c.bounce_xy == pytest.approx(xy, abs=1e-6)


def test_sc6_el_rectangulo_de_banda_usa_la_banda_de_cada_eje():
    bands = ServeBands(near_center_m=0.01, near_service_m=0.30, far_center_m=0.01, far_service_m=0.30)
    # a 20 cm dentro de la línea de saque: dudoso por la banda de saque (30 cm), no por la central (1 cm)
    assert _judge_at(FAR_BOX, (7.0, 16.75), bands).decision == "doubtful"
    # a 20 cm dentro de la central: firme, la banda central es de 1 cm
    assert _judge_at(FAR_BOX, (5.20, 12.0), bands).decision == "in"
    # fuera de la central por 5 cm y a 10 cm dentro de la línea: la banda central (1 cm) no cubre
    assert _judge_at(FAR_BOX, (4.95, 16.85), bands).decision == "out"


def test_sc6_las_bandas_se_leen_de_la_mitad_del_receptor():
    bands = ServeBands(near_center_m=0.01, near_service_m=0.01, far_center_m=0.50, far_service_m=0.50)
    assert _judge_at(FAR_BOX, (7.0, 16.75), bands).decision == "doubtful"
    assert _judge_at(NEAR_BOX, (2.0, 3.35), bands).decision == "in"
    with pytest.raises(ValueError):
        bands.for_half("middle")


# --------------------------------------------------------------------------------------------- SC7 (e)
def _serie(seed=1):
    sv = simulate_serve(seed)
    t, uv = series(sv)
    return sv, t, uv


def _wall_first_shot():
    """Pelota hecha a mano que va a la pared lateral derecha en el aire antes de botar (t_hit = 0)."""
    p0, v0 = (4.0, 17.0, 1.2), (9.0, -1.0, 6.0)
    ts, pos, events = simulate_ball(p0, v0, 2.5, 30.0)
    assert events[0].kind == "wall" and events[0].t > 0.3
    return ts, np.array([CAM.project(p)[0] for p in pos])


def test_sc7_sin_calibracion():
    sv, t, uv = _serie()
    c = judge_serve(t, uv, None, sv.t_hit, sv.server_xy)
    assert (c.decision, c.reason) == ("no_data", "no_calibration")
    c = judge_bounce((640.0, 360.0), None, FAR_BOX, B5)
    assert (c.decision, c.reason) == ("no_data", "no_calibration")


def test_sc7_calibracion_sin_image_size():
    sv, t, uv = _serie()
    calib = CourtCalibration.from_points(CAM.reference_image_points())
    c = judge_serve(t, uv, calib, sv.t_hit, sv.server_xy)
    assert (c.decision, c.reason) == ("no_data", "no_calibration")


def test_sc7_sin_golpe():
    sv, t, uv = _serie()
    c = judge_serve(t, uv, CALIB, None, sv.server_xy)
    assert (c.decision, c.reason) == ("no_data", "no_hit")


def test_sc7_sin_pelota_y_ventana_sin_contactos():
    sv, t, uv = _serie()
    c = judge_serve(t, np.full_like(uv, np.nan), CALIB, sv.t_hit, sv.server_xy)
    assert (c.decision, c.reason) == ("no_data", "no_bounce")
    c = judge_serve(t, uv, CALIB, float(t[-1]) + 5.0, sv.server_xy)  # ventana tras el final de la serie
    assert (c.decision, c.reason) == ("no_data", "no_bounce")
    c = judge_serve(t[:0], uv[:0], CALIB, 0.0, sv.server_xy)  # serie vacía
    assert (c.decision, c.reason) == ("no_data", "no_bounce")
    c = judge_bounce((np.nan, np.nan), CALIB, FAR_BOX, B5)
    assert (c.decision, c.reason) == ("no_data", "no_bounce")


def test_sc7_primer_contacto_pared_no_es_bote_y_no_salta_al_siguiente():
    t, uv = _wall_first_shot()
    c = judge_serve(t, uv, CALIB, -0.1, (2.0, 1.5))  # la ventana empieza en t = 0
    assert (c.decision, c.reason) == ("no_data", "no_bounce")


def test_sc7_judge_serve_sin_cuadro_ni_sacador_es_error_de_programacion():
    sv, t, uv = _serie()
    with pytest.raises(ValueError):
        judge_serve(t, uv, CALIB, sv.t_hit)


def test_sc7_box_explicito_manda_sobre_el_sacador():
    sv, t, uv = _serie()
    otro = ServiceBox.for_server((9.0 - sv.server_xy[0], sv.server_xy[1]))  # el cuadro del otro lado de x
    c = judge_serve(t, uv, CALIB, sv.t_hit, sv.server_xy, box=otro)
    assert c.box == otro


def test_sc7_el_informe_de_los_casos_sin_datos_es_json_estricto():
    sv, t, uv = _serie()
    calls = [judge_serve(t, uv, None, sv.t_hit, sv.server_xy),
             judge_serve(t, uv, CALIB, None, sv.server_xy),
             judge_serve(t, np.full_like(uv, np.nan), CALIB, sv.t_hit, sv.server_xy),
             judge_serve(t, uv, CALIB, sv.t_hit, sv.server_xy),
             _judge_at(FAR_BOX, (7.0, 9.5))]
    rep = serve_report(calls, SERVE_BANDS_NOISE1, delta_s=0.1, window_s=2.5)
    txt = json.dumps(rep, allow_nan=False)
    back = json.loads(txt)
    assert back["schema_version"] == "1.0" and len(back["serves"]) == 5
    assert back["params"]["delta_s"] == 0.1 and back["params"]["window_s"] == 2.5
    assert back["params"]["bands"]["far"]["service_cm"] == pytest.approx(100.0 * SERVE_BANDS_NOISE1.far_service_m)
    assert [s["label"] for s in back["serves"][:3]] == ["sin datos"] * 3
    assert [s["reason"] for s in back["serves"][:3]] == ["no_calibration", "no_hit", "no_bounce"]
    assert back["serves"][0]["signed_distance_cm"] is None and back["serves"][0]["bounce_xy"] is None
    assert back["serves"][4]["label"] == "red"


def test_sc6_informe_da_linea_distancia_en_cm_y_decision():
    c = _judge_at(FAR_BOX, (7.0, 16.91))
    d = serve_report([c], B5)["serves"][0]
    assert (d["line"], d["label"], d["decision"]) == ("service", LABELS_ES["doubtful"], "doubtful")
    assert d["signed_distance_cm"] == pytest.approx(4.0, abs=1e-4) and d["band_cm"] == pytest.approx(5.0)


# --------------------------------------------------------------------------------------------- SC3 / SC4
# (b) (cobertura de la banda) NO se prueba aquí: con p99 da 3/3 (noise 1) y 3/4 (noise 2) en 0-199 y 94,1 % en 0-999;
# su umbral lo reformula el PO (docs/designs/T-263.md, «Decisiones»). Las cifras van al diario, sin umbral.
def _common_checks(m):
    assert m.n == 200 and m.n_net_truth > 0 and m.n_nonnet > 100
    assert m.n_nodata / m.n_nonnet <= 0.05, f"sin datos {m.n_nodata}/{m.n_nonnet}"
    assert m.n_nonnet_net == 0, "un saque no-net salió «red»"
    assert m.n_net_wrong == 0, "un saque que no pasa la red salió dentro/fuera/dudoso"
    assert m.n_net_called >= 0.9 * m.n_net_truth
    assert m.n_firm > 100 and m.acc >= 0.98, f"(a) {m.n_firm_ok}/{m.n_firm}"


def test_sc3_criterio_con_noise_1():
    m = evaluate(range(200), SERVE_BANDS_NOISE1, 1.0)
    _common_checks(m)
    assert m.doubtful <= 0.20, f"(c) {m.n_doubtful}/{m.n_judged}"
    # SC8: |t_bounce − verdad| <= 1/fps en todos los juzgados de SC3 (con noise 2 la semilla 173 da 0,054 s: diario)
    assert max(m.t_err) <= 1.0 / 30.0, f"t_bounce a {max(m.t_err):.4f} s del real"


def test_sc4_criterio_con_noise_2():
    m = evaluate(range(200), SERVE_BANDS_NOISE2, 2.0)
    _common_checks(m)  # (c) sin umbral: va al diario


def test_sc3_control_negativo_sin_banda_nunca_hay_dudoso_y_el_acierto_cae():
    """Con bandas nulas (c) = 0 y (a) mide la llamada cruda: es peor que con banda, que es lo que la banda compra."""
    m0 = evaluate(range(60), ServeBands(0.0, 0.0, 0.0, 0.0), 1.0)
    m1 = evaluate(range(60), SERVE_BANDS_NOISE1, 1.0)
    assert m0.n_doubtful == 0 and m1.n_doubtful > 0
    assert m1.acc >= m0.acc and m1.n_firm_ok / max(m1.n_firm, 1) >= 0.98


# --------------------------------------------------------------------------------------------- SC5
@pytest.mark.parametrize("noise, const", [(1.0, SERVE_BANDS_NOISE1), (2.0, SERVE_BANDS_NOISE2)])
def test_sc5_las_bandas_son_el_p99_medido_en_1000_1199(noise, const):
    measured, counts = measure_bands(range(1000, 1200), noise)
    for name in ("near_center_m", "near_service_m", "far_center_m", "far_service_m"):
        assert abs(getattr(const, name) - getattr(measured, name)) <= 1e-3, (name, getattr(const, name),
                                                                              getattr(measured, name))
        assert getattr(const, name) >= getattr(measured, name) - 1e-9  # redondeadas hacia arriba
    assert min(counts.values()) > 60


# --------------------------------------------------------------------------------------------- SC8
@pytest.mark.parametrize("shift", [-2.0 / 30.0, 2.0 / 30.0])
def test_sc8_robusto_a_dos_fotogramas_de_error_en_el_golpe_y_nunca_juzga_el_bote_previo(shift):
    cam = Camera.default()
    calib = make_calib(cam)
    m = Metrics()
    for s in range(50):
        sv = simulate_serve(s, cam=cam, noise_px=1.0)
        c = judge_truth(sv, calib, SERVE_BANDS_NOISE1, t_hit_shift=shift)
        score(sv, c, m)
        if c.t_bounce is not None and sv.call != "net":
            assert abs(c.t_bounce - sv.t_bounce) <= 1.0 / 30.0
            assert abs(c.t_bounce - sv.t_drop_bounce) > 0.1
    assert m.n_firm > 30 and m.acc >= 0.98, f"(a) {m.n_firm_ok}/{m.n_firm}"
    assert m.doubtful <= 0.20, f"(c) {m.n_doubtful}/{m.n_judged}"


# --------------------------------------------------------------------------------------------- invariantes
def test_el_juez_no_importa_padel_sim():
    tree = ast.parse(Path(serve_judge.__file__).read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(n.module or "")
    assert not any(m == "padel.sim" or m.startswith("padel.sim.") for m in mods), mods
    assert "sim_truth" not in Path(serve_judge.__file__).read_text()
