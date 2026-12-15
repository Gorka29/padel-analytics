"""T-111: aviso de cámara movida (SC5, SC6, SC8, SC9 en el gate; SC5 completo y SC7 `e2e`)."""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import pytest
from line_scene import FPS, clicks_calibration, frame

from padel.court_lines import CameraMotionMonitor, MotionAlert, refine_calibration

T_TURN = 6.0


@lru_cache(maxsize=8)
def refined(seed: int):
    calib, rep = refine_calibration(frame(seed, 0), clicks_calibration(seed, 3.0))
    assert rep.ok, rep.reason
    return calib


def run_video(seed: int, seconds: float, *, pan: float = 0.0, tilt: float = 0.0,
              t_turn: float | None = T_TURN, light_change: bool = False):
    """Vídeo a 25 fps como en el uso real: sólo se renderiza y se llama a `update` si `due(t)`."""
    mon = CameraMotionMonitor(refined(seed))
    alerts: list[MotionAlert] = []
    for k in range(int(seconds * FPS)):
        t = k / FPS
        if not mon.due(t):
            continue
        after = t_turn is not None and t >= t_turn
        kw = {"pan": pan, "tilt": tilt} if after and (pan or tilt) else {}
        if light_change and after:
            kw.update(contrast=65.0, background=130.0)
        alert = mon.update(t, frame(seed, k, **kw))
        if alert is not None:
            alerts.append(alert)
    return mon, alerts


def _check_one_alert(alerts, *, reason: str | None = "shift"):
    assert len(alerts) == 1, alerts
    a = alerts[0]
    assert a.t > T_TURN, a
    assert a.t - T_TURN < 5.0, a
    if reason is not None:
        assert a.reason == reason, a


def test_sc5_giro_de_medio_grado_panoramica():
    _, alerts = run_video(0, 12.0, pan=0.5)
    _check_one_alert(alerts)


def test_sc5_giro_de_medio_grado_inclinacion():
    _, alerts = run_video(0, 12.0, tilt=0.5)
    _check_one_alert(alerts)


def test_sc6_camara_quieta_un_minuto_sin_avisos():
    mon, alerts = run_video(0, 60.0, t_turn=None)
    assert alerts == []
    shifts = [s for _, s, _ in mon.history if np.isfinite(s)]
    assert len(shifts) >= 100
    assert max(shifts) < mon.threshold_px / 10, max(shifts)
    assert not mon.moved


def test_sc8_cambio_de_iluminacion_sin_avisos():
    _, alerts = run_video(0, 12.0, light_change=True)
    assert alerts == []


def test_sc9_movimiento_grande_avisa():
    _, alerts = run_video(0, 12.0, pan=3.0)
    _check_one_alert(alerts, reason=None)


def test_periodo_en_segundos_y_un_aviso_por_evento():
    mon = CameraMotionMonitor(refined(0), period_s=0.5)
    assert mon.due(0.0)
    assert mon.update(0.0, frame(0, 0)) is None
    # sin leer la imagen si no toca: una imagen inválida no se toca
    assert not mon.due(0.3)
    assert mon.update(0.3, None) is None
    assert not mon.due(0.499)
    assert mon.due(0.5)
    # fps irregular (VFR): el periodo va sobre t, no sobre fotogramas
    assert mon.update(0.5, frame(0, 1)) is None
    assert mon.due(1.0)
    assert [h[0] for h in mon.history] == [0.0, 0.5]  # sólo las comprobaciones medidas


def test_reset_rearma_el_monitor():
    mon, alerts = run_video(0, 12.0, pan=0.5)
    assert len(alerts) == 1 and mon.moved
    mon.reset(refined(0))
    assert not mon.moved and mon.history == []
    assert mon.due(100.0)


def test_validacion_de_tamano():
    mon = CameraMotionMonitor(refined(0))
    with pytest.raises(ValueError, match="tamaño"):
        mon.update(0.0, np.zeros((480, 640), np.float32))


def test_imagen_con_nan_es_error():
    mon = CameraMotionMonitor(refined(0))
    bad = frame(0, 0)
    bad[5, 5] = np.nan
    with pytest.raises(ValueError, match="finit"):
        mon.update(0.0, bad)
    assert mon.history == [] and mon.due(0.0)  # la comprobación fallida no consume el turno


def test_t_no_finito_y_t_que_retrocede():
    mon = CameraMotionMonitor(refined(0))
    for bad_t in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finit"):
            mon.due(bad_t)
    assert mon.update(10.0, frame(0, 0)) is None
    assert not mon.due(10.2)
    assert mon.due(3.0)  # el reloj retrocede (otro vídeo, salto): se vuelve a medir
    assert mon.update(3.0, frame(0, 1)) is None
    assert not mon.due(3.2)


@pytest.mark.e2e
def test_sc5_completo_giros_en_los_dos_sentidos():
    rows = []
    for seed in range(5):
        for kw in ({"pan": 0.5}, {"pan": -0.5}, {"tilt": 0.5}, {"tilt": -0.5}):
            _, alerts = run_video(seed, 12.0, **kw)
            _check_one_alert(alerts)
            rows.append((seed, kw, round(alerts[0].t - T_TURN, 2), round(alerts[0].shift_px, 2)))
    print(rows)


@pytest.mark.e2e
def test_sc7_camara_quieta_diez_minutos():
    rows = []
    for seed in range(5):
        t0 = time.perf_counter()
        mon, alerts = run_video(seed, 600.0, t_turn=None)
        shifts = [s for _, s, _ in mon.history if np.isfinite(s)]
        fracs = [f for _, _, f in mon.history]
        rows.append((seed, len(alerts), max(shifts), min(fracs), len(mon.history),
                     round(time.perf_counter() - t0, 1)))
        assert alerts == [], rows
    print(rows)
