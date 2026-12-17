"""T-271: aviso de cámara movida con `k1 ≠ 0` (SC4 en el gate, SC5 `e2e`, SC6 parte de monitor)."""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import pytest
from line_scene import FPS, clicks_calibration, frame
from line_scene_lens import clicks_k, frame_k

from padel import court_lines, sim_image
from padel.court_lines import CameraMotionMonitor, MotionAlert, refine_calibration

T_TURN = 6.0


@lru_cache(maxsize=8)
def refined_k(seed: int):
    calib, rep = refine_calibration(frame_k(seed, 0), clicks_k(seed, 3.0))
    assert rep.ok, rep.reason
    assert calib.k1 != 0.0
    return calib


def run_video(seed: int, seconds: float, *, pan: float = 0.0, tilt: float = 0.0,
              t_turn: float | None = T_TURN):
    """Vídeo a 25 fps: sólo se renderiza y se llama a `update` si `due(t)` (como en T-111)."""
    mon = CameraMotionMonitor(refined_k(seed))
    alerts: list[MotionAlert] = []
    for k in range(int(seconds * FPS)):
        t = k / FPS
        if not mon.due(t):
            continue
        after = t_turn is not None and t >= t_turn
        kw = {"pan": pan, "tilt": tilt} if after and (pan or tilt) else {}
        alert = mon.update(t, frame_k(seed, k, **kw))
        if alert is not None:
            alerts.append(alert)
    return mon, alerts


def _check_one_alert(alerts):
    assert len(alerts) == 1, alerts
    a = alerts[0]
    assert a.reason == "shift", a
    assert a.t > T_TURN, a  # ninguno antes del giro
    assert a.t - T_TURN < 5.0, a


def test_sc4_giro_de_medio_grado_panoramica_con_lente():
    _, alerts = run_video(0, 12.0, pan=0.5)
    _check_one_alert(alerts)


def test_sc4_giro_de_medio_grado_inclinacion_con_lente():
    _, alerts = run_video(0, 12.0, tilt=0.5)
    _check_one_alert(alerts)


def test_sc4_camara_quieta_un_minuto_sin_avisos_con_lente():
    mon, alerts = run_video(0, 60.0, t_turn=None)
    assert alerts == []
    shifts = [s for _, s, _ in mon.history if np.isfinite(s)]
    assert len(shifts) >= 100
    assert max(shifts) < mon.threshold_px / 10, max(shifts)
    assert not mon.moved


def test_muestras_curvas_el_monitor_no_toca_k1():
    calib = refined_k(0)
    k0 = calib.k1
    mon = CameraMotionMonitor(calib)
    assert mon._S.gain is not None and len(mon._S) >= 10
    assert calib.k1 == k0


@pytest.mark.e2e
def test_sc5_giros_en_los_dos_sentidos_con_lente():
    rows = []
    for seed in range(5):
        for kw in ({"pan": 0.5}, {"pan": -0.5}, {"tilt": 0.5}, {"tilt": -0.5}):
            _, alerts = run_video(seed, 12.0, **kw)
            _check_one_alert(alerts)
            rows.append((seed, kw, round(alerts[0].t - T_TURN, 2), round(alerts[0].shift_px, 2)))
    print(rows)


@pytest.mark.e2e
def test_sc5_camara_quieta_diez_minutos_con_lente():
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


# ---------------------------------------------------------------- SC6 (k1 = 0, monitor)
def _history_k0():
    calib, rep = refine_calibration(frame(0, 0), clicks_calibration(0))
    assert rep.ok
    mon = CameraMotionMonitor(calib)
    alerts = []
    for k in range(int(12 * FPS)):
        t = k / FPS
        if mon.due(t):
            a = mon.update(t, frame(0, k, **({"pan": 0.5} if t >= T_TURN else {})))
            if a is not None:
                alerts.append(a)
    return mon.history, alerts


def test_sc6_monitor_k1_cero_no_usa_muestras_curvas(monkeypatch):
    hist_a, alerts_a = _history_k0()

    def boom(*args, **kw):
        raise AssertionError("camino con lente llamado con k1 = 0")

    for name in ("_make_samples_lens", "_residuals_lens", "_grid_shift_lens"):
        monkeypatch.setattr(court_lines, name, boom)
    for name in ("_coverage_lens", "_fill_lens"):
        monkeypatch.setattr(sim_image, name, boom)
    hist_b, alerts_b = _history_k0()
    assert len(alerts_a) == 1
    assert np.array_equal(np.array(hist_a), np.array(hist_b), equal_nan=True)
    assert alerts_a == alerts_b
    mon = CameraMotionMonitor(refine_calibration(frame(0, 0), clicks_calibration(0))[0])
    assert mon._S.gain is None
