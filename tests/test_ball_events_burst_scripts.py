"""Scripts de medición de ráfagas (T-222): control negativo y `ball_events_burst_eval` con `--kind`."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ball_scenarios import random_shot

from padel.sim import Camera, simulate_ball

_EXP = Path(__file__).resolve().parents[1] / "scripts/experiments"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ctl = _load("ball_events_burst_control")
ev = _load("ball_events_burst_eval")


# --- (1) predicado de HIGH-2 -------------------------------------------------------------------------------
# ráfaga en los fotogramas [10, 20): s0=10, L=10

@pytest.mark.parametrize("box,esperado", [
    ((30, 40), True),   # toda fuera
    ((9, 19), False),   # toda dentro: (9, 19] = fotogramas 10..19
    ((5, 15), False),   # 6 de 10 fotogramas sobre la ráfaga
])
def test_mostly_real_predicado(box, esperado):
    assert ctl.mostly_real(box, 10, 10) is esperado


def test_mostly_real_mitad_exacta_y_un_fotograma_menos():
    assert ctl.mostly_real((9, 29), 10, 10) is False   # solape 10, mitad de 20: no es mayoritariamente real
    assert ctl.mostly_real((10, 30), 10, 10) is True   # solape 9 < 10: un fotograma menos y pasa a real


# --- (2) inicio/final y desplazamiento de HIGH-2 -------------------------------------------------------------

@pytest.mark.parametrize("side", ["inicio", "final"])
def test_high2_borde_y_desplazamiento_exacto(side):
    cam = Camera.default()
    for i in range(30):
        rng = np.random.default_rng([i, 5])
        s = random_shot(rng, cam, 1.0, 0.1)
        n, L = len(s.t), 16
        s0, shift = ctl.high2_burst(rng, n, L, side)
        dist = s0 if side == "inicio" else n - (s0 + L)
        assert 5 <= dist <= 7
        assert np.hypot(*shift) == pytest.approx(25.0)
        # misma RNG sin la ráfaga: la serie base es la de `random_shot`
        base = random_shot(np.random.default_rng([i, 5]), cam, 1.0, 0.1)
        np.testing.assert_array_equal(base.uv, s.uv)


def test_high2_angulo_con_el_literal_6283():
    rng = np.random.default_rng(7)
    _, shift = ctl.high2_burst(rng, 60, 14, "inicio")
    r2 = np.random.default_rng(7)
    r2.integers(5, 8)
    ang = r2.uniform(0, 6.283)
    np.testing.assert_array_equal(shift, 25.0 * np.array([np.cos(ang), np.sin(ang)]))
    r3 = np.random.default_rng(7)
    r3.integers(5, 8)
    assert r3.uniform(0, 2 * np.pi) != ang  # el literal no es 2π: la RNG da otro ángulo


def test_high2_fuera_de_la_serie_es_error():
    with pytest.raises(ValueError):
        ctl.high2_burst(np.random.default_rng(0), 10, 14, "final")


# --- (3) buenas anuladas -------------------------------------------------------------------------------------

def test_good_nullified_cuenta_solo_buenas():
    proj = np.tile([100.0, 100.0], (12, 1))
    uv2 = proj.copy()
    uv2[4] = proj[4] + [25.0, 0.0]
    uv2[5] = np.nan
    uv2[3] = np.nan
    assert ctl.good_nullified(uv2, proj, [(2, 8)]) == 3  # 6, 7, 8 buenas; 3 y 5 NaN; 4 outlier


def test_good_nullified_con_hueco_lleva_el_desfase():
    proj = np.tile([100.0, 100.0], (30, 1))
    uv = proj.copy()
    uv[10:20] = np.nan
    # la caja (a, b] es de la serie completa: tras el hueco, fotogramas 21..24
    assert ctl.good_nullified(uv, proj, [(20, 24)]) == 4
    assert ctl.good_nullified(uv, proj, [(9, 14)]) == 0   # dentro del hueco no hay observaciones


# --- (4) emparejado uno a uno --------------------------------------------------------------------------------

def _e(kind, t, wall=None):
    return SimpleNamespace(kind=kind, t=t, wall=wall)


def test_match_events_uno_a_uno():
    real = [_e("bounce", 1.0)]
    got = [_e("bounce", 1.0), _e("bounce", 1.02)]
    h = ctl.match_events(got, real)
    assert h == 1 and len(got) - h == 1


def test_match_events_un_predicho_no_cubre_dos_reales():
    real = [_e("bounce", 1.0), _e("bounce", 1.03)]
    assert ctl.match_events([_e("bounce", 1.015)], real) == 1


def test_match_events_pared_equivocada_y_tolerancia():
    real = [_e("wall", 1.0, "back")]
    assert ctl.match_events([_e("wall", 1.0, "left")], real) == 0
    assert ctl.match_events([_e("wall", 1.0, "back")], real) == 1
    assert ctl.match_events([_e("wall", 1.0 + 2.0 / 30.0 + 0.01, "back")], real) == 0  # > 2 f
    assert ctl.match_events([_e("hit", 1.0)], [_e("bounce", 1.0)]) == 0


# --- (5) configuración -----------------------------------------------------------------------------------------

def test_campo_desconocido_es_error():
    with pytest.raises(ValueError, match="no_existe"):
        ctl.parse_config("x:no_existe=1")
    assert ctl.main(["high2", "--config", "x:no_existe=1"]) != 0
    assert ctl.parse_config("a:burst_k=0") == ("a", {"burst_k": 0})
    assert ctl.parse_config("main") == ("main", {})


# --- cajas con tramos: la caja lleva el desfase del tramo ----------------------------------------------------

def test_run_boxes_lleva_el_desfase_del_tramo(monkeypatch):
    t = np.arange(60) / 30.0
    uv = np.tile([100.0, 100.0], (60, 1))
    uv[20:32] = np.nan  # hueco de 12 > split_gap_frames por defecto (si no, se ajusta abajo)
    prm = ctl.EventParams()
    uv[20:20 + prm.split_gap_frames + 2] = np.nan
    visto = []

    def falso(tt, uu, p, *a, **k):
        visto.append(len(tt))
        return [(1, 3)]

    monkeypatch.setattr(ctl, "_find_bursts", falso)
    out = ctl.run_boxes(t, uv, prm)
    assert len(out) == 2
    assert out[0][1] == [(out[0][0].start + 1, out[0][0].start + 3)]
    assert out[1][1] == [(out[1][0].start + 1, out[1][0].start + 3)]
    assert out[1][0].start > 20


# --- (6) cabecera de burst_eval ---------------------------------------------------------------------------------

def _head(capsys, *extra):
    import sys
    old = sys.argv
    sys.argv = ["x", "--seeds", "0", "--lengths", "3", "--positions", "A", *extra]
    try:
        ev.main()
    finally:
        sys.argv = old
    return capsys.readouterr().out.splitlines()


def test_burst_eval_cabecera_displaced_sin_kind(capsys):
    out = _head(capsys)
    assert out[0].startswith("padel.__file__ = ") and "kind=" not in out[0] and "shift=" not in out[0]
    assert out[0].endswith("params={}")


def test_burst_eval_cabecera_static_lleva_kind(capsys):
    out = _head(capsys, "--kind", "static")
    assert "kind=static" in out[0] and "shift=[20.0, -15.0]" in out[0]


# --- (7) _series ------------------------------------------------------------------------------------------------

def _caso():
    cam = Camera.default()
    t, xyz, _ = ev._case()
    return cam, t, xyz


def test_series_static_cerca_de_la_proyeccion_mas_shift():
    cam, t, xyz = _caso()
    s0, L, shift = 12, 5, np.array([20.0, -15.0])
    uv, fuera = ev._series(cam, t, xyz, None, "static", s0, L, shift, 3)
    obj = cam.project(xyz)[s0] + shift
    d = np.hypot(*(uv[s0:s0 + L] - obj).T)
    assert fuera == 0 and np.all(d < 6.0)
    # y no coincide con la trayectoria real (la ráfaga está de verdad desplazada)
    assert np.hypot(*(uv[s0:s0 + L] - cam.project(xyz)[s0:s0 + L]).T).min() > 10.0


def test_series_displaced_suma_el_shift_exacto():
    cam, t, xyz = _caso()
    shift = np.array([20.0, -15.0])
    uv, _ = ev._series(cam, t, xyz, None, "displaced", 12, 5, shift, 3)
    rng = np.random.default_rng(3)
    base = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    base[rng.random(len(t)) < 0.10] = np.nan
    np.testing.assert_allclose(uv[12:17], base[12:17] + shift)
    np.testing.assert_array_equal(uv[:12], base[:12])


@pytest.mark.parametrize("kind", ["neigh", "mirror"])
def test_series_neigh_mirror_siguen_su_trayectoria(kind):
    cam, t, xyz = _caso()
    if kind == "neigh":
        _, xn, _ = simulate_ball([5 + 12.0, 6, 1], [1, 10, 4], 2.0, fps=30)
        other = xn[:len(t)]
    else:
        other = xyz * np.array([1.0, -1.0, 1.0]) + np.array([0.0, 40.0, 0.0])
    s0, L = 12, 6
    uv, fuera = ev._series(cam, t, xyz, other, kind, s0, L, np.zeros(2), 1)
    ref = cam.project(other[s0:s0 + L])
    seg = uv[s0:s0 + L]
    dentro = ~np.isnan(seg[:, 0])
    assert fuera == int((~dentro).sum())
    if dentro.any():
        assert np.hypot(*(seg[dentro] - ref[dentro]).T).max() < 6.0
