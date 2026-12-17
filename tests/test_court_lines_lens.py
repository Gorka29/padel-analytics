"""T-271: refinado por líneas con distorsión de lente y `k1` reajustado (SC1, SC2, SC6, SC7, SC9)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from line_scene import clicks_calibration, frame
from line_scene_lens import CAM_97, CAM_K, K_TRUE, clicks_k, frame_k, ground_error_k

from padel import court_lines, sim_image
from padel.court_lines import FLOOR_LINES, refine_calibration

SEEDS = range(5)


def _run(seed: int, decoys: bool = False):
    calib = clicks_k(seed, 3.0)
    assert calib.k1 != 0.0
    h0, k0 = calib.H_img2court.copy(), calib.k1
    refined, rep = refine_calibration(frame_k(seed, 0, decoys=decoys), calib)
    return calib, h0, k0, refined, rep


@pytest.fixture(scope="module")
def sc1():
    return {s: _run(s) for s in SEEDS}


@pytest.fixture(scope="module")
def sc2():
    return {s: _run(s, decoys=True) for s in SEEDS}


# ---------------------------------------------------------------- SC1
@pytest.mark.parametrize("seed", SEEDS)
def test_sc1_suelo_bajo_2_cm_con_lente(sc1, seed):
    calib, _, _, refined, rep = sc1[seed]
    assert rep.ok, rep.reason
    assert ground_error_k(calib) > 0.10  # los clics solos están lejos (cifra al diario)
    assert ground_error_k(refined) < 0.02
    assert all(n >= 20 for n in rep.samples_per_line.values()), rep.samples_per_line
    assert len(rep.samples_per_line) == 7


# ---------------------------------------------------------------- SC2
@pytest.mark.parametrize("seed", SEEDS)
def test_sc2_senuelos_no_arrastran_el_ajuste(sc2, seed):
    _, _, _, refined, rep = sc2[seed]
    assert rep.ok, rep.reason
    assert ground_error_k(refined) < 0.02


# ---------------------------------------------------------------- SC9 (d)
@pytest.mark.parametrize("seed", SEEDS)
def test_sc9_1_k1_reajustado_y_entrada_intacta(sc1, seed):
    calib, h0, k0, refined, rep = sc1[seed]
    assert rep.ok, rep.reason
    assert abs(refined.k1 - K_TRUE) <= 0.01
    assert np.array_equal(calib.H_img2court, h0)
    assert calib.k1 == k0
    assert refined is not calib and refined.k1 != k0


@pytest.mark.parametrize("cam_clicks", [CAM_97, CAM_K], ids=["clics_97", "clics_45"])
def test_sc9_2_lente_fuera_de_la_cota_nunca_ok_en_la_cota(cam_clicks):
    calib = clicks_k(0, 3.0, cam=cam_clicks)
    assert calib.k1 != 0.0
    out, rep = refine_calibration(frame_k(0, 0, cam=CAM_97), calib)
    assert not (rep.ok and abs(out.k1) >= 0.9), (out.k1, rep.reason)
    if not rep.ok:
        assert out is calib


def test_sc9_3_cota_pegada_falla_cerrada(monkeypatch):
    calib = clicks_k(0, 3.0)
    assert abs(calib.k1) < 0.445
    h0, k0 = calib.H_img2court.copy(), calib.k1
    monkeypatch.setattr(court_lines, "K1_BOUND", 0.446)
    out, rep = refine_calibration(frame_k(0, 0), calib)
    assert rep.ok is False
    assert "k1" in rep.reason
    assert out is calib
    assert np.array_equal(calib.H_img2court, h0) and calib.k1 == k0


def test_sc9_4_k1_de_entrada_en_la_cota():
    calib = dataclasses.replace(clicks_k(0, 3.0), k1=-0.95)
    out, rep = refine_calibration(frame_k(0, 0), calib)
    assert rep.ok is False
    assert "k1" in rep.reason
    assert out is calib


# ---------------------------------------------------------------- SC7 (guardas con k1 != 0)
def test_sc7_i_solo_tres_lineas_interiores():
    calib = clicks_k(0, 3.0)
    out, rep = refine_calibration(frame_k(0, 0, kind="inner"), calib)
    assert rep.ok is False and "líneas" in rep.reason
    assert out is calib


def test_sc7_ii_sin_lineas():
    calib = clicks_k(0, 3.0)
    out, rep = refine_calibration(frame_k(0, 0, kind="none"), calib)
    assert rep.ok is False and rep.reason
    assert out is calib


def test_sc7_iii_tres_mas_una_es_degenerada():
    calib = clicks_k(0, 3.0)
    lines = {n: FLOOR_LINES[n] for n in ("back_near", "service_near", "service_far", "center")}
    out, rep = refine_calibration(frame_k(0, 0), calib, lines=lines)
    assert rep.ok is False and "familia" in rep.reason
    assert out is calib


def test_sc7_iv_cambio_en_el_suelo_excesivo():
    calib = clicks_k(0, 3.0)
    out, rep = refine_calibration(frame_k(0, 0), calib, max_shift_m=0.01)
    assert rep.ok is False and "cambio en el suelo" in rep.reason
    assert out is calib


# ---------------------------------------------------------------- SC6 (k1 = 0 bit a bit, refinado)
def test_sc6_k1_cero_no_entra_en_el_camino_con_lente(monkeypatch):
    calib = clicks_calibration(0)
    img = frame(0, 0)
    a, ra = refine_calibration(img, calib)

    def boom(*args, **kw):
        raise AssertionError("camino con lente llamado con k1 = 0")

    for name in ("_make_samples_lens", "_residuals_lens", "_grid_shift_lens"):
        monkeypatch.setattr(court_lines, name, boom)
    for name in ("_coverage_lens", "_fill_lens"):
        monkeypatch.setattr(sim_image, name, boom)
    b, rb = refine_calibration(img, calib)
    assert ra.ok and rb.ok
    assert np.array_equal(a.H_img2court, b.H_img2court)
    assert a.k1 == b.k1 == 0.0
    assert ra == rb
