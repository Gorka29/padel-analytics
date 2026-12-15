"""T-111: refinado de la calibración por las líneas de la pista (SC1-SC4, SC12, SC13 e2e)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from line_scene import clicks_calibration, frame, ground_error

from padel.court_lines import FLOOR_LINES, refine_calibration

SEEDS = range(5)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sc1():
    out = {}
    for s in SEEDS:
        calib = clicks_calibration(s, 3.0)
        h_before = calib.H_img2court.copy()
        refined, rep = refine_calibration(frame(s, 0), calib)
        out[s] = (calib, h_before, refined, rep)
    return out


def test_sc1_error_en_el_suelo_menor_de_2_cm(sc1):
    for s, (calib, _, refined, rep) in sc1.items():
        assert ground_error(calib) > 0.10, f"semilla {s}: los clics deberían ser malos"
        assert ground_error(refined) < 0.02, f"semilla {s}: {ground_error(refined) * 100:.2f} cm"
        assert rep.ok


def test_sc2_informe_y_entrada_intacta(sc1):
    assert set(FLOOR_LINES) == {"back_near", "side_right", "back_far", "side_left", "service_near",
                                "service_far", "center"}
    for s, (calib, h_before, refined, rep) in sc1.items():
        assert rep.ok and rep.reason == ""
        assert set(rep.samples_per_line) == set(FLOOR_LINES)
        assert all(n >= 20 for n in rep.samples_per_line.values()), (s, rep.samples_per_line)
        assert refined.image_size == (1280, 720)
        assert np.array_equal(calib.H_img2court, h_before)
        assert refined is not calib
        assert not np.array_equal(refined.H_img2court, calib.H_img2court)
        assert rep.accept_fraction >= 0.6 and rep.rms_px < 1.0 and 0.0 < rep.max_shift_m <= 1.0


def test_sc3_senuelos_reflejo_y_pista_vecina():
    for s in SEEDS:
        calib = clicks_calibration(s, 3.0)
        assert not np.array_equal(frame(s, 0, decoys=True), frame(s, 0)), "los señuelos deben pintarse"
        refined, rep = refine_calibration(frame(s, 0, decoys=True), calib)
        assert rep.ok, (s, rep.reason)
        assert ground_error(refined) < 0.02, f"semilla {s}: {ground_error(refined) * 100:.2f} cm"


def test_sc4_guarda_sin_perimetro_pintado():
    calib = clicks_calibration(0, 3.0)
    before = calib.H_img2court.copy()
    out, rep = refine_calibration(frame(0, 0, kind="inner"), calib)
    assert rep.ok is False
    assert "líneas" in rep.reason
    assert out is calib or np.array_equal(out.H_img2court, before)
    assert np.array_equal(calib.H_img2court, before)


def test_sc4_guarda_sin_lineas():
    calib = clicks_calibration(0, 3.0)
    before = calib.H_img2court.copy()
    out, rep = refine_calibration(frame(0, 0, kind="none"), calib)
    assert rep.ok is False
    assert rep.reason
    assert np.array_equal(out.H_img2court, before)
    assert np.array_equal(calib.H_img2court, before)


def _never_wrong_ok(out, rep):
    assert (not rep.ok) or ground_error(out) < 0.02, (rep.reason, ground_error(out))


def test_sc4_configuracion_degenerada_4_mas_1():
    """4 paralelas a x + la central (rango 7): nunca ok=True con error ≥ 2 cm; falla cerrada."""
    for s in range(5):
        calib = clicks_calibration(s, 3.0)
        before = calib.H_img2court.copy()
        out, rep = refine_calibration(frame(s, 0, kind="h4c"), calib)
        _never_wrong_ok(out, rep)
        assert rep.ok is False and "familia" in rep.reason, (s, rep.reason)
        assert np.array_equal(out.H_img2court, before)


def test_sc4_configuracion_degenerada_3_mas_1():
    """3 paralelas a x + 1 perpendicular (parámetro `lines`), con la pista entera pintada."""
    sub = {n: FLOOR_LINES[n] for n in ("back_near", "service_near", "service_far", "center")}
    for s in range(5):
        calib = clicks_calibration(s, 3.0)
        out, rep = refine_calibration(frame(s, 0), calib, lines=sub)
        _never_wrong_ok(out, rep)
        assert rep.ok is False and "familia" in rep.reason, (s, rep.reason)


def test_sc4_falta_una_familia():
    only_h = {n: FLOOR_LINES[n] for n in ("back_near", "back_far", "service_near", "service_far")}
    calib = clicks_calibration(0, 3.0)
    out, rep = refine_calibration(frame(0, 0), calib, lines=only_h)
    assert rep.ok is False and "familia" in rep.reason and out is calib


def test_sc4_dos_mas_dos_si_es_valido():
    """2 + 2 en posición general (fondos + laterales) determina la homografía."""
    sub = {n: FLOOR_LINES[n] for n in ("back_near", "back_far", "side_left", "side_right")}
    for s in range(3):
        calib = clicks_calibration(s, 3.0)
        out, rep = refine_calibration(frame(s, 0), calib, lines=sub)
        _never_wrong_ok(out, rep)
        assert rep.ok, (s, rep.reason)


def test_g2_pocas_muestras_aceptadas():
    calib = clicks_calibration(0, 3.0)
    out, rep = refine_calibration(frame(0, 0), calib, min_accept_fraction=0.99)
    assert rep.ok is False and "aceptadas" in rep.reason
    assert out is calib


def test_g3_cambio_maximo_en_el_suelo():
    calib = clicks_calibration(0, 3.0)
    out, rep = refine_calibration(frame(0, 0), calib, max_shift_m=0.01)
    assert rep.ok is False and "cambio en el suelo" in rep.reason
    assert out is calib and rep.max_shift_m > 0.01


def test_sc4_validacion_de_entrada():
    calib = clicks_calibration(0, 3.0)
    with pytest.raises(ValueError, match="2D"):
        refine_calibration(np.zeros((720, 1280, 3), np.float32), calib)
    with pytest.raises(ValueError, match="tamaño"):
        refine_calibration(np.zeros((480, 640), np.float32), calib)
    bad = frame(0, 0)
    bad[10, 10] = np.nan
    with pytest.raises(ValueError, match="finit"):
        refine_calibration(bad, calib)


def test_sc12_nucleo_ligero_y_separacion():
    code = (
        "import sys, padel.court_lines;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('cv2','torch','PIL','matplotlib')"
        " or m in ('padel.sim','padel.video') or m.startswith('padel.detection')];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    # `-I` ignora PYTHONPATH: el subproceso depende de que `padel` esté instalado (pip install -e).
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                       cwd=ROOT, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    for pkg in ("analytics", "tracking"):
        for path in (ROOT / "src/padel" / pkg).rglob("*.py"):
            text = path.read_text()
            assert "court_lines" not in text and "sim_image" not in text, path
    own = (ROOT / "src/padel/court_lines.py").read_text()
    assert "padel.sim" not in own and "import padel.sim" not in own


@pytest.mark.e2e
def test_sc13_cuenca_y_guardas_sin_fallo_silencioso():
    """Clics con σ = 12 px, semillas 0-9: cada una falla cerrada (ok False) o queda < 2 cm."""
    rows = []
    for s in range(10):
        calib = clicks_calibration(s, 12.0)
        refined, rep = refine_calibration(frame(s, 0), calib)
        err = ground_error(refined)
        rows.append((s, rep.ok, err, rep.accept_fraction))
        assert (not rep.ok) or err < 0.02, rows
    print(rows)
