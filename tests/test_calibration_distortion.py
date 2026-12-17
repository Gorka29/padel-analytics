"""T-269: herramienta `padel calib fit --distortion`, imagen de control curva y guardas de T-111."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_video import require_ffmpeg

from padel.calibration import write_png
from padel.cli import main
from padel.court import REFERENCE_POINTS, CourtCalibration
from padel.court_lines import CameraMotionMonitor, refine_calibration
from padel.sim import Camera
from padel.video import VideoReader

K_TRUE = -0.45
CAM_K = dataclasses.replace(Camera.default(), k1=K_TRUE)
SIZE = (1280, 720)
MAGENTA = (255, 0, 255)


def _points(cam: Camera = CAM_K, names=None) -> dict:
    return {n: [float(c) for c in cam.project(np.array([[*xy, 0.0]]))[0]]
            for n, xy in REFERENCE_POINTS.items() if names is None or n in names}


def _fit(tmp_path: Path, pts: dict, capsys, *flags: str):
    frame = tmp_path / "f.png"
    write_png(frame, np.zeros((720, 1280, 3), np.uint8))
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps({"points": pts}))
    code = main(["calib", "fit", str(pj), "--frame", str(frame), "--out", str(tmp_path / "calib.json"), *flags])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _kv(out: str, key: str) -> float:
    for line in out.splitlines():
        if line.startswith(key + "="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"{key} no está en la salida:\n{out}")


def _px(img: np.ndarray, uv) -> tuple[int, int, int]:
    u, v = np.round(uv).astype(int)
    return tuple(int(c) for c in img[v, u])


# ---------------------------------------------------------------- SC6
def test_sc6_cli_con_distorsion_curva_las_lineas(tmp_path, capsys):
    require_ffmpeg()
    code, out, err = _fit(tmp_path, _points(), capsys, "--distortion")
    assert code == 0
    k1 = _kv(out, "k1")
    assert abs(k1 - K_TRUE) < 0.01
    assert json.loads((tmp_path / "calib.json").read_text())["k1"] == k1
    assert "nota: k1≠0" in err
    for key in ("k1_fit", "reprojection_error_m_plain", "reprojection_error_px", "reprojection_error_px_plain",
                "loo_error_px", "loo_error_px_plain"):
        _kv(out, key)
    assert "con corrección" in out and "sin corrección" in out
    for line in out.splitlines():
        if line.startswith("corner "):
            _, name, u, v = line.split()
            true = CAM_K.project(np.array([[*REFERENCE_POINTS[name], 0.0]]))[0]
            assert np.linalg.norm(np.array([float(u[2:]), float(v[2:])]) - true) <= 1.0
    with VideoReader(tmp_path / "calib_control.png") as r:
        ctrl = next(iter(r)).image
    for xy in ((5.0, 0.0), (5.0, 3.05), (0.0, 10.0)):
        assert _px(ctrl, CAM_K.project(np.array([[*xy, 0.0]]))[0]) == MAGENTA, xy
    # el punto medio de la cuerda del fondo cercano queda a ~41,9 px de la curva: no es línea
    chord = (CAM_K.project(np.array([[0.0, 0.0, 0.0]]))[0] + CAM_K.project(np.array([[10.0, 0.0, 0.0]]))[0]) / 2
    assert _px(ctrl, chord) == (0, 0, 0)


def test_sc6_sin_distorsion_no_hay_claves_nuevas(tmp_path, capsys):
    require_ffmpeg()
    code, out, err = _fit(tmp_path, _points(Camera.default()), capsys)
    assert code == 0
    for key in ("k1=", "k1_fit=", "loo_error_px="):
        assert key not in out
    assert "nota: k1" not in err


# ---------------------------------------------------------------- SC7 (i, por la CLI)
def test_sc7_i_cli_con_cinco_puntos(tmp_path, capsys):
    pts = _points(Camera.default(), list(REFERENCE_POINTS)[:5])
    code, _, err = _fit(tmp_path, pts, capsys, "--distortion")
    assert code == 2
    assert "6" in err
    assert not (tmp_path / "calib.json").exists()
    assert not (tmp_path / "calib_control.png").exists()


# ---------------------------------------------------------------- SC8
@pytest.fixture(scope="module")
def calib_k() -> CourtCalibration:
    pts = {n: tuple(np.array(p) + np.random.default_rng(0).normal(0, 1, 2)) for n, p in _points().items()}
    c = CourtCalibration.from_points(pts, SIZE, distortion=True)
    assert c.k1 != 0.0
    return c


def test_sc8_refinado_con_k1_sobre_imagen_sin_lineas_falla_cerrado(calib_k):
    """T-271 (SC7 vi): ya no se rechaza `k1 ≠ 0` por la lente; sin líneas en la imagen falla por «líneas»."""
    gray = np.full((720, 1280), 128, np.uint8)
    out, report = refine_calibration(gray, calib_k)
    assert out is calib_k
    assert report.ok is False
    assert "líneas" in report.reason


def test_sc8_monitor_arranca_con_k1(calib_k):
    """T-271 (SC7 vi): el monitor admite `k1 ≠ 0` y fija muestras curvas."""
    mon = CameraMotionMonitor(calib_k)
    assert len(mon._S) >= 10
    assert mon._S.gain is not None


# ---------------------------------------------------------------- SC10
def test_sc10_nucleo_ligero(tmp_path):
    require_ffmpeg()
    frame = tmp_path / "f.png"
    write_png(frame, np.zeros((720, 1280, 3), np.uint8))
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps({"points": _points()}))
    code = (
        "import sys; from padel.cli import main; "
        f"r = main(['calib','fit',{str(pj)!r},'--frame',{str(frame)!r},'--out',{str(tmp_path / 'c.json')!r},"
        "'--distortion']); "
        "bad = [m for m in ('cv2','torch','PIL','matplotlib') if m in sys.modules]; "
        "print(r, bad)"
    )
    env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert res.stdout.strip().endswith("0 []"), res.stdout + res.stderr
