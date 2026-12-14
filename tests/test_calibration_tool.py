"""Tests de `padel calib` (T-034) contra `padel.sim` (ground truth)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_video import _gen, require_ffmpeg

from padel.calibration import write_png
from padel.cli import main
from padel.court import REFERENCE_POINTS, CourtCalibration
from padel.sim import Camera
from padel.video import VideoReader

CAM = Camera.default()
SIZE = (1280, 720)


@pytest.fixture(scope="module")
def video_a(tmp_path_factory):
    require_ffmpeg()
    p = tmp_path_factory.mktemp("calib_video") / "a.mp4"
    _gen(p, "25")
    return p


def _frame_png(tmp_path: Path) -> Path:
    p = tmp_path / "f.png"
    write_png(p, np.zeros((720, 1280, 3), np.uint8))
    return p


def _write_points(tmp_path: Path, pts: dict, *, extra: dict | None = None) -> Path:
    data = {"points": {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in pts.items()},
            **(extra or {})}
    p = tmp_path / "p.json"
    p.write_text(json.dumps(data))
    return p


def _noisy(seed: int) -> dict:
    ref = CAM.reference_image_points()
    noise = np.random.default_rng(seed).normal(0, 1, (len(ref), 2))
    return {n: tuple(np.array(uv) + noise[i]) for i, (n, uv) in enumerate(ref.items())}


def _fit(tmp_path: Path, pts: dict, capsys, **kw):
    frame = _frame_png(tmp_path)
    pj = _write_points(tmp_path, pts, **kw)
    code = main(["calib", "fit", str(pj), "--frame", str(frame), "--out", str(tmp_path / "calib.json")])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _kv(out: str, key: str) -> float:
    for line in out.splitlines():
        if line.startswith(key + "="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"{key} no está en la salida:\n{out}")


# ---------- frame ----------

def test_sc1_frame(video_a, tmp_path, capsys):
    png, pj = tmp_path / "f.png", tmp_path / "p.json"
    code = main(["calib", "frame", str(video_a), "--t", "1.0", "--out", str(png), "--points", str(pj)])
    out = capsys.readouterr().out
    assert code == 0
    assert "k=25" in out
    with VideoReader(video_a) as r:
        ref = next(f.image for f in r if f.index == 25)
    with VideoReader(png) as r:
        got = next(iter(r)).image
    assert np.array_equal(got, ref)
    tpl = json.loads(pj.read_text())
    assert list(tpl["points"]) == list(REFERENCE_POINTS)
    assert all(v is None for v in tpl["points"].values())
    assert tpl["image_size"] == [640, 360]


@pytest.mark.parametrize("t", ["2.98", "-1", "nan"])
def test_sc2_t_invalido(video_a, tmp_path, capsys, t):
    png, pj = tmp_path / "f.png", tmp_path / "p.json"
    code = main(["calib", "frame", str(video_a), f"--t={t}", "--out", str(png), "--points", str(pj)])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("error:") and "t=" in err
    assert not png.exists() and not pj.exists()


def test_sc2_no_pisa_plantilla(video_a, tmp_path, capsys):
    png, pj = tmp_path / "f.png", tmp_path / "p.json"
    pj.write_text('{"mia": 1}')
    argv = ["calib", "frame", str(video_a), "--t", "0.5", "--out", str(png), "--points", str(pj)]
    assert main(argv) == 2
    assert "--force" in capsys.readouterr().err
    assert pj.read_bytes() == b'{"mia": 1}'
    assert not png.exists()
    assert main([*argv, "--force"]) == 0
    assert "image_size" in pj.read_text()


# ---------- png ----------

def test_sc3_write_png_roundtrip(tmp_path):
    require_ffmpeg()
    img = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    p = tmp_path / "r.png"
    write_png(p, img)
    with VideoReader(p) as r:
        assert np.array_equal(next(iter(r)).image, img)


# ---------- fit ----------

@pytest.mark.parametrize("seed", range(5))
def test_sc4_sc5_fit_con_ruido(tmp_path, capsys, seed):
    require_ffmpeg()
    pts = _noisy(seed)
    code, out, _ = _fit(tmp_path, pts, capsys)
    assert code == 0
    ref = CourtCalibration.from_points(pts, SIZE)
    assert _kv(out, "reprojection_error_m") == ref.reprojection_error_m
    assert _kv(out, "ground_error_1px_m") == ref.ground_error_1px_m
    grid = np.array([(x, y) for x in np.linspace(0, 10, 11) for y in np.linspace(0, 20, 21)])
    loaded = CourtCalibration.load(tmp_path / "calib.json")
    err = np.linalg.norm(loaded.to_court(CAM.project(grid)) - grid, axis=1).mean()
    print(f"seed={seed} reproj={ref.reprojection_error_m!r} ground1px={ref.ground_error_1px_m!r} suelo={err:.4f}")
    assert err < 0.05
    if seed == 0:  # SC7
        assert np.abs(loaded.H_img2court - ref.H_img2court).max() <= 1e-9
        assert loaded.image_size == SIZE


def test_sc6_esquinas_y_control(tmp_path, capsys):
    require_ffmpeg()
    code, out, _ = _fit(tmp_path, CAM.reference_image_points(), capsys)
    assert code == 0
    corners = {}
    for line in out.splitlines():
        if line.startswith("corner "):
            _, name, u, v = line.split()
            corners[name] = (float(u[2:]), float(v[2:]))
    assert set(corners) == {"near_left", "near_right", "far_left", "far_right"}
    with VideoReader(tmp_path / "calib_control.png") as r:
        ctrl = next(iter(r)).image
    for name, uv in corners.items():
        true = CAM.project(np.array([*REFERENCE_POINTS[name], 0.0]))[0]
        assert np.linalg.norm(np.array(uv) - true) <= 1.0
        u, v = np.round(true).astype(int)
        assert tuple(ctrl[v, u]) == (255, 0, 255), name
    u, v = np.round(CAM.project(np.array([[5.0, 10.0, 0.0]]))[0]).astype(int)
    assert tuple(ctrl[v, u]) == (255, 0, 255)
    u, v = np.round(CAM.project(np.array([[2.5, 6.5, 0.0]]))[0]).astype(int)
    assert tuple(ctrl[v, u]) == (0, 0, 0)


# ---------- entradas inválidas ----------

# El diseño proponía los 7 puntos de la mitad cercana, pero con ellos ground_error_1px_m = 0,0435 m (sin aviso);
# se usan los 4 de las dos líneas más cercanas a la cámara: 0,1229 m (> 0,10, umbral sin tocar).
NEAR4 = ("near_left", "near_right", "service_near_left", "service_near_right")


def _subset(names) -> dict:
    ref = CAM.reference_image_points()
    return {n: ref[n] for n in names}


@pytest.mark.parametrize("case,expect", [
    ("nombre", "centre"),
    ("tres", "≥ 4"),
    ("alineados", "degenerados"),
    ("u_solo", "near_left"),
    ("texto", "near_left"),
    ("fuera", "near_right"),
    ("tamano", "image_size"),
])
def test_sc8_invalidos(tmp_path, capsys, case, expect):
    require_ffmpeg()
    pts: dict = dict(CAM.reference_image_points())
    extra = None
    if case == "nombre":
        pts["centre"] = (100.0, 100.0)
    elif case == "tres":
        pts = _subset(["near_left", "near_right", "far_left"])
    elif case == "alineados":
        pts = _subset(["near_left", "service_near_left", "net_left", "far_left"])
    elif case == "u_solo":
        pts["near_left"] = [100.0]
    elif case == "texto":
        pts["near_left"] = "a"
    elif case == "fuera":
        pts["near_right"] = (1281.0, 600.0)
    elif case == "tamano":
        extra = {"image_size": [640, 360]}
    code, _out, err = _fit(tmp_path, pts, capsys, extra=extra)
    assert code == 2
    assert expect in err
    assert not (tmp_path / "calib.json").exists()
    assert not (tmp_path / "calib_control.png").exists()


def test_sc8_json_roto(tmp_path, capsys):
    require_ffmpeg()
    frame = _frame_png(tmp_path)
    bad = tmp_path / "p.json"
    bad.write_text("{no es json")
    code = main(["calib", "fit", str(bad), "--frame", str(frame), "--out", str(tmp_path / "calib.json")])
    assert code == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "calib.json").exists()


def test_sc9_aviso_poco_fiable(tmp_path, capsys):
    require_ffmpeg()
    code, out, err = _fit(tmp_path, _subset(NEAR4), capsys)
    assert code == 0
    assert "AVISO:" in err and "poco fiable" in err
    assert (tmp_path / "calib.json").exists()
    g = _kv(out, "ground_error_1px_m")
    print(f"SC9 ground_error_1px_m={g!r}")
    assert g > 0.10


def test_sc10_sin_pantalla_ni_dependencias(tmp_path):
    require_ffmpeg()
    frame = _frame_png(tmp_path)
    pj = _write_points(tmp_path, CAM.reference_image_points())
    code = (
        "import sys; from padel.cli import main; "
        f"r = main(['calib','fit',{str(pj)!r},'--frame',{str(frame)!r},'--out',{str(tmp_path / 'c.json')!r}]); "
        "bad = [m for m in ('cv2','torch','PIL','matplotlib','tkinter') if m in sys.modules]; "
        "print(r, bad)"
    )
    env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert res.stdout.strip().endswith("0 []"), res.stdout + res.stderr


# ---------- revisión (MEDIUM) ----------

def test_reproyeccion_fuera_de_imagen_no_pinta_bandas(tmp_path):
    """Una reproyección con v negativo no debe pintar una banda roja (slice con índice negativo)."""
    from padel.calibration import fit_points, render_control

    ref = CAM.reference_image_points()
    shifted = {n: (u, v - 650.0) for n, (u, v) in ref.items()}  # los puntos lejanos caen en v < 0
    calib, _ = fit_points(shifted, SIZE)
    img = render_control(np.zeros((720, 1280, 3), np.uint8), calib, ref)
    red = int(((img == (255, 0, 0)).all(axis=2)).sum())
    assert red <= 12 * 9, red


def test_control_inalcanzable_no_deja_calib(tmp_path, capsys):
    require_ffmpeg()
    frame = _frame_png(tmp_path)
    pj = _write_points(tmp_path, CAM.reference_image_points())
    out = tmp_path / "calib.json"
    code = main(["calib", "fit", str(pj), "--frame", str(frame), "--out", str(out),
                 "--control", str(tmp_path / "no" / "dir" / "c.png")])
    assert code == 2
    assert "error:" in capsys.readouterr().err
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.png", "p.json"]


def test_ffmpeg_ausente_codigo_2(tmp_path, monkeypatch, capsys):
    frame = _frame_png(tmp_path)
    pj = _write_points(tmp_path, CAM.reference_image_points())
    vacio = tmp_path / "vacio"
    vacio.mkdir()
    monkeypatch.setenv("PATH", str(vacio))
    code = main(["calib", "fit", str(pj), "--frame", str(frame), "--out", str(tmp_path / "calib.json")])
    assert code == 2
    assert "ffprobe" in capsys.readouterr().err
    assert not (tmp_path / "calib.json").exists()


def test_cuatro_puntos_matiza_error_de_reproyeccion(tmp_path, capsys):
    require_ffmpeg()
    four = _subset(["near_left", "near_right", "far_left", "far_right"])
    code, out, _ = _fit(tmp_path, four, capsys)
    assert code == 0
    assert "exactamente 4 puntos" in out
    assert "imagen de control" in out
    assert _kv(out, "reprojection_error_m") < 1e-6


# ---------- orientación invertida (etiquetas cambiadas) ----------

def _mirror(pts: dict, axis: int, only: set[str] | None = None) -> dict:
    """Intercambia los clics entre cada nombre y su simétrico (axis 0: izquierda/derecha; 1: cerca/lejos)."""
    from padel.court import COURT_LENGTH, COURT_WIDTH
    size = (COURT_WIDTH, COURT_LENGTH)[axis]
    by_xy = {(round(x, 6), round(y, 6)): n for n, (x, y) in REFERENCE_POINTS.items()}
    out = {}
    for n, uv in pts.items():
        x, y = REFERENCE_POINTS[n]
        xy = [x, y]
        if only is None or n in only:
            xy[axis] = size - xy[axis]
        out[by_xy[(round(xy[0], 6), round(xy[1], 6))]] = uv
    return out


CORNERS = ("near_left", "near_right", "far_left", "far_right")


@pytest.mark.parametrize("case", ["lr12", "nf12", "cruzadas4"])
def test_orientacion_invertida_rechazada(tmp_path, capsys, case):
    require_ffmpeg()
    if case == "lr12":
        pts = _mirror(CAM.reference_image_points(), 0)
    elif case == "nf12":
        pts = _mirror(CAM.reference_image_points(), 1)
    else:
        pts = _mirror(_subset(CORNERS), 0)
    code, _out, err = _fit(tmp_path, pts, capsys)
    assert code == 2
    assert "orientación invertida" in err
    assert not (tmp_path / "calib.json").exists()
    assert not (tmp_path / "calib_control.png").exists()


def test_doce_bien_etiquetados_y_dos_cambiados(tmp_path, capsys):
    require_ffmpeg()
    code, _out, err = _fit(tmp_path, CAM.reference_image_points(), capsys)
    assert code == 0 and "orientación" not in err
    swapped = _mirror(CAM.reference_image_points(), 0, only={"service_far_left", "service_far_right"})
    code, _out, err = _fit(tmp_path, swapped, capsys)
    assert code == 0
    assert "AVISO:" in err
