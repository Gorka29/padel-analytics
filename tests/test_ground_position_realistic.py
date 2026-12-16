"""T-038 (SC4–SC12): `ground_position` con cuerpos y cámaras realistas, medido contra la verdad de `padel.sim`.

Criterio de T-007 por variante (< 5 cm de media con tobillos, < 15 cm sólo con el bbox) sobre una rejilla que cubre
las dos mitades y las esquinas; las excepciones (pala sólo bbox ≤ 26 cm, tobillo a 5/11 cm con la fusión apagada) las
fijó el PO. Tiene su propia rejilla y calibración (no importa nada de `test_ground_position.py`).
"""

import numpy as np
import pytest

from padel.court import ANKLE_HEIGHT, CourtCalibration
from padel.sim import Camera, player_bbox, player_keypoints
from padel.tracking.players import _at_height, _axis_u_through, _one_ankle_ground, ground_position
from padel.types import PlayerDetection

R = [(float(x), float(y)) for x in np.linspace(0, 10, 21) for y in np.linspace(0, 20, 41)]
T007 = [(float(x), float(y)) for x in np.linspace(0, 10, 41) for y in np.linspace(0, 20, 81)]
E = [(float(x), float(y)) for x in list(np.linspace(0, 1, 21)) + list(np.linspace(9, 10, 21))
     for y in np.linspace(0, 1.5, 31)]

_CAMS = {
    "default": Camera.default(),
    "corner": Camera.corner(),
    "roll+": Camera.default().rotated(roll_deg=5.0),
    "roll-": Camera.default().rotated(roll_deg=-5.0),
}
_CACHE: dict[str, tuple] = {}


def setup(name):
    """(cámara simulada, calibración, cámara recuperada) de una de las cámaras del módulo."""
    if name not in _CACHE:
        cam = _CAMS[name]
        calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
        _CACHE[name] = (cam, calib, calib.camera())
    return _CACHE[name]


def _det(cam, xy, *, kp, height=1.8, width=0.7, ankle=ANKLE_HEIGHT, **body):
    return PlayerDetection(
        bbox=player_bbox(cam, xy, height, width, **body), conf=0.9,
        keypoints=player_keypoints(cam, xy, height, ankle_height=ankle) if kp else None)


def run(name, grid, mode, *, height=1.8, width=0.7, ankle=ANKLE_HEIGHT, only_clipped=False, **body):
    """Errores (m) de las detecciones que dan posición, y la lista de puntos con `None`.
    mode: 'off' (tobillos, fusión apagada), 'on' (tobillos, fusión encendida), 'bb' (sólo bbox)."""
    cam, calib, pc = setup(name)
    errs, nones = [], []
    for xy in grid:
        if only_clipped and (player_bbox(cam, xy, height, width) == player_bbox(cam, xy, height, width, clip=False)):
            continue
        g = ground_position(_det(cam, xy, kp=mode != "bb", height=height, width=width, ankle=ankle, **body),
                            calib, pc, fuse_bbox_base=mode == "on")
        if g is None:
            nones.append(xy)
        else:
            errs.append(float(np.linalg.norm(g - np.array(xy))))
    return np.array(errs), nones


# --- SC4: cuerpo nominal, cámara de T-007: no empeora -------------------------------------------------------------

@pytest.mark.parametrize("grid", [R, T007], ids=["R", "T007"])
def test_sc4_nominal_does_not_get_worse(grid):
    for mode in ("off", "on"):
        e, _ = run("default", grid, mode)
        assert e.max() < 0.001  # medido 0,00 cm (hoy 0)
    e, _ = run("default", grid, "bb")
    assert e.max() < 0.05 and e.mean() < 0.03  # medido máx. 3,43 / media 2,10 cm (hoy 3,74 / 1,56)


# --- SC5: fondo del cuerpo 0,3 m ----------------------------------------------------------------------------------

def test_sc5_body_depth():
    assert run("default", R, "off", depth=0.3)[0].mean() < 0.05  # 0,00
    assert run("default", R, "on", depth=0.3)[0].mean() < 0.05  # 3,39
    assert run("default", R, "bb", depth=0.3)[0].mean() < 0.15  # 13,62 (hoy 15,42)


# --- SC6: pala extendida 0,6 m (sólo bbox: límite físico fijado por el PO, techo 26 cm) -----------------------------

def test_sc6_paddle():
    means = {}
    for side in (1, -1):
        for mode in ("off", "on"):
            assert run("default", R, mode, paddle=0.6, paddle_side=side)[0].mean() < 0.05  # 0,00
        means[side] = run("default", R, "bb", paddle=0.6, paddle_side=side)[0].mean()
        assert means[side] <= 0.26  # 25,81 con cada lado (hoy 25,89); sin el umbral de 15 cm
    assert abs(means[1] - means[-1]) < 0.001  # el lado no se elige con una constante


# --- SC7: tobillo a 5 y a 11 cm ---------------------------------------------------------------------------------

@pytest.mark.parametrize("ankle", [0.05, 0.11])
def test_sc7_ankle_height(ankle):
    assert run("default", R, "on", ankle=ankle)[0].mean() < 0.05  # 3,39 y 3,43
    off = run("default", R, "off", ankle=ankle)[0]
    assert off.mean() > 0.05  # sin fusión se anota (6,77 y 6,84 cm), sin umbral: la fusión sí aporta


# --- SC8: alabeo ±5° -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["roll+", "roll-"])
def test_sc8_roll(name):
    cam = setup(name)[0]
    for mode in ("off", "on"):
        assert run(name, R, mode)[0].mean() < 0.05  # 0,00 y 0,02
    e, nones = run(name, R, "bb")
    assert e.mean() < 0.15  # 2,07 (hoy 7,15)
    assert len(nones) == 3
    # los None son los de los pies realmente fuera de la imagen (v de la base del bbox sin recortar)
    assert all(player_bbox(cam, xy, clip=False)[3] > cam.height - 1 for xy in nones)


# --- SC9: otros cuerpos con el bbox recortado en las esquinas cercanas -------------------------------------------

@pytest.mark.parametrize(("height", "width", "n_min"), [(1.65, 0.5, 30), (1.95, 0.9, 30)])
def test_sc9_other_bodies_clipped(height, width, n_min):
    for mode in ("off", "on"):
        e, _ = run("default", E, mode, height=height, width=width, only_clipped=True)
        assert len(e) >= n_min and e.mean() < 0.05  # 0,00
    e, _ = run("default", E, "bb", height=height, width=width, only_clipped=True)
    assert len(e) >= n_min
    assert e.mean() < 0.15  # 7,68 (39 puntos) y 5,13 (219); hoy 19,09 y 11,36


# --- SC10: cámara en la esquina -------------------------------------------------------------------------------------

def test_sc10_corner_camera():
    for mode in ("off", "on"):
        assert run("corner", R, mode)[0].mean() < 0.05  # 0,00 y 0,18
    assert run("corner", R, "bb")[0].mean() < 0.15  # 1,32 (hoy 17,33)


# --- Un solo tobillo con cámaras oblicuas (alabeo y esquina) ---------------------------------------------------------

@pytest.mark.parametrize("name", ["roll+", "roll-", "corner"])
@pytest.mark.parametrize("missing", [15, 16])
@pytest.mark.parametrize("fuse", [False, True])
def test_one_ankle_oblique_cameras(name, missing, fuse):
    # medido: ver diario (ronda de revisión), media y máx. en cm por cámara y tobillo quitado.
    cam, calib, pc = setup(name)
    errs = []
    for xy in R:
        det = _det(cam, xy, kp=True)
        if det.bbox[3] >= cam.height - 1:
            continue
        kps = [(u, v, 0.0) if i == missing else (u, v, c) for i, (u, v, c) in enumerate(det.keypoints)]
        g = ground_position(PlayerDetection(det.bbox, 0.9, kps), calib, pc, fuse_bbox_base=fuse)
        if g is not None:
            errs.append(float(np.linalg.norm(g - np.array(xy))))
    e = np.array(errs)
    assert len(e) > 800 and e.mean() < 0.05


def test_one_ankle_fallback_is_previous_path():
    """Con el rayo C→Gb paralelo a x de pista (d[1] = 0) se usa exactamente la u del eje por Gb en la fila v."""
    _, calib, pc = setup("default")
    Gb = np.array([pc.C[0] + 5.0, pc.C[1]])
    uv = (900.0, 700.0)
    expected = _at_height(calib, pc, [(_axis_u_through(calib, pc, Gb, uv[1]), uv[1])], ANKLE_HEIGHT)[0]
    assert np.array_equal(_one_ankle_ground(calib, pc, uv, Gb), expected)


# --- SC11: con la fusión apagada la salida es la de hoy, bit a bit -----------------------------------------------

_SC11 = [
    ("default", {}), ("default", {"depth": 0.3}),
    ("default", {"paddle": 0.6, "paddle_side": 1}), ("default", {"paddle": 0.6, "paddle_side": -1}),
    ("roll+", {}), ("roll-", {}), ("corner", {}),
    ("default", {"ankle": 0.05}), ("default", {"ankle": 0.11}),
    ("default", {"height": 1.65, "width": 0.5}), ("default", {"height": 1.95, "width": 0.9}),
]


@pytest.mark.parametrize(("name", "kw"), _SC11, ids=[f"{n}-{sorted(k.items())}" for n, k in _SC11])
def test_sc11_fusion_off_is_bit_identical(name, kw):
    cam, calib, pc = setup(name)
    n = 0
    for xy in R:
        det = _det(cam, xy, kp=True, **kw)
        if det.bbox[3] >= cam.height - 1:
            continue
        good = [(u, v) for u, v, c in (det.keypoints[15], det.keypoints[16]) if c >= 0.5]
        if len(good) != 2:
            continue
        expected = _at_height(calib, pc, good, ANKLE_HEIGHT).mean(axis=0)
        assert np.array_equal(ground_position(det, calib, pc), expected)
        assert np.array_equal(ground_position(det, calib, pc, fuse_bbox_base=False), expected)
        n += 1
    assert n > 800


# --- SC12: robustez de la fusión al ruido ---------------------------------------------------------------------------

def _noisy(name, fuse, *, ankle_noise, seed=0, passes=3, sigma=2.0):
    """Error medio (m) con ruido gaussiano en y2 del bbox (y, si `ankle_noise`, el mismo desplazamiento en los dos
    tobillos, como `add_ankle_noise`), con las mismas semillas para encendida y apagada."""
    cam, calib, pc = setup(name)
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(passes):
        for xy in R:
            det = _det(cam, xy, kp=True)
            x1, y1, x2, y2 = det.bbox
            dy2 = rng.normal(0, sigma)
            du, dv = rng.normal(0, sigma, 2) if ankle_noise else (0.0, 0.0)
            kps = [(u + du, v + dv, c) if i in (15, 16) else (u, v, c) for i, (u, v, c) in enumerate(det.keypoints)]
            g = ground_position(PlayerDetection((x1, y1, x2, y2 + dy2), 0.9, kps), calib, pc, fuse_bbox_base=fuse)
            if g is not None:
                errs.append(float(np.linalg.norm(g - np.array(xy))))
    return float(np.mean(errs))


def test_sc12_fusion_is_robust_to_noise():
    assert _noisy("default", True, ankle_noise=False) < 0.05  # 2,63 cm
    on, off = _noisy("default", True, ankle_noise=True), _noisy("default", False, ankle_noise=True)
    assert on <= off  # 9,43 frente a 10,58 cm
