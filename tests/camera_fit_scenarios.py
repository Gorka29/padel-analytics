"""Escenarios de la cámara ajustada con puntos de altura (T-047), compartidos por los tests y
`scripts/experiments/camera_fit_eval.py`.

Sorteo fijo del diseño: `default_rng(semilla).normal(0, 1, (26, 2))`; las filas 0–11 son los puntos del suelo en el
orden de `REFERENCE_POINTS` y las 12–25 los de altura en el orden de `HEIGHT_POINTS`. Se sortean los 26 siempre.

Ejecutado como script (`python tests/camera_fit_scenarios.py`) escribe la referencia de `main` para SC8. Se generó
ANTES de tocar `court.py`: regenerarla con el código nuevo la vaciaría de contenido.
"""

from __future__ import annotations

import json
import platform
import tempfile
import warnings
from pathlib import Path

import numpy as np
from ball_scenarios import evaluate, shots

from padel.court import (
    HEIGHT_POINTS,
    REFERENCE_POINTS,
    CourtCalibration,
    _fit_camera,
    fit_homography,
)
from padel.sim import Camera
from padel.tracking.ball import track_ball

REFERENCE_PATH = Path(__file__).parent / "data" / "camera_fit_main_ref.json"
CAMERAS = {"default": Camera.default, "corner": Camera.corner}
SHIFTS = {"zero": (0.0, 0.0), "plus": (20.0, -15.0), "minus": (-20.0, 15.0)}  # punto principal (px)
POSTS = ("net_post_left_top", "net_post_right_top")
N_GROUND = len(REFERENCE_POINTS)  # 12
N_DRAW = 26  # 12 del suelo + 14 de altura


def click_noise(seed: int) -> np.ndarray:
    """Ruido de clics (px, sigma 1) de una semilla: siempre los 26, se vean o no."""
    return np.random.default_rng(seed).normal(0.0, 1.0, (N_DRAW, 2))


def visible(cam: Camera, uv) -> bool:
    """¿El punto proyectado SIN ruido cae dentro de `[0, ancho) × [0, alto)`?"""
    return bool(0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height)


def ground_clicks(cam: Camera, seed: int) -> dict[str, tuple[float, float]]:
    noise = click_noise(seed)
    out = {}
    for i, (name, uv) in enumerate(cam.reference_image_points().items()):
        if visible(cam, uv):
            out[name] = (float(uv[0] + noise[i, 0]), float(uv[1] + noise[i, 1]))
    return out


def shifted(cam: Camera, du: float, dv: float) -> Camera:
    """Copia de la cámara con el punto principal desplazado (du, dv) px del centro."""
    K = cam.K.copy()
    K[0, 2] += du
    K[1, 2] += dv
    return Camera(K=K, R=cam.R, C=cam.C, width=cam.width, height=cam.height)


def true_camera(name: str, shift: str) -> Camera:
    return shifted(CAMERAS[name](), *SHIFTS[shift])


def height_clicks(cam: Camera, seed: int, names=None, dz: float = 0.0) -> dict[str, tuple[float, float]]:
    """Clics de los puntos de altura visibles (`names` restringe; el sorteo no cambia). Con `dz` la altura REAL de
    cada punto es la nominal ± `dz` m (`default_rng([semilla, 47])`); la calibración sigue usando la nominal."""
    noise = click_noise(seed)
    delta = np.random.default_rng([seed, 47]).choice([-dz, dz], len(HEIGHT_POINTS)) if dz else None
    out = {}
    for i, (name, xyz) in enumerate(HEIGHT_POINTS.items()):
        if names is not None and name not in names:
            continue
        x, y, z = xyz
        if delta is not None:
            z += float(delta[i])
        uv = cam.project(np.array([x, y, z]))[0]
        if visible(cam, uv):
            j = N_GROUND + i
            out[name] = (float(uv[0] + noise[j, 0]), float(uv[1] + noise[j, 1]))
    return out


def calibrate(cam: Camera, seed: int, heights: bool = True, names=None, dz: float = 0.0):
    """`(calibración, avisos)` con los clics de la semilla `seed`."""
    hp = height_clicks(cam, seed, names, dz) if heights else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calib = CourtCalibration.from_points(ground_clicks(cam, seed), image_size=(cam.width, cam.height),
                                             height_points=hp)
    return calib, [str(w.message) for w in caught]


def pp_error(calib: CourtCalibration, cam: Camera) -> float:
    """Distancia (px) entre el punto principal de `calib.camera()` y el verdadero."""
    return float(np.linalg.norm(calib.camera().K[:2, 2] - cam.K[:2, 2]))


def shot_events(args) -> list:
    """Golpes `shots(20, seed)` vistos por `cam` y sus eventos con `calib`. Trabajo independiente para un pool."""
    cam, calib, shot_seed = args
    s = shots(20, seed=shot_seed, cam=cam)
    return [(x, track_ball(x.t, x.uv, calib).events) for x in s]


def event_metrics(pairs) -> dict:
    """`ball_scenarios.evaluate` sobre la concatenación de los pares `(golpe, eventos)`."""
    return evaluate([s for s, _ in pairs], [e for _, e in pairs])


def failures(m: dict, pp: float) -> list[str]:
    """Umbrales de SC1 que se incumplen (lista vacía = cumple)."""
    out = []
    if not m["bounce_recall"] >= 0.95:
        out.append("botes")
    if not m["bounce_pos_err_mean"] <= 0.10:
        out.append("error de bote")
    if not m["wall_recall"] >= 0.90:
        out.append("paredes")
    if not m["false_pos"] <= 4:
        out.append("FP")
    if not pp <= 10.0:
        out.append("punto principal")
    return out


def bad_clicks(cam: Camera, seed: int, offset_px: float = 40.0):
    """SC7: `(etiqueta, suelo, altura)` con un solo clic desplazado `offset_px` (cada punto, 8 direcciones) y, al
    final, con los de altura con izquierda y derecha cambiadas en todos a la vez."""
    ground, height = ground_clicks(cam, seed), height_clicks(cam, seed)
    for name in [*ground, *height]:
        for k in range(8):
            a = k * np.pi / 4
            d = offset_px * np.array([np.cos(a), np.sin(a)])
            g, h = dict(ground), dict(height)
            target = g if name in g else h
            target[name] = (target[name][0] + d[0], target[name][1] + d[1])
            yield f"{name} dir {45 * k}", g, h
    yield "izquierda-derecha", ground, {mirrored(n): uv for n, uv in height.items()}


def mirrored(name: str) -> str:
    return name.replace("left", "\0").replace("right", "left").replace("\0", "right")


def direct_fit(ground: dict, height: dict, size=(1280, 720)):
    """`_fit_camera` sin el resto de `from_points` (sin el Monte Carlo de la homografía): `(cámara, CameraFit)`."""
    g_court = np.array([REFERENCE_POINTS[n] for n in ground], float)
    g_img = np.array(list(ground.values()), float)
    H = fit_homography(g_img, g_court)
    xyz = np.vstack([np.c_[g_court, np.zeros(len(g_court))],
                     np.array([HEIGHT_POINTS[n] for n in height], float).reshape(-1, 3)])
    img = np.vstack([g_img, np.array(list(height.values()), float).reshape(-1, 2)])
    return _fit_camera(np.linalg.inv(H), xyz, img, size)


def platform_id() -> list[str]:
    return [platform.system(), platform.machine(), np.__version__]


def calib_snapshot(calib: CourtCalibration) -> dict:
    """Todo lo observable de una calibración: los bytes de `save` y `K, R, t, C` de `camera()`."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "calib.json"
        calib.save(p)
        text = p.read_text()
    cam = calib.camera()
    return {"saved": text, "H": calib.H_img2court.tolist(), "K": cam.K.tolist(), "R": cam.R.tolist(),
            "t": cam.t.tolist(), "C": cam.C.tolist()}


def reference_payload() -> dict:
    """Entradas y salidas de `from_points` y `load` sin puntos de altura, con el código en ejecución."""
    cases = {}
    for name, make in CAMERAS.items():
        cam = make()
        clicks = ground_clicks(cam, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            calib = CourtCalibration.from_points(clicks, image_size=(cam.width, cam.height))
        cases[name] = {"clicks": clicks, "out": calib_snapshot(calib)}
    base = json.loads(cases["default"]["out"]["saved"])
    old = {  # formatos antiguos de calib.json: sin `k1` ni `ground_error_1px_m`, y el de `image_points`
        "homography": {"H_img2court": base["H_img2court"], "reprojection_error_m": base["reprojection_error_m"],
                       "image_size": base["image_size"]},
        "image_points": {"image_points": cases["default"]["clicks"], "image_size": base["image_size"]},
    }
    loaded = {}
    for key, data in old.items():
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "old.json"
            p.write_text(json.dumps(data))
            loaded[key] = {"file": data, "out": calib_snapshot(CourtCalibration.load(p))}
    return {"platform": platform_id(), "cases": cases, "old": loaded}


if __name__ == "__main__":
    REFERENCE_PATH.write_text(json.dumps(reference_payload(), indent=1) + "\n")
    print(REFERENCE_PATH)
