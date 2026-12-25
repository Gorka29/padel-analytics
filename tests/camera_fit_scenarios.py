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

from padel.court import REFERENCE_POINTS, CourtCalibration
from padel.sim import Camera

REFERENCE_PATH = Path(__file__).parent / "data" / "camera_fit_main_ref.json"
CAMERAS = {"default": Camera.default, "corner": Camera.corner}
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
