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
from padel.sim import Camera, player_bbox, player_keypoints
from padel.tracking.ball import track_ball
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

REFERENCE_PATH = Path(__file__).parent / "data" / "camera_fit_main_ref.json"
CAMERAS = {"default": Camera.default, "corner": Camera.corner}
SHIFTS = {"zero": (0.0, 0.0), "plus": (20.0, -15.0), "minus": (-20.0, 15.0)}  # punto principal (px)
POSTS = ("net_post_left_top", "net_post_right_top")
N_GROUND = len(REFERENCE_POINTS)  # 12
N_DRAW = 26  # 12 del suelo + 14 de altura


def click_noise(seed: int | None) -> np.ndarray:
    """Ruido de clics (px, sigma 1) de una semilla: siempre los 26, se vean o no. `None`: clics exactos."""
    if seed is None:
        return np.zeros((N_DRAW, 2))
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


def height_clicks(cam: Camera, seed: int, names=None, dz: float = 0.0,
                  bias: float = 0.0) -> dict[str, tuple[float, float]]:
    """Clics de los puntos de altura visibles (`names` restringe; el sorteo no cambia). Con `dz` la altura REAL de
    cada punto es la nominal ± `dz` m (`default_rng([semilla, 47])`) y con `bias`, la nominal + `bias` m en todos; la
    calibración sigue usando la nominal."""
    noise = click_noise(seed)
    delta = np.random.default_rng([seed, 47]).choice([-dz, dz], len(HEIGHT_POINTS)) if dz else None
    out = {}
    for i, (name, xyz) in enumerate(HEIGHT_POINTS.items()):
        if names is not None and name not in names:
            continue
        x, y, z = xyz
        z += bias
        if delta is not None:
            z += float(delta[i])
        uv = cam.project(np.array([x, y, z]))[0]
        if visible(cam, uv):
            j = N_GROUND + i
            out[name] = (float(uv[0] + noise[j, 0]), float(uv[1] + noise[j, 1]))
    return out


def calibrate(cam: Camera, seed: int, heights: bool = True, names=None, dz: float = 0.0, bias: float = 0.0):
    """`(calibración, avisos)` con los clics de la semilla `seed`."""
    hp = height_clicks(cam, seed, names, dz, bias) if heights else None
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


CORNERS = ("near_left", "near_right", "far_left", "far_right")


def few_point_cases(cam: Camera, seed: int, ks=None, offset_px: float = 40.0):
    """SC15: `(etiqueta, suelo, altura)` con pocos puntos y un solo clic desplazado `offset_px` (cada punto usado, 8
    direcciones). Alturas: las `k` primeras de `default_rng([semilla, 48]).permutation(nº visibles)` sobre las
    visibles (`ks` restringe `k`; por defecto de 1 a todas); suelo: las 4 esquinas o los 12."""
    all_ground, all_height = ground_clicks(cam, seed), height_clicks(cam, seed)
    visible_names = list(all_height)
    order = np.random.default_rng([seed, 48]).permutation(len(visible_names))
    for k in ks or range(1, len(visible_names) + 1):
        chosen = {visible_names[i] for i in order[:k]}
        height = {n: uv for n, uv in all_height.items() if n in chosen}
        for ground in ({n: uv for n, uv in all_ground.items() if n in CORNERS}, all_ground):
            for name in [*ground, *height]:
                for d in range(8):
                    a = d * np.pi / 4
                    g, h = dict(ground), dict(height)
                    target = g if name in g else h
                    target[name] = (target[name][0] + offset_px * np.cos(a), target[name][1] + offset_px * np.sin(a))
                    yield f"k={k} suelo={len(ground)} {name} dir {45 * d}", g, h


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


def ground_position_delta(cam: Camera, seeds, grid) -> dict[bool, list[dict]]:
    """SC12: punto de apoyo (`ground_position`) con la cámara ajustada frente a la de hoy, mismos clics, en los puntos
    `grid`. Por `tobillos` (con o sin), una fila por semilla: `mean` y `max` = error de la ajustada − error de hoy (m),
    `n` = puntos con posición en la ajustada."""
    dets = {ankles: [(xy, PlayerDetection(bbox=player_bbox(cam, xy), conf=0.9,
                                          keypoints=player_keypoints(cam, xy) if ankles else None))
                     for xy in grid] for ankles in (True, False)}
    out = {ankles: [] for ankles in dets}
    for seed in seeds:
        fitted, _ = calibrate(cam, seed)
        today, _ = calibrate(cam, seed, heights=False)
        assert fitted.camera_fit.ok, (seed, fitted.camera_fit)
        for ankles, cases in dets.items():
            errs = []
            for calib in (fitted, today):
                pc = calib.camera()
                got = [(xy, ground_position(det, calib, pc)) for xy, det in cases]
                errs.append([np.linalg.norm(g - np.array(xy)) for xy, g in got if g is not None])
            out[ankles].append({"seed": seed, "n": len(errs[0]), "mean": float(np.mean(errs[0]) - np.mean(errs[1])),
                                "max": float(np.max(errs[0]) - np.max(errs[1]))})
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
