"""T-038: tabla de `ground_position` con cuerpos y cámaras realistas (fuera del gate).

Imprime, por variante y modo (kp off = tobillos con la fusión apagada, kp on = tobillos con
`fuse_bbox_base=True`, bb = sólo bbox), el error medio, el máximo (cm) y el nº de `None` sobre la misma
rejilla y calibración que `tests/test_ground_position_realistic.py`. Es la tabla del diario
`docs/progress/T-038.md`. Uso: `.venv/bin/python scripts/research/t038_variants.py`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from padel.court import CourtCalibration
from padel.sim import Camera, player_bbox, player_keypoints
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

GRID_R = [(float(x), float(y)) for x in np.linspace(0, 10, 21) for y in np.linspace(0, 20, 41)]
GRID_E = [(float(x), float(y)) for x in list(np.linspace(0, 1, 21)) + list(np.linspace(9, 10, 21))
          for y in np.linspace(0, 1.5, 31)]
GRID_T007 = [(float(x), float(y)) for x in np.linspace(0, 10, 41) for y in np.linspace(0, 20, 81)]


def setup(cam: Camera):
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    return calib, calib.camera()


def detection(cam, xy, *, with_kp, height=1.8, width=0.7, ankle_height=0.08, body=None):
    bb = player_bbox(cam, xy, height, width, **(body or {}))
    kp = player_keypoints(cam, xy, height, ankle_height=ankle_height) if with_kp else None
    return PlayerDetection(bbox=bb, conf=0.9, keypoints=kp)


def measure(cam, grid, *, mode, height=1.8, width=0.7, ankle_height=0.08, body=None, only_clipped=False):
    """(media m, máx m, nº None, nº puntos) de la variante en el modo `off` | `on` | `bb`."""
    calib, pc = setup(cam)
    err, none = [], 0
    for xy in grid:
        if only_clipped and player_bbox(cam, xy, height, width) == player_bbox(cam, xy, height, width, clip=False):
            continue
        det = detection(cam, xy, with_kp=mode != "bb", height=height, width=width,
                        ankle_height=ankle_height, body=body)
        g = ground_position(det, calib, pc, fuse_bbox_base=(mode == "on"))
        if g is None:
            none += 1
        else:
            err.append(float(np.linalg.norm(g - np.array(xy))))
    e = np.array(err)
    return float(e.mean()), float(e.max()), none, len(err) + none


def variants():
    d, c = Camera.default(), Camera.corner()
    return [
        ("nominal (T-007 41x81)", {"cam": d, "grid": GRID_T007}),
        ("nominal", {"cam": d, "grid": GRID_R}),
        ("fondo 0,3 m", {"cam": d, "grid": GRID_R, "body": {"depth": 0.3}}),
        ("pala +1 0,6 m", {"cam": d, "grid": GRID_R, "body": {"paddle": 0.6, "paddle_side": 1}}),
        ("pala -1 0,6 m", {"cam": d, "grid": GRID_R, "body": {"paddle": 0.6, "paddle_side": -1}}),
        ("tobillo 5 cm", {"cam": d, "grid": GRID_R, "ankle_height": 0.05}),
        ("tobillo 11 cm", {"cam": d, "grid": GRID_R, "ankle_height": 0.11}),
        ("roll +5", {"cam": d.rotated(roll_deg=5.0), "grid": GRID_R}),
        ("roll -5", {"cam": d.rotated(roll_deg=-5.0), "grid": GRID_R}),
        ("cuerpo 1,65x0,5 recortado", {"cam": d, "grid": GRID_E, "height": 1.65, "width": 0.5, "only_clipped": True}),
        ("cuerpo 1,95x0,9 recortado", {"cam": d, "grid": GRID_E, "height": 1.95, "width": 0.9, "only_clipped": True}),
        ("cámara esquina", {"cam": c, "grid": GRID_R}),
        ("guiñada 45 (sin umbral)", {"cam": d, "grid": GRID_R, "body": {"yaw_deg": 45.0, "depth": 0.0}}),
        ("guiñada 90 (sin umbral)", {"cam": d, "grid": GRID_R, "body": {"yaw_deg": 90.0, "depth": 0.0}}),
    ]


def main() -> None:
    t0 = time.time()
    print(f"{'variante':30s} {'n':>5s} | {'kp off':>20s} | {'kp on':>20s} | {'bb':>20s}")
    for name, kw in variants():
        cells = []
        for mode in ("off", "on", "bb"):
            m, mx, nn, n = measure(mode=mode, **kw)
            cells.append(f"{m * 100:6.2f} {mx * 100:6.2f} {nn:3d}N")
        print(f"{name:30s} {n:5d} | " + " | ".join(f"{c:>20s}" for c in cells))
    print(f"(media cm, máx cm, nº None) — {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
