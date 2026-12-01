"""Puntos buenos que `_reject_outliers` quita (T-213, sólo medida).

Uso:
    .venv/bin/python scripts/experiments/ball_events_rejects.py N SEMILLA [clave=valor ...]

SEMILLA puede ser un rango `0-7`. Para cada golpe se ejecuta el segmentador y el rechazo por
residuo igual que `_segment_run` y se listan los puntos quitados que NO son outliers inyectados
(error de la detección respecto a la proyección real <= 3 × noise_px), con su distancia en
fotogramas al contacto real más cercano. Es una medida: no cambia ningún umbral.
"""

import ast
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import FPS, shots

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball_events import (
    EventParams,
    _reject_outliers,
    _segment_obs,
    fit_chain,
    split_runs,
)


def main():
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    pc = calib.camera()
    n = int(sys.argv[1])
    lo, _, hi = sys.argv[2].partition("-")
    kw = {k: ast.literal_eval(v) for k, v in (a.split("=") for a in sys.argv[3:])}
    noise = kw.get("noise_px", 1.0)
    prm = EventParams()
    total = near = 0
    for seed in range(int(lo), int(hi or lo) + 1):
        for i, s in enumerate(shots(n, seed=seed, **kw)):
            true_uv = cam.project(s.xyz)
            ev_f = np.array([e.t * FPS for e in s.events])
            for r in split_runs(s.uv, prm.split_gap_frames):
                res = _segment_obs(pc, s.t[r], s.uv[r], FPS, prm)
                if res is None or not res[0]:
                    continue
                contacts, _sigma, _seg, tv, uvv = res
                final = fit_chain(pc, tv, uvv, contacts, prm.reweight_iters)
                if not final.ok:
                    continue
                keep = _reject_outliers(pc, tv, uvv, final, prm)
                for k in np.flatnonzero(~keep):
                    f = round(tv[k] * FPS)
                    if f >= len(true_uv) or np.linalg.norm(uvv[k] - true_uv[f]) > 3 * noise:
                        continue  # outlier inyectado
                    d = float(np.min(np.abs(ev_f - tv[k] * FPS))) if len(ev_f) else float("nan")
                    total += 1
                    near += d <= 2
                    print(f"semilla {seed} golpe {i:2d}: f{tv[k] * FPS:6.1f} quitado, "
                          f"a {d:4.1f} f del contacto real más cercano")
    print(f"TOTAL puntos buenos quitados: {total} (a <= 2 f de un contacto real: {near})")


if __name__ == "__main__":
    main()
