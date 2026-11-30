"""Evaluación de los eventos de pelota (T-003) sobre golpes sintéticos.

Uso:
    .venv/bin/python scripts/experiments/ball_events_eval.py N SEMILLA [clave=valor ...]

SEMILLA puede ser un rango `0-7`: una fila por semilla y, al final, el total de falsos positivos.

Claves de `tests/ball_scenarios.random_shot`: noise_px, drop, friction, outliers.
Ejemplos: `20 2`, `20 7 noise_px=3.0 drop=0.25`, `10 7 friction=0.85`.
"""

import ast
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import evaluate, shots

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import track_ball

KEYS = ("bounce_recall", "bounce_pos_err_mean", "bounce_pos_err_p90", "bounce_time_err_max",
        "wall_recall", "wall_name_acc", "by_wall", "false_pos", "fp_kinds", "pred")


def main():
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    n = int(sys.argv[1])
    lo, _, hi = sys.argv[2].partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    kw = {k: ast.literal_eval(v) for k, v in (a.split("=") for a in sys.argv[3:])}
    total_fp = 0
    for seed in seeds:
        S = shots(n, seed=seed, **kw)
        t0 = time.time()
        r = evaluate(S, [track_ball(s.t, s.uv, calib).events for s in S])
        res = {k: round(r[k], 3) if isinstance(r[k], float) else r[k] for k in KEYS}
        total_fp += r["false_pos"]
        print(f"n={n} semilla={seed} {kw}: {res}  {(time.time() - t0) / n:.1f} s/golpe")
    if len(seeds) > 1:
        print(f"falsos positivos totales ({len(seeds)} semillas): {total_fp}")


if __name__ == "__main__":
    main()
