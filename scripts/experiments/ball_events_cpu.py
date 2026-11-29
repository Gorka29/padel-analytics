"""Tiempo de CPU por golpe del detector de eventos de pelota (criterio de T-028).

Uso:
    .venv/bin/python scripts/experiments/ball_events_cpu.py [N] [SEMILLAS...]

Por defecto 20 golpes de cada semilla 0, 2, 5 y 7, en serie y en un solo proceso. El núcleo
compilado se calienta antes con un golpe aparte, así que la compilación de numba no cuenta.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import shots

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import track_ball


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    seeds = [int(a) for a in sys.argv[2:]] or [0, 2, 5, 7]
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    warm = shots(1, seed=99)[0]
    track_ball(warm.t, warm.uv, calib)
    total, count, worst = 0.0, 0, 0.0
    for seed in seeds:
        per = []
        for s in shots(n, seed=seed):
            t0 = time.process_time()
            track_ball(s.t, s.uv, calib)
            per.append(time.process_time() - t0)
        total += sum(per)
        count += len(per)
        worst = max(worst, max(per))
        print(f"semilla {seed}: {sum(per) / len(per):.3f} s CPU/golpe (máx. {max(per):.2f})")
    print(f"total: {total / count:.3f} s CPU/golpe en {count} golpes; peor golpe {worst:.2f} s")


if __name__ == "__main__":
    main()
