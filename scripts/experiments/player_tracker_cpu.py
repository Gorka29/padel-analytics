"""CPU de `track_players` con y sin descriptores de apariencia (T-009, criterio (g)).

Rally de 60 s (`player_scenarios.rally`), `time.process_time`, mediana de 5 repeticiones en la misma
sesión. Imprime las dos medianas y el cociente (criterio: ≤ 2,0). Uso:

    .venv/bin/python scripts/experiments/player_tracker_cpu.py
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from player_scenarios import add_ankle_noise, add_descriptors, detections, rally

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players

REPS = 5


def median_cpu(calib, frames, **kw) -> float:
    runs = []
    for _ in range(REPS):
        t0 = time.process_time()
        track_players(calib, frames, **kw)
        runs.append(time.process_time() - t0)
    return statistics.median(runs)


def main(seconds: float = 60.0, mode: str = "ruidosos") -> float:
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    t = np.arange(int(seconds * 30)) / 30.0
    truth = rally(seconds)
    plain = add_ankle_noise(detections(cam, t, truth, tag_origin=True), 1.0, 0)
    desc = add_descriptors(add_ankle_noise(detections(cam, t, truth, tag_origin=True), 1.0, 0), mode, 0, 4,
                           people_xy=list(truth.values()))
    track_players(calib, plain)  # calentamiento
    base, with_desc = median_cpu(calib, plain, appearance=True), median_cpu(calib, desc, appearance=True)
    print(f"rally({seconds:.0f}) {len(t)} fotogramas, mediana de {REPS} (process_time)")
    print(f"sin descriptores: {base:.3f} s | con descriptores {mode}: {with_desc:.3f} s | cociente {with_desc / base:.2f}")
    return with_desc / base


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--descriptors", choices=("ruidosos", "contaminado"), default="ruidosos")
    main(mode=ap.parse_args().descriptors)
