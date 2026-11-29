"""Barrido de robustez del tracker de jugadores (T-002).

20 semillas x 3 niveles de ruido en los escenarios difíciles: cruce ajustado de compañeros con
oclusión, jugador que se pierde 1 s corriendo hacia su compañero y público junto a la línea
mientras falta un jugador. Uso:

    .venv/bin/python scripts/experiments/sweep_player_tracker.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from player_scenarios import (
    add_ankle_noise,
    detections,
    identity_report,
    segment,
    times,
    wander,
)
from test_tracking_players import _crossing, _visible

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


def run(stats, name, t, truth, observed, noise, seed, **kw):
    frames = detections(CAM, t, observed, shuffle_seed=seed, **kw)
    if noise:
        frames = add_ankle_noise(frames, noise, seed)
    rep = identity_report(track_players(CALIB, frames), truth, far_m=1.0)
    s = stats.setdefault((name, noise), {"cases": 0, "bad": 0, "wrong_frames": 0, "lost": 0})
    s["cases"] += 1
    s["bad"] += rep["wrong"] > 0 or rep["switches"] > 0
    s["wrong_frames"] += rep["wrong"]
    s["lost"] += rep["tracked"] < _visible(observed)


def main(n_seeds: int = 20):
    stats = {}
    for seed in range(n_seeds):
        rng = np.random.default_rng(100 + seed)
        for noise in (0.0, 1.0, 2.0):
            # cruce de compañeros con 0,1–0,6 m de separación y el de detrás ocluido 4–15 fotogramas
            t, truth, k = _crossing(rng.uniform(0.1, 0.6), rng.uniform(1.0, 1.8))
            obs = {p: v.copy() for p, v in truth.items()}
            occ = int(rng.integers(4, 16))
            for back in ("P2", "P4"):
                obs[back][k - occ // 2 : k + occ // 2] = np.nan
            run(stats, "cruce_ocluido", t, truth, obs, noise, seed)

            # P1 corre hacia P2 (quieto) y se pierde 1 s mientras frena
            stop_x = rng.uniform(5.3, 6.6)
            t = times(6.0)
            truth = wander(t, seed)
            truth["P2"] = np.tile([7.0, 6.0], (len(t), 1))
            truth["P1"] = np.vstack([segment((2, 6), (stop_x, 6), 120), np.tile([stop_x, 6], (60, 1))])
            obs = {p: v.copy() for p, v in truth.items()}
            g0 = int(rng.integers(80, 100))
            obs["P1"][g0 : g0 + 30] = np.nan
            run(stats, "corre_hacia_companero", t, truth, obs, noise, seed)

            # un jugador falta 1 s y hay público fuera de la línea a su altura
            t = times(10.0)
            truth = wander(t, seed)
            obs = {p: v.copy() for p, v in truth.items()}
            pid = ("P1", "P2", "P3", "P4")[seed % 4]
            obs[pid][120:150] = np.nan
            x_extra = float(rng.choice([-0.8, -0.4, -0.1, 10.1, 10.4, 10.8]))
            run(stats, "publico_y_ausente", t, truth, obs, noise, seed,
                extra_people=[(x_extra, truth[pid][120][1])])

    for (name, noise), s in sorted(stats.items()):
        print(f"{name:22s} ruido {noise} px: error de identidad en {s['bad']}/{s['cases']} casos "
              f"({s['wrong_frames']} fotogramas mal), detecciones perdidas en {s['lost']}")


if __name__ == "__main__":
    main()
