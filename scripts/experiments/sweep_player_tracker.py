"""Barrido de robustez del tracker de jugadores (T-002, ampliado en T-009).

20 semillas x 3 niveles de ruido en los escenarios difíciles: cruce ajustado de compañeros con
oclusión, jugador que se pierde 1 s corriendo hacia su compañero y público junto a la línea
mientras falta un jugador. Uso:

    .venv/bin/python scripts/experiments/sweep_player_tracker.py [--seeds 0-19]

Con `--descriptors MODO` (T-009) las detecciones llevan un descriptor de apariencia simulado
(`ruidosos`, `enganosos`, `no_informativos`, `no_informativos_ruido`; `ninguno` = sólo geometría),
se añade el escenario `coinciden` (dos compañeros llegan al mismo punto, se paran 1 s y salen) y
cada celda da además la identidad por ORIGEN de la detección (`origin_report`, D1 del diseño).
Sin `--descriptors` la salida es la de siempre.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from player_scenarios import (
    DESC_DIM,
    DESC_MODES,
    DESC_SIGMA,
    add_ankle_noise,
    add_descriptors,
    detections,
    identity_report,
    meet_and_stop,
    origin_report,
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


def run(stats, name, t, truth, observed, noise, seed, mode=None, tracker_kw=None, **kw):
    extra = kw.get("extra_people") or []
    frames = detections(CAM, t, observed, shuffle_seed=seed, tag_origin=mode is not None, **kw)
    if mode is not None:
        add_descriptors(frames, mode, seed, 4 + len(extra))
    if noise:
        frames = add_ankle_noise(frames, noise, seed)
    track = track_players(CALIB, frames, **(tracker_kw or {}))
    rep = identity_report(track, truth, far_m=1.0)
    s = stats.setdefault((name, noise), {"cases": 0, "bad": 0, "wrong_frames": 0, "lost": 0,
                                         "strict": 0, "origin": 0, "origin_frames": 0, "unassigned": 0,
                                         "ambiguous": 0, "bad_list": []})
    s["cases"] += 1
    bad = rep["wrong"] > 0 or rep["switches"] > 0
    s["bad"] += bad
    s["wrong_frames"] += rep["wrong"]
    s["lost"] += rep["tracked"] < _visible(observed)
    if mode is not None:
        o = origin_report(track, frames, truth)
        s["strict"] += o["strict"] > 0
        s["origin"] += o["origin"] > 0
        s["origin_frames"] += o["origin"]
        s["unassigned"] += o["unassigned"]
        s["ambiguous"] += o["ambiguous"]
        if bad:
            s["bad_list"].append(f"{seed}:{rep['wrong']}/{rep['switches']}/origen {o['origin']}")


def parse_seeds(text: str) -> range:
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main(seeds=range(20), mode=None, tracker_kw=None):
    stats = {}
    kw = {"mode": mode, "tracker_kw": tracker_kw}
    for seed in seeds:
        rng = np.random.default_rng(100 + seed)
        for noise in (0.0, 1.0, 2.0):
            # cruce de compañeros con 0,1–0,6 m de separación y el de detrás ocluido 4–15 fotogramas
            t, truth, k = _crossing(rng.uniform(0.1, 0.6), rng.uniform(1.0, 1.8))
            obs = {p: v.copy() for p, v in truth.items()}
            occ = int(rng.integers(4, 16))
            for back in ("P2", "P4"):
                obs[back][k - occ // 2 : k + occ // 2] = np.nan
            run(stats, "cruce_ocluido", t, truth, obs, noise, seed, **kw)

            # P1 corre hacia P2 (quieto) y se pierde 1 s mientras frena
            stop_x = rng.uniform(5.3, 6.6)
            t = times(6.0)
            truth = wander(t, seed)
            truth["P2"] = np.tile([7.0, 6.0], (len(t), 1))
            truth["P1"] = np.vstack([segment((2, 6), (stop_x, 6), 120), np.tile([stop_x, 6], (60, 1))])
            obs = {p: v.copy() for p, v in truth.items()}
            g0 = int(rng.integers(80, 100))
            obs["P1"][g0 : g0 + 30] = np.nan
            run(stats, "corre_hacia_companero", t, truth, obs, noise, seed, **kw)

            # un jugador falta 1 s y hay público fuera de la línea a su altura
            t = times(10.0)
            truth = wander(t, seed)
            obs = {p: v.copy() for p, v in truth.items()}
            pid = ("P1", "P2", "P3", "P4")[seed % 4]
            obs[pid][120:150] = np.nan
            x_extra = float(rng.choice([-0.8, -0.4, -0.1, 10.1, 10.4, 10.8]))
            run(stats, "publico_y_ausente", t, truth, obs, noise, seed, **kw,
                extra_people=[(x_extra, truth[pid][120][1])])

            if mode is not None:  # escenario nuevo, con su propio generador (no consume `rng`)
                t, truth = meet_and_stop(seed)
                run(stats, "coinciden", t, truth, truth, noise, seed, **kw)

    if mode is not None:
        print(f"descriptores: modo {mode}, D={DESC_DIM}, sigma={DESC_SIGMA}, "
              f"semillas {seeds.start}-{seeds.stop - 1}")
    for (name, noise), s in sorted(stats.items()):
        line = (f"{name:22s} ruido {noise} px: error de identidad en {s['bad']}/{s['cases']} casos "
                f"({s['wrong_frames']} fotogramas mal), detecciones perdidas en {s['lost']}")
        if mode is not None:
            line += (f" | estricto {s['strict']}/{s['cases']} | origen {s['origin']}/{s['cases']} "
                     f"({s['origin_frames']} fotogramas) | sin asignar {s['unassigned']} "
                     f"| ambiguos {s['ambiguous']}")
        print(line)
        if mode is not None and s["bad_list"]:
            print("    casos con error (semilla:mal/cambios/origen): " + ", ".join(s["bad_list"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--descriptors", choices=DESC_MODES, default=None,
                    help="descriptores simulados (T-009); sin la opción, el barrido de siempre")
    ap.add_argument("--seeds", default="0-19", help="rango de semillas, p. ej. 0-19 (por defecto)")
    ap.add_argument("--no-appearance", action="store_true", help="apariencia apagada en el tracker (geometría pura)")
    ap.add_argument("--set", action="append", default=[], metavar="PARAM=VALOR",
                    help="parámetro numérico de PlayerTracker (variantes), p. ej. --set appearance_weight=1.5")
    args = ap.parse_args()
    # la apariencia está apagada por defecto en el tracker (T-009 [~]): el barrido la enciende con --descriptors
    kw = {"appearance": args.descriptors is not None and not args.no_appearance}
    kw.update({k: float(v) for k, v in (s.split("=", 1) for s in args.set)})
    main(parse_seeds(args.seeds), args.descriptors, kw or None)
