"""Medida completa de T-027: eventos de pelota con arrastre del aire, en dos cámaras.

Escenario de cierre de T-003 (`tests/ball_scenarios.shots(N, seed=s)`, ruido 1 px, 10 % de detecciones perdidas),
cámara por defecto y `Camera.corner()`, con y sin arrastre en el simulador (`BALL_DRAG_K`) y con el modelo del
detector de main (gravedad sola) o con el arrastre conocido (`EventParams(drag_k=...)`). Además, sin umbral, la
cámara por defecto con arrastre en el simulador y el k del modelo a ×s del k del simulador (`--k-scales`).

Uso (CPU pura):
    .venv/bin/python -u scripts/experiments/ball_events_drag_eval.py [--n 20] [--seeds 0-3] [--workers 4]
        [--k-scales 0.75,1.25] [--json salida.json]

Los 80 golpes de la medida de cierre son `--n 20 --seeds 0-3` (por defecto). La CPU por golpe es el
`time.process_time` del proceso que lo ajusta (incluye lo que tarde en cargar la caché de numba).
Criterio de T-027 (c)/(d), por cámara con arrastre en el simulador y modelo con arrastre: recall de botes ≥ 95 %,
error de posición < 0,25 m, error temporal ≤ 2 fotogramas, paredes ≥ 85 %, ≤ 4 falsos positivos; CPU/golpe ≤ 0,5 s
(cámara por defecto).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import numpy as np
from ball_scenarios import evaluate, shots

from padel.court import BALL_DRAG_K, CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import EventParams

CAMERAS = {"default": Camera.default, "corner": Camera.corner}


def _job(args):
    t, uv, calib, k = args
    t0 = time.process_time()
    events = track_ball(t, uv, calib, params=EventParams(drag_k=k)).events
    return events, time.process_time() - t0


def run_row(cam_name: str, sim_drag: bool, model_k: float, n: int, seeds: range, workers: int, cache: dict):
    """Una fila: 80 golpes (n × semillas) → métricas agregadas, por semilla y CPU/golpe."""
    cam = CAMERAS[cam_name]()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    key = (cam_name, sim_drag)
    if key not in cache:
        cache[key] = [shots(n, seed=s, cam=cam, drag_k=BALL_DRAG_K if sim_drag else None) for s in seeds]
    per_seed = cache[key]
    S = [s for chunk in per_seed for s in chunk]
    jobs = [(s.t, s.uv, calib, model_k) for s in S]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(_job, jobs, chunksize=1))
    else:
        out = [_job(j) for j in jobs]
    events = [o[0] for o in out]
    cpu = [o[1] for o in out]
    res = evaluate(S, events)
    res["cpu_per_shot"] = float(np.mean(cpu))
    res["n_shots"] = len(S)
    res["per_seed"] = []
    for i, s in enumerate(seeds):
        lo = i * n
        r = evaluate(S[lo:lo + n], events[lo:lo + n])
        res["per_seed"].append({"seed": s, **{k: r[k] for k in (
            "bounce_recall", "bounce_pos_err_mean", "bounce_pos_err_p90", "bounce_time_err_max", "wall_recall",
            "wall_name_acc", "false_pos", "fp_kinds", "by_wall")}})
    return res


def fmt(res: dict) -> str:
    walls = " ".join(f"{k}={v}" for k, v in res["by_wall"].items())
    return (f"botes {100 * res['bounce_recall']:.1f} % ({res['n_bounces']}) | err pos {res['bounce_pos_err_mean']:.3f} m "
            f"(p90 {res['bounce_pos_err_p90']:.3f}) | err t máx {res['bounce_time_err_max']:.2f} f | "
            f"paredes {100 * res['wall_recall']:.1f} % ({res['n_walls']}), nombre {100 * res['wall_name_acc']:.1f} % "
            f"[{walls}] | FP {res['false_pos']} {res['fp_kinds']} | CPU/golpe {res['cpu_per_shot']:.2f} s")


def verdict(res: dict) -> dict[str, bool]:
    return {
        "recall>=95%": res["bounce_recall"] >= 0.95,
        "pos<0.25m": res["bounce_pos_err_mean"] < 0.25,
        "t<=2f": res["bounce_time_err_max"] <= 2,
        "walls>=85%": res["wall_recall"] >= 0.85,
        "FP<=4": res["false_pos"] <= 4,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="golpes por semilla")
    ap.add_argument("--seeds", default="0-3", help="semilla o rango lo-hi")
    ap.add_argument("--workers", type=int, default=1, help="procesos")
    ap.add_argument("--k-scales", default="0.75,1.25", help="factores del k del modelo (filas sin umbral); vacío = ninguno")
    ap.add_argument("--json", default=None, help="guarda las métricas en este fichero")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    scales = [float(x) for x in a.k_scales.split(",") if x.strip()]
    rows = []
    for cam_name in CAMERAS:
        for sim_drag in (False, True):
            for model_k, model_name in ((0.0, "modelo main (gravedad)"), (BALL_DRAG_K, "modelo con arrastre")):
                rows.append((cam_name, sim_drag, model_k, model_name, f"{cam_name}, sim {'con' if sim_drag else 'sin'} arrastre"))
    for s in scales:
        rows.append(("default", True, s * BALL_DRAG_K, f"modelo con k×{s}", "default, sim con arrastre"))
    cache: dict = {}
    out = []
    ok_all = True
    for cam_name, sim_drag, model_k, model_name, label in rows:
        t0 = time.time()
        res = run_row(cam_name, sim_drag, model_k, a.n, seeds, a.workers, cache)
        print(f"[{label} | {model_name}] {res['n_shots']} golpes: {fmt(res)}  ({time.time() - t0:.0f} s de reloj)", flush=True)
        for ps in res["per_seed"]:
            print(f"    semilla {ps['seed']}: botes {100 * ps['bounce_recall']:.1f} % err {ps['bounce_pos_err_mean']:.3f} m "
                  f"t {ps['bounce_time_err_max']:.2f} f paredes {100 * ps['wall_recall']:.1f} % FP {ps['false_pos']}", flush=True)
        out.append({"camera": cam_name, "sim_drag": sim_drag, "model_k": model_k, "model": model_name, **res})
        if sim_drag and model_k == BALL_DRAG_K:  # SC5
            v = verdict(res)
            ok_all &= all(v.values())
            cpu_ok = res["cpu_per_shot"] <= 0.5 if cam_name == "default" else None
            print(f"    SC5 {cam_name}: " + " ".join(f"{k}={'OK' if x else 'NO'}" for k, x in v.items())
                  + (f" | SC10 CPU<=0.5s={'OK' if cpu_ok else 'NO'}" if cpu_ok is not None else ""), flush=True)
    print("SC5 (umbrales de (c) en las 2 cámaras):", "CUMPLE" if ok_all else "NO CUMPLE")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
