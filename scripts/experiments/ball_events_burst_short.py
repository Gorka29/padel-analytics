"""Control negativo del suelo `burst_cap_min_valid` en tramos cortos (T-230).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_short.py [--n-runs 200] [--outliers 3]
        [--outlier-px 25] [--shot-outliers] [--config nombre[:clave=valor,...]]... [--jobs N]

Escenario: `ball_scenarios.short_run_case(i, cam)`, i = 0, 1, 2... hasta reunir `--n-runs` tramos de 16-32 válidas con
dos contactos reales seguidos (a <= 8 f) y `--outliers` falsos dentro del tramo. Sin `--config`: referencia
`main:burst_cap_min_valid=0` y `def` (valores por defecto); la PRIMERA es la referencia.

Las tres cifras por configuración (sumas sobre los tramos): buenas anuladas (`good_nullified`), botes y paredes
perdidos frente al ground truth del recorte, y eventos de más (predichos - aciertos). Nada de tiempos en la salida:
dos ejecuciones dan los mismos bytes.
"""

import argparse
import dataclasses
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ball_events_burst_control import good_nullified, match_events, parse_config, run_boxes
from ball_scenarios import short_run_case

import padel
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import remove_outliers, track_ball
from padel.tracking.ball_events import EventParams

MAX_GOLPES = 20000  # tope de seguridad del recorrido


def measure(run, prm: EventParams, calib) -> dict:
    """Las tres cifras de un tramo con una configuración (camino de `track_ball`)."""
    boxes = [b for _, bx in run_boxes(run.t, run.uv, prm) for b in bx]
    ev = track_ball(run.t, run.uv, calib, params=prm).events
    bounces = [e for e in run.events if e.kind == "bounce"]
    walls = [e for e in run.events if e.kind != "bounce"]
    hb, hw = match_events(ev, bounces), match_events(ev, walls)
    return {"boxes": boxes, "good": good_nullified(run.uv, run.proj, boxes),
            "lost_b": len(bounces) - hb, "lost_w": len(walls) - hw,
            "extra": len(ev) - (hb + hw)}


def _job(args):
    i, kvs, outliers, outlier_px, shot_outliers = args
    cam = Camera.default()
    run = short_run_case(i, cam, outliers=outliers, outlier_px=outlier_px, shot_outliers=shot_outliers)
    if run is None:
        return None
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    prms = [EventParams(**kv) for kv in kvs]
    nocap = [len([b for _, bx in run_boxes(run.t, run.uv, dataclasses.replace(p, burst_max_frac=0.0)) for b in bx])
             for p in prms]
    clean = remove_outliers(run.uv)
    surv = sum(1 for j in run.injected if not np.isnan(clean[j, 0]))
    return {"i": i, "n_valid": run.n_valid, "surv": surv, "n_events": len(run.events),
            "cfg": [measure(run, p, calib) for p in prms], "nocap": nocap}


def _fig(c: dict) -> tuple[int, int, int]:
    return c["good"], c["lost_b"] + c["lost_w"], c["extra"]


def report(cfgs, rows, golpes) -> list[str]:
    names = [n for n, _ in cfgs]
    ref = names[0]
    nv = [r["n_valid"] for r in rows]
    lines = [(f"tramos {len(rows)}  golpes recorridos {golpes}  n_valid mín./máx. {min(nv)}/{max(nv)}  "
              f"en 16-32: {sum(16 <= v <= 32 for v in nv)}"),
             f"outliers inyectados que sobreviven a remove_outliers: {sum(r['surv'] for r in rows)}",
             "histograma n_valid: " + " ".join(f"{k}:{v}" for k, v in sorted(Counter(nv).items())),
             f"eventos reales en los recortes: {sum(r['n_events'] for r in rows)}"]
    for k, name in enumerate(names):
        cs = [r["cfg"][k] for r in rows]
        nb = sum(len(c["boxes"]) for c in cs)
        discarded = sum(r["nocap"][k] - len(r["cfg"][k]["boxes"]) for r in rows)
        lb, lw = sum(c["lost_b"] for c in cs), sum(c["lost_w"] for c in cs)
        lines.append(f"[{name}] buenas anuladas {sum(c['good'] for c in cs)}  perdidos {lb + lw} "
                     f"(botes {lb}, paredes {lw})  de más {sum(c['extra'] for c in cs)}  "
                     f"cajas {nb}  tramos con caja {sum(bool(c['boxes']) for c in cs)}  "
                     f"cajas que el tope descarta {discarded}")
    for k in range(1, len(names)):
        ch = [r for r in rows if r["cfg"][k] != r["cfg"][0]]
        lines.append(f"[{names[k]}] frente a [{ref}]: tramos que cambian {len(ch)}")
        for r in ch:
            c0, c1 = r["cfg"][0], r["cfg"][k]
            lines.append(f"  i={r['i']} n_valid={r['n_valid']} cajas {c0['boxes']}->{c1['boxes']}  "
                         f"(buenas, perdidos, de más) {_fig(c0)}->{_fig(c1)}")
        for j, label in enumerate(("buenas anuladas", "perdidos", "de más")):
            a = sum(_fig(r["cfg"][0])[j] for r in rows)
            b = sum(_fig(r["cfg"][k])[j] for r in rows)
            lines.append(f"  {label}: {a} -> {b}  ({'<= referencia' if b <= a else 'MAYOR que la referencia'})")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs", type=int, default=200)
    ap.add_argument("--outliers", type=int, default=3)
    ap.add_argument("--outlier-px", type=float, default=25.0)
    ap.add_argument("--shot-outliers", action="store_true")
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args(argv)
    try:
        cfgs = [parse_config(c) for c in a.config] or [("main", {"burst_cap_min_valid": 0}), ("def", {})]
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    print(f"padel.__file__ = {padel.__file__}  git={sha}  args=n_runs={a.n_runs} outliers={a.outliers} "
          f"outlier_px={a.outlier_px} shot_outliers={a.shot_outliers} configs={cfgs}")
    kvs = [kv for _, kv in cfgs]
    rows: list[dict] = []
    golpes = 0
    batch = 64
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        while len(rows) < a.n_runs and golpes < MAX_GOLPES:
            res = pool.map(_job, [(i, kvs, a.outliers, a.outlier_px, a.shot_outliers)
                                  for i in range(golpes, golpes + batch)], chunksize=4)
            for r in res:
                golpes += 1
                if r is not None and len(rows) < a.n_runs:
                    rows.append(r)
                elif len(rows) >= a.n_runs:
                    golpes -= 1
                    break
    print("\n".join(report(cfgs, rows, golpes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
