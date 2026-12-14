"""Recall de botes, paredes y golpes del detector de T-003 sobre rallies completos simulados (T-020, SC10).

Uso (minutos de CPU: ~1,2-1,5 s por golpe, T-028; nunca en el gate):
    .venv/bin/python -u scripts/experiments/rally_events_eval.py SEMILLAS [noise_px [drop]]

SEMILLAS es un rango `0-19` (o una sola). Por defecto noise_px=1, drop=0. Las bboxes y posiciones de
jugador que recibe `track_ball` son las de la verdad. Se empareja con `tests/ball_scenarios.evaluate`
(sin cambiarlo) a ±4 fotogramas: sólo se le pasan los `bounce`/`wall` de la verdad (convertidos a
`TrueEvent`) y las predicciones que no son golpes; los golpes se miden aparte con el mismo emparejamiento.

El golpe de saque (t = 0) se excluye del recall de golpes y se cuenta aparte (`serves`): `track_ball` saca los
golpes de contactos entre tramos de trayectoria y el primero no tiene tramo previo, así que es indetectable
por construcción. Se miden además el mínimo y la media de hit[i+1].t - hit[i].t.

Se excluyen (y se cuentan aparte) los eventos a < 0,15 s del último fotograma o sin detección de la
pelota a ±3 fotogramas. Sin oclusión de la red, reflejos, pelotas vecinas ni efecto: NO son cifras de vídeo real.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import evaluate

from padel.court import CourtCalibration
from padel.sim import TrueEvent, player_bbox, simulate_rally
from padel.tracking.ball import track_ball

MATCH_FRAMES = 4
EXCLUDE_TAIL_S = 0.15
EXCLUDE_GAP = 3


def rally_inputs(r):
    """(t, uv con NaN, bboxes por jugador, posiciones por jugador) del rally simulado."""
    uv = np.array([[f.ball.u, f.ball.v] if f.ball is not None else [np.nan, np.nan] for f in r.frames])
    boxes = {k: np.array([player_bbox(r.cam, xy) for xy in v]) for k, v in r.players_xy.items()}
    return r.t, uv, boxes, r.players_xy


def split_truth(r, uv):
    """(eventos incluidos, nº excluidos) de bote/pared, y golpes incluidos / excluidos (sin el saque en t = 0)."""
    n = len(r.t)
    seen = ~np.isnan(uv[:, 0])

    def excluded(t):
        k = round(t * r.fps)
        return t > r.t[-1] - EXCLUDE_TAIL_S or not seen[max(0, k - EXCLUDE_GAP):min(n, k + EXCLUDE_GAP + 1)].any()

    inc, exc, hits_inc, hits_exc = [], 0, [], 0
    for e in r.events:
        if e.kind in ("bounce", "wall"):
            if excluded(e.t):
                exc += 1
            else:
                inc.append(TrueEvent(e.t, e.kind, e.xyz, e.wall))
        elif e.kind == "hit" and e.t > 0.0:
            if excluded(e.t):
                hits_exc += 1
            else:
                hits_inc.append(e)
    return inc, exc, hits_inc, hits_exc


def match_hits(r, hits, preds):
    ok = right = 0
    used: set[int] = set()
    for h in hits:
        f = h.t * r.fps
        c = [(abs(p.t * r.fps - f), k) for k, p in enumerate(preds)
             if p.kind == "hit" and k not in used and abs(p.t * r.fps - f) <= MATCH_FRAMES]
        if c:
            _, k = min(c)
            used.add(k)
            ok += 1
            right += preds[k].player == h.player
    return ok, right, sum(p.kind == "hit" for p in preds) - len(used)


def main():
    lo, _, hi = sys.argv[1].partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    noise = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    drop = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    tot = {"hits": 0, "hit_ok": 0, "hit_right": 0, "hit_fp": 0, "hits_exc": 0, "exc": 0, "net": 0, "serves": 0}
    gaps = []
    shots, preds_all = [], []
    for seed in seeds:
        t0 = time.time()
        r = simulate_rally(seed, noise_px=noise, drop=drop)
        calib = CourtCalibration.from_points(r.cam.reference_image_points(), image_size=(r.cam.width, r.cam.height))
        t, uv, boxes, pos = rally_inputs(r)
        events = track_ball(t, uv, calib, boxes, pos).events
        inc, exc, hits, hits_exc = split_truth(r, uv)
        ok, right, fp = match_hits(r, hits, events)
        shots.append(SimpleNamespace(events=inc))
        preds_all.append([p for p in events if p.kind != "hit"])
        for k, v in (("hits", len(hits)), ("hit_ok", ok), ("hit_right", right), ("hit_fp", fp),
                     ("hits_exc", hits_exc), ("exc", exc)):
            tot[k] += v
        tot["serves"] += sum(e.kind == "hit" and e.t == 0.0 for e in r.events)
        ht = [e.t for e in r.events if e.kind == "hit"]
        gaps += list(np.diff(ht))
        tot["net"] += sum(e.kind == "net" for e in r.events)
        print(f"semilla={seed} {r.end_cause}: golpes {len(hits)}/{ok} bote+pared {len(inc)} excl {exc}  "
              f"{time.time() - t0:.0f} s", flush=True)
    res = evaluate(shots, preds_all, match_frames=MATCH_FRAMES)
    print(f"semillas={seeds.start}-{seeds.stop - 1} noise_px={noise} drop={drop}")
    for k in ("n_bounces", "bounce_recall", "bounce_pos_err_mean", "bounce_pos_err_p90", "n_walls",
              "wall_recall", "wall_name_acc", "by_wall", "false_pos", "fp_kinds", "pred"):
        v = res[k]
        print(f"  {k}: {round(v, 3) if isinstance(v, float) else v}")
    print(f"  golpes: {tot['hits']} incluidos, emparejados {tot['hit_ok']}, jugador correcto {tot['hit_right']}, "
          f"FP de golpe {tot['hit_fp']}, excluidos {tot['hits_exc']}")
    print(f"  saques (t = 0) excluidos del recall de golpes: {tot['serves']}")
    if gaps:
        print(f"  golpe-golpe: min {min(gaps):.3f} s, media {np.mean(gaps):.3f} s, n {len(gaps)}")
    print(f"  bote/pared excluidos: {tot['exc']}; eventos net (no evaluables): {tot['net']}")


if __name__ == "__main__":
    main()
