"""Cifras de T-021 (golpes por jugador, velocidad horizontal media estimada, zonas de impacto). Fuera del gate.

Uso:
    .venv/bin/python -u scripts/experiments/shots_eval.py truth
        SC1-SC6 sobre `simulate_rally` (25 fps, semillas 0-99) con eventos de la verdad; el ruido de jugadores
        se repite en 4 flujos (21, 31, 41, 51) para ver la dispersión.
    .venv/bin/python -u scripts/experiments/shots_eval.py detector 0-19
        SC11: eventos del detector de T-003 (`track_ball`, protocolo de `rally_events_eval.py`: 30 fps, 1 px,
        `drop` 0, cajas y posiciones de la verdad) + `shot_stats` con la verdad de los jugadores. Minutos de CPU
        (~1,3 s por golpe de la verdad). Sin umbral: dato para T-027. Los golpes de `track_ball` llevan
        `court_xy` = posición del jugador cuya caja contiene la pelota, así que mide sobre todo el detector.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tests"))

import rally_events_eval as rev
from shot_scenarios import (
    assign_accuracy,
    cell_accuracy,
    noisy_bounces,
    noisy_track,
    rally,
    shift_hits,
    speed_errors,
    truth_events,
    truth_track,
)

from padel.analytics.shots import shot_stats
from padel.sim import simulate_rally
from padel.tracking.ball import track_ball
from padel.types import partner_of

SEEDS = range(100)


def pct(a, b):
    return f"{a}/{b} = {100 * a / b:.2f} %" if b else "sin datos"


def stats(errs):
    a = np.array(errs)
    return f"mediana {100 * np.median(a):.2f} %, p90 {100 * np.percentile(a, 90):.2f} %, máx {100 * a.max():.1f} %"


def truth_mode():
    tot = unassigned = 0
    ok = 0
    errs0, errs_c = [], []
    for seed in SEEDS:
        r = rally(seed)
        rep = shot_stats(truth_events(r), truth_track(r))
        a, n = assign_accuracy(rep, r)
        ok, tot, unassigned = ok + a, tot + n, unassigned + rep.n_unassigned
        errs0 += speed_errors(rep, r)
        errs_c += speed_errors(rep, r, origin=lambda h, r=r: r.players_xy[partner_of(h.player)][round(h.t * r.fps)])
    print(f"SC1 (a) sin ruido, instante exacto: {pct(ok, tot)}, sin asignar {unassigned}")
    print(f"SC3 (b) sin ruido: {len(errs0)} golpes evaluados; {stats(errs0)}")
    print(f"SC4c (b) control, origen = compañero: {stats(errs_c)}")
    ok_s = tot_s = 0
    for seed in SEEDS:  # SC1c: control con P1 y P2 intercambiados en la pista
        r = rally(seed)
        tt = truth_track(r)
        pos = dict(tt.positions)
        pos["P1"], pos["P2"] = pos["P2"], pos["P1"]
        tt = type(tt)(tt.times, tt.frames, pos, tt.interpolated, tt.segments, tt.noise_px)
        a, n = assign_accuracy(shot_stats(truth_events(r), tt), r)
        ok_s, tot_s = ok_s + a, tot_s + n
    print(f"SC1c control P1↔P2 intercambiados: {pct(ok_s, tot_s)}")
    ok_c = tot_c = 0
    for seed in SEEDS:  # SC6c: control, celda comparada con la del compañero (flujo de ruido por defecto)
        r = rally(seed)
        rep = shot_stats(truth_events(r), noisy_track(seed))
        o, _, n = cell_accuracy(rep, r, who=lambda h: partner_of(h.player))
        ok_c, tot_c = ok_c + o, tot_c + n
    print(f"SC6c control celda del compañero: {pct(ok_c, tot_c)}")
    ok10 = tot10 = 0
    errs10 = []
    for seed in range(20):  # SC10b: 30 fps, semillas 0-19
        r = rally(seed, 30.0)
        rep = shot_stats(truth_events(r), truth_track(r))
        a, n = assign_accuracy(rep, r)
        ok10, tot10 = ok10 + a, tot10 + n
        errs10 += speed_errors(rep, r)
    print(f"SC10b 30 fps, semillas 0-19: acierto {pct(ok10, tot10)}; velocidad {stats(errs10)}")
    for stream in (21, 31, 41, 51):
        ok = tot = un = c_ok = c_both = c_tot = 0
        ok_u = 0
        errs = []
        for seed in SEEDS:
            r = rally(seed)
            sm = noisy_track(seed, 25.0, 2.0, stream)
            rep = shot_stats(shift_hits(truth_events(r), r), sm)
            a, n = assign_accuracy(rep, r)
            ok, tot, un = ok + a, tot + n, un + rep.n_unassigned
            ok_u += assign_accuracy(shot_stats(truth_events(r), sm), r)[0]
            errs += speed_errors(shot_stats(noisy_bounces(truth_events(r), seed), sm), r)
            o, b, m = cell_accuracy(shot_stats(truth_events(r), sm), r)
            c_ok, c_both, c_tot = c_ok + o, c_both + b, c_tot + m
        print(f"flujo {stream}: SC2 (a) ±2 exacto {pct(ok, tot)} (sin asignar {un}); sin desplazar {pct(ok_u, tot)}")
        print(f"          SC4 (b) σ = 0,2 m: {stats(errs)}")
        print(f"          SC6 (c) celda {pct(c_ok, c_tot)}; celda y jugador {pct(c_both, c_tot)}")


def detector_mode(arg):
    lo, _, hi = arg.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    n_hits = matched = right = assigned = unassigned = others = 0
    spd = []
    for seed in seeds:
        r = simulate_rally(seed, noise_px=1.0, drop=0.0)
        calib = rev.CourtCalibration.from_points(r.cam.reference_image_points(),
                                                 image_size=(r.cam.width, r.cam.height))
        t, uv, boxes, pos = rev.rally_inputs(r)
        events = track_ball(t, uv, calib, boxes, pos).events
        rep = shot_stats(events, truth_track(r))
        _, _, hits, _ = rev.split_truth(r, uv)
        ordinal = {k: i for i, k in enumerate(k for k, e in enumerate(events) if e.kind == "hit")}
        truth_all = [e for e in r.events if e.kind in ("hit", "bounce", "wall")]
        used = set()
        for h in hits:
            f = h.t * r.fps
            c = [(abs(p.t * r.fps - f), k) for k, p in enumerate(events)
                 if p.kind == "hit" and k not in used and abs(p.t * r.fps - f) <= rev.MATCH_FRAMES]
            if not c:
                continue
            k = min(c)[1]
            used.add(k)
            matched += 1
            s = rep.shots[ordinal[k]]
            if s.player == h.player:
                right += 1
                i = next(j for j, e in enumerate(truth_all) if e is h)
                if i + 1 < len(truth_all) and s.speed_ms is not None:
                    n = truth_all[i + 1]
                    true = np.hypot(n.xyz[0] - h.xyz[0], n.xyz[1] - h.xyz[1]) / (n.t - h.t)
                    spd.append(abs(s.speed_ms - true) / true)
        n_hits += len(hits)
        assigned += rep.n_hits - rep.n_unassigned
        unassigned += rep.n_unassigned
        others += sum(e.kind == "other" for e in events)
        print(f"semilla={seed}: golpes {len(hits)}, pred {rep.n_hits}, sin asignar {rep.n_unassigned}", flush=True)
    print(f"semillas={seeds.start}-{seeds.stop - 1} 30 fps, 1 px, drop 0")
    print(f"  golpes de la verdad incluidos: {n_hits}; golpes de track_ball: {assigned + unassigned} "
          f"(asignados {assigned}, sin asignar {unassigned}); barreras 'other': {others}")
    print(f"  emparejados (±{rev.MATCH_FRAMES} fotogramas): {matched}; con jugador correcto: {right}")
    print(f"  precisión (jugador correcto / golpes asignados): {pct(right, assigned)}")
    print(f"  recall (jugador correcto / golpes de la verdad): {pct(right, n_hits)}")
    if spd:
        print(f"  error de velocidad en los emparejados con jugador correcto y velocidad ({len(spd)}): {stats(spd)}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "truth":
        truth_mode()
    elif len(sys.argv) >= 3 and sys.argv[1] == "detector":
        detector_mode(sys.argv[2])
    else:
        sys.exit(__doc__)
