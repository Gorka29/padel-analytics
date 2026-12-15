"""Medidas de la segmentación de rallies (T-026). Fuera del gate.

Uso:
    .venv/bin/python -u scripts/experiments/rally_segments_eval.py sc1      # (a), segundos de CPU
    .venv/bin/python -u scripts/experiments/rally_segments_eval.py sc2      # (b), degradaciones rep 0-4 (y 0-9 en control)
    .venv/bin/python -u scripts/experiments/rally_segments_eval.py sc8 [workers]   # (c), `track_ball` extremo a extremo

`sc1` y `sc2` reproducen con las cifras del diario los escenarios SC1 y SC2 de `tests/test_rallies.py` (más
desgloses sin umbral: por causa, fuera del subgrupo, reparto de `end_evidence`, `infer_hits=False`).

`sc8` (SC8, minutos de CPU: ~1,2-1,5 s por golpe de `track_ball`, T-028): semillas 0-19 de SC10 de T-020 como
dos partidos de 10 (25 fps, `noise_px` 1, `drop` 0, pausas de 8-25 s con el 1 % de detecciones falsas en
posiciones uniformes de la imagen), `track_ball` sobre cada partido entero con las bboxes y posiciones de
jugador de la verdad (NaN en pausas) y `calib` de `cam.reference_image_points()`; presencia = pelota
detectada. Sin umbral: dato para T-027. Sin oclusión de la red, reflejos, pelotas vecinas ni efecto: NO son
cifras de vídeo real.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from rally_scenarios import build_match, degrade, evaluate

from padel.analytics.rallies import RallyRules, _clean_presence, segment_rallies
from padel.court import CourtCalibration
from padel.sim import player_bbox
from padel.tracking.ball import track_ball

KEYS = ("n", "ok", "ok_start", "ok_end", "sub_n", "sub_ok", "out_n", "out_ok", "n_segments", "split", "merged")


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f} % ({a}/{b})" if b else "n/a"


def add(rows: list[dict]) -> Counter:
    tot: Counter = Counter()
    for r in rows:
        for k in KEYS:
            tot[k] += r[k]
        for c, (n, ok) in r["by_cause"].items():
            tot[f"n_{c}"] += n
            tot[f"ok_{c}"] += ok
    return tot


def causes(tot: Counter) -> str:
    cs = sorted(k[2:] for k in tot if k.startswith("n_") and k not in ("n_segments", "n_events"))
    return "  ".join(f"{c} {tot['ok_' + c]}/{tot['n_' + c]}" for c in cs)


def sc1() -> None:
    t0 = time.time()
    matches = [build_match(m) for m in range(10)]
    t1 = time.time()
    rows = [evaluate(mt, segment_rallies(mt.events, mt.t, mt.seen)) for mt in matches]
    t2 = time.time()
    tot = add(rows)
    print(f"SC1: inicio y fin a ±0,5 s {pct(tot['ok'], tot['n'])}; detectados {tot['n_segments']}; "
          f"partidos {tot['split']}; fundidos {tot['merged']}")
    print(f"  por causa: {causes(tot)}")
    print(f"  CPU: generar los 10 partidos {t1 - t0:.1f} s; segmentar {t2 - t1:.2f} s")
    rows = []
    for mt in matches:
        evs = [e if e.kind == "hit" else dataclasses.replace(e, court_xy=None) for e in mt.events]
        rows.append(evaluate(mt, segment_rallies(evs, mt.t, mt.seen)))
    tot = add(rows)
    print(f"SC1c (sin mitades en botes/paredes): {pct(tot['ok'], tot['n'])}; inicio {pct(tot['ok_start'], tot['n'])}")


def sc2() -> None:
    matches = [build_match(m) for m in range(10)]
    for label, rules, reps in (("infer_hits=True", RallyRules(), range(10)),
                               ("infer_hits=False", RallyRules(infer_hits=False), range(10))):
        print(f"SC2 {label}")
        per = []
        ev_dist: Counter = Counter()
        for rep in reps:
            rows, segs_all = [], []
            for mt in matches:
                evs, kept = degrade(mt, rep)
                segs = segment_rallies(evs, mt.t, mt.seen, rules)
                rows.append(evaluate(mt, segs, kept))
                segs_all += segs
            tot = add(rows)
            per.append(tot)
            if rep < 5:
                ev_dist.update(s.end_evidence for s in segs_all)
            print(f"  rep {rep}: global {pct(tot['ok'], tot['n'])}  inicio {pct(tot['ok_start'], tot['n'])}  "
                  f"subgrupo {pct(tot['sub_ok'], tot['sub_n'])}  fuera {pct(tot['out_ok'], tot['out_n'])}  "
                  f"rallies {tot['n_segments']}  partidos {tot['split']}  fundidos {tot['merged']}")
        for name, sel in (("rep 0-4", per[:5]), ("rep 0-9", per)):
            g = np.mean([100 * t['ok'] / t['n'] for t in sel])
            s = np.mean([100 * t['ok_start'] / t['n'] for t in sel])
            b = np.mean([100 * t['sub_ok'] / t['sub_n'] for t in sel])
            tot = sum(sel, Counter())
            print(f"  {name}: media global {g:.1f} %  inicio {s:.1f} %  subgrupo {b:.1f} %  "
                  f"(agregado: subgrupo {pct(tot['sub_ok'], tot['sub_n'])}, fuera {pct(tot['out_ok'], tot['out_n'])})  "
                  f"rallies {min(t['n_segments'] for t in sel)}-{max(t['n_segments'] for t in sel)}")
        print(f"  reparto de end_evidence (rep 0-4): {dict(sorted(ev_dist.items()))}")
        print("  por causa (rep 0-4): " + causes(sum(per[:5], Counter())))


def player_arrays(mt):
    """Bboxes y posiciones por jugador de la verdad (NaN en pausas)."""
    boxes = {}
    for k, xy in mt.players_xy.items():
        b = np.full((len(xy), 4), np.nan)
        ok = ~np.isnan(xy).any(axis=1)
        b[ok] = [player_bbox(mt.cam, p) for p in xy[ok]]
        boxes[k] = b
    return boxes, mt.players_xy


def sc8(workers: int = 1) -> None:
    tot: Counter = Counter()
    for m in (0, 1):
        t0 = time.time()
        mt = build_match(m, fps=25.0, drop=0.0, noise_px=1.0)
        calib = CourtCalibration.from_points(mt.cam.reference_image_points(),
                                             image_size=(mt.cam.width, mt.cam.height))
        boxes, pos = player_arrays(mt)
        events = track_ball(mt.t, mt.uv, calib, boxes, pos, workers=workers).events
        segs = segment_rallies(events, mt.t, mt.seen)
        res = evaluate(mt, segs)
        # variante de inicio: comienzo de la racha de presencia limpia que precede al golpe que abre
        clean = _clean_presence(mt.t, mt.seen, RallyRules().min_seen_run_s)
        start_run = 0
        for r in mt.truth:
            near = [s for s in segs if s.start <= r.t_end and s.closed_at >= r.t0]
            if len(near) != 1:
                continue
            k = int(np.searchsorted(mt.t, near[0].start, side="right")) - 1
            while k > 0 and not clean[k]:
                k -= 1
            while k > 0 and clean[k - 1]:
                k -= 1
            start_run += abs(float(mt.t[k]) - r.t0) <= 0.5
        for k in KEYS:
            tot[k] += res[k]
        tot["start_run"] += start_run
        tot["n_events"] += len(events)
        print(f"partido {m}: {pct(res['ok'], res['n'])}  rallies {res['n_segments']}  {time.time() - t0:.0f} s",
              flush=True)
    print("SC8 (track_ball extremo a extremo, semillas 0-19, 25 fps, noise_px 1, drop 0)")
    print(f"  inicio y fin a ±0,5 s: {pct(tot['ok'], tot['n'])}")
    print(f"  sólo inicio: {pct(tot['ok_start'], tot['n'])}; sólo fin: {pct(tot['ok_end'], tot['n'])}")
    print(f"  rallies detectados {tot['n_segments']}; partidos {tot['split']}; fundidos {tot['merged']}")
    print(f"  inicio = comienzo de la racha de presencia: {pct(tot['start_run'], tot['n'])}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "sc1":
        sc1()
    elif mode == "sc2":
        sc2()
    elif mode == "sc8":
        sc8(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
