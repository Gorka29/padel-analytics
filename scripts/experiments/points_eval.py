"""Medidas de la detección de puntos (T-022). Fuera del gate.

Uso:
    .venv/bin/python -u scripts/experiments/points_eval.py a        # (a): eventos de la verdad, drop 0,1
    .venv/bin/python -u scripts/experiments/points_eval.py b        # (b): degradaciones rep 0-4 + control de T-026
    .venv/bin/python -u scripts/experiments/points_eval.py robust   # SC8: e = 0,65 / 0,85 y cola cortada a t_end + 0,3 s
    .venv/bin/python -u scripts/experiments/points_eval.py c [workers]   # SC9: `track_ball` extremo a extremo

`a` y `b` reproducen SC1 y SC2 de `tests/test_points.py` con desgloses (matriz causa × causa, reparto por regla,
cifras por `rep`). `robust` no tiene umbral. `c` (minutos de CPU, ~1,2-1,5 s por golpe de `track_ball`, T-028):
las semillas 0-19 de SC10 de T-020 como dos partidos de 10, 25 fps, `noise_px` 1, `drop` 0, bboxes y posiciones de
la verdad y `calib` de `cam.reference_image_points()`; sin umbral, dato para T-027. No son cifras de vídeo real
(sin oclusión de la red, reflejos, pelotas vecinas ni efecto).
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from rally_scenarios import SIDES_SIM, build_match, degrade, evaluate, evaluate_points

from padel.analytics.points import PointRules, detect_points
from padel.analytics.rallies import segment_rallies
from padel.court import CourtCalibration
from padel.sim import player_bbox
from padel.tracking.ball import track_ball

KEYS = ("n", "ok", "ok_start", "ok_end", "sub_n", "sub_ok", "out_n", "out_ok", "out_ok_end", "n_segments", "split",
        "merged", "winner_ok", "winner_wrong", "winner_unknown", "cause_ok")


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f} % ({a}/{b})" if b else "n/a"


def run(mt, events, kept=None, rules: PointRules | None = None):
    segs = segment_rallies(events, mt.t, mt.seen)
    pts = detect_points(segs, events, mt.t, mt.seen, SIDES_SIM, rules)
    return segs, pts, evaluate_points(mt, pts, kept)


def add(rows: list[dict]) -> dict:
    tot: Counter = Counter()
    matrix: Counter = Counter()
    by_rule: dict[str, list[int]] = {}
    for r in rows:
        for k in KEYS:
            tot[k] += int(r[k])
        matrix.update(r["matrix"])
        for k, v in r["by_rule"].items():
            acc = by_rule.setdefault(k, [0, 0, 0])
            for i in range(3):
                acc[i] += int(v[i])
    return {"tot": tot, "matrix": matrix, "by_rule": by_rule}


def show_a() -> None:
    t0 = time.time()
    matches = [build_match(m) for m in range(10)]
    t1 = time.time()
    rows = [run(mt, mt.events)[2] for mt in matches]
    t2 = time.time()
    a = add(rows)
    t = a["tot"]
    print(f"SC1: inicio y fin a ±0,5 s {pct(t['ok'], t['n'])}; puntos {t['n_segments']}; partidos {t['split']}; "
          f"fundidos {t['merged']}")
    print(f"  causa correcta {pct(t['cause_ok'], t['n'])}; ganador correcto {pct(t['winner_ok'], t['n'])}; "
          f"equivocado {t['winner_wrong']}; desconocido {t['winner_unknown']}")
    print(f"  matriz causa->emitida: {dict(sorted(a['matrix'].items()))}")
    print(f"  por regla [n, fin ok, ganador ok]: {dict(sorted(a['by_rule'].items()))}")
    print(f"  CPU: generar los 10 partidos {t1 - t0:.1f} s; detectar {t2 - t1:.2f} s")


def show_b() -> None:
    matches = [build_match(m) for m in range(10)]
    per, per_ctrl = [], []
    for rep in range(5):
        rows, ctrl = [], []
        for mt in matches:
            evs, kept = degrade(mt, rep)
            segs, _pts, res = run(mt, evs, kept)
            rows.append(res)
            ctrl.append(evaluate(mt, segs, kept))
        a = add(rows)
        per.append(a)
        c = add([{**r, "matrix": {}, "by_rule": {}, "out_ok_end": 0, "winner_ok": 0, "winner_wrong": 0,
                  "winner_unknown": 0, "cause_ok": 0} for r in ctrl])
        per_ctrl.append(c)
        t = a["tot"]
        print(f"rep {rep}: global {pct(t['ok'], t['n'])}  sin evidencia fin {pct(t['out_ok_end'], t['out_n'])} "
              f"(inicio y fin {pct(t['out_ok'], t['out_n'])})  ganador ok {pct(t['winner_ok'], t['n'])}  "
              f"mal {t['winner_wrong']}  desconocido {t['winner_unknown']}  causa {pct(t['cause_ok'], t['n'])}  "
              f"puntos {t['n_segments']}")

    def mean(sel, num, den):
        return float(np.mean([100 * s["tot"][num] / s["tot"][den] for s in sel]))

    print(f"media 5: global {mean(per, 'ok', 'n'):.1f} %  inicio {mean(per, 'ok_start', 'n'):.1f} %  "
          f"sin evidencia fin {mean(per, 'out_ok_end', 'out_n'):.1f} %  inicio y fin {mean(per, 'out_ok', 'out_n'):.1f} %  "
          f"ganador ok {mean(per, 'winner_ok', 'n'):.1f} %  mal {mean(per, 'winner_wrong', 'n'):.1f} %  "
          f"desconocido {mean(per, 'winner_unknown', 'n'):.1f} %  causa {mean(per, 'cause_ok', 'n'):.1f} %")
    print(f"control T-026 (segment.end): global {mean(per_ctrl, 'ok', 'n'):.1f} %  "
          f"sin evidencia inicio y fin {mean(per_ctrl, 'out_ok', 'out_n'):.1f} %")
    tot = Counter()
    matrix: Counter = Counter()
    by_rule: dict[str, list[int]] = {}
    for a in per:
        tot.update(a["tot"])
        matrix.update(a["matrix"])
        for k, v in a["by_rule"].items():
            acc = by_rule.setdefault(k, [0, 0, 0])
            for i in range(3):
                acc[i] += v[i]
    print(f"agregado: sin evidencia inicio y fin {pct(tot['out_ok'], tot['out_n'])}; fin {pct(tot['out_ok_end'], tot['out_n'])}")
    print(f"matriz causa->emitida (500): {dict(sorted(matrix.items()))}")
    print(f"por regla [n, fin ok, ganador ok]: {dict(sorted(by_rule.items()))}")


def cut_tail(mt, events, cut_s: float = 0.3):
    """Quita los eventos de la cola de cada rally con t > t_end + cut_s (sólo en el script, con la verdad)."""
    out = []
    spans = [(tr.first_ev, tr.last_ev, tr.t_end) for tr in mt.truth]
    for i, e in enumerate(events):
        sp = next((s for s in spans if s[0] <= i <= s[1]), None)
        if sp is None or e.t <= sp[2] + cut_s:
            out.append(e)
    return out


def robust() -> None:
    matches = [build_match(m) for m in range(10)]
    for label, rules, cut in (("e=0,65", PointRules(restitution=0.65), False),
                              ("e=0,85", PointRules(restitution=0.85), False),
                              ("cola cortada a t_end+0,3", PointRules(), True)):
        rows_a = []
        for mt in matches:
            evs = cut_tail(mt, mt.events) if cut else mt.events
            rows_a.append(run(mt, evs, None, rules)[2])
        ta = add(rows_a)["tot"]
        per = []
        for rep in range(5):
            rows = []
            for mt in matches:
                evs, kept = degrade(mt, rep)
                if cut:  # `degrade` conserva el orden; se corta por t con los rangos de la verdad
                    spans = [(tr.t0, tr.t_end) for tr in mt.truth]
                    evs = [e for e in evs if not any(a <= e.t and e.t > b + 0.3 and e.t <= b + 5.0 for a, b in spans)]
                rows.append(run(mt, evs, kept, rules)[2])
            per.append(add(rows)["tot"])
        g = np.mean([100 * t["ok"] / t["n"] for t in per])
        s = np.mean([100 * t["out_ok_end"] / t["out_n"] for t in per])
        w = np.mean([100 * t["winner_ok"] / t["n"] for t in per])
        wr = np.mean([100 * t["winner_wrong"] / t["n"] for t in per])
        print(f"{label}: (a) {pct(ta['ok'], ta['n'])}; (b) global {g:.1f} %  sin evidencia (fin) {s:.1f} %  "
              f"ganador ok {w:.1f} %  mal {wr:.1f} %")


def player_arrays(mt):
    boxes = {}
    for k, xy in mt.players_xy.items():
        b = np.full((len(xy), 4), np.nan)
        ok = ~np.isnan(xy).any(axis=1)
        b[ok] = [player_bbox(mt.cam, p) for p in xy[ok]]
        boxes[k] = b
    return boxes, mt.players_xy


def show_c(workers: int = 1) -> None:
    tot: Counter = Counter()
    rules_n: Counter = Counter()
    for m in (0, 1):
        t0 = time.time()
        mt = build_match(m, fps=25.0, drop=0.0, noise_px=1.0)
        calib = CourtCalibration.from_points(mt.cam.reference_image_points(),
                                             image_size=(mt.cam.width, mt.cam.height))
        boxes, pos = player_arrays(mt)
        events = track_ball(mt.t, mt.uv, calib, boxes, pos, workers=workers).events
        _segs, pts, res = run(mt, events)
        for k in KEYS:
            tot[k] += int(res[k])
        rules_n.update(p.rule for p in pts)
        print(f"partido {m}: {pct(res['ok'], res['n'])}  ganador ok {pct(res['winner_ok'], res['n'])}  "
              f"{time.time() - t0:.0f} s", flush=True)
    print("SC9 (track_ball extremo a extremo, semillas 0-19, 25 fps, noise_px 1, drop 0)")
    print(f"  inicio y fin a ±0,5 s: {pct(tot['ok'], tot['n'])}; sólo fin {pct(tot['ok_end'], tot['n'])}")
    print(f"  ganador correcto {pct(tot['winner_ok'], tot['n'])}; equivocado {tot['winner_wrong']}; "
          f"desconocido {tot['winner_unknown']}; causa correcta {pct(tot['cause_ok'], tot['n'])}")
    print(f"  puntos {tot['n_segments']}; partidos {tot['split']}; fundidos {tot['merged']}")
    print(f"  reparto de rule: {dict(sorted(rules_n.items()))}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "a":
        show_a()
    elif mode == "b":
        show_b()
    elif mode == "robust":
        robust()
    elif mode == "c":
        show_c(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
