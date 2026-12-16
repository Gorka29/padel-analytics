"""Escenario (b) de T-023 en las 4 combinaciones, con desglose por `rep` (fuera del gate).

Uso: `.venv/bin/python scripts/experiments/score_eval.py`

Imprime por combinación y `rep` 0–4: puntos marcados, ganador correcto y juegos correctos (k/n) corrigiendo con la
verdad sólo los marcados, e identidad del oráculo; después los errores de ganador sin marcar por regla y los puntos
`after_end`. Sólo CPU (~3 s de generación + <1 s por combinación).
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from score_scenarios import (
    REPS,
    build_matches,
    chained_points,
    games_correct,
    oracle_corrections,
    oracle_identical,
    pair_with_truth,
    points_doc,
    truth_corrections,
    winner_correct,
)

from padel.analytics.score import MatchFormat, score_match


def main() -> None:
    matches = build_matches()
    data = {}
    for rep in REPS:
        pts, truth = chained_points(matches, rep)
        data[rep] = (points_doc(pts), pair_with_truth(pts, truth), truth)
    for golden in (True, False):
        for final_set in ("normal", "super_tiebreak"):
            fmt = MatchFormat(golden, final_set)
            print(f"== punto de oro={golden}, tercer set={final_set}")
            fl, wn, gm, orc = [], [], [], []
            unmarked: Counter = Counter()
            for rep in REPS:
                doc, pairing, truth = data[rep]
                prop = score_match(doc, fmt)
                fixed = score_match(doc, fmt, corrections=truth_corrections(prop, pairing, truth))
                oracle = score_match(doc, fmt, corrections=oracle_corrections(prop, pairing, truth))
                f = (len(prop["review"]), len(prop["points"]))
                w = winner_correct(fixed, pairing, truth)
                g = games_correct(fixed, truth, fmt)
                o = oracle_identical(oracle, pairing, truth, fmt)
                after_end = sum(p["status"] == "after_end" for p in prop["points"])
                for p in prop["points"]:
                    kind, j = pairing[p["id"]]
                    if not p["review"] and kind == "matched" and p["proposed"] != truth[j].winner:
                        unmarked[p["rule"]] += 1
                fl.append(f)
                wn.append(w)
                gm.append(g)
                orc.append(o)
                print(f"rep {rep}: marcados {f[0]}/{f[1]} ({100 * f[0] / f[1]:.1f} %), ganador {w[0]}/{w[1]}, "
                      f"juegos {g[0]}/{g[1]} ({100 * g[0] / g[1]:.1f} %), oráculo {'idéntico' if o else 'DISTINTO'}, "
                      f"after_end {after_end}, terminado {prop['final']['finished']}")
            mean = lambda rows: 100 * float(np.mean([a / b for a, b in rows]))
            print(f"media: marcados {mean(fl):.1f} %, ganador {mean(wn):.1f} %, juegos {mean(gm):.1f} %, "
                  f"oráculo {sum(orc)}/5")
            print(f"errores de ganador sin marcar por regla: {dict(sorted(unmarked.items()))}")


if __name__ == "__main__":
    main()
