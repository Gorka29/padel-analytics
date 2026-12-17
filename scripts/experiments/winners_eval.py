"""Medidas de winners y errores por jugador (T-267). Fuera del gate.

Uso:
    .venv/bin/python -u scripts/experiments/winners_eval.py a        # (a): eventos de la verdad (SC1, SC1w)
    .venv/bin/python -u scripts/experiments/winners_eval.py b        # (b): degradaciones rep 0-4 (SC2)

Reproducen SC1 y SC2 de `tests/test_winners.py` con las cifras por `rep` y la media de las 5: acertados sobre los
100 rallies, atribuciones emitidas y no correctas, precisión (acertados / `n_attributed`), cobertura (`n_attributed`
/ `n_points`) y reparto de los no atribuidos por motivo. Partidos sintéticos 0-9 de T-026, pista de jugadores = la
verdad, `sides` de `padel.sim`. No son cifras de vídeo real.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from rally_scenarios import SIDES_SIM, degrade, evaluate_attribution
from report_scenarios import match_sm

from padel.analytics.points import detect_points
from padel.analytics.rallies import segment_rallies
from padel.analytics.shots import shot_stats
from padel.analytics.winners import UNATTRIBUTED_REASONS, attribute_points


def run(mt, sm, evs):
    segs = segment_rallies(evs, mt.t, mt.seen)
    pts = detect_points(segs, evs, mt.t, mt.seen, SIDES_SIM)
    return evaluate_attribution(mt, attribute_points(pts, shot_stats(evs, sm)).points)


def total(rows: list[dict]) -> Counter:
    tot: Counter = Counter()
    for r in rows:
        for k in ("n_rallies", "ok", "wrong", "no_unique", "n_points", "n_attributed", "emitted_wrong"):
            tot[k] += r[k]
        for k, v in r["unattributed"].items():
            tot["un_" + k] += v
    return tot


def reasons(t: Counter) -> str:
    return ", ".join(f"{k} {t['un_' + k]}" for k in UNATTRIBUTED_REASONS)


def show_a() -> None:
    t0 = time.time()
    data = [match_sm(m) for m in range(10)]
    t1 = time.time()
    per_match = []
    rows = []
    for mt, sm in data:
        r = run(mt, sm, mt.events)
        rows.append(r)
        per_match.append(f"{r['ok']}/{r['n_rallies']}")
    t = total(rows)
    print(f"(a) acertados {t['ok']}/{t['n_rallies']}; emitidos y no correctos {t['emitted_wrong']} "
          f"(en puntos con rally único: {t['wrong']}); n_points {t['n_points']}; atribuidos {t['n_attributed']}")
    print(f"    precision {100 * t['ok'] / t['n_attributed']:.1f} % ({t['ok']}/{t['n_attributed']})  cobertura "
          f"{100 * t['n_attributed'] / t['n_points']:.1f} % ({t['n_attributed']}/{t['n_points']})")
    print(f"    por partido: {per_match}")
    print(f"    sin atribuir: {reasons(t)}")
    print(f"    CPU: construir 10 partidos {t1 - t0:.1f} s; atribuir {time.time() - t1:.2f} s")


def show_b() -> None:
    data = [match_sm(m) for m in range(10)]
    t0 = time.time()
    per, prec, cov, okr = [], [], [], []
    for rep in range(5):
        rows = [run(mt, sm, degrade(mt, rep)[0]) for mt, sm in data]
        t = total(rows)
        per.append(t)
        prec.append(100 * t["ok"] / t["n_attributed"])
        cov.append(100 * t["n_attributed"] / t["n_points"])
        okr.append(100 * t["ok"] / t["n_rallies"])
        print(f"rep {rep}: acertados {t['ok']}/{t['n_rallies']}; emitidos y no correctos {t['emitted_wrong']} "
              f"(con rally único {t['wrong']}); precision {prec[-1]:.1f} % ({t['ok']}/{t['n_attributed']}); "
              f"cobertura {cov[-1]:.1f} % ({t['n_attributed']}/{t['n_points']})")
        print(f"       sin atribuir: {reasons(t)}")
    agg: Counter = Counter()
    for t in per:
        agg.update(t)
    print(f"media 5: acertados/rallies {np.mean(okr):.1f} %  precision {np.mean(prec):.1f} % (umbral 90; peor rep "
          f"{min(prec):.1f})  cobertura {np.mean(cov):.1f} % (umbral 80; peor rep {min(cov):.1f})")
    print(f"agregado: n_points {agg['n_points']}, atribuidos {agg['n_attributed']}, "
          f"emitidos y no correctos {agg['emitted_wrong']}; sin atribuir: {reasons(agg)}")
    print(f"CPU (b): {time.time() - t0:.2f} s")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "a":
        show_a()
    elif mode == "b":
        show_b()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
