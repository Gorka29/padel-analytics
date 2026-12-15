"""T-013: mide M1-M3 (separación, área del rectángulo, rally) con la cadena completa sobre `padel.sim`.

Uso: python scripts/experiments/pairs_eval.py [a|b|d|all] [semilla_ini] [semilla_fin_exclusiva]
Por defecto semillas 0-4 (rango [0, 5)). Imprime la peor pareja/semilla por configuración.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from player_scenarios import rally
from scipy.spatial import ConvexHull
from test_pairs import SC1_CASES, run, sc1_truth, sc2_truth

from padel.analytics.pairs import partner_stats
from padel.types import PLAYER_IDS


def m1(seeds):
    print("M1 (a): error relativo (%) de la media de separación; peor sobre T1/T2 y semillas")
    for sep, ang in SC1_CASES:
        truth = sc1_truth(sep, ang)
        clean = partner_stats(run(truth)).teams
        e0 = max(abs(clean[t].separation.mean_m - sep) for t in clean) * 100
        worst, worst_med, mn, mx = 0.0, 0.0, 0.0, 0.0
        for s in seeds:
            for st in partner_stats(run(truth, 2.0, s)).teams.values():
                e = (st.separation.mean_m - sep) / sep * 100
                em = (st.separation.median_m - sep) / sep * 100
                worst = e if abs(e) > abs(worst) else worst
                worst_med = em if abs(em) > abs(worst_med) else worst_med
                mn = min(mn, st.separation.min_m - sep)
                mx = max(mx, st.separation.max_m - sep)
        print(f"  sep {sep:.0f} m ang {ang:2d}: 0px {e0:.3f} cm | 2px media {worst:+.2f} % mediana {worst_med:+.2f} % "
              f"min {mn * 100:+.1f} cm max {mx * 100:+.1f} cm")


def m2(seeds):
    print("M2 (b): error del área frente a 12 m2 (%)")
    for v, laps in ((2.0, 1), (1.0, 1), (2.0, 2), (2.0, 4)):
        truth = sc2_truth(v, laps)
        c = partner_stats(run(truth)).teams
        z = [(c[t].area_m2 / 12 - 1) * 100 for t in ("T1", "T2")]
        e = {"T1": [], "T2": []}
        for s in seeds:
            r = partner_stats(run(truth, 2.0, s)).teams
            for t, vals in e.items():
                vals.append((r[t].area_m2 / 12 - 1) * 100)
        print(f"  {v:.0f} m/s x {laps} vueltas: 0px T1 {z[0]:+.3f} T2 {z[1]:+.3f} | 2px T1 "
              f"[{min(e['T1']):+.2f}; {max(e['T1']):+.2f}] T2 [{min(e['T2']):+.2f}; {max(e['T2']):+.2f}]")


def m3(seeds):
    r = rally(6.0, 25.0)
    truth = dict(zip(PLAYER_IDS, (r["A"], r["B"], r["C"], r["D"]), strict=True))
    print("M3 (d): rally")
    rep = partner_stats(run(truth)).teams
    for t, (a, b) in (("T1", ("P1", "P2")), ("T2", ("P3", "P4"))):
        ref = ConvexHull(np.vstack([truth[a], truth[b]])).volume
        sep = np.linalg.norm(truth[a] - truth[b], axis=1).mean()
        print(f"  0px {t}: sep {(rep[t].separation.mean_m / sep - 1) * 100:+.4f} % area "
              f"{(rep[t].area_m2 / ref - 1) * 100:+.4f} % ({rep[t].area_m2:.2f} m2) n_frames {rep[t].separation.n_frames}")
    es, ea = [], []
    for s in seeds:
        for t, (a, b) in (("T1", ("P1", "P2")), ("T2", ("P3", "P4"))):
            st = partner_stats(run(truth, 2.0, s)).teams[t]
            ref = ConvexHull(np.vstack([truth[a], truth[b]])).volume
            es.append((st.separation.mean_m / np.linalg.norm(truth[a] - truth[b], axis=1).mean() - 1) * 100)
            ea.append((st.area_m2 / ref - 1) * 100)
    print(f"  2px: sep [{min(es):+.2f}; {max(es):+.2f}] % area [{min(ea):+.2f}; {max(ea):+.2f}] %")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    seeds = range(lo, hi)
    for key, fn in (("a", m1), ("b", m2), ("d", m3)):
        if which in (key, "all"):
            fn(seeds)
