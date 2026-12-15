"""T-014: mide M1-M5 (posicionamiento de pareja) con la cadena completa sobre `padel.sim`.

Uso: python scripts/experiments/positioning_eval.py [a|b|c|d|e|all] [semilla_ini] [semilla_fin_exclusiva]
Por defecto semillas 0-4 (rango [0, 5)). Imprime el peor caso por pareja/semilla y variante.
M1 (a) escena A; M2 (b) paradas; M3 (c) huecos; M4 (d) rally; M5 histéresis (escena B).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from test_positioning import (
    CALIB,
    DT,
    SCENES,
    STOP_SCENES,
    chain,
    gap_track,
    hand_truth,
    raw_chain,
    runs_of,
    truth_states,
)

from padel.analytics.positioning import STATES, pair_positioning
from padel.tracking.smoothing import smooth_tracks
from padel.types import TEAMS


def m1(seeds):
    print("M1 (a): escena A; peor |time_s - verdad| (s y % del total) y peor instante (s)")
    for v in (1.0, 2.5):
        key = ("A", v)
        truth = SCENES[key]()
        variants = [("sin ruido", chain(key, 0.0, 0))] + [(f"2px s{s}", chain(key, 2.0, s)) for s in seeds]
        for name, sm in variants:
            rep = pair_positioning(sm)
            worst_s, worst_t, same = 0.0, 0.0, True
            for team in TEAMS:
                st = truth_states(truth, team)
                runs = runs_of(st)
                pp = rep.teams[team]
                for s in STATES:
                    worst_s = max(worst_s, abs(pp.time_s[s] - st.count(s) * DT))
                same &= [(t.from_state, t.to_state) for t in pp.transitions] == [
                    (runs[i][0], runs[i + 1][0]) for i in range(len(runs) - 1)
                ]
                for t, r in zip(pp.transitions, runs[1:], strict=False):
                    worst_t = max(worst_t, abs(t.t_s - r[1] * DT))
            total = len(truth["P1"]) * DT
            print(f"  v={v} {name}: estado {worst_s:.3f} s ({worst_s / total * 100:.2f} %) instante {worst_t:.3f} s "
                  f"listas iguales {same}")


def m2(seeds):
    print("M2 (b): paradas de 10 s; peor % en el estado correcto y nº de transiciones")
    for name, (_, _, _, expected) in STOP_SCENES.items():
        key = ("stop", name)
        pct, ntr = 100.0, 0
        for s in seeds:
            rep = pair_positioning(chain(key, 2.0, s))
            for pp in rep.teams.values():
                pct = min(pct, 100 * pp.time_s[expected] / pp.total_s)
                ntr += len(pp.transitions)
        print(f"  {name}: peor {pct:.2f} %, transiciones {ntr}")


def m3(seeds):
    print("M3 (c): huecos")
    for scene in ("ataque", "mixto_a"):
        pp = pair_positioning(gap_track(raw_chain(("stop", scene), 2.0, 0), 100, 25)).teams["T1"]
        print(f"  parada {scene}: sin dato {pp.no_data_frames} fot ({pp.no_data_s:.2f} s) "
              f"estado {max(pp.time_s.values()):.2f} s transiciones {len(pp.transitions)} "
              f"suma {abs(sum(pp.time_s.values()) + pp.no_data_s - pp.total_s):.1e}")
    key = ("A", 2.5)
    for s in [None, *seeds]:
        raw = raw_chain(key, 0.0, 0) if s is None else raw_chain(key, 2.0, s)
        base = pair_positioning(smooth_tracks(raw, CALIB))
        gap = pair_positioning(gap_track(raw, 228, 25))
        for team in TEAMS:
            b, g = base.teams[team], gap.teams[team]
            same = [(t.from_state, t.to_state) for t in b.transitions] == [(t.from_state, t.to_state) for t in g.transitions]
            dt = max((abs(x.t_s - y.t_s) for x, y in zip(b.transitions, g.transitions, strict=False)), default=0.0)
            dm = max(abs(g.time_s[x] - b.time_s[x]) for x in ("mixed", "defense"))
            da = g.time_s["attack"] - (b.time_s["attack"] - 1.0)
            print(f"  A v=2.5 {'sin ruido' if s is None else f'2px s{s}'} {team}: listas iguales {same} "
                  f"instante {dt:.3f} s mixto/defensa {dm:.3f} s ataque-1s {da:+.3f} s")


def m4(seeds):
    key = ("rally",)
    truth = SCENES[key]()
    ref = pair_positioning(hand_truth(truth))
    print("M4 (d): rally(6, 25)")
    for name, sm in [("sin ruido", chain(key, 0.0, 0))] + [(f"2px s{s}", chain(key, 2.0, s)) for s in seeds]:
        rep = pair_positioning(sm)
        for team in TEAMS:
            g, r = rep.teams[team], ref.teams[team]
            dt = max(abs(g.time_s[s] - r.time_s[s]) for s in STATES)
            same = [(t.from_state, t.to_state) for t in g.transitions] == [(t.from_state, t.to_state) for t in r.transitions]
            print(f"  {name} {team}: peor tiempo {dt:.3f} s transiciones {len(g.transitions)} iguales {same}")
    for team in TEAMS:
        print(f"  verdad {team}: " + ", ".join(f"{t.from_state}->{t.to_state} {t.t_s:.2f}" for t in ref.teams[team].transitions))


def m5(seeds):
    print("M5 (histéresis, escena B): transiciones con 0,5 s y 0,2 s")
    key = ("B",)
    truth = SCENES[key]()
    print("  verdad T1:", [(s, round(n * DT, 2)) for s, _, n in runs_of(truth_states(truth, "T1"))])
    for name, sm in [("sin ruido", chain(key, 0.0, 0))] + [(f"2px s{s}", chain(key, 2.0, s)) for s in seeds]:
        for dwell in (0.5, 0.2):
            pp = pair_positioning(sm, dwell).teams["T1"]
            print(f"  {name} dwell {dwell}: {len(pp.transitions)} transiciones "
                  f"[{', '.join(f'{t.t_s:.2f}' for t in pp.transitions)}] mixto {pp.time_s['mixed']:.2f} s")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    seeds = range(lo, hi)
    for key, fn in (("a", m1), ("b", m2), ("c", m3), ("d", m4), ("e", m5)):
        if which in (key, "all"):
            fn(seeds)
