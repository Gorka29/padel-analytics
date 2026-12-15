"""T-025: mide M1–M5 de las métricas tácticas sobre las escenas de `tests/test_tactics.py`.

Uso: `.venv/bin/python scripts/experiments/tactics_eval.py [seed_lo seed_hi]` (por defecto semillas 0–4).
Imprime el peor caso por métrica: regiones (a), separación media y cuerda (b), conjuntos (b), paradas (c) y rally (e).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import test_tactics as T

from padel.analytics.tactics import REGIONS, lateral_velocity, tactical_stats
from padel.types import PLAYER_IDS, TEAMS


def seeds() -> list[int]:
    if len(sys.argv) >= 3:
        return list(range(int(sys.argv[1]), int(sys.argv[2]) + 1))
    return list(range(5))


def m1() -> None:
    print("M1 regiones (peor error por jugador y región)")
    for v in (1.0, 2.5):
        key = ("R", v)
        truth = T.SCENES[key]()
        for sd in (None, *seeds()):
            rep = tactical_stats(T.sm_of(key, sd))
            worst = max(
                abs(rep.players[p].time_s[r] - T.truth_region_time(truth, p)[r]) for p in PLAYER_IDS for r in REGIONS
            )
            total = rep.players["P1"].total_s
            print(f"  v={v} seed={sd}: {worst / T.DT:.0f} fot = {100 * worst / total:.2f} % del total")


def m2() -> None:
    print("M2 cuerda (error relativo de la separación media; % en cuerda)")
    for s in (2.0, 4.0, 6.0):
        for sd in (None, *seeds()):
            rep = tactical_stats(T.sm_of(("rope", s), sd))
            res = [
                f"{t} {100 * (rep.teams[t].rope.mean_sep_m - s) / s:+.2f} % cuerda {rep.teams[t].rope.pct['on_rope']:.1f} %"
                for t in TEAMS
            ]
            print(f"  s={s} seed={sd}: " + "; ".join(res))


def m3() -> None:
    print("M3 conjuntos (escena J): error en fotogramas por tramo y total")
    truth, bounds = T.scene_j_bounds()
    for sd in (None, *seeds()):
        sm = T.sm_of(("J",), sd)
        rep = tactical_stats(sm)
        line = []
        for t, (a, b) in TEAMS.items():
            jt = T.truth_joint(truth[a][:, 0], truth[b][:, 0])
            err = [round(rep.teams[t].joint.joint_s / T.DT) - int(jt.sum())]
            per = []
            va, vb = lateral_velocity(sm, a), lateral_velocity(sm, b)
            jg = ((va >= 0.5) & (vb >= 0.5)) | ((va <= -0.5) & (vb <= -0.5))
            for k0, k1 in bounds:
                per.append(int(jg[k0:k1].sum()) - int(jt[k0:k1].sum()))
            tot = rep.teams[t].total_s / T.DT
            line.append(f"{t} tramos {per} total {err[0]:+d} fot ({100 * abs(err[0]) / tot:.2f} %)")
        print(f"  seed={sd}: " + " | ".join(line))


def m4() -> None:
    print("M4 paradas (peor % en región, cuerda y conjunto)")
    reg, rope, joint = 100.0, 100.0, 0.0
    for name, (_, (ra, rb, rs)) in T.STOPS.items():
        for sd in seeds():
            rep = tactical_stats(T.chain(("stop", name), 2.0, sd))
            for t, (a, b) in TEAMS.items():
                reg = min(
                    reg,
                    100 * rep.players[a].time_s[ra] / rep.players[a].data_s,
                    100 * rep.players[b].time_s[rb] / rep.players[b].data_s,
                )
                rope = min(rope, 100 * rep.teams[t].rope.time_s[rs] / rep.teams[t].data_s)
                joint = max(joint, rep.teams[t].joint.pct)
    print(f"  región {reg:.1f} %, cuerda {rope:.1f} %, conjunto {joint:.2f} %")


def m5() -> None:
    print("M5 rally sin ruido frente a la verdad (fotogramas)")
    ref = tactical_stats(T.hand_truth(T.rally_truth()))
    rep = tactical_stats(T.chain(("rally",), 0.0, 0))
    for p in PLAYER_IDS:
        print(f"  {p}: " + ", ".join(
            f"{r} {rep.players[p].time_s[r] / T.DT:.0f}/{ref.players[p].time_s[r] / T.DT:.0f}" for r in REGIONS))
    for t in TEAMS:
        g, r = rep.teams[t], ref.teams[t]
        print(f"  {t}: cuerda {g.rope.time_s['on_rope'] / T.DT:.0f}/{r.rope.time_s['on_rope'] / T.DT:.0f}"
              f" conjuntos {g.joint.joint_s / T.DT:.0f}/{r.joint.joint_s / T.DT:.0f}")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    for f in (m1, m2, m3, m4, m5):
        f()
