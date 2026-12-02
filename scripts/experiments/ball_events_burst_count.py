"""Cuenta las cajas de `_find_bursts` y la fracción de fotogramas anulados por tramo (criterio a de T-215).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_count.py N SEMILLAS [clave=valor ...]

SEMILLAS: `0-15` o `7`. Claves de `tests/ball_scenarios.random_shot` (`noise_px`, `drop`, `friction`, `outliers`;
tuplas con `ast.literal_eval`) y, con prefijo `prm.`, campos de `EventParams` (p. ej. `prm.burst_poly_deg=2`).
Mismo camino que `track_ball`: `remove_outliers` -> `split_runs` -> `_find_bursts` por tramo. La fracción anulada
de un tramo = observaciones válidas dentro de la unión de cajas / observaciones válidas del tramo.
Para el «antes»: `PYTHONPATH=<worktree>/src` (se imprime `padel.__file__` y el SHA de git).
"""

import ast
import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import shots

import padel
from padel.tracking.ball import remove_outliers
from padel.tracking.ball_events import EventParams, _find_bursts, split_runs


def _count(S, prm):
    boxes, fracs = [], []
    for i, s in enumerate(S):
        uv = remove_outliers(s.uv)
        for r in split_runs(uv, prm.split_gap_frames):
            tt, uu = s.t[r], uv[r]
            valid = ~np.isnan(uu[:, 0])
            bx = _find_bursts(tt, uu, prm)
            boxes += [(i, a, b) for a, b in bx]
            cut = np.zeros(len(tt), bool)
            for a, b in bx:
                cut[a + 1 : b + 1] = True
            fracs.append(float((cut & valid).sum() / max(1, valid.sum())))
    return boxes, fracs


def main():
    n = int(sys.argv[1])
    lo, _, hi = sys.argv[2].partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    kw, pk = {}, {}
    for a in sys.argv[3:]:
        k, v = a.split("=", 1)
        (pk if k.startswith("prm.") else kw)[k.removeprefix("prm.")] = ast.literal_eval(v)
    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    print(f"padel.__file__ = {padel.__file__}  git={sha}  shot={kw}  prm={pk}")
    prm = EventParams(**pk)
    has_cap = "burst_max_frac" in {f.name for f in dataclasses.fields(EventParams)}
    all_boxes, all_fracs, ntot, dropped = [], [], 0, 0
    for seed in seeds:
        S = shots(n, seed=seed, **kw)
        ntot += len(S)
        boxes, fracs = _count(S, prm)
        all_boxes += [(seed, i, a, b) for i, a, b in boxes]
        all_fracs += fracs
        if has_cap and prm.burst_max_frac > 0:
            off, _ = _count(S, dataclasses.replace(prm, burst_max_frac=0))
            dropped += len(off) - len(boxes)
    f = np.array(all_fracs)
    print(f"tiros {ntot}  tramos {len(f)}  tramos con caja {int((f > 0).sum())}")
    print(f"cajas (semilla, tiro, a, b): {all_boxes}")
    print(f"total cajas {len(all_boxes)}  fracción anulada por tramo: máx {f.max():.3f}  p95 {np.percentile(f, 95):.3f}")
    print(f"cajas descartadas por el tope: {dropped if has_cap else 'n/a (sin burst_max_frac)'}")


if __name__ == "__main__":
    main()
