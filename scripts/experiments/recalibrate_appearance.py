"""Recalibración de `appearance_sep_lo` y `swap_min_mean` con el descriptor contaminado (T-244, criterio (d)).

Rejilla de 9 combinaciones (`appearance_sep_lo` x `swap_min_mean`), cada una con `--descriptors contaminado`,
8 realizaciones y las semillas dadas. Regla de elección (fijada en el diseño antes de medir):
(1) entre las que cumplen (b2), la de menor suma de la media de `origen` (casos) en las 12 celdas; empate, menor suma
de la media de `origen` (fotogramas); empate, la más cercana a 0,3/0,1 (pasos de rejilla) y, si sigue, la de
`sep_lo` mayor. (2) Si ninguna cumple, el mismo orden entre todas. Control obligatorio de la elegida: con
`no_informativos` y `no_informativos_ruido` ninguna celda tiene la media de `origen` por encima de la geometría;
si falla se descarta y se pasa a la siguiente. Uso:

    .venv/bin/python scripts/experiments/recalibrate_appearance.py --seeds 0-19 --realizations 8 [--jobs 4]
"""

import argparse
import contextlib
import io
import itertools
import multiprocessing
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sweep_player_tracker as sw

SEP_LO = (0.1, 0.2, 0.3)
SWAP_MIN_MEAN = (0.05, 0.1, 0.2)
CENTER = (SEP_LO.index(0.3), SWAP_MIN_MEAN.index(0.1))  # los valores de hoy, para el desempate


def _kw(sep_lo, swap):
    return {"appearance": True, "appearance_sep_lo": sep_lo, "swap_min_mean": swap}


def evaluate(args):
    """Una combinación: tabla de (b2), sumas y texto. Función de nivel de módulo (la usa `multiprocessing`)."""
    (sep_lo, swap), seeds, n_real, geo = args
    res = sw.main(seeds, "contaminado", _kw(sep_lo, swap), n_real, quiet=True)
    app = sw.cell_tables(res["reals"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = sw.print_decide(geo, app, n_real)
    cells = sorted(res["reals"][0])
    return {
        "combo": (sep_lo, swap), "ok": ok, "text": buf.getvalue(),
        "sum_cases": float(sum(np.mean(app[c]) for c in cells)),
        "sum_frames": float(sum(np.mean([r[c]["origin_frames"] for r in res["reals"]]) for c in cells)),
    }


def order_key(r):
    sep_lo, swap = r["combo"]
    dist = abs(SEP_LO.index(sep_lo) - CENTER[0]) + abs(SWAP_MIN_MEAN.index(swap) - CENTER[1])
    return (not r["ok"], r["sum_cases"], r["sum_frames"], dist, -sep_lo)


def control_ok(combo, seeds, n_real, geo) -> tuple[bool, dict]:
    """Control de descriptores no informativos: ninguna celda con la media de `origen` sobre la geometría."""
    worst = {}
    for mode in ("no_informativos", "no_informativos_ruido"):
        res = sw.main(seeds, mode, _kw(*combo), n_real, quiet=True)
        app = sw.cell_tables(res["reals"])
        worst[mode] = max(float(np.mean(app[c])) - geo[c] for c in app)
    return all(v <= 0 for v in worst.values()), worst


def main(seeds, n_real=8, jobs=1):
    geo = {c: s["origin"] for c, s in sw.sweep(seeds, "ninguno", {"appearance": True}).items()}
    tasks = [(c, seeds, n_real, geo) for c in itertools.product(SEP_LO, SWAP_MIN_MEAN)]
    if jobs > 1:
        with multiprocessing.Pool(jobs) as pool:
            results = pool.map(evaluate, tasks)
    else:
        results = [evaluate(t) for t in tasks]
    for r in results:
        print(f"== appearance_sep_lo={r['combo'][0]}, swap_min_mean={r['combo'][1]}: "
              f"{'cumple' if r['ok'] else 'no cumple'} (b2) | suma media origen casos {r['sum_cases']:.3f} "
              f"| fotogramas {r['sum_frames']:.1f}")
        print(r["text"], end="")
    print("tabla: sep_lo swap_min_mean (b2) suma_casos suma_fotogramas")
    for r in sorted(results, key=order_key):
        print(f"  {r['combo'][0]:<4} {r['combo'][1]:<5} {'sí' if r['ok'] else 'no'} "
              f"{r['sum_cases']:8.3f} {r['sum_frames']:10.1f}")
    chosen = None
    for r in sorted(results, key=order_key):
        passed, worst = control_ok(r["combo"], seeds, n_real, geo)
        print(f"control no informativos con {r['combo']}: peor (media - geometría) por modo "
              f"{ {k: round(v, 3) for k, v in worst.items()} } -> {'pasa' if passed else 'descartada'}")
        if passed:
            chosen = r
            break
    if chosen is None:
        print("elegida: ninguna (todas fallan el control)")
        return None
    print(f"elegida: appearance_sep_lo={chosen['combo'][0]}, swap_min_mean={chosen['combo'][1]} "
          f"(b2 en estas semillas: {'merece la pena' if chosen['ok'] else 'no merece la pena'})")
    return chosen


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--realizations", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1, help="procesos en paralelo (no cambia el orden de la salida)")
    a = ap.parse_args()
    main(sw.parse_seeds(a.seeds), a.realizations, a.jobs)
