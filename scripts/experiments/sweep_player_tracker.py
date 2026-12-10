"""Barrido de robustez del tracker de jugadores (T-002, ampliado en T-009).

20 semillas x 3 niveles de ruido en los escenarios difíciles: cruce ajustado de compañeros con
oclusión, jugador que se pierde 1 s corriendo hacia su compañero y público junto a la línea
mientras falta un jugador. Uso:

    .venv/bin/python scripts/experiments/sweep_player_tracker.py [--seeds 0-19]

Con `--descriptors MODO` (T-009) las detecciones llevan un descriptor de apariencia simulado
(`ruidosos`, `enganosos`, `no_informativos`, `no_informativos_ruido`; `ninguno` = sólo geometría),
se añade el escenario `coinciden` (dos compañeros llegan al mismo punto, se paran 1 s y salen) y
cada celda da además la identidad por ORIGEN de la detección (`origin_report`, D1 del diseño).
Sin `--descriptors` la salida es la de siempre.

T-244: `--descriptors contaminado` (vecino < 0,7 m y componente común por pareja), `--realizations N` (semilla de
descriptores `seed + 1000·r`; resumen por celda y acierto del descriptor suelto) y `--decide` (regla (b2) frente a la
geometría, `--descriptors ninguno`).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from player_scenarios import (
    DESC_DIM,
    DESC_MODES,
    DESC_SIGMA,
    DESC_TEAM_RHO,
    add_ankle_noise,
    add_descriptors,
    descriptor_accuracy,
    detections,
    identity_report,
    meet_and_stop,
    origin_report,
    segment,
    times,
    wander,
)
from test_tracking_players import _crossing, _visible

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


def run(stats, name, t, truth, observed, noise, seed, mode=None, tracker_kw=None, dseed_shift=0, acc=None, **kw):
    """Una ejecución. `dseed_shift` (T-244) desplaza sólo la semilla de los descriptores (`seed + 1000·r`); el
    escenario, el barajado y el ruido de tobillos siguen con `seed`. `acc` acumula el acierto del descriptor suelto."""
    extra = kw.get("extra_people") or []
    frames = detections(CAM, t, observed, shuffle_seed=seed, tag_origin=mode is not None, **kw)
    if mode is not None:
        people_xy = [truth[p] for p in observed] + [np.tile(e, (len(t), 1)) for e in extra]
        add_descriptors(frames, mode, seed + dseed_shift, 4 + len(extra), people_xy=people_xy)
        if acc is not None and mode != "ninguno":
            rho = DESC_TEAM_RHO if mode == "contaminado" else 0.0
            a = descriptor_accuracy(frames, people_xy, 4 + len(extra), rho)
            for key in (name, None):
                tot = acc.setdefault(key, dict.fromkeys(a, 0))
                for k, v in a.items():
                    tot[k] += v
    if noise:
        frames = add_ankle_noise(frames, noise, seed)
    track = track_players(CALIB, frames, **(tracker_kw or {}))
    rep = identity_report(track, truth, far_m=1.0)
    s = stats.setdefault((name, noise), {"cases": 0, "bad": 0, "wrong_frames": 0, "lost": 0,
                                         "strict": 0, "origin": 0, "origin_frames": 0, "unassigned": 0,
                                         "ambiguous": 0, "bad_list": []})
    s["cases"] += 1
    bad = rep["wrong"] > 0 or rep["switches"] > 0
    s["bad"] += bad
    s["wrong_frames"] += rep["wrong"]
    s["lost"] += rep["tracked"] < _visible(observed)
    if mode is not None:
        o = origin_report(track, frames, truth)
        s["strict"] += o["strict"] > 0
        s["origin"] += o["origin"] > 0
        s["origin_frames"] += o["origin"]
        s["unassigned"] += o["unassigned"]
        s["ambiguous"] += o["ambiguous"]
        if bad:
            s["bad_list"].append(f"{seed}:{rep['wrong']}/{rep['switches']}/origen {o['origin']}")


def parse_seeds(text: str) -> range:
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def sweep(seeds, mode=None, tracker_kw=None, dseed_shift=0, acc=None) -> dict:
    """Los 4 escenarios x 3 niveles de ruido x `seeds`; devuelve las estadísticas por celda `(nombre, ruido)`."""
    stats = {}
    kw = {"mode": mode, "tracker_kw": tracker_kw, "dseed_shift": dseed_shift, "acc": acc}
    for seed in seeds:
        rng = np.random.default_rng(100 + seed)
        for noise in (0.0, 1.0, 2.0):
            # cruce de compañeros con 0,1–0,6 m de separación y el de detrás ocluido 4–15 fotogramas
            t, truth, k = _crossing(rng.uniform(0.1, 0.6), rng.uniform(1.0, 1.8))
            obs = {p: v.copy() for p, v in truth.items()}
            occ = int(rng.integers(4, 16))
            for back in ("P2", "P4"):
                obs[back][k - occ // 2 : k + occ // 2] = np.nan
            run(stats, "cruce_ocluido", t, truth, obs, noise, seed, **kw)

            # P1 corre hacia P2 (quieto) y se pierde 1 s mientras frena
            stop_x = rng.uniform(5.3, 6.6)
            t = times(6.0)
            truth = wander(t, seed)
            truth["P2"] = np.tile([7.0, 6.0], (len(t), 1))
            truth["P1"] = np.vstack([segment((2, 6), (stop_x, 6), 120), np.tile([stop_x, 6], (60, 1))])
            obs = {p: v.copy() for p, v in truth.items()}
            g0 = int(rng.integers(80, 100))
            obs["P1"][g0 : g0 + 30] = np.nan
            run(stats, "corre_hacia_companero", t, truth, obs, noise, seed, **kw)

            # un jugador falta 1 s y hay público fuera de la línea a su altura
            t = times(10.0)
            truth = wander(t, seed)
            obs = {p: v.copy() for p, v in truth.items()}
            pid = ("P1", "P2", "P3", "P4")[seed % 4]
            obs[pid][120:150] = np.nan
            x_extra = float(rng.choice([-0.8, -0.4, -0.1, 10.1, 10.4, 10.8]))
            run(stats, "publico_y_ausente", t, truth, obs, noise, seed, **kw,
                extra_people=[(x_extra, truth[pid][120][1])])

            if mode is not None:  # escenario nuevo, con su propio generador (no consume `rng`)
                t, truth = meet_and_stop(seed)
                run(stats, "coinciden", t, truth, truth, noise, seed, **kw)

    return stats


def print_block(stats, mode, seeds) -> None:
    """El bloque de siempre: cabecera de descriptores y una línea por celda."""
    if mode is not None:
        print(f"descriptores: modo {mode}, D={DESC_DIM}, sigma={DESC_SIGMA}, "
              f"semillas {seeds.start}-{seeds.stop - 1}")
    for (name, noise), s in sorted(stats.items()):
        line = (f"{name:22s} ruido {noise} px: error de identidad en {s['bad']}/{s['cases']} casos "
                f"({s['wrong_frames']} fotogramas mal), detecciones perdidas en {s['lost']}")
        if mode is not None:
            line += (f" | estricto {s['strict']}/{s['cases']} | origen {s['origin']}/{s['cases']} "
                     f"({s['origin_frames']} fotogramas) | sin asignar {s['unassigned']} "
                     f"| ambiguos {s['ambiguous']}")
        print(line)
        if mode is not None and s["bad_list"]:
            print("    casos con error (semilla:mal/cambios/origen): " + ", ".join(s["bad_list"]))


def _mm(values) -> str:
    return f"media {np.mean(values):.3f} máximo {max(values)}"


def print_summary(reals) -> None:
    """Resumen por celda sobre las realizaciones: `origen` (casos) por realización, media y máximo; columna de
    hoy (casos con error y perdidas) y `origen` (fotogramas)."""
    print(f"resumen de {len(reals)} realizaciones")
    for cell in sorted(reals[0]):
        name, noise = cell
        rows = [r[cell] for r in reals]
        print(f"{name:22s} ruido {noise} px: origen (casos) {[r['origin'] for r in rows]} "
              f"{_mm([r['origin'] for r in rows])} | error de identidad {_mm([r['bad'] for r in rows])} "
              f"| perdidas {_mm([r['lost'] for r in rows])} "
              f"| origen (fotogramas) {_mm([r['origin_frames'] for r in rows])}")


def print_accuracy(acc) -> None:
    """(a2) acierto del descriptor suelto con y sin vecino a < 0,7 m, total y por escenario."""
    def line(a, label):
        p, q = a["near_ok"] / max(a["near_n"], 1), a["rest_ok"] / max(a["rest_n"], 1)
        diff = f"{100 * (q - p):.1f} puntos" if a["near_n"] and a["rest_n"] else "n/d (sin detecciones cerca)"
        print(f"{label}acierto del descriptor suelto: cerca {a['near_ok']}/{a['near_n']} ({100 * p:.1f} %) "
              f"| resto {a['rest_ok']}/{a['rest_n']} ({100 * q:.1f} %) | diferencia {diff}")
    line(acc[None], "")
    for name in sorted(k for k in acc if k is not None):
        line(acc[name], f"  {name}: ")


CLAVE = (("cruce_ocluido", 2.0), ("coinciden", 2.0))  # celdas de la regla (b2)


def decide_b2(geo: dict, app: dict, n_real: int) -> tuple[bool, list[str]]:
    """Regla (b2) de T-244, función pura. `geo[celda]` = `origen` (casos) de la geometría; `app[celda]` = lista de
    `origen` (casos) por realización. «Media menor» es estricta; «≤ geometría» y «por encima» comparan con
    la geometría de la celda. Devuelve (merece la pena, condiciones que fallan)."""
    need = -(-6 * n_real // 8)  # 6 de 8
    fails = []
    for cell in CLAVE:
        g, vals = geo[cell], app[cell]
        if not float(np.mean(vals)) < g:
            fails.append(f"{cell[0]} {cell[1]} px: media {np.mean(vals):.3f} no es menor que geometría {g}")
        k = sum(v <= g for v in vals)
        if k < need:
            fails.append(f"{cell[0]} {cell[1]} px: sólo {k}/{n_real} realizaciones ≤ geometría {g} (hacen falta {need})")
    for cell in sorted(app):
        if float(np.mean(app[cell])) > geo[cell]:
            fails.append(f"{cell[0]} {cell[1]} px: media {np.mean(app[cell]):.3f} por encima de geometría {geo[cell]}")
    return not fails, fails


def cell_tables(reals) -> dict:
    return {cell: [r[cell]["origin"] for r in reals] for cell in reals[0]}


def print_decide(geo: dict, app: dict, n_real: int) -> bool:
    for cell in sorted(app):
        vals = app[cell]
        print(f"{cell[0]:22s} ruido {cell[1]} px: geometría {geo[cell]} | media {np.mean(vals):.3f} "
              f"| máximo {max(vals)} | realizaciones ≤ g: {sum(v <= geo[cell] for v in vals)}/{n_real}")
    ok, fails = decide_b2(geo, app, n_real)
    print("regla (b2): merece la pena" if ok else f"regla (b2): no merece la pena ({'; '.join(fails)})")
    return ok


def main(seeds=range(20), mode=None, tracker_kw=None, realizations=None, decide=False, quiet=False) -> dict:
    """Barrido. Sin `realizations`: la salida de siempre. Con `realizations=N`: realizaciones r = 0..N-1 con semilla
    de descriptores `seed + 1000·r` (T-244). Devuelve `{"reals": [stats por r], "acc": ..., "geo": ..., "ok": ...}`."""
    out = print if not quiet else (lambda *a, **k: None)
    n = realizations or 1
    acc: dict = {}
    reals = []
    for r in range(n):
        stats = sweep(seeds, mode, tracker_kw, 1000 * r, acc if realizations else None)
        reals.append(stats)
        if realizations:
            out(f"realización {r}")
        if not quiet:
            print_block(stats, mode, seeds)
    res = {"reals": reals, "acc": acc or None, "geo": None, "ok": None}
    if realizations:
        if not quiet:
            print_summary(reals)
            if acc:
                print_accuracy(acc)
        if decide:
            geo_stats = sweep(seeds, "ninguno", tracker_kw)
            res["geo"] = {c: s["origin"] for c, s in geo_stats.items()}
            if quiet:
                res["ok"] = decide_b2(res["geo"], cell_tables(reals), n)[0]
            else:
                res["ok"] = print_decide(res["geo"], cell_tables(reals), n)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--descriptors", choices=DESC_MODES, default=None,
                    help="descriptores simulados (T-009); sin la opción, el barrido de siempre")
    ap.add_argument("--seeds", default="0-19", help="rango de semillas, p. ej. 0-19 (por defecto)")
    ap.add_argument("--no-appearance", action="store_true", help="apariencia apagada en el tracker (geometría pura)")
    ap.add_argument("--set", action="append", default=[], metavar="PARAM=VALOR",
                    help="parámetro numérico de PlayerTracker (variantes), p. ej. --set appearance_weight=1.5")
    ap.add_argument("--realizations", type=int, default=None, metavar="N",
                    help="N realizaciones de los descriptores (semilla seed + 1000·r, T-244) con resumen por celda")
    ap.add_argument("--decide", action="store_true",
                    help="aplica la regla (b2) de T-244 contra la geometría (exige --realizations)")
    args = ap.parse_args()
    if args.decide and not args.realizations:
        ap.error("--decide exige --realizations")
    if args.decide and args.descriptors in (None, "ninguno"):
        ap.error("--decide exige --descriptors con descriptores (no ninguno)")
    # la apariencia está apagada por defecto en el tracker (T-009 [~]): el barrido la enciende con --descriptors
    kw = {"appearance": args.descriptors is not None and not args.no_appearance}
    kw.update({k: float(v) for k, v in (s.split("=", 1) for s in args.set)})
    main(parse_seeds(args.seeds), args.descriptors, kw or None, args.realizations, args.decide)
