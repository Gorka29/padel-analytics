"""Cifras de T-037 (golpes por fusión de audio + trayectoria frente a sólo trayectoria). Fuera del gate.

Uso:
    .venv/bin/python scripts/experiments/hit_fusion_eval.py fingerprint OUT.json
        Huellas de `synth_rally_audio(s, sr=8000)` por defecto, semillas 0-39 (SC4). Se generó sobre `origin/main`
        antes de tocar `sim_audio.py`.
    .venv/bin/python -u scripts/experiments/hit_fusion_eval.py tune [--workers N] [--cache DIR]
        Pasada por coordenadas (semillas 0-19, SNR 10 dB, vecino encendido) con la regla de ajuste del diseño: de
        cada rejilla, partiendo de `fs.START` (valores de partida del diseño), se queda el valor de mayor F1 de la fusión entre los que cumplen (1) P fusión >= P base - 0,02,
        (2) % jugador fusión >= % base - 0,02 y (3) `viol_audio` = 0. Con empate de F1 gana el más conservador.
    .venv/bin/python -u scripts/experiments/hit_fusion_eval.py dev [--snr 10|0] [--workers N] [--cache DIR]
        Semillas 0-19 con los valores por defecto de `FusionParams` (SC7, SC8, SC8b).
    .venv/bin/python -u scripts/experiments/hit_fusion_eval.py reserve [--snr 10|0] [--workers N]
        Semillas 20-39: la reserva de QA. SÓLO QA y una sola vez; no ajusta nada.

`track_ball` (5-90 s de CPU por rally) va una vez por semilla en un `ProcessPoolExecutor` y se reutiliza en las dos
columnas y en toda la rejilla. La fusión y los recuentos de (d) van en el proceso principal sobre la lista devuelta
(la misma que recibe `fuse_hits`: la identidad de «golpe creado o movido» depende de ello). `--cache DIR` guarda esos
eventos en `DIR/base_<semilla>.pkl` para no repetir `track_ball` entre ejecuciones (los pickles se leen antes de
fusionar, así que la lista que ve `fuse_hits` y la del recuento es la misma).
"""

import argparse
import dataclasses
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))

import fusion_scenarios as fs

from padel.bench.stats import bootstrap_ci
from padel.sim import simulate_rally
from padel.sim_audio import synth_rally_audio
from padel.tracking.ball import track_ball
from padel.tracking.hit_fusion import FusionParams, fuse_hits

DEV = range(20)
RESERVE = range(20, 40)

# Rejillas de la pasada de ajuste, en el orden del diseño; el último valor es el más conservador.
GRID = (
    ("min_score", (6.0, 8.0, 10.0), "high"),
    ("refine_s", (0.2, 0.15, 0.1), "low"),
    ("min_side", (3, 4), "high"),
    ("min_kink", (0.6, 0.8, 1.0), "high"),
    ("kink_tol_s", (0.035, 0.02), "low"),
    ("max_ray_m", (0.8, 0.6, 0.4), "low"),
    ("contact_guard_s", (0.05, 0.1, 0.15, 0.25), "high"),
)


def fingerprint_mode(out: str) -> None:
    data = {str(s): fs.fingerprint(synth_rally_audio(s, sr=8000)) for s in range(40)}
    Path(out).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"{len(data)} huellas en {out}")


# ---------------------------------------------------------------------------------------------- eventos de entrada
def _base(seed: int):
    """Eventos de `track_ball` sobre las detecciones del escenario de (b) (protocolo SC11 de T-021)."""
    r = simulate_rally(seed, fps=30, noise_px=1.0, drop=0.1)
    calib = fs.CourtCalibration.from_points(r.cam.reference_image_points(), image_size=(r.cam.width, r.cam.height))
    t, uv, boxes, pos = fs.rev.rally_inputs(r)
    return track_ball(t, uv, calib, boxes, pos).events


def base_events(seeds, workers: int, cache: str | None) -> dict[int, list]:
    out: dict[int, list] = {}
    todo = []
    for s in seeds:
        p = Path(cache) / f"base_{s}.pkl" if cache else None
        if p is not None and p.exists():
            out[s] = pickle.loads(p.read_bytes())
        else:
            todo.append(s)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for s, ev in zip(todo, ex.map(_base, todo), strict=True):
                out[s] = ev
                print(f"  track_ball semilla {s}: {sum(e.kind == 'hit' for e in ev)} golpes", flush=True)
                if cache:
                    Path(cache).mkdir(parents=True, exist_ok=True)
                    (Path(cache) / f"base_{s}.pkl").write_bytes(pickle.dumps(ev))
    return out


# ---------------------------------------------------------------------------------------------- una semilla
def run_seed(seed: int, base: list, snr: float, params: FusionParams) -> dict:
    s = fs.scenario(seed, snr_db=snr)
    out = fuse_hits(base, s.t, s.uv, s.calib, s.pos, s.onsets, params)
    cb, cf = fs.counts(s.r, base), fs.counts(s.r, out)
    n_nb, n_on = fs.neighbor_onsets(s.audio, s.onsets, params.min_score)
    in_ids = {id(e) for e in base}
    out_ids = {id(e) for e in out}
    return {
        "seed": seed,
        "n": sum(e.kind == "hit" for e in s.r.events),
        "base": cb, "fus": cf,
        "moved": sum(e.kind == "hit" and id(e) not in in_ids for e in out)
        - (sum(e.kind == "hit" for e in out) - sum(e.kind == "hit" for e in base)),
        "rescued": sum(e.kind == "hit" for e in out) - sum(e.kind == "hit" for e in base),
        "dropped": sum(e.kind == "hit" and id(e) not in out_ids for e in base),
        "viol_all_b": fs.neighbor_violations(s.r, s.audio, base),
        "viol_audio_b": fs.neighbor_violations(s.r, s.audio, base, inputs=base),
        "viol_all_f": fs.neighbor_violations(s.r, s.audio, out),
        "viol_audio_f": fs.neighbor_violations(s.r, s.audio, out, inputs=base),
        "n_nb": n_nb, "n_nb_onset": n_on,
    }


def f1(tp, fp, fn) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else float("nan")


def prf(tp, fp, fn):
    return (tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan"), f1(tp, fp, fn))


def summarize(rows: list[dict]) -> dict:
    tot: dict = {}
    for k in ("base", "fus"):
        for i, name in enumerate(("tp", "fp", "fn", "ok")):
            tot[f"{k}_{name}"] = int(sum(r[k][i] for r in rows))
    for k in ("n", "moved", "rescued", "dropped", "viol_all_b", "viol_audio_b", "viol_all_f", "viol_audio_f",
              "n_nb", "n_nb_onset"):
        tot[k] = int(sum(r[k] for r in rows))
    for k in ("base", "fus"):
        p, r_, f = prf(tot[f"{k}_tp"], tot[f"{k}_fp"], tot[f"{k}_fn"])
        tot[f"{k}_p"], tot[f"{k}_r"], tot[f"{k}_f1"] = p, r_, f
        tot[f"{k}_player"] = tot[f"{k}_ok"] / tot[f"{k}_tp"] if tot[f"{k}_tp"] else float("nan")
    return tot


def conditions(tot: dict) -> tuple[bool, bool, bool]:
    return (tot["fus_p"] >= tot["base_p"] - 0.02,
            tot["fus_player"] >= tot["base_player"] - 0.02,
            tot["viol_audio_f"] == 0)


def delta_ci(rows: list[dict]):
    g = np.array([[*r["fus"][:3], *r["base"][:3]] for r in rows], float)

    def stat(v):
        return f1(*v[:3]) - f1(*v[3:])

    return stat(g.sum(axis=0)), bootstrap_ci(g, stat, n_boot=2000, seed=0)


def print_rows(rows: list[dict]) -> None:
    print("semilla  N | base TP/FP/FN/jug | fusión TP/FP/FN/jug | mov resc | viol_all b/f | viol_audio b/f | vecinos/onset")
    for r in rows:
        b, f = r["base"], r["fus"]
        print(f"{r['seed']:>6} {r['n']:>3} | {b[0]:>3}/{b[1]:>2}/{b[2]:>3}/{b[3]:>3} | "
              f"{f[0]:>3}/{f[1]:>2}/{f[2]:>3}/{f[3]:>3} | {r['moved']:>3} {r['rescued']:>4} | "
              f"{r['viol_all_b']:>3}/{r['viol_all_f']:>3} | {r['viol_audio_b']:>3}/{r['viol_audio_f']:>3} | "
              f"{r['n_nb']:>3}/{r['n_nb_onset']:>3}")


def print_totals(rows: list[dict], label: str) -> dict:
    t = summarize(rows)
    print(f"== {label}: {len(rows)} rallies, {t['n']} golpes de la verdad")
    for k, name in (("base", "sólo trayectoria"), ("fus", "fusión")):
        print(f"  {name:>17}: TP {t[k + '_tp']} FP {t[k + '_fp']} FN {t[k + '_fn']}  "
              f"P {t[k + '_p']:.3f} R {t[k + '_r']:.3f} F1 {t[k + '_f1']:.3f}  "
              f"jugador correcto {t[k + '_ok']}/{t[k + '_tp']} = {100 * t[k + '_player']:.1f} %")
    d, ci = delta_ci(rows)
    print(f"  ΔF1 (fusión − base) = {d:+.3f}, IC95 bootstrap por rally = "
          f"{'sin intervalo' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'}")
    print(f"  movidos {t['moved']}, rescatados {t['rescued']}, golpes de entrada que faltan en la salida {t['dropped']}")
    print(f"  viol_all (todos los golpes junto a un vecino): sólo trayectoria {t['viol_all_b']}, fusión {t['viol_all_f']}")
    print(f"  viol_audio (creados o movidos por la fusión):   sólo trayectoria {t['viol_audio_b']}, "
          f"fusión {t['viol_audio_f']}")
    print(f"  señuelos vecinos {t['n_nb']}, con onset score >= min_score a <= 5 ms de su llegada {t['n_nb_onset']}")
    return {**t, "d": d, "ci": ci}


def evaluate(seeds, base, snr, params):
    return [run_seed(s, base[s], snr, params) for s in seeds]


# ---------------------------------------------------------------------------------------------- modos
def tune_mode(workers, cache):
    seeds = DEV
    base = base_events(seeds, workers, cache)
    params = fs.START  # valores de partida del diseño, no los defectos finales
    log = []
    for name, values, tie in GRID:
        results = []
        for v in values:
            cand = dataclasses.replace(params, **{name: v})
            tot = summarize(evaluate(seeds, base, 10.0, cand))
            ok = conditions(tot)
            results.append((v, tot, ok))
            print(f"  {name}={v}: F1 {tot['fus_f1']:.4f} P {tot['fus_p']:.3f} jugador {100 * tot['fus_player']:.1f} % "
                  f"viol_audio {tot['viol_audio_f']} viol_all {tot['viol_all_f']} "
                  f"cumple {''.join('SN'[not c] for c in ok)}", flush=True)
        valid = [x for x in results if all(x[2])]
        if valid:
            best = max(round(x[1]["fus_f1"], 12) for x in valid)
            tied = [x for x in valid if round(x[1]["fus_f1"], 12) == best]
        else:
            tied = [results[-1]]  # el más conservador
        pick = (max if tie == "high" else min)(tied, key=lambda x: x[0])
        params = dataclasses.replace(params, **{name: pick[0]})
        log.append((name, pick[0], bool(valid)))
        print(f"-> {name} = {pick[0]}{'' if valid else '  (ningún valor cumple las tres: el más conservador)'}",
              flush=True)
    print("configuración final:", {k: v for k, v in dataclasses.asdict(params).items()
                                   if k in {g[0] for g in GRID}})
    rows = evaluate(seeds, base, 10.0, params)
    print_rows(rows)
    t = print_totals(rows, "final, 0-19, SNR 10 dB")
    print("  condiciones 1, 2 y 3:", ["PASA" if c else "FALLA" for c in conditions(t)])


def dev_mode(snr, workers, cache):
    base = base_events(DEV, workers, cache)
    params = FusionParams()
    print("parámetros:", params)
    rows = evaluate(DEV, base, snr, params)
    print_rows(rows)
    t = print_totals(rows, f"dev 0-19, SNR {snr:g} dB")
    if snr == 10.0:
        c = conditions(t)
        print(f"  P fusión >= P base - 0,02: {'PASA' if c[0] else 'FALLA'}; "
              f"jugador >= base - 0,02: {'PASA' if c[1] else 'FALLA'}; viol_audio = 0: {'PASA' if c[2] else 'FALLA'}")
    assert t["viol_audio_b"] == 0


def reserve_mode(snr, workers):
    print("AVISO: reserva de QA (semillas 20-39). Se mide UNA sola vez y no se ajusta nada.")
    base = base_events(RESERVE, workers, None)
    params = FusionParams()
    print("parámetros:", params)
    rows = evaluate(RESERVE, base, snr, params)
    print_rows(rows)
    t = print_totals(rows, f"reserva 20-39, SNR {snr:g} dB")
    lo = t["ci"][0] if t["ci"] else float("nan")
    print(f"  SC6 límite inferior IC95 de ΔF1 > 0: {'PASA' if lo > 0 else 'FALLA'} ({lo:+.3f})")
    print(f"  SC6 P fusión - P base >= -0,02: {'PASA' if t['fus_p'] - t['base_p'] >= -0.02 else 'FALLA'} "
          f"({t['fus_p'] - t['base_p']:+.3f})")
    print(f"  SC6 jugador fusión - base >= -0,02: "
          f"{'PASA' if t['fus_player'] - t['base_player'] >= -0.02 else 'FALLA'} "
          f"({t['fus_player'] - t['base_player']:+.3f})")
    print(f"  SC8 viol_audio de la fusión = 0: {'PASA' if t['viol_audio_f'] == 0 else 'FALLA'} ({t['viol_audio_f']})")
    assert t["viol_audio_b"] == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    fp = sub.add_parser("fingerprint")
    fp.add_argument("out")
    for name in ("tune", "dev", "reserve"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=4)
        if name != "tune":
            p.add_argument("--snr", type=float, default=10.0, choices=(10.0, 0.0))
        if name != "reserve":
            p.add_argument("--cache", default=None)
    a = ap.parse_args()
    if a.mode == "fingerprint":
        fingerprint_mode(a.out)
    elif a.mode == "tune":
        tune_mode(a.workers, a.cache)
    elif a.mode == "dev":
        dev_mode(a.snr, a.workers, a.cache)
    else:
        reserve_mode(a.snr, a.workers)


if __name__ == "__main__":
    main()
