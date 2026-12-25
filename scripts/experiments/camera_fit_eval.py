"""Medida completa de T-047 (cámara ajustada con puntos de altura conocida), sólo en `padel.sim`. Fuera del gate.

Uso (CPU):
    .venv/bin/python -u scripts/experiments/camera_fit_eval.py dev
        Semillas de clics 0-4 y 80 golpes por celda (`shots(20, seed=s)`, s = 0-3): SC1 (punto principal desplazado),
        SC2 (control negativo sin alturas), SC4 (centrada, sin avisos), SC5 (sólo postes), SC7 (un clic malo con
        todos los puntos) y SC15 (un clic malo con pocos).
    .venv/bin/python -u scripts/experiments/camera_fit_eval.py robust
        SC3: semillas 100-159, punto principal a (+20, −15) px, las dos cámaras. El tope de fallos es de las 60: un
        trozo (`--seeds`) no da veredicto (salvo NO PASA si él solo ya lo supera).
    .venv/bin/python -u scripts/experiments/camera_fit_eval.py heights
        SC14, (f): SC1 con las alturas reales a ±2 y ±5 cm de las nominales, al azar por punto, y a +10 y −10 cm
        iguales en todas (estas dos, también con la cámara centrada). Sin umbral.
    .venv/bin/python -u scripts/experiments/camera_fit_eval.py serve
        SC13: juez de saque en `simulate_serve` 0-299, `default` centrada y a (+20, −15) px, clics de la semilla 0.
    .venv/bin/python -u scripts/experiments/camera_fit_eval.py ground
        SC12: punto de apoyo en una rejilla de 41 × 81 puntos sobre x ∈ [0, 10] e y ∈ [0, 20] m, semillas 0-4.

`--seeds LO-HI` parte la medida en trozos y `--jobs N` fija los procesos (por defecto núcleos − 2; el resultado no
depende de N). Las semillas de clics 20-24 y 9000-9004 son las reservas de QA: sólo `dev --reserve` y
`dev --reserve-b` las usan.

Los tiempos salen por stderr, así que stdout es idéntico entre ejecuciones. Código de salida: 0 si se cumplen los
umbrales de la suborden (`heights` no tiene), 1 si no, 2 si la entrada no es válida, 3 si un trozo de `robust` no
permite decidir.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"  # un hilo de BLAS por proceso: se fija antes de importar numpy

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))

from camera_fit_scenarios import (
    CAMERAS,
    POSTS,
    SHIFTS,
    bad_clicks,
    calibrate,
    direct_fit,
    event_metrics,
    failures,
    few_point_cases,
    ground_position_delta,
    pp_error,
    shot_events,
    true_camera,
)
from serve_scenarios import Metrics, score, series

from padel.analytics.serve_judge import SERVE_BANDS_NOISE1, judge_bounce, locate_serve_bounce
from padel.sim import simulate_serve

DEV_SEEDS = range(5)
RESERVE_SEEDS = range(20, 25)  # reserva de QA: sólo con `dev --reserve`
RESERVE_B_SEEDS = range(9000, 9005)  # reserva B de QA: sólo con `dev --reserve-b`
HEIGHT_ERRORS = ((0.02, 0.0), (0.05, 0.0), (0.0, 0.10), (0.0, -0.10))  # (± al azar, mismo signo en todas), m
GROUND_GRID = [(x, y) for x in np.linspace(0.0, 10.0, 41) for y in np.linspace(0.0, 20.0, 81)]  # SC12
ROBUST_SEEDS = range(100, 160)
SHOT_SEEDS = range(4)  # 4 × 20 = 80 golpes
SERVE_SEEDS = range(300)
ROBUST_MAX_FAILS = 2  # de 60, por cámara


def measure(cells: list[dict], pool) -> list[dict]:
    """Mide cada celda `{cam, shift, seed, heights, dz, bias}` sobre los 80 golpes. Cada (celda, semilla de golpes) es
    un trabajo independiente y `map` conserva el orden: el resultado no depende del número de procesos. Una cámara
    centrada con puntos de altura que avisa incumple (SC4: 0 avisos)."""
    calibs, jobs = [], []
    for c in cells:
        cam = true_camera(c["cam"], c["shift"])
        calib, notes = calibrate(cam, c["seed"], heights=c["heights"], dz=c["dz"], bias=c["bias"])
        calibs.append((cam, calib, notes))
        jobs += [(cam, calib, s) for s in SHOT_SEEDS]
    done = list(pool.map(shot_events, jobs))
    out = []
    n = len(SHOT_SEEDS)
    for i, (c, (cam, calib, notes)) in enumerate(zip(cells, calibs, strict=True)):
        m = event_metrics([p for part in done[n * i:n * (i + 1)] for p in part])
        pp = pp_error(calib, cam)
        fit = calib.camera_fit
        fails = failures(m, pp)
        if fit is not None and not fit.ok:
            fails = [f"rechazada ({fit.reason})", *fails]
        if c["heights"] and c["shift"] == "zero" and notes:
            fails.append(f"avisos: {len(notes)}")
        out.append(c | {"m": m, "pp": pp, "fit": fit, "notes": notes, "fails": fails})
    return out


def row(r: dict) -> str:
    m, fit = r["m"], r["fit"]
    state = "sin alturas" if fit is None else ("ok" if fit.ok else fit.reason)
    sigma = "  —  " if fit is None else f"{fit.pp_sigma_px:5.2f}"
    rms = "  —  " if fit is None else f"{fit.rms_px:5.2f}"
    return (f"  {r['cam']:7s} {r['shift']:5s} semilla {r['seed']:3d}  {state:11s} botes {100 * m['bounce_recall']:5.1f} %  "
            f"error {m['bounce_pos_err_mean']:.3f} m  paredes {100 * m['wall_recall']:5.1f} %  FP {m['false_pos']:3d}  "
            f"punto principal {r['pp']:5.1f} px  σ {sigma} px  rms {rms} px  avisos {len(r['notes'])}  "
            f"{'CUMPLE' if not r['fails'] else 'incumple: ' + ', '.join(r['fails'])}")


def worst(rows: list[dict]) -> str:
    """Peor valor de cada métrica de un grupo de celdas."""
    ms = [r["m"] for r in rows]
    rejected = sum(r["fit"] is not None and not r["fit"].ok for r in rows)
    return (f"{sum(bool(r['fails']) for r in rows)} de {len(rows)} incumplen, {rejected} rechazadas; peor: botes "
            f"{100 * min(m['bounce_recall'] for m in ms):.1f} %, error {max(m['bounce_pos_err_mean'] for m in ms):.3f} m, "
            f"paredes {100 * min(m['wall_recall'] for m in ms):.1f} %, FP {min(m['false_pos'] for m in ms)}-"
            f"{max(m['false_pos'] for m in ms)}, punto principal {max(r['pp'] for r in rows):.1f} px")


def _cells(cams, shifts, seeds, heights=True, dz=0.0, bias=0.0) -> list[dict]:
    return [{"cam": c, "shift": s, "seed": k, "heights": heights, "dz": dz, "bias": bias} for c in cams
            for s in shifts for k in seeds]


def _groups(rows: list[dict]):
    keys = dict.fromkeys((r["cam"], r["shift"]) for r in rows)
    for key in keys:
        yield key, [r for r in rows if (r["cam"], r["shift"]) == key]


def _posts_case(args) -> str:
    cam_name, shift, seed = args
    cam = true_camera(cam_name, shift)
    calib, notes = calibrate(cam, seed, names=POSTS)
    base, _ = calibrate(cam, seed, heights=False)
    a, b = calib.camera(), base.camera()
    same = all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("K", "R", "t", "C"))
    ok = len(notes) == 1 and calib.camera_fit.reason == "weak" and calib.pinhole is None and same
    fit = calib.camera_fit
    return "" if ok else f"{cam_name} {shift} semilla {seed}: {fit.reason!r}, avisos {len(notes)}, igual {same}"


def _bad_clicks_case(args) -> tuple[int, list[tuple[str, float]]]:
    """`(casos, [(aceptado, error del punto principal en px)])` de los clics malos de `source` (SC7 o SC15)."""
    source, cam_name, shift, seed = args
    cam = true_camera(cam_name, shift)
    n, accepted = 0, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, ground, height in source(cam, seed):
            n += 1
            pinhole, _ = direct_fit(ground, height)
            if pinhole is not None:
                err = float(np.linalg.norm(pinhole.K[:2, 2] - cam.K[:2, 2]))
                accepted.append((f"{cam_name} {shift} semilla {seed}: {label}", err))
    return n, accepted


def _bad_clicks(title: str, source, seeds, pool) -> bool:
    jobs = [(source, c, s, k) for c in CAMERAS for s in SHIFTS for k in seeds]
    results = list(pool.map(_bad_clicks_case, jobs))
    total = sum(n for n, _ in results)
    accepted = [a for _, acc in results for a in acc]
    worst_pp = f", peor punto principal {max(e for _, e in accepted):.1f} px" if accepted else ""
    print(f"{title}, semillas {seeds.start}-{seeds.stop - 1}: {len(accepted)} aceptados de {total}{worst_pp}")
    for label, err in accepted:
        print(f"  {label}: {err:.1f} px")
    return not accepted


def cmd_dev(seeds, pool) -> bool:
    label = f"semillas {seeds.start}-{seeds.stop - 1}"
    ok = True

    print(f"SC1: punto principal desplazado, con puntos de altura, {label}")
    sc1 = measure(_cells(CAMERAS, ("plus", "minus"), seeds), pool)
    for r in sc1:
        print(row(r))
    for (cam, shift), rows in _groups(sc1):
        print(f"  {cam} {shift}: {worst(rows)}")
    ok &= not any(r["fails"] for r in sc1)

    print(f"SC4: cámara centrada, con puntos de altura, {label}")
    sc4 = measure(_cells(CAMERAS, ("zero",), seeds), pool)
    for r in sc4:
        print(row(r))
    for (cam, shift), rows in _groups(sc4):
        print(f"  {cam} {shift}: {worst(rows)}")
    ok &= not any(r["fails"] for r in sc4)

    print(f"SC2: control negativo, los mismos clics sin los de altura (se exige FP > 4), {label}")
    sc2 = measure(_cells(CAMERAS, ("plus", "minus"), seeds, heights=False), pool)
    for r in sc2:
        print(row(r))
    for (cam, shift), rows in _groups(sc2):
        print(f"  {cam} {shift}: {worst(rows)}")
    weak_control = [r for r in sc2 if not r["m"]["false_pos"] > 4]
    print(f"  control negativo: {len(sc2) - len(weak_control)} de {len(sc2)} con FP > 4")
    ok &= not weak_control

    cases = [(c, s, k) for c in ("default",) for s in SHIFTS for k in seeds]
    bad = [x for x in pool.map(_posts_case, cases) if x]
    print(f"SC5: default sólo con los postes, {label}: {len(cases) - len(bad)} de {len(cases)} avisan con `weak` y "
          "dejan `camera()` como hoy")
    for x in bad:
        print(f"  {x}")
    ok &= not bad

    ok &= _bad_clicks("SC7: un clic a 40 px (8 direcciones) y alturas izquierda-derecha cambiadas", bad_clicks,
                      seeds, pool)
    ok &= _bad_clicks("SC15: un clic a 40 px (8 direcciones) con pocos puntos", few_point_cases, seeds, pool)
    return ok


def cmd_robust(seeds, pool) -> bool | None:
    """`None` = sin veredicto: el tope de fallos es de las 60 semillas y esto es un trozo que no lo supera."""
    ok = True
    print(f"SC3: punto principal a (+20, −15) px, semillas {seeds.start}-{seeds.stop - 1}")
    res = measure(_cells(CAMERAS, ("plus",), seeds), pool)
    for r in res:
        print(row(r))
    for (cam, shift), rows in _groups(res):
        n = sum(bool(r["fails"]) for r in rows)
        ms = [r["m"] for r in rows]
        print(f"  {cam} {shift}: {worst(rows)}; error máx. de σ {max(r['fit'].pp_sigma_px for r in rows):.2f} px, "
              f"rms máx. {max(r['fit'].rms_px for r in rows):.2f} px, semillas con FP = 4: "
              f"{sum(m['false_pos'] == 4 for m in ms)}")
        ok &= n <= ROBUST_MAX_FAILS
    if ok and seeds != ROBUST_SEEDS:
        return None
    return ok


def cmd_heights(seeds, pool) -> bool:
    for dz, bias in HEIGHT_ERRORS:
        name = f"±{100 * dz:.0f} cm" if dz else f"{100 * bias:+.0f} cm en todas"
        shifts = ("plus", "minus") if dz else ("plus", "minus", "zero")
        print(f"SC14: alturas reales a {name}, semillas {seeds.start}-{seeds.stop - 1}")
        res = measure(_cells(CAMERAS, shifts, seeds, dz=dz, bias=bias), pool)
        for r in res:
            print(row(r))
        for (cam, shift), rows in _groups(res):
            print(f"  {name} {cam} {shift}: {worst(rows)}")
        print(f"  {name}: {sum(not r['fit'].ok for r in res)} rechazadas de {len(res)}")
    return True


def _ground_case(args) -> tuple[str, str, dict]:
    cam_name, shift, seeds = args
    return cam_name, shift, ground_position_delta(true_camera(cam_name, shift), seeds, GROUND_GRID)


def cmd_ground(seeds, pool) -> bool:
    """Criterio de SC12: la media de las semillas, por cámara, posición y con o sin tobillos, sube ≤ 0,5 cm."""
    ok = True
    print(f"SC12: punto de apoyo, ajustada frente a hoy, rejilla 41×81 (x 0-10, y 0-20 m), semillas "
          f"{seeds.start}-{seeds.stop - 1}; en cm")
    for cam, shift, delta in pool.map(_ground_case, [(c, s, seeds) for c in CAMERAS for s in SHIFTS]):
        for ankles, rows in delta.items():
            means = [100 * r["mean"] for r in rows]
            mean = float(np.mean(means))
            print(f"  {cam:7s} {shift:5s} {'con' if ankles else 'sin'} tobillos: media {mean:+.2f} (por semilla "
                  f"{min(means):+.3f} a {max(means):+.3f}); máximo, peor semilla {100 * max(r['max'] for r in rows):+.2f};"
                  f" puntos {min(r['n'] for r in rows)}")
            ok &= mean <= 0.5
    return ok


def _serve_case(args) -> tuple:
    """`(saque, llamada, hueco)` de un saque: `judge_serve` por partes para leer el `court_xy` de la cámara."""
    seed, cam, calib = args
    sv = simulate_serve(seed, cam=cam, noise_px=1.0)
    t, uv = series(sv)
    ev, reason = locate_serve_bounce(t, uv, calib, sv.t_hit)
    if ev is None:
        call = judge_bounce((np.nan, np.nan), calib, sv.box, SERVE_BANDS_NOISE1)
        call.reason = reason
        return sv, call, None
    call = judge_bounce(ev.uv, calib, sv.box, SERVE_BANDS_NOISE1)
    if call.decision != "no_data":
        call.t_bounce = float(ev.t)
    gap = None if call.bounce_xy is None else float(np.linalg.norm(np.subtract(ev.court_xy, call.bounce_xy)))
    return sv, call, gap


def cmd_serve(seeds, pool) -> bool:
    ok = True
    print(f"SC13: saques {SERVE_SEEDS.start}-{SERVE_SEEDS.stop - 1}, noise_px 1, `default`, clics de la semilla 0")
    for shift in ("zero", "plus"):
        cam = true_camera("default", shift)
        for name, heights in (("hoy", False), ("ajustada", True)):
            calib, _ = calibrate(cam, 0, heights=heights)
            m, gaps, errs = Metrics(), [], []
            for sv, call, gap in pool.map(_serve_case, [(s, cam, calib) for s in SERVE_SEEDS], chunksize=5):
                score(sv, call, m)
                if gap is not None:
                    gaps.append(gap)
                if sv.call != "net" and call.decision in ("in", "out", "doubtful"):
                    errs.append(float(np.linalg.norm(np.subtract(call.bounce_xy, sv.bounce_xy))))
            print(f"  {shift:4s} {name:8s} firmes {m.n_firm_all}, mal {m.n_firm_wrong}; sin datos {m.n_nodata}; hueco "
                  f"court_xy/bounce_xy mediano {np.median(gaps):.3f} m, máx. {max(gaps):.3f} m; error del juez p95 "
                  f"{np.percentile(errs, 95):.3f} m")
            if heights:
                ok &= 100 * m.n_firm_wrong <= m.n_firm_all and max(gaps) <= 0.10
    return ok


COMMANDS = {"dev": (cmd_dev, DEV_SEEDS), "robust": (cmd_robust, ROBUST_SEEDS), "heights": (cmd_heights, DEV_SEEDS),
            "serve": (cmd_serve, None), "ground": (cmd_ground, DEV_SEEDS)}


def _seed_range(text: str) -> range:
    lo, _, hi = text.partition("-")
    r = range(int(lo), int(hi or lo) + 1)
    if not r:
        raise argparse.ArgumentTypeError(f"rango de semillas vacío: {text}")
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=list(COMMANDS))
    ap.add_argument("--seeds", type=_seed_range, help="semillas de clics LO-HI (por trozos)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="procesos")
    ap.add_argument("--reserve", action="store_true", help="semillas 20-24, la reserva de QA (sólo `dev`)")
    ap.add_argument("--reserve-b", action="store_true", help="semillas 9000-9004, la reserva B de QA (sólo `dev`)")
    a = ap.parse_args(argv)
    run, seeds = COMMANDS[a.command]
    if a.reserve or a.reserve_b:
        if a.command != "dev" or a.seeds is not None or (a.reserve and a.reserve_b):
            ap.error("--reserve y --reserve-b usan una reserva de QA: sólo una, con `dev` y sin --seeds")
        seeds = RESERVE_SEEDS if a.reserve else RESERVE_B_SEEDS
    elif a.seeds is not None:
        if a.command == "serve":
            ap.error("`serve` usa los clics de la semilla 0: no admite --seeds")
        if set(a.seeds) & set(RESERVE_SEEDS):
            ap.error("las semillas 20-24 son la reserva de QA: sólo con `dev --reserve`")
        if set(a.seeds) & set(RESERVE_B_SEEDS):
            ap.error("las semillas 9000-9004 son la reserva B de QA: sólo con `dev --reserve-b`")
        seeds = a.seeds
    jobs = min(max(1, a.jobs), os.cpu_count() or 1)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        ok = run(seeds, pool)
    if a.command != "heights":
        verdict = "SIN VEREDICTO (trozo: decide el rango completo 100-159)" if ok is None else (
            "PASA" if ok else "NO PASA")
        print(f"{a.command}: {verdict}", flush=True)
    print(f"{a.command}: {time.perf_counter() - t0:.0f} s con {jobs} procesos", file=sys.stderr, flush=True)
    return 3 if ok is None else (0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())
