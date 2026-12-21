"""Cifras de T-263 (juez de línea del saque). Fuera del gate.

Uso (CPU, ~0,07 s por saque):
    .venv/bin/python -u scripts/experiments/serve_judge_eval.py calibrate
        Mide las bandas (p99 de |error| por mitad del receptor y eje) en las semillas 1000-1199 con `noise_px` 1 y 2
        y las imprime sin redondear y redondeadas hacia arriba al mm (las constantes `SERVE_BANDS_NOISE1/2`).
    .venv/bin/python -u scripts/experiments/serve_judge_eval.py eval
        Criterio (a)-(c) en las semillas 0-199 con `noise_px` 1 y 2 y las bandas versionadas; sin datos, `net`,
        CPU por saque.
    .venv/bin/python -u scripts/experiments/serve_judge_eval.py stress
        SC9 (sin umbral): `drop` 10 %, 25 y 60 fps, arrastre en la verdad (con `EventParams()` y con
        `EventParams(drag_k=BALL_DRAG_K)`), 3 outliers de 25 px por saque y oclusión de la red al 50 %.
    .venv/bin/python -u scripts/experiments/serve_judge_eval.py nearest
        Comparación sesgada: el bote tomado del fotograma más cercano al bote verdadero + homografía.
    .venv/bin/python -u scripts/experiments/serve_judge_eval.py reserve
        Criterio (b′) en las semillas de reserva 2000-2999 con `noise_px` 1 y 2 y las bandas versionadas: firmes
        equivocadas ≤ 1 % y «sin datos» ≤ 3 % en cada ruido; imprime cada firme equivocada. Código de salida 0 si
        pasan los dos ruidos, 1 si no, 2 si el generador falla. Se ejecuta una vez con el código terminado; no se
        repite tras cambiar lo medido (ver el diseño).
"""

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))

from serve_scenarios import (
    Metrics,
    evaluate,
    make_calib,
    measure_bands,
    reserve_failures,
    roundup_mm,
    score,
    series,
)

from padel.analytics.serve_judge import (
    SERVE_BANDS_NOISE1,
    SERVE_BANDS_NOISE2,
    ServeBands,
    judge_bounce,
    judge_serve,
)
from padel.court import BALL_DRAG_K
from padel.sim import NET_HEIGHT, Camera, simulate_serve
from padel.tracking.ball_events import EventParams

CAL_SEEDS = range(1000, 1200)
EVAL_SEEDS = range(200)
RESERVE_SEEDS = range(2000, 3000)  # reserva de (b′): sólo las lee `reserve`


def fmt(m: Metrics, label: str) -> str:
    return (f"{label}: (a) {m.n_firm_ok}/{m.n_firm} = {100 * m.acc:.1f} %  (b) {m.n_misjudged_in_band}/"
            f"{m.n_misjudged} = {100 * m.coverage:.1f} %  (c) {m.n_doubtful}/{m.n_judged} = "
            f"{100 * m.doubtful:.1f} %  sin datos {m.n_nodata}/{m.n_nonnet}  no-net «red» {m.n_nonnet_net}  "
            f"net: {m.n_net_called}/{m.n_net_truth} red, {m.n_net_nodata} sin datos, {m.n_net_wrong} mal")


def cmd_calibrate() -> None:
    for noise in (1.0, 2.0):
        bands, counts = measure_bands(CAL_SEEDS, noise)
        r = roundup_mm(bands)
        print(f"noise_px {noise:g}  juzgados por mitad {counts}")
        for name in ("near_center_m", "near_service_m", "far_center_m", "far_service_m"):
            print(f"  {name:15s} medida {getattr(bands, name) * 100:7.3f} cm -> constante {getattr(r, name):.3f} m")
        print(f"  ServeBands(near_center_m={r.near_center_m}, near_service_m={r.near_service_m}, "
              f"far_center_m={r.far_center_m}, far_service_m={r.far_service_m})", flush=True)


def cmd_eval() -> None:
    for noise, bands in ((1.0, SERVE_BANDS_NOISE1), (2.0, SERVE_BANDS_NOISE2)):
        t0 = time.perf_counter()
        m = evaluate(EVAL_SEEDS, bands, noise)
        dt = time.perf_counter() - t0
        print(fmt(m, f"noise_px {noise:g}"))
        print(f"  CPU {dt:.1f} s para {m.n} saques ({dt / m.n:.3f} s por saque, con simulación)", flush=True)


def cmd_wide() -> None:
    """(b) y el resto en las semillas 0-999 (sin umbral): denominadores mayores que en 0-199."""
    for noise, bands in ((1.0, SERVE_BANDS_NOISE1), (2.0, SERVE_BANDS_NOISE2)):
        print(fmt(evaluate(range(1000), bands, noise), f"0-999 noise_px {noise:g}"), flush=True)


def _cm(v) -> str:
    return "—" if v is None else f"{v:+.1f}"


def cmd_reserve() -> None:
    """(b′), SC10: semillas de reserva 2000-2999. Sale con código 1 si algún ruido no cumple."""
    failed = False
    for noise, bands in ((1.0, SERVE_BANDS_NOISE1), (2.0, SERVE_BANDS_NOISE2)):
        try:
            m = evaluate(RESERVE_SEEDS, bands, noise)
        except Exception as exc:  # fallo del generador: no se salta la semilla (pregunta al TL)
            print(f"ERROR del generador con noise_px {noise:g}: {exc!r}", flush=True)
            raise SystemExit(2) from exc
        print(fmt(m, f"noise_px {noise:g}"))
        print(f"  firmes equivocadas {m.n_firm_wrong}/{m.n_firm_all} = "
              f"{100 * m.n_firm_wrong / m.n_firm_all if m.n_firm_all else float('nan'):.2f} %  (de ellas net firmes "
              f"{m.n_net_firm})")
        print(f"  sin datos {m.n_nodata}/{m.n_nonnet} = {100 * m.nodata:.2f} %  no-net «red» {m.n_nonnet_net}")
        if m.firm_wrong:
            print("  semilla mitad verdad->decisión línea     d_verd d_juzg   dx    dy   |e|  (cm)")
            for e in m.firm_wrong:
                print(f"  {e['seed']:6d} {e['half']:5s} {e['truth']}->{e['decision']:5s} {e['line']!s:8s} "
                      f"{_cm(e['true_signed_cm']):>7s} {_cm(e['judged_signed_cm']):>7s} {e['dx_cm']:+6.1f} "
                      f"{e['dy_cm']:+6.1f} {e['err_cm']:5.1f}")
        fails = reserve_failures(m)
        print("  PASA" if not fails else "  NO PASA: " + "; ".join(fails), flush=True)
        failed |= bool(fails)
    if failed:
        raise SystemExit(1)


def _net_polygon(cam: Camera) -> np.ndarray:
    """Proyección de la red (rectángulo y = 10, x en [0, 10], z en [0, 0,92]) en la imagen."""
    pts = np.array([[0, 10, 0], [10, 10, 0], [10, 10, 0.92], [0, 10, 0.92]], float)
    return cam.project(pts)


def _inside(poly: np.ndarray, p) -> bool:
    s = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        s.append((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
    return all(v >= 0 for v in s) or all(v <= 0 for v in s)


def _run(label: str, bands: ServeBands, noise: float = 1.0, *, fps: float = 30.0, transform=None, params=None,
         **sim_kw) -> Metrics:
    cam = Camera.default()
    calib = make_calib(cam)
    m = Metrics()
    cpu = []
    for s in EVAL_SEEDS:
        sv = simulate_serve(s, fps=fps, cam=cam, noise_px=noise, **sim_kw)
        t, uv = series(sv)
        if transform is not None:
            uv = transform(sv, cam, t, uv, s)
        t0 = time.perf_counter()
        c = judge_serve(t, uv, calib, sv.t_hit, sv.server_xy, bands=bands, params=params)
        cpu.append(time.perf_counter() - t0)
        score(sv, c, m)
    print(fmt(m, label) + f"  CPU juez {np.mean(cpu):.3f} s (máx. {np.max(cpu):.2f})", flush=True)
    return m


def _outliers(sv, cam, t, uv, seed):
    rng = np.random.default_rng([seed, 9])
    uv = uv.copy()
    have = np.flatnonzero(np.isfinite(uv[:, 0]))
    for k in rng.choice(have, size=min(3, len(have)), replace=False):
        ang = rng.uniform(0, 2 * np.pi)
        uv[k] = cam.project(sv.ball_xyz[k])[0] + 25.0 * np.array([np.cos(ang), np.sin(ang)])
    return uv


def _occlusion(sv, cam, t, uv, seed):
    rng = np.random.default_rng([seed, 10])
    uv = uv.copy()
    poly = _net_polygon(cam)
    for k in range(len(uv)):
        if np.isfinite(uv[k, 0]) and sv.ball_xyz[k, 1] > 10.0 and sv.ball_xyz[k, 2] < NET_HEIGHT + 0.1 \
                and _inside(poly, uv[k]) and rng.random() < 0.5:
            uv[k] = np.nan
    return uv


def cmd_stress() -> None:
    b = SERVE_BANDS_NOISE1
    _run("drop 10 %", b, drop=0.10)
    _run("25 fps", b, fps=25.0)
    _run("60 fps", b, fps=60.0)
    _run("arrastre en la verdad, EventParams()", b, drag_k=BALL_DRAG_K)
    _run("arrastre en la verdad, EventParams(drag_k=BALL_DRAG_K)", b, drag_k=BALL_DRAG_K,
         params=EventParams(drag_k=BALL_DRAG_K))
    _run("3 outliers de 25 px por saque", b, transform=_outliers)
    _run("oclusión de la red al 50 %", b, transform=_occlusion)


def cmd_nearest() -> None:
    cam = Camera.default()
    calib = make_calib(cam)
    err = {"near": ([], [], []), "far": ([], [], [])}
    n_doubt = n_judged = 0
    for s in EVAL_SEEDS:
        sv = simulate_serve(s, cam=cam, noise_px=1.0)
        if sv.call == "net":
            continue
        t, uv = series(sv)
        k = int(np.argmin(np.abs(t - sv.t_bounce)))
        if not np.isfinite(uv[k, 0]):
            continue
        c = judge_bounce(uv[k], calib, sv.box, SERVE_BANDS_NOISE1)
        if c.decision == "net":
            continue
        dx, dy = c.bounce_xy[0] - sv.bounce_xy[0], c.bounce_xy[1] - sv.bounce_xy[1]
        err[sv.box.half][0].append(abs(dx))
        err[sv.box.half][1].append(abs(dy))
        err[sv.box.half][2].append(dy)
        n_judged += 1
        n_doubt += c.decision == "doubtful"
    for h, (ex, ey, sy) in err.items():
        print(f"fotograma más cercano, receptor {h}: n {len(ey)}  p95 |Δx| {100 * np.percentile(ex, 95):.1f} cm  "
              f"p95 |Δy| {100 * np.percentile(ey, 95):.1f} cm  sesgo Δy {100 * np.mean(sy):+.1f} cm")
    print(f"  dudoso con las bandas del juez: {n_doubt}/{n_judged}", flush=True)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"calibrate": cmd_calibrate, "eval": cmd_eval, "stress": cmd_stress, "nearest": cmd_nearest,
                                    "wide": cmd_wide, "reserve": cmd_reserve}.get(cmd)
    if fn is None:
        raise SystemExit(__doc__)
    fn()


if __name__ == "__main__":
    main()
