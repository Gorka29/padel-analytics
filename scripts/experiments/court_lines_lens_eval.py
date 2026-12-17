"""T-271: tabla de evaluación del refinado por líneas con lente (`k1 = -0,45`) y volcado de `k1 = 0`.

    python -u scripts/experiments/court_lines_lens_eval.py                 # tabla del diario (SC1, SC2, SC9)
    python -u scripts/experiments/court_lines_lens_eval.py --dump-k0 out.npz   # SC6 fuera del gate (QA)

El volcado usa sólo API pública que ya existe en `main`: se ejecuta con el `src` de `origin/main` y con el de la
rama y se comparan los `.npz` con `np.array_equal`. Reutiliza la escena de `tests/` (`line_scene*.py`).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from line_scene import FPS, clicks_calibration, frame  # noqa: E402

from padel import court_lines  # noqa: E402
from padel.court_lines import CameraMotionMonitor, refine_calibration  # noqa: E402
from padel.sim import Camera  # noqa: E402
from padel.sim_image import court_frame, floor_line_coverage  # noqa: E402


def dump_k0(path: str) -> None:
    out: dict[str, np.ndarray] = {}
    cam = Camera.default()
    out["cov"] = floor_line_coverage(cam)
    for s in range(5):
        img = frame(s, 0)
        out[f"frame{s}"] = img
        calib = clicks_calibration(s)
        ref, rep = refine_calibration(img, calib)
        out[f"H{s}"] = ref.H_img2court
        out[f"k1_{s}"] = np.array(ref.k1)
        out[f"rep{s}"] = np.array([rep.ok, rep.accept_fraction, rep.rms_px, rep.max_shift_m, rep.passes], float)
        out[f"per_line{s}"] = np.array(list(rep.samples_per_line.values()), float)
        mon = CameraMotionMonitor(ref)
        for k in range(int(12 * FPS)):
            t = k / FPS
            if mon.due(t):
                kw = {"pan": 0.5} if t >= 6.0 else {}
                mon.update(t, frame(s, k, **kw))
        out[f"hist{s}"] = np.array(mon.history, float)
    out["court_frame"] = court_frame(out["cov"], np.random.default_rng([0, 1]), cam)
    np.savez(path, **out)
    print("volcado en", path)


def table() -> None:
    from line_scene_lens import CAM_97, CAM_K, K_TRUE, clicks_k, frame_k, ground_error_k

    print(f"SC1/SC2/SC9: k1 verdadero {K_TRUE}, clics σ = 3 px, K1_BOUND = {court_lines.K1_BOUND}")
    print("seed  k1_clics  suelo_clics_cm  suelo_ref_cm  k1_ref   |k1+0.45|  decoys_cm  k1_dec   t_ref_s  ok")
    for s in range(5):
        calib = clicks_k(s, 3.0)
        img = frame_k(s, 0)
        t0 = time.perf_counter()
        ref, rep = refine_calibration(img, calib)
        dt = time.perf_counter() - t0
        e_clic, e_ref = ground_error_k(calib) * 100, ground_error_k(ref) * 100
        refd, repd = refine_calibration(frame_k(s, 0, decoys=True), calib)
        print(f"{s:>4}  {calib.k1:8.4f}  {e_clic:14.2f}  {e_ref:12.2f}  {ref.k1:7.4f}  {abs(ref.k1 - K_TRUE):9.5f}  "
              f"{ground_error_k(refd) * 100:9.2f}  {refd.k1:7.4f}  {dt:7.2f}  {rep.ok and repd.ok}")
    print("\nSC9.2: cámara k1 = -0,97, fotograma semilla 0")
    for name, cam in (("clics_97", CAM_97), ("clics_45", CAM_K)):
        calib = clicks_k(0, 3.0, cam=cam)
        out, rep = refine_calibration(frame_k(0, 0, cam=CAM_97), calib)
        print(f"  {name}: k1_clics={calib.k1:.4f} ok={rep.ok} k1_final={out.k1:.4f} motivo={rep.reason!r}")
    print("\nSC9.3: K1_BOUND = 0,446")
    saved = court_lines.K1_BOUND
    court_lines.K1_BOUND = 0.446
    try:
        calib = clicks_k(0, 3.0)
        out, rep = refine_calibration(frame_k(0, 0), calib)
        print(f"  k1_clics={calib.k1:.4f} ok={rep.ok} motivo={rep.reason!r}")
    finally:
        court_lines.K1_BOUND = saved
    print("\nSC9.4: k1 de entrada -0,95")
    out, rep = refine_calibration(frame_k(0, 0), dataclasses.replace(clicks_k(0, 3.0), k1=-0.95))
    print(f"  ok={rep.ok} motivo={rep.reason!r}")


def sc5() -> None:
    """SC5: 20 vídeos de giro de ±0,5° y 10 min de cámara quieta por semilla, con `k1 = -0,45`."""
    from test_camera_motion_lens import T_TURN, run_video

    print("SC5 giros: semilla  giro        avisos  t-t_g (s)  reason  shift_px")
    for seed in range(5):
        for kw in ({"pan": 0.5}, {"pan": -0.5}, {"tilt": 0.5}, {"tilt": -0.5}):
            _, alerts = run_video(seed, 12.0, **kw)
            a = alerts[0] if alerts else None
            print(f"  {seed}  {str(kw):12s}  {len(alerts)}  "
                  f"{a.t - T_TURN if a else float('nan'):.2f}  {a.reason if a else '-'}  "
                  f"{a.shift_px if a else float('nan'):.2f}")
    print("SC5 quieta 10 min: semilla  avisos  max shift_px  min valid_fraction  comprobaciones  s")
    for seed in range(5):
        t0 = time.perf_counter()
        mon, alerts = run_video(seed, 600.0, t_turn=None)
        shifts = [s for _, s, _ in mon.history if np.isfinite(s)]
        fracs = [f for _, _, f in mon.history]
        print(f"  {seed}  {len(alerts)}  {max(shifts):.4f}  {min(fracs):.3f}  {len(mon.history)}  "
              f"{time.perf_counter() - t0:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-k0", metavar="OUT.npz")
    ap.add_argument("--sc5", action="store_true", help="giros y 10 min quieta (monitor con lente)")
    ap.add_argument("--sc3", action="store_true", help="sesgo del render curvo por línea")
    a = ap.parse_args()
    if a.dump_k0:
        dump_k0(a.dump_k0)
    elif a.sc3:
        from line_scene_lens import coverage_k
        from test_sim_image_lens import _profile_bias

        for y in (0.0, 3.05, 16.95, 20.0):
            print(f"y={y:5.2f}  sesgo medio del centroide = {_profile_bias(coverage_k(), y):+.4f} px")
    elif a.sc5:
        sc5()
    else:
        table()
