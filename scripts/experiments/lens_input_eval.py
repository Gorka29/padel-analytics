"""Cifras de T-270 (análisis con lente): la medida completa del criterio, fuera del gate.

Uso (CPU, unos minutos):
    .venv/bin/python -u scripts/experiments/lens_input_eval.py            # (a), (b) y (c)
    .venv/bin/python -u scripts/experiments/lens_input_eval.py a          # sólo (a)
    .venv/bin/python -u scripts/experiments/lens_input_eval.py b          # sólo (b)
    .venv/bin/python -u scripts/experiments/lens_input_eval.py c          # sólo (c)

Escena de la sonda del diseño (`docs/designs/T-270.md`): `cam0 = Camera.default()`, `cam_k` con `k1 = -0,45` y su
calibración exacta con la misma `H`; semillas 0-4. Imprime tablas Markdown listas para el diario.
(a) jugadores (T-010) con control negativo; (b) pelota (T-003): `shots(4, s)` por semilla y agregado de 20 golpes, con
control negativo (sin `prepare`); (c) B-02 sintético de 20 s en los niveles cero, medio y fuerte (wander con semilla
s + 1), IDF1 con y sin lente y pérdidas de `prepare`.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))

from ball_scenarios import evaluate, shots
from lens_scenarios import K1, SIZE, ball_arrays, calibrations, cameras, frames_with_ball, write_clip_lens
from player_scenarios import add_ankle_noise, detections, identity_report, times, wander

from padel.bench import b02, simdet
from padel.tracking.ball import track_ball
from padel.tracking.lens_input import prepare
from padel.tracking.players import track_players
from padel.tracking.smoothing import smooth_tracks

CAM0, CAM_K = cameras()
CALIB0, CALIB_K = calibrations()
SEEDS = range(5)
PIDS = ("P1", "P2", "P3", "P4")


def _err(smoothed, truth) -> float:
    errs = []
    for pid in PIDS:
        e = np.linalg.norm(smoothed.positions[pid] - truth[pid], axis=1)
        errs.append(e[np.isfinite(e)])
    return float(np.concatenate(errs).mean())


def eval_a() -> None:
    print("\n## (a) Jugadores (T-010: wander 20 s, tobillos con ruido de 2 px)\n")
    print("| semilla | ref k1=0 (cm) | k1=-0,45 con prepare (cm) | Δ (cm) | control sin corregir (cm) "
          "| cambios ref/k1 | wrong k1 |")
    print("|---|---|---|---|---|---|---|")
    for s in SEEDS:
        t = times(20, 25.0)
        truth = wander(t, s)
        f0 = detections(CAM0, t, truth)
        add_ankle_noise(f0, 2.0, s)
        fk = detections(CAM_K, t, truth)
        add_ankle_noise(fk, 2.0, s)
        ref = track_players(CALIB0, f0)
        p = prepare(fk, CALIB_K, SIZE)
        trk = track_players(p.calib, p.frames)
        ctrl = track_players(CALIB0, fk)
        e0 = _err(smooth_tracks(ref, CALIB0), truth)
        ek = _err(smooth_tracks(trk, p.calib), truth)
        ec = _err(smooth_tracks(ctrl, CALIB0), truth)
        r0, rk = identity_report(ref, truth, far_m=1.0), identity_report(trk, truth, far_m=1.0)
        print(f"| {s} | {100 * e0:.2f} | {100 * ek:.2f} | {100 * (ek - e0):+.2f} | {100 * ec:.2f} "
              f"| {r0['switches']}/{rk['switches']} | {rk['wrong']} |")


def _events(shot, calib, via_prepare: bool):
    if not via_prepare:
        return track_ball(shot.t, shot.uv, calib).events
    p = prepare(frames_with_ball(shot.t, shot.uv), calib, SIZE)
    t, uv = ball_arrays(p.frames)
    return track_ball(t, uv, p.calib).events


def eval_b() -> None:
    print("\n## (b) Pelota (T-003: `shots(4, s)`, ruido de 1 px, 10 % de pérdidas)\n")
    print("| semilla | recall bote ref / k1 / control | error medio bote (cm) ref / k1 / control "
          "| paredes ref / k1 | falsos positivos ref / k1 / control |")
    print("|---|---|---|---|---|")
    all_ref, all_k, all_c, ev_ref, ev_k, ev_c = [], [], [], [], [], []
    for s in SEEDS:
        sh0, shk = shots(4, s, CAM0), shots(4, s, CAM_K)
        e0 = [_events(x, CALIB0, True) for x in sh0]
        ek = [_events(x, CALIB_K, True) for x in shk]
        ec = [_events(x, CALIB0, False) for x in shk]
        r, k, c = evaluate(sh0, e0), evaluate(shk, ek), evaluate(shk, ec)
        print(f"| {s} | {r['bounce_recall']:.3f} / {k['bounce_recall']:.3f} / {c['bounce_recall']:.3f} "
              f"| {100 * r['bounce_pos_err_mean']:.2f} / {100 * k['bounce_pos_err_mean']:.2f} / "
              f"{100 * c['bounce_pos_err_mean']:.2f} | {r['wall_recall']:.3f} / {k['wall_recall']:.3f} "
              f"| {r['false_pos']} / {k['false_pos']} / {c['false_pos']} |")
        all_ref += sh0
        all_k += shk
        all_c += shk
        ev_ref += e0
        ev_k += ek
        ev_c += ec
    r, k, c = evaluate(all_ref, ev_ref), evaluate(all_k, ev_k), evaluate(all_c, ev_c)
    print(f"| agregado (20 golpes) | {r['bounce_recall']:.3f} / {k['bounce_recall']:.3f} / {c['bounce_recall']:.3f} "
          f"| {100 * r['bounce_pos_err_mean']:.2f} / {100 * k['bounce_pos_err_mean']:.2f} / "
          f"{100 * c['bounce_pos_err_mean']:.2f} | {r['wall_recall']:.3f} / {k['wall_recall']:.3f} "
          f"| {r['false_pos']} / {k['false_pos']} / {c['false_pos']} |")
    print(f"\nUmbrales: recall k1 ≥ ref − 0,05 → {k['bounce_recall'] >= r['bounce_recall'] - 0.05}; "
          f"error k1 ≤ ref + 3 cm → {k['bounce_pos_err_mean'] <= r['bounce_pos_err_mean'] + 0.03}")


def eval_c() -> None:
    print("\n## (c) B-02 sintético de 20 s (cámara TV, wander con semilla s + 1)\n")
    print("| semilla | nivel | IDF1 ref | IDF1 k1=-0,45 | Δ | IDSW ref / k1 | pérdidas k1 (pelotas/keypoints/personas) |")
    print("|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as tmp:
        for s in SEEDS:
            players = wander(times(20.0), seed=s + 1)
            clips = {}
            for k1 in (0.0, K1):
                d = Path(tmp) / f"s{s}_{abs(k1)}"
                d.mkdir()
                clips[k1] = write_clip_lens(d, players, k1)
            for level in ("cero", "medio", "fuerte"):
                res = {}
                for k1, (clip, ident) in clips.items():
                    _, frames = simdet.simulate(clip, ident, level)
                    pred = b02.track_ours(clip, frames, 20.0)
                    excl = np.zeros(clip.hi - clip.lo + 1, bool)
                    m = b02.score_prediction(clip, ident, pred, 20.0, excl, 10)["metrics"]
                    res[k1] = (m["track_IDF1"]["value"], m["track_IDSW"]["value"], pred.diag.get("lens_input"))
                (i0, w0, _), (ik, wk, li) = res[0.0], res[K1]
                lo = li["losses"]
                print(f"| {s + 1} | {level} | {i0:.4f} | {ik:.4f} | {ik - i0:+.4f} | {w0:.0f} / {wk:.0f} "
                      f"| {lo['balls']}/{lo['keypoints']}/{lo['players']} |")


def main(argv: list[str]) -> int:
    which = argv[1] if len(argv) > 1 else "abc"
    if "a" in which:
        eval_a()
    if "b" in which:
        eval_b()
    if "c" in which:
        eval_c()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
