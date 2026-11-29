"""Compara la detección de cambios de dirección de la pelota sobre padel.sim:
  A) la nuestra (remove_outliers + interpolate_gaps + detect_direction_changes)
  B) reimplementación propia de la idea de CVZone: ajuste polinómico separado antes y después
     del fotograma, excluyéndolo, con control de suavidad y ángulo mínimo.
Solo mide si se localiza el evento (bote/pared), no su clasificación.
"""
import math
import sys

import numpy as np

from padel.sim import Camera, simulate_ball
from padel.tracking.ball import detect_direction_changes, interpolate_gaps, remove_outliers

FPS = 30.0
TOL = 2  # fotogramas
MIN_DV = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0  # m/s: solo eventos con cambio de velocidad real


# ---------------- B: idea CVZone (reimplementada, parámetros escalados de 25 a 30 fps)
def kinks_fit(uv, fit=7, min_points=3, min_change=9 * 25 / 30, min_angle=35, peak=4):
    n = len(uv)
    ok = ~np.isnan(uv).any(axis=1)
    size = np.full(n, np.nan)

    def vel(frames, at):
        t = np.array(frames, float) - at
        xy = uv[frames]
        deg = 2 if len(frames) >= 5 else 1
        cx, cy = np.polyfit(t, xy[:, 0], deg), np.polyfit(t, xy[:, 1], deg)
        err = math.sqrt(np.mean((np.polyval(cx, t) - xy[:, 0]) ** 2 + (np.polyval(cy, t) - xy[:, 1]) ** 2))
        return np.array([np.polyval(np.polyder(cx), 0), np.polyval(np.polyder(cy), 0)]), err

    for k in range(n):
        if not ok[k]:
            continue
        before = [f for f in range(max(0, k - fit - 1), k) if ok[f]]
        after = [f for f in range(k + 1, min(n, k + fit + 2)) if ok[f]]
        if len(before) < min_points or len(after) < min_points:
            continue
        vb, eb = vel(before, k)
        va, ea = vel(after, k)
        speed = max(np.linalg.norm(vb), np.linalg.norm(va))
        if max(eb, ea) > max(4, 0.2 * speed):
            continue
        cos = vb @ va / (np.linalg.norm(vb) * np.linalg.norm(va) + 1e-6)
        ang = math.degrees(math.acos(max(-1, min(1, cos))))
        ch = np.linalg.norm(va - vb)
        if ch >= min_change and ang >= min_angle:
            size[k] = ch
    out, last = [], -peak - 1
    for k in range(n):
        if np.isnan(size[k]) or k - last <= peak:
            continue
        win = size[max(0, k - peak): k + peak + 1]
        if size[k] >= np.nanmax(win):
            out.append(k)
            last = k
    return out


def ours(t, uv):
    clean = remove_outliers(uv)
    filled, _ = interpolate_gaps(t, clean, max_gap=8)
    return detect_direction_changes(t, filled)


def random_case(rng):
    p0 = [rng.uniform(1, 9), rng.uniform(1, 19), rng.uniform(0.8, 2.5)]
    ang = rng.uniform(0, 2 * np.pi)
    sp = rng.uniform(8, 25)
    v0 = [sp * math.cos(ang), sp * math.sin(ang), rng.uniform(-2, 6)]
    return p0, v0


def score(pred, gt_frames, n):
    gt_frames = sorted(set(gt_frames))
    used, hits, terr = set(), 0, []
    for g in gt_frames:
        cands = [p for p in pred if abs(p - g) <= TOL and p not in used]
        if cands:
            p = min(cands, key=lambda p: abs(p - g))
            used.add(p)
            hits += 1
            terr.append(abs(p - g))
    return hits, len(gt_frames), len(pred) - len(used), terr


def main(n_cases=200, drop=0.10, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    cam = Camera.default()
    tot = {"A": [0, 0, 0, []], "B": [0, 0, 0, []]}
    by_kind = {"A": {}, "B": {}}
    for _ in range(n_cases):
        p0, v0 = random_case(rng)
        t, xyz, events = simulate_ball(p0, v0, 2.0, fps=FPS)
        n = len(t)
        uv = cam.project(xyz) + rng.normal(0, noise, (n, 2))
        uv[rng.random(n) < drop] = np.nan
        # GT: fotograma más cercano; se ignoran eventos en los bordes (no observables)
        vel = np.gradient(xyz, axis=0) * FPS
        frames_ev = [(round(e.t * FPS), e.kind) for e in events]
        gt = [(f, kind) for f, kind in frames_ev
              if 4 <= f < n - 4 and np.linalg.norm(vel[min(n - 1, f + 2)] - vel[max(0, f - 2)]) >= MIN_DV]
        gt_frames = [g for g, _ in gt]
        for name, pred in (("A", ours(t, uv)), ("B", kinks_fit(uv))):
            h, g, fp, te = score(pred, gt_frames, n)
            tot[name][0] += h
            tot[name][1] += g
            tot[name][2] += fp
            tot[name][3] += te
            for f, kind in gt:
                d = by_kind[name].setdefault(kind, [0, 0])
                d[1] += 1
                if any(abs(p - f) <= TOL for p in pred):
                    d[0] += 1
    print(f"casos={n_cases} ruido={noise}px pérdidas={drop:.0%} tolerancia=±{TOL} fotogramas")
    for name, label in (("A", "nuestro"), ("B", "idea CVZone")):
        h, g, fp, te = tot[name]
        kinds = ", ".join(f"{k}: {a}/{b} ({a / b:.0%})" for k, (a, b) in sorted(by_kind[name].items()))
        print(f"{label:12s} recall {h}/{g} = {h / g:.1%} | falsos positivos {fp} "
              f"| error temporal medio {np.mean(te):.2f} fot. | por tipo: {kinds}")


if __name__ == "__main__":
    # Uso: compare_kinks.py [ruido_px] [cambio_min_velocidad_m_s]   (cifras del informe: 1.0 4.0)
    for drop in (0.0, 0.10, 0.30):
        main(drop=drop, noise=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
