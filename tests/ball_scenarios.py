"""Golpes sintéticos realistas y medida del criterio de T-003 (eventos de pelota).

Un golpe sale de un jugador, pasa la red, bota en el campo contrario y puede dar en las
paredes; el punto acaba en el 2º bote (lo que pasa después no interesa).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padel.court import COURT_LENGTH, COURT_WIDTH, NET_Y
from padel.sim import Camera, G, TrueEvent, simulate_ball

FPS = 30.0
NET_CLEARANCE = 1.0  # m sobre el suelo al pasar la red (la red mide 0,88 en el centro)


@dataclass
class Shot:
    t: np.ndarray
    xyz: np.ndarray
    events: list[TrueEvent]  # botes y paredes hasta el final del tramo (0,3 s tras el 2º bote)
    uv: np.ndarray  # detecciones con ruido y pérdidas (NaN)


def random_shot(rng: np.random.Generator, cam: Camera, noise_px: float = 1.0, drop: float = 0.10,
                friction: float | tuple[float, float] = 1.0, outliers: int = 0,
                outlier_px: float = 25.0) -> Shot:
    """Golpe aleatorio: desde la mitad cercana o la lejana, con tiempo hasta el bote entre
    0,35 s (drive fuerte) y 1,6 s (globo).

    `friction`: factor tangencial en cada choque (o rango (min, max) aleatorio por golpe).
    `outliers`: detecciones falsas por golpe, desplazadas ~`outlier_px` de la pelota real."""
    while True:
        near = rng.random() < 0.5
        y0 = rng.uniform(1.0, 9.0) if near else rng.uniform(11.0, 19.0)
        p0 = np.array([rng.uniform(1.0, 9.0), y0, rng.uniform(0.4, 2.5)])
        yt = rng.uniform(10.8, 19.5) if near else rng.uniform(0.5, 9.2)
        target = np.array([rng.uniform(0.5, 9.5), yt])
        T = rng.uniform(0.35, 1.6)
        v0 = np.array([*(target - p0[:2]) / T, (0.5 * G * T**2 - p0[2]) / T])
        t_net = (NET_Y - p0[1]) / v0[1]
        z_net = p0[2] + v0[2] * t_net - 0.5 * G * t_net**2
        if z_net >= NET_CLEARANCE and np.hypot(*v0[:2]) <= 30.0:
            break
    kappa = rng.uniform(*friction) if isinstance(friction, tuple) else friction
    t, xyz, events = simulate_ball(p0, v0, 3.0, fps=FPS, floor_friction=kappa, wall_friction=kappa)
    bounces = [e for e in events if e.kind == "bounce"]
    t_end = bounces[1].t + 0.3 if len(bounces) >= 2 else t[-1]
    keep = t <= t_end
    t, xyz = t[keep], xyz[keep]
    events = [e for e in events if e.t <= t[-1]]  # todos los eventos del tramo simulado
    uv = cam.project(xyz) + rng.normal(0, noise_px, (len(t), 2))
    uv[rng.random(len(t)) < drop] = np.nan
    for k in rng.choice(len(t), size=min(outliers, len(t)), replace=False):
        ang = rng.uniform(0, 2 * np.pi)
        uv[k] = cam.project(xyz[k])[0] + outlier_px * np.array([np.cos(ang), np.sin(ang)])
    return Shot(t=t, xyz=xyz, events=events, uv=uv)


def shots(n: int, seed: int = 0, cam: Camera | None = None, **kw) -> list[Shot]:
    cam = cam or Camera.default()
    rng = np.random.default_rng(seed)
    return [random_shot(rng, cam, **kw) for _ in range(n)]


def evaluate(shot_list: list[Shot], predicted: list[list], match_frames: float = 4.0) -> dict:
    """Empareja eventos reales y predichos (`BallEvent`) del mismo tipo a ±`match_frames`.

    Botes: recall, error de posición (m) y temporal (fotogramas) de los emparejados.
    Paredes: recall y acierto del nombre de la pared.
    Falsos positivos: TODO evento predicho que no quede emparejado (de cualquier tipo, incluidos
    "other"/"hit" y duplicados). El error temporal se mide aparte (la tolerancia de
    emparejamiento es más ancha que el criterio, para que el criterio no sea tautológico).
    """
    out = {"bounces": 0, "bounce_hits": 0, "pos_err": [], "time_err": [], "walls": 0, "wall_hits": 0,
           "wall_name_ok": 0, "pred": 0, "false_pos": 0, "by_wall": {}, "fp_kinds": {}}
    for shot, preds in zip(shot_list, predicted):
        out["pred"] += len(preds)
        used: set[int] = set()
        for ev in sorted(shot.events, key=lambda e: e.t):
            f_true = ev.t * FPS
            kind = ev.kind
            cands = [(abs(p.t * FPS - f_true), k) for k, p in enumerate(preds)
                     if p.kind == kind and k not in used and abs(p.t * FPS - f_true) <= match_frames]
            if kind == "bounce":
                out["bounces"] += 1
            else:
                out["walls"] += 1
                out["by_wall"].setdefault(ev.wall, [0, 0])[1] += 1
            if not cands:
                continue
            dt, k = min(cands)
            used.add(k)
            p = preds[k]
            if kind == "bounce":
                out["bounce_hits"] += 1
                out["time_err"].append(dt)
                xy = p.court_xy
                out["pos_err"].append(float(np.hypot(xy[0] - ev.xyz[0], xy[1] - ev.xyz[1])) if xy else float("inf"))
            else:
                out["wall_hits"] += 1
                out["by_wall"][ev.wall][0] += 1
                out["wall_name_ok"] += p.wall == ev.wall
        for k, p in enumerate(preds):
            if k not in used:
                out["false_pos"] += 1
                out["fp_kinds"][p.kind] = out["fp_kinds"].get(p.kind, 0) + 1
    pe = np.array(out["pos_err"]) if out["pos_err"] else np.array([np.nan])
    te = np.array(out["time_err"]) if out["time_err"] else np.array([np.nan])
    return {
        "bounce_recall": out["bounce_hits"] / max(out["bounces"], 1),
        "bounce_pos_err_mean": float(np.mean(pe)),
        "bounce_pos_err_p90": float(np.percentile(pe, 90)),
        "bounce_time_err_max": float(np.max(te)),
        "bounce_time_err_mean": float(np.mean(te)),
        "wall_recall": out["wall_hits"] / max(out["walls"], 1),
        "wall_name_acc": out["wall_name_ok"] / max(out["wall_hits"], 1),
        "by_wall": {k: f"{a}/{b}" for k, (a, b) in sorted(out["by_wall"].items())},
        "false_pos": out["false_pos"],
        "fp_kinds": out["fp_kinds"],
        "pred": out["pred"],
        "n_bounces": out["bounces"],
        "n_walls": out["walls"],
    }


def in_court_fraction(xyz: np.ndarray) -> float:
    return float(np.mean((xyz[:, 0] >= 0) & (xyz[:, 0] <= COURT_WIDTH) & (xyz[:, 1] >= 0) & (xyz[:, 1] <= COURT_LENGTH)))
