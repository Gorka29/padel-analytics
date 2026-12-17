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
                outlier_px: float = 25.0, drag_k: float | None = None) -> Shot:
    """Golpe aleatorio: desde la mitad cercana o la lejana, con tiempo hasta el bote entre
    0,35 s (drive fuerte) y 1,6 s (globo).

    `friction`: factor tangencial en cada choque (o rango (min, max) aleatorio por golpe).
    `outliers`: detecciones falsas por golpe, desplazadas ~`outlier_px` de la pelota real.
    `drag_k` (T-027): arrastre del aire, sólo en `simulate_ball` (la v₀ se calcula sin él y la RNG no cambia:
    los golpes con y sin arrastre son los mismos tiros)."""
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
    t, xyz, events = simulate_ball(p0, v0, 3.0, fps=FPS, floor_friction=kappa, wall_friction=kappa,
                                  drag_k=drag_k)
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


@dataclass
class ShortRun:
    """Tramo corto (16-32 válidas tras `remove_outliers`) recortado de un golpe, con ground truth (T-230)."""

    i: int
    t: np.ndarray
    uv: np.ndarray  # con los outliers inyectados
    xyz: np.ndarray
    proj: np.ndarray  # proyección real (sin ruido)
    events: list[TrueEvent]  # botes y paredes dentro del recorte
    n_valid: int  # válidas tras remove_outliers
    pair: tuple[int, int]  # índices (en los eventos ordenados del golpe) del par de contactos seguidos
    injected: tuple[int, ...] = ()  # índices (en el recorte) de los outliers inyectados


def short_run_case(i: int, cam: Camera, outliers: int = 3, outlier_px: float = 25.0,
                   shot_outliers: bool = False) -> ShortRun | None:
    """Tramo corto con dos contactos reales seguidos (a <= 8 f) y `outliers` falsos DENTRO del recorte (T-230).

    El orden de consumo de la RNG (clave `[i, 230]`) es parte del escenario: no se reordena. Con
    `shot_outliers=True` los outliers son los de `random_shot(outliers=3)` (lectura literal; quedan 0-3)."""
    from padel.tracking.ball import remove_outliers
    from padel.tracking.ball_events import split_runs

    rng = np.random.default_rng([i, 230])
    s = random_shot(rng, cam, noise_px=1.0, drop=0.10, outliers=3 if shot_outliers else 0)
    ev = sorted(s.events, key=lambda e: e.t)
    for k in range(len(ev) - 1):
        f1 = int(np.floor(ev[k].t * FPS))
        f2 = int(np.ceil(ev[k + 1].t * FPS))
        if f2 - f1 > 8:
            continue
        w = int(rng.integers(18, 37))
        lo = max(0, f2 + 4 - w + 1)
        hi = min(f1 - 4, len(s.t) - w)
        if hi < lo:
            continue
        a0 = int(rng.integers(lo, hi + 1))
        t, uv, xyz = s.t[a0:a0 + w], s.uv[a0:a0 + w].copy(), s.xyz[a0:a0 + w]
        proj = cam.project(xyz)
        injected: tuple[int, ...] = ()
        if not shot_outliers:
            idx = rng.choice(w, size=outliers, replace=False)
            for j in idx:
                ang = rng.uniform(0, 2 * np.pi)
                uv[j] = proj[j] + outlier_px * np.array([np.cos(ang), np.sin(ang)])
            injected = tuple(int(j) for j in idx)
        clean = remove_outliers(uv)
        nv = int((~np.isnan(clean[:, 0])).sum())
        if len(split_runs(clean, 8)) != 1 or not 16 <= nv <= 32:
            continue
        return ShortRun(i, t, uv, xyz, proj, [e for e in ev if t[0] <= e.t <= t[-1]], nv, (k, k + 1), injected)
    return None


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
