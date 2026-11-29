"""Escenarios sintéticos de jugadores con ground truth exacto (para T-002 y benchmarks)."""

from __future__ import annotations

import numpy as np

FPS = 30.0
GT_TO_PID = {"A": "P1", "B": "P2", "C": "P3", "D": "P4"}  # A,B cerca (x creciente); C,D lejos


def path(waypoints, speed: float, fps: float = FPS) -> np.ndarray:
    """Trayectoria a velocidad constante por una lista de puntos [(x, y), ...] o pausas ("wait", s)."""
    out = [np.asarray(waypoints[0], float)]
    for wp in waypoints[1:]:
        if isinstance(wp, tuple) and wp and wp[0] == "wait":
            out += [out[-1].copy() for _ in range(round(wp[1] * fps))]
            continue
        p0, p1 = out[-1], np.asarray(wp, float)
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / speed * fps)))
        out += [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]
    return np.asarray(out)


def pad(tracks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = max(len(t) for t in tracks.values())
    return {k: np.vstack([t, np.repeat(t[-1:], n - len(t), axis=0)]) for k, t in tracks.items()}


def rally(seconds: float = 6.0, fps: float = FPS) -> dict[str, np.ndarray]:
    """Los 4 jugadores se mueven en su mitad (laterales, red/fondo) sin cruzarse."""
    t = np.arange(int(seconds * fps)) / fps
    w = 2 * np.pi
    return {
        "A": np.c_[2.5 + 1.2 * np.sin(w * 0.30 * t), 4.0 + 2.0 * np.sin(w * 0.20 * t)],
        "B": np.c_[7.5 + 1.2 * np.sin(w * 0.25 * t + 1), 5.0 + 2.5 * np.sin(w * 0.15 * t)],
        "C": np.c_[2.5 + 1.0 * np.sin(w * 0.35 * t + 2), 15.5 + 2.0 * np.sin(w * 0.22 * t)],
        "D": np.c_[7.5 + 1.3 * np.sin(w * 0.28 * t + 3), 16.0 + 2.0 * np.sin(w * 0.18 * t + 1)],
    }


def partners_cross(fps: float = FPS) -> dict[str, np.ndarray]:
    """A y B se intercambian el lado (cruce con 0,6 m de separación en profundidad)."""
    a = path([(2.0, 4.0), ("wait", 1.0), (8.0, 4.0), ("wait", 1.0)], 3.0, fps)
    b = path([(8.0, 4.6), ("wait", 1.0), (2.0, 4.6), ("wait", 1.0)], 3.0, fps)
    c = path([(3.0, 15.0), ("wait", 5.0)], 1.0, fps)
    d = path([(7.0, 16.0), ("wait", 5.0)], 1.0, fps)
    return pad({"A": a, "B": b, "C": c, "D": d})


def side_change(fps: float = FPS, gap: float = 0.7) -> tuple[dict[str, np.ndarray], float]:
    """Ambas parejas cambian de lado a la vez rodeando la red por postes distintos.

    `gap` = separación lateral entre compañeros al rodear el poste (0,7 m realista; 0,2 m es el
    caso imposible de distinguir sólo por geometría). Devuelve las trayectorias y el instante (s)
    en que la pareja T1 queda claramente en su nuevo lado (criterio del tracker).
    """
    speed = 1.5
    xa, xb = 10.2 + gap, 10.2
    xc, xd = -0.2 - gap, -0.2
    a = path(
        [(3.0, 5.0), ("wait", 1.0), (xa, 8.5), (xa, 11.5), (3.0, 15.0), ("wait", 7.0)], speed, fps
    )
    b = path(
        [(7.0, 4.0), ("wait", 1.0), (xb, 8.0), (xb, 12.0), (7.0, 16.0), ("wait", 7.0)], speed, fps
    )
    c = path(
        [(3.0, 15.0), ("wait", 1.0), (xc, 11.5), (xc, 8.5), (3.0, 5.0), ("wait", 7.0)], speed, fps
    )
    d = path(
        [(7.0, 16.0), ("wait", 1.0), (xd, 12.0), (xd, 8.0), (7.0, 4.0), ("wait", 7.0)], speed, fps
    )
    tracks = pad({"A": a, "B": b, "C": c, "D": d})
    y = (tracks["A"][:, 1] + tracks["B"][:, 1]) / 2
    both_far = (tracks["A"][:, 1] >= 10) & (tracks["B"][:, 1] >= 10) & (np.abs(y - 10) >= 1.0)
    return tracks, float(np.argmax(both_far) / fps)


def final_identity_ok(result, gt: dict[str, np.ndarray], seconds: float = 3.0, tol: float = 0.6):
    """Fracción de fotogramas observados de los últimos `seconds` en que cada PID está a < tol m
    de SU jugador. Un intercambio permanente da ~0."""
    n = int(seconds * FPS)
    out = {}
    for name, pid in GT_TO_PID.items():
        pos, g = result.positions[pid][-n:], gt[name][-n:]
        ok = [np.linalg.norm(p - q) < tol for p, q in zip(pos, g) if not np.isnan(p).any()]
        out[pid] = float(np.mean(ok)) if ok else 0.0
    return out


def identity_metrics(result, gt: dict[str, np.ndarray], gate: float = 0.5):
    """(cambios de identidad, error medio, cobertura mínima).

    - cambios: fotogramas en que un PID está más cerca de otro jugador que del suyo y a > `gate` m.
    - error medio de posición sobre los fotogramas publicados.
    - cobertura: fracción mínima (entre PIDs) de fotogramas con el jugador visible en el GT en que el
      tracker publica posición. Evita que un tracker que deja de publicar pase el test.
    """
    switches, errs, cover = 0, [], []
    names = list(gt)
    for name, pid in GT_TO_PID.items():
        pos = result.positions[pid]
        visible = ~np.isnan(gt[name]).any(axis=1)
        published = ~np.isnan(pos).any(axis=1)
        cover.append(float((published & visible).sum() / max(visible.sum(), 1)))
        for k in np.flatnonzero(published):
            d = {
                n: np.linalg.norm(pos[k] - gt[n][k]) for n in names if not np.isnan(gt[n][k]).any()
            }
            if name not in d:
                continue
            errs.append(d[name])
            if min(d, key=d.get) != name and d[name] > gate:
                switches += 1
    return switches, float(np.mean(errs)) if errs else float("nan"), min(cover)


def crossing_time(gt: dict[str, np.ndarray], team: tuple[str, str], to_far: bool) -> float:
    """Instante físico (s) en que el ÚLTIMO jugador de la pareja cruza la red (y = 10)."""
    times = []
    for name in team:
        y = gt[name][:, 1]
        side = y >= 10.0 if to_far else y < 10.0
        times.append(np.argmax(side) / FPS)
    return float(max(times))
