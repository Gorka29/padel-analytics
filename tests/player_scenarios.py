"""Escenarios sintéticos de movimiento de los 4 jugadores para probar el tracker.

Convención de identidades (la misma que usa el tracker al inicializar):
P1/P2 = pareja T1 en la mitad cercana (P1 a la izquierda), P3/P4 = pareja T2 en la lejana.
"""

from __future__ import annotations

import numpy as np

from padel.sim import Camera, make_frames
from padel.types import PLAYER_IDS, FrameDetections

FPS = 30.0
HOME = {"P1": (3.0, 6.5), "P2": (7.0, 6.0), "P3": (3.0, 13.5), "P4": (7.0, 14.0)}


def times(duration: float) -> np.ndarray:
    return np.arange(round(duration * FPS)) / FPS


def wander(t: np.ndarray, seed: int, amp=(1.2, 1.8)) -> dict[str, np.ndarray]:
    """Movimiento suave alrededor de la posición base de cada jugador (suma de senos),
    con velocidades de hasta unos 4 m/s, siempre en su mitad."""
    rng = np.random.default_rng(seed)
    out = {}
    for pid in PLAYER_IDS:
        x0, y0 = HOME[pid]
        xy = np.zeros((len(t), 2))
        for axis, a in enumerate(amp):
            for _ in range(3):
                f = rng.uniform(0.15, 0.6)
                ph = rng.uniform(0, 2 * np.pi)
                xy[:, axis] += a / 3 * np.sin(2 * np.pi * f * t + ph)
        xy[:, 0] += x0
        xy[:, 1] += y0
        out[pid] = xy
    return out


def max_speed(xy: dict[str, np.ndarray]) -> float:
    return max(float(np.linalg.norm(np.diff(v, axis=0), axis=1).max() * FPS) for v in xy.values())


def segment(p0, p1, n: int) -> np.ndarray:
    s = (1 - np.cos(np.linspace(0, np.pi, n))) / 2  # acelera y frena
    return np.asarray(p0, float) + s[:, None] * (np.asarray(p1, float) - np.asarray(p0, float))


def detections(
    cam: Camera,
    t: np.ndarray,
    players_xy: dict[str, np.ndarray],
    ankles: bool = True,
    shuffle_seed: int | None = 0,
    **kw,
) -> list[FrameDetections]:
    """Detecciones sintéticas con keypoints COCO-17 realistas del simulador (tobillos a
    `ANKLE_HEIGHT` del suelo) si `ankles=True`, o sólo bbox. El orden de las detecciones se
    baraja en cada fotograma."""
    frames = make_frames(cam, t, players_xy=players_xy, keypoints=ankles, **kw)
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for fd in frames:
        if rng is not None:
            rng.shuffle(fd.players)
    return frames


def identity_report(track, truth: dict[str, np.ndarray], far_m: float = 0.5) -> dict:
    """Compara la salida del tracker con el ground truth fotograma a fotograma.

    La identidad real detrás de cada salida es la del jugador real más cercano.
    - `wrong`: fotogramas en los que una identidad está sobre otro jugador.
    - `switches`: veces que cambia el jugador real que hay detrás de una identidad.
    - `far`: fotogramas con la identidad correcta pero a más de `far_m` (ruido grande o
      asignación a algo que no es un jugador).
    - `mean_err` / `max_err`: error de posición con la identidad correcta.
    """
    wrong, switches, far, errs = 0, 0, 0, []
    for pid in PLAYER_IDS:
        pos = track.positions[pid]
        last = None
        for k in range(len(pos)):
            if np.isnan(pos[k]).any():
                continue
            d = {q: np.linalg.norm(pos[k] - truth[q][k]) for q in PLAYER_IDS if not np.isnan(truth[q][k]).any()}
            who = min(d, key=d.get)
            if who != pid:
                wrong += 1
            else:
                errs.append(d[pid])
                far += d[pid] > far_m
            if last is not None and who != last:
                switches += 1
            last = who
    return {
        "wrong": wrong,
        "switches": switches,
        "far": int(far),
        "mean_err": float(np.mean(errs)) if errs else float("nan"),
        "max_err": float(np.max(errs)) if errs else float("nan"),
        "tracked": len(errs),
    }


def add_ankle_noise(frames, sigma_px: float, seed: int = 0):
    """Ruido gaussiano en los dos tobillos (el mismo desplazamiento en ambos: el punto de apoyo
    recibe un error de `sigma_px` por eje, como en un detector real)."""
    rng = np.random.default_rng(seed)
    for fd in frames:
        for det in fd.players:
            if det.keypoints is None:  # público: sin keypoints
                continue
            du, dv = rng.normal(0, sigma_px, 2)
            for k in (15, 16):
                u, v, c = det.keypoints[k]
                det.keypoints[k] = (u + du, v + dv, c)
    return frames


def rally(seconds: float = 6.0, fps: float = FPS) -> dict[str, np.ndarray]:
    """Los 4 jugadores se mueven en su mitad (laterales, red/fondo) sin cruzarse (T-130)."""
    t = np.arange(int(seconds * fps)) / fps
    w = 2 * np.pi
    return {
        "A": np.c_[2.5 + 1.2 * np.sin(w * 0.30 * t), 4.0 + 2.0 * np.sin(w * 0.20 * t)],
        "B": np.c_[7.5 + 1.2 * np.sin(w * 0.25 * t + 1), 5.0 + 2.5 * np.sin(w * 0.15 * t)],
        "C": np.c_[2.5 + 1.0 * np.sin(w * 0.35 * t + 2), 15.5 + 2.0 * np.sin(w * 0.22 * t)],
        "D": np.c_[7.5 + 1.3 * np.sin(w * 0.28 * t + 3), 16.0 + 2.0 * np.sin(w * 0.18 * t + 1)],
    }
