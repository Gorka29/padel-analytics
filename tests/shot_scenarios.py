"""Escenarios compartidos de T-021 (golpes, velocidad horizontal media estimada, zonas): tests y script.

Todo sale de `simulate_rally` (T-020, sin detecciones) con caché por proceso; no escribe a disco. Los oráculos
(`assign_accuracy`, `speed_errors`, `cell_accuracy`) calculan la verdad por su cuenta, sin `shot_stats`.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from padel.court import CourtCalibration, side_of, zone_of
from padel.sim import simulate_rally
from padel.tracking.ball import BallEvent
from padel.tracking.smoothing import SmoothedTrack, smooth_trajectory
from padel.types import PLAYER_IDS

KINDS = ("hit", "bounce", "wall")


@functools.cache
def rally(seed: int, fps: float = 25.0):
    return simulate_rally(seed, fps, detections=False)


def truth_events(r) -> list[BallEvent]:
    """Los `hit`/`bounce`/`wall` de la verdad como `BallEvent` (sin `player`, sin `uv`)."""
    return [
        BallEvent(frame_idx=round(e.t * r.fps), t=float(e.t), kind=e.kind, uv=(math.nan, math.nan),
                  court_xy=(float(e.xyz[0]), float(e.xyz[1])), player=None)
        for e in r.events if e.kind in KINDS
    ]


def truth_track(r) -> SmoothedTrack:
    """`SmoothedTrack` a mano con la posición de la verdad: un tramo, sin interpolados."""
    n = len(r.t)
    return SmoothedTrack(
        times=np.array(r.t, float), frames=np.arange(n),
        positions={p: np.array(r.players_xy[p], float) for p in PLAYER_IDS},
        interpolated={p: np.zeros(n, bool) for p in PLAYER_IDS},
        segments={p: [(0, n - 1)] for p in PLAYER_IDS}, noise_px={p: 0.0 for p in PLAYER_IDS},
    )


@functools.cache
def _calib(seed: int, fps: float) -> CourtCalibration:
    cam = rally(seed, fps).cam
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


@functools.cache
def noisy_track(seed: int, fps: float = 25.0, px: float = 2.0, stream: int = 21) -> SmoothedTrack:
    """Verdad proyectada con `px` de ruido y pasada por `smooth_trajectory` por defecto (identidad dada)."""
    r, calib = rally(seed, fps), _calib(seed, fps)
    rng = np.random.default_rng([seed, stream])
    pos, interp, segs, noise = {}, {}, {}, {}
    for pid in PLAYER_IDS:
        uv = calib.to_image(r.players_xy[pid]) + rng.normal(0.0, px, size=(len(r.t), 2))
        pos[pid], interp[pid], segs[pid], noise[pid] = smooth_trajectory(r.t, calib.to_court(uv), calib)
    n = len(r.t)
    return SmoothedTrack(times=np.array(r.t, float), frames=np.arange(n), positions=pos, interpolated=interp,
                         segments=segs, noise_px=noise)


def shift_hits(events: list[BallEvent], r, frames: int = 2) -> list[BallEvent]:
    """Cada golpe exactamente `frames` fotogramas antes o después (signo al azar), dentro de [t[0], t[-1]].
    Sólo se mueve el instante; la posición es la de la verdad. Orden estable por `t`."""
    rng = np.random.default_rng([r.seed, 22])
    out = []
    for e in events:
        if e.kind != "hit":
            out.append(e)
            continue
        sign = 1 if rng.integers(2) else -1
        t = float(np.clip(e.t + sign * frames / r.fps, r.t[0], r.t[-1]))
        out.append(BallEvent(frame_idx=round(t * r.fps), t=t, kind="hit", uv=e.uv, court_xy=e.court_xy))
    return sorted(out, key=lambda e: e.t)


def noisy_bounces(events: list[BallEvent], seed: int, sigma: float = 0.2) -> list[BallEvent]:
    """Ruido gaussiano de `sigma` m por eje en la posición de botes y paredes."""
    rng = np.random.default_rng([seed, 23])
    out = []
    for e in events:
        if e.kind in ("bounce", "wall"):
            dx, dy = rng.normal(0.0, sigma, size=2)
            out.append(BallEvent(frame_idx=e.frame_idx, t=e.t, kind=e.kind, uv=e.uv,
                                 court_xy=(e.court_xy[0] + float(dx), e.court_xy[1] + float(dy))))
        else:
            out.append(e)
    return out


def truth_hits(r):
    return [e for e in r.events if e.kind == "hit"]


def assign_accuracy(report, r) -> tuple[int, int]:
    """(aciertos, golpes): `player` del informe vs. el de la verdad, golpe a golpe (mismo orden)."""
    hits = truth_hits(r)
    assert len(report.shots) == len(hits)
    return sum(s.player == h.player for s, h in zip(report.shots, hits, strict=True)), len(hits)


def speed_errors(report, r, origin=None) -> list[float]:
    """Error relativo de la velocidad de cada golpe cuyo evento siguiente existe en `Rally.events`
    (hit/bounce/wall). Verdad = |Δxyz[:2]| / Δt de los dos eventos. `None` donde la verdad existe = inf.
    `origin(h) -> (x, y)` sustituye al origen estimado (control negativo)."""
    ev = [e for e in r.events if e.kind in KINDS]
    errs, h = [], 0
    for i, e in enumerate(ev):
        if e.kind != "hit":
            continue
        rec = report.shots[h]
        h += 1
        if i + 1 >= len(ev):
            continue
        n = ev[i + 1]
        dt = n.t - e.t
        true = math.hypot(n.xyz[0] - e.xyz[0], n.xyz[1] - e.xyz[1]) / dt
        if origin is not None:
            ox, oy = origin(e)
            est = math.hypot(n.xyz[0] - ox, n.xyz[1] - oy) / dt
        else:
            est = rec.speed_ms
        errs.append(math.inf if est is None else abs(est - true) / true)
    return errs


def cell_of_truth(r, pid: str, t: float) -> tuple[str, str, str]:
    x, y = r.players_xy[pid][round(t * r.fps)]
    return (side_of(y), zone_of(y), "left" if x < 5.0 else "right")


def cell_accuracy(report, r, who=None) -> tuple[int, int, int]:
    """(celda correcta, celda y jugador correctos, golpes). Celda de la verdad = posición del jugador que golpea
    de verdad en el fotograma del golpe (instante exacto). `who(h) -> pid` sustituye al jugador (control)."""
    hits = truth_hits(r)
    ok = both = 0
    for s, h in zip(report.shots, hits, strict=True):
        true = cell_of_truth(r, who(h) if who else h.player, h.t)
        if s.cell == true:
            ok += 1
            both += s.player == h.player
    return ok, both, len(hits)
