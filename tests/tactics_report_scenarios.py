"""Verdad y escenas de la táctica en el informe (T-321, diseño `docs/designs/T-321.md`).

La verdad se calcula aquí con bucles por fotograma que **no importan** `tactics`, `heatmap` ni `play_map`: peso 1/25 s y
los límites escritos a mano. «Partidos» = 0–9 de `clear_report_scenarios.scene` (posiciones de la verdad y sus marcas).
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from play_scenarios import PIDS, sm_of
from test_tactics import scene_j_bounds

FPS = 25.0
PAIRS = {"T1": ("P1", "P2"), "T2": ("P3", "P4")}
REGION_NAMES = ("too_close", "ideal", "back")
ROPE_NAMES = ("narrow", "on_rope", "wide")


def _region(y: float) -> str:
    d = abs(y - 10.0)
    return "too_close" if d < 2.25 else "ideal" if d <= 5.5 else "back"


def _rope(sep: float) -> str:
    return "narrow" if sep < 2.75 else "on_rope" if sep <= 5.5 else "wide"


def _shares(frames: dict[str, int], no_data: int) -> dict:
    total = sum(frames.values())
    return {
        "time_s": {k: n / FPS for k, n in frames.items()},
        "pct": {k: 100.0 * n / total if total else None for k, n in frames.items()},
        "no_data_s": no_data / FPS,
    }


def truth_tactics(players: dict[str, np.ndarray], playing: np.ndarray) -> dict[str, float]:
    """Cifras de región y de cuerda de los fotogramas `playing`, como `{ruta: valor}`."""
    out: dict[str, float] = {}
    for pid in PIDS:
        frames, no_data = dict.fromkeys(REGION_NAMES, 0), 0
        for (x, y), on in zip(players[pid].tolist(), playing.tolist(), strict=True):
            if not on:
                continue
            if math.isnan(x) or math.isnan(y):
                no_data += 1
            else:
                frames[_region(y)] += 1
        _flatten(out, pid, _shares(frames, no_data))
    for tid, (a, b) in PAIRS.items():
        frames, no_data, total, n = dict.fromkeys(ROPE_NAMES, 0), 0, 0.0, 0
        for (xa, ya), (xb, yb), on in zip(players[a].tolist(), players[b].tolist(), playing.tolist(), strict=True):
            if not on:
                continue
            if any(math.isnan(v) for v in (xa, ya, xb, yb)):
                no_data += 1
                continue
            frames[_rope(abs(xa - xb))] += 1
            total += abs(xa - xb)
            n += 1
        _flatten(out, tid, _shares(frames, no_data))
        out[f"{tid}/mean_sep_m"] = total / n
    return out


def _flatten(out: dict, key: str, shares: dict) -> None:
    for name, value in shares["time_s"].items():
        out[f"{key}/time_s/{name}"] = value
        out[f"{key}/pct/{name}"] = shares["pct"][name]
    out[f"{key}/no_data_s"] = shares["no_data_s"]


def figures(doc: dict) -> dict[str, float]:
    """Las mismas cifras leídas de `TacticsReport.to_dict()`."""
    out: dict[str, float] = {}
    for pid in PIDS:
        _flatten(out, pid, doc["players"][pid])
    for tid in PAIRS:
        team = doc["teams"][tid]
        _flatten(out, tid, dict(team["rope"], no_data_s=team["no_data_s"]))
        out[f"{tid}/mean_sep_m"] = team["rope"]["mean_sep_m"]
    return out


def diffs(got: dict, want: dict) -> tuple[float, float]:
    """`(mayor diferencia en segundos, mayor diferencia en metros)`."""
    assert got.keys() == want.keys()
    seconds = max(abs(got[k] - want[k]) for k in want if "/time_s/" in k or k.endswith("no_data_s"))
    metres = max(abs(got[k] - want[k]) for k in want if k.endswith("mean_sep_m"))
    return seconds, metres


# --------------------------------------------------------------------------------------------------------------
# Escena de (b): la escena J de T-025 cinco veces seguidas, una sí y una no del revés; juego = la 2.ª y la 4.ª
# --------------------------------------------------------------------------------------------------------------


@cache
def scene_b():
    """`(SmoothedTrack, máscara, verdad por pareja de fotograma conjunto, tramos)`. Cada tramo es `(copia, k0, k1)`
    sobre la escena entera; las copias 1 y 3 son los puntos."""
    truth, bounds = scene_j_bounds()
    length = len(truth["P1"])
    players = {p: np.concatenate([truth[p] if i % 2 == 0 else truth[p][::-1] for i in range(5)]) for p in PIDS}
    n = 5 * length
    t = np.arange(n) / FPS
    mask = np.array([k // length in (1, 3) for k in range(n)], bool)
    segments = []
    for i in range(5):
        for k0, k1 in bounds:
            a, b = (k0, k1) if i % 2 == 0 else (length - k1, length - k0)
            segments.append((i, i * length + a, i * length + b))
    joint = {}
    for tid, (a, b) in PAIRS.items():
        va, vb = np.gradient(players[a][:, 0], t), np.gradient(players[b][:, 0], t)
        joint[tid] = ((va >= 0.5) & (vb >= 0.5)) | ((va <= -0.5) & (vb <= -0.5))
    return sm_of(t, players), mask, joint, segments
