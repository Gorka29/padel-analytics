"""Huellas SHA-256 de la verdad del simulador y de los eventos del detector (T-027, SC1 y SC8).

Las huellas congeladas en los tests se calcularon en `origin/main` ANTES de tocar `sim.py` y
`ball_events.py`: con el arrastre apagado todo debe coincidir bit a bit.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def true_events_json(events) -> str:
    """Eventos verdaderos de `simulate_ball` (`TrueEvent`) en JSON estable (floats de Python)."""
    return json.dumps([[float(e.t), e.kind, [float(x) for x in e.xyz], e.wall] for e in events])


def shot_hashes(shot_list) -> list[tuple[str, str]]:
    """(huella de `xyz.tobytes()`, huella de los eventos) de cada golpe."""
    return [(sha(np.ascontiguousarray(s.xyz).tobytes()), sha(true_events_json(s.events).encode()))
            for s in shot_list]


def rally_hashes(rallies) -> list[tuple[str, str]]:
    """(huella de `ball_xyz.tobytes()`, huella de `to_meta()["events"]`) de cada rally."""
    return [(sha(np.ascontiguousarray(r.ball_xyz).tobytes()),
             sha(json.dumps(r.to_meta()["events"]).encode())) for r in rallies]


def combined(pairs) -> list[str]:
    """Una huella por caso: SHA-256 de las dos huellas concatenadas."""
    return [sha("".join(p).encode()) for p in pairs]


def ball_events_hash(events) -> str:
    """Huella de la lista de `BallEvent` de `track_ball` (JSON estable de `to_dict`)."""
    return sha(json.dumps([e.to_dict() for e in events], sort_keys=True).encode())
