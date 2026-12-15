"""Huellas SHA-256 de la verdad del simulador y de los eventos del detector (T-027, SC1 y SC8).

Las huellas congeladas en los tests se calcularon en `origin/main` ANTES de tocar `sim.py` y
`ball_events.py`. Los flotantes se redondean antes de hacer la huella (`DECIMALS`): el último bit de `exp`/`sin`/
`lstsq` cambia con la plataforma (macOS/Linux) y con la versión de Python/numpy, así que una huella bit a bit
fijada en macOS falla en la CI de Linux aun siendo el mismo algoritmo. El redondeo (1e-6, ~1e9 veces el ruido de
plataforma) sigue detectando cualquier cambio real de la ruta por defecto; la igualdad bit a bit en una misma
plataforma se comprueba en proceso (`drag_k=0` frente al valor por defecto).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

DECIMALS = 6


def _rnd(x):
    """Redondea (recursivamente) los flotantes; suma 0.0 para que -0.0 y 0.0 den la misma huella."""
    if isinstance(x, float):
        return round(x, DECIMALS) + 0.0
    if isinstance(x, dict):
        return {k: _rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rnd(v) for v in x]
    return x


def rounded_bytes(a) -> bytes:
    """Bytes de un array float redondeado a `DECIMALS` decimales."""
    return (np.round(np.ascontiguousarray(a, dtype=float), DECIMALS) + 0.0).tobytes()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def true_events_json(events) -> str:
    """Eventos verdaderos de `simulate_ball` (`TrueEvent`) en JSON estable (floats redondeados)."""
    return json.dumps(_rnd([[float(e.t), e.kind, [float(x) for x in e.xyz], e.wall] for e in events]))


def shot_hashes(shot_list) -> list[tuple[str, str]]:
    """(huella de `xyz` redondeado, huella de los eventos) de cada golpe."""
    return [(sha(rounded_bytes(s.xyz)), sha(true_events_json(s.events).encode())) for s in shot_list]


def rally_hashes(rallies) -> list[tuple[str, str]]:
    """(huella de `ball_xyz` redondeado, huella de `to_meta()["events"]`) de cada rally."""
    return [(sha(rounded_bytes(r.ball_xyz)), sha(json.dumps(_rnd(r.to_meta()["events"])).encode()))
            for r in rallies]


def combined(pairs) -> list[str]:
    """Una huella por caso: SHA-256 de las dos huellas concatenadas."""
    return [sha("".join(p).encode()) for p in pairs]


def ball_events_hash(events) -> str:
    """Huella de la lista de `BallEvent` de `track_ball` (JSON estable de `to_dict`, floats redondeados)."""
    return sha(json.dumps(_rnd([e.to_dict() for e in events]), sort_keys=True).encode())
