"""Simulador de saques (T-263): SC1 (distribución y física del generador) y SC2 (no toca `simulate_rally`)."""

from __future__ import annotations

import hashlib
import json

from padel.sim import simulate_rally

# --------------------------------------------------------------------------------------------- SC2
# Huellas de las detecciones (`frames`) de `simulate_rally`, semillas 0-4, calculadas en `main` ANTES de
# tocar `sim.py` (T-263). Uv de la pelota (o None), conf, y cajas de jugadores, redondeados a 1e-6 (el último bit
# de exp/sin cambia con la plataforma; ver `tests/ball_hashes.py`).
_RALLY_FRAMES_HASHES = (
    "256bf758270c7f15ecbf98a4e786d0ae47c4fda826ede0b1b59361bd069624ac",
    "e0ca783a904a977ac9771bed064682e443983515126f1d3885fbff6d15d88dca",
    "af1e2f91f006ae544423f8dea8fd11dfb72dd944623e4ba26e281e51c0544220",
    "faabe47ada20f8bcd21793a319a05364892f59b7ee9723be60cd6e15b9982cfe",
    "59c233c5ad46ca2cb461bdfc39efd6c184732c9452837bdb51d63c9509a18da5",
)


def _frames_hash(rally) -> str:
    rows = []
    for fd in rally.frames:
        b = fd.ball
        ball = None if b is None else [round(b.u, 6) + 0.0, round(b.v, 6) + 0.0, round(b.conf, 6) + 0.0]
        pl = [[round(float(c), 6) + 0.0 for c in p.bbox] for p in fd.players]
        rows.append([fd.frame, round(fd.t, 6) + 0.0, ball, pl])
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def test_sc2_las_detecciones_de_simulate_rally_no_cambian():
    got = tuple(_frames_hash(simulate_rally(s)) for s in range(5))
    assert got == _RALLY_FRAMES_HASHES
