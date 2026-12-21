"""Escenarios compartidos de T-037 (fusión de audio y trayectoria): tests y script. No escribe a disco.

Aquí vive el oráculo (la verdad de `padel.sim` y `padel.sim_audio`), nunca en `padel.tracking.hit_fusion`.
"""

from __future__ import annotations

import json

from ball_hashes import rounded_bytes, sha


def fingerprint(audio) -> str:
    """Huella (SHA-256 de los flotantes redondeados, `ball_hashes.DECIMALS`) de un audio sintético:
    `x`, `hit_t`, `decoy_t` y `decoy_kind`. Los demás campos de `info` no entran (no cambian con el señuelo vecino)."""
    h = sha(rounded_bytes(audio.x) + rounded_bytes(audio.hit_t) + rounded_bytes(audio.decoy_t)
            + json.dumps(list(audio.info["decoy_kind"])).encode())
    return h
