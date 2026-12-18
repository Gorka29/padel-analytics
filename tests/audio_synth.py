"""Ayudas de los tests de audio de T-141: rallies sintéticos ya pasados por el front-end (con caché por proceso)."""

from __future__ import annotations

from functools import cache

from padel.audio.hits import ClipCache, build_cache
from padel.sim_audio import synth_rally_audio

TOL_S = 0.02  # ±20 ms del gate (b)


@cache
def synth_cache(seed: int, decoys: bool, snr_db: float = 10.0) -> tuple[ClipCache, tuple, tuple]:
    """(cache del audio, ventanas `[t, t]` de los golpes, instantes de señuelo) del rally `seed`."""
    a = synth_rally_audio(seed, decoys=decoys, snr_db=snr_db)
    cache = build_cache(a.x, a.sr, 0.0)
    return cache, tuple((float(t), float(t)) for t in a.hit_t), tuple(float(t) for t in a.decoy_t)


def synth_rallies(seeds, decoys: bool, snr_db: float = 10.0):
    """Lista de `RallyData` (un grupo por semilla) para el protocolo."""
    from padel.audio.protocol import RallyData

    out = []
    for s in seeds:
        cache, windows, _ = synth_cache(s, decoys, snr_db)
        out.append(RallyData(rally_id=f"s{s}", group=f"g{s}", windows=windows, cache=cache))
    return out
