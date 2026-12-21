"""T-037 SC3-SC5: alineación audio/trayectoria del escenario, huella de `synth_rally_audio` y señuelo de pista vecina."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fusion_scenarios import fingerprint

from padel.sim import simulate_rally
from padel.sim_audio import PREAMBLE_S, SOUND_SPEED, synth_rally_audio

SEEDS = range(40)
HASHES = json.loads((Path(__file__).parent / "data" / "sim_audio_t037_hashes.json").read_text())


@pytest.mark.parametrize("seed", SEEDS)
def test_sc3_audio_y_trayectoria_son_el_mismo_rally(seed):
    """Los golpes de `rally.events` (30 fps, drop 0,1) son los `hit_t` del audio, restando preámbulo y propagación."""
    r = simulate_rally(seed, fps=30, noise_px=1.0, drop=0.1)
    a = synth_rally_audio(seed, sr=8000, decoys=False)
    hits = [e for e in r.events if e.kind == "hit"]
    assert len(hits) == len(a.hit_t)
    c = np.asarray(r.cam.C, float)
    for e, ht in zip(hits, a.hit_t, strict=True):
        arrival = e.t + np.linalg.norm(np.asarray(e.xyz, float) - c) / SOUND_SPEED + PREAMBLE_S
        assert abs(ht - arrival) <= 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_sc4_huella_por_defecto_no_cambia(seed):
    """La salida por defecto de `synth_rally_audio` es la de `origin/main` (huella redondeada, 40 semillas)."""
    a = synth_rally_audio(seed, sr=8000)
    assert fingerprint(a) == HASHES[str(seed)]

