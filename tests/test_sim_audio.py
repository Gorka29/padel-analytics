"""T-141 SC3: el audio sintético es determinista, tiene el SNR pedido, la llegada correcta y señuelos de igual energía."""

from __future__ import annotations

import numpy as np
import pytest

from padel.sim import simulate_rally
from padel.sim_audio import SOUND_SPEED, peak_power_10ms, power_first_10ms, synth_rally_audio

SEEDS = (1, 4)


@pytest.fixture(scope="module")
def clips():
    return {s: synth_rally_audio(s) for s in SEEDS}


def test_misma_semilla_mismos_bytes(clips):
    again = synth_rally_audio(SEEDS[0])
    assert again.x.tobytes() == clips[SEEDS[0]].x.tobytes()
    assert again.hit_t.tobytes() == clips[SEEDS[0]].hit_t.tobytes()
    assert synth_rally_audio(SEEDS[0] + 100).x.tobytes() != clips[SEEDS[0]].x.tobytes()


@pytest.mark.parametrize("snr_db", [10.0, 3.0])
def test_snr_de_cada_golpe(snr_db):
    a = synth_rally_audio(SEEDS[0], snr_db=snr_db)
    bg_power = float(np.mean(a.info["bg"] ** 2))
    assert len(a.info["hit_dry"]) == len(a.hit_t) > 2
    for w in a.info["hit_dry"]:
        snr = 10 * np.log10(power_first_10ms(w, a.sr) / bg_power)
        assert snr == pytest.approx(snr_db, abs=0.1)


def test_llegada_al_microfono(clips):
    for s in SEEDS:
        rally = simulate_rally(s, detections=False)
        hits = [e for e in rally.events if e.kind == "hit"]
        C = np.asarray(rally.cam.C, float)
        expect = [e.t + np.linalg.norm(np.asarray(e.xyz) - C) / SOUND_SPEED + 0.5 for e in hits]
        assert np.max(np.abs(clips[s].hit_t - np.array(expect))) <= 1e-9
        assert clips[s].hit_t[0] > 0.5  # el primer golpe está en t = 0 más preámbulo y propagación


def test_el_golpe_esta_en_la_senal_en_su_llegada(clips):
    a = clips[SEEDS[0]]
    env = np.abs(a.x.astype(float))
    for t in a.hit_t:
        k = round(t * a.sr)
        assert env[k:k + 480].max() > 3 * np.median(env)


def test_senuelos_misma_energia_que_un_golpe(clips):
    for s in SEEDS:
        a = clips[s]
        hit = [10 * np.log10(peak_power_10ms(w, a.sr)) for w in a.info["hit_dry"]]
        assert a.info["decoy_kind"] and {"bounce", "glass"} <= set(a.info["decoy_kind"])
        for w in a.info["decoy_dry"]:
            assert abs(10 * np.log10(peak_power_10ms(w, a.sr)) - np.mean(hit)) <= 1.0


def test_sin_senuelos_no_hay_senuelos():
    a = synth_rally_audio(SEEDS[0], decoys=False)
    assert len(a.decoy_t) == 0 and a.info["decoy_dry"] == []
    assert len(a.hit_t) > 2
