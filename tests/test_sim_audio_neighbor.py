"""T-037 SC3-SC5: alineación audio/trayectoria del escenario, huella de `synth_rally_audio` y señuelo de pista vecina."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest
from fusion_scenarios import fingerprint
from scipy import stats

from padel.sim import simulate_rally
from padel.sim_audio import PREAMBLE_S, SOUND_SPEED, power_first_10ms, synth_rally_audio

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


@pytest.mark.parametrize("seed", (0, 7))
def test_sc4_neighbor_false_explicito_es_igual_bit_a_bit(seed):
    d = synth_rally_audio(seed, sr=8000)
    e = synth_rally_audio(seed, sr=8000, neighbor=False)
    assert np.array_equal(d.x, e.x)
    assert np.array_equal(d.hit_t, e.hit_t)
    assert np.array_equal(d.decoy_t, e.decoy_t)
    assert d.info["decoy_kind"] == e.info["decoy_kind"]
    assert "neighbor_t" not in e.info


@functools.cache
def _pair(seed):
    return synth_rally_audio(seed, sr=8000, neighbor=False), synth_rally_audio(seed, sr=8000, neighbor=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_sc5_el_vecino_no_toca_golpes_ni_otros_senuelos(seed):
    off, on = _pair(seed)
    assert np.array_equal(off.hit_t, on.hit_t)
    for w0, w1 in zip(off.info["hit_dry"], on.info["hit_dry"], strict=True):
        assert np.array_equal(w0, w1)
    keep = [i for i, k in enumerate(on.info["decoy_kind"]) if k != "neighbor"]
    assert [on.info["decoy_kind"][i] for i in keep] == off.info["decoy_kind"]
    assert np.array_equal(on.decoy_t[keep], off.decoy_t)
    for i, w in zip(keep, off.info["decoy_dry"], strict=True):
        assert np.array_equal(on.info["decoy_dry"][i], w)


@pytest.mark.parametrize("seed", SEEDS)
def test_sc5_el_vecino_llega_6_db_mas_debil_y_fuera_de_la_pista(seed):
    _, on = _pair(seed)
    r = simulate_rally(seed, detections=False)
    c = np.asarray(r.cam.C, float)
    idx = [i for i, k in enumerate(on.info["decoy_kind"]) if k == "neighbor"]
    nt, nxyz = on.info["neighbor_t"], on.info["neighbor_xyz"]
    assert len(idx) == len(nt) == len(nxyz)
    assert np.all(np.diff(nt) >= 0)
    arrivals = np.sort(nt + np.linalg.norm(nxyz - c, axis=1) / SOUND_SPEED + PREAMBLE_S)
    assert np.allclose(on.decoy_t[idx], arrivals, atol=1e-9, rtol=0)
    assert np.all((nxyz[:, 0] < -2) | (nxyz[:, 0] > 12))
    assert np.all((nxyz[:, 1] >= 0) & (nxyz[:, 1] <= 20))
    assert np.all(nxyz[:, 2] == 1.0)
    for i in idx:
        db = 10 * np.log10(power_first_10ms(on.info["decoy_dry"][i], on.sr))
        assert db == pytest.approx(-6.0, abs=0.01)


def test_sc5_tasa_de_poisson_de_0_5_por_segundo():
    total_t, total_k = 0.0, 0
    for s in SEEDS:
        _, on = _pair(s)
        r = simulate_rally(s, detections=False)
        c = np.asarray(r.cam.C, float)
        last = max(e.t + np.linalg.norm(np.asarray(e.xyz, float) - c) / SOUND_SPEED + PREAMBLE_S
                   for e in r.events if e.kind in ("hit", "bounce", "wall"))
        total_t += last - PREAMBLE_S
        total_k += len(on.info["neighbor_t"])
    lo, hi = stats.poisson.interval(0.999, 0.5 * total_t)
    assert lo <= total_k <= hi

