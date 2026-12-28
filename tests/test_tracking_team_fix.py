"""T-306: deshacer la mezcla de las dos parejas (`team_fix`). Oráculo: origen de cada detección en `padel.sim`.

Semillas 0–19 (desarrollo); las 20–39 son la reserva de QA y ningún test las usa.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from player_scenarios import (
    LEGIT_KINDS,
    ends_mixed,
    gate_side_change,
    legit_visit,
    max_speed,
    mix_frames,
    origin_frames,
    rivals_lost,
)

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
SEEDS = range(20)
SCENARIOS = {
    "a1": functools.partial(gate_side_change, variant="a1"),
    "a2": functools.partial(gate_side_change, variant="a2"),
    "b": rivals_lost,
}


@functools.cache
def scenario(name: str, seed: int, fps: float = 30.0):
    return SCENARIOS[name](seed, fps=fps)


# ------------------------------------------------------------------------------------------------ generadores


@pytest.mark.parametrize("name", SCENARIOS)
def test_generadores_cumplen_sus_condiciones(name):
    for seed in SEEDS:
        t, truth, observed, meta = scenario(name, seed)
        assert max_speed(truth) <= 8.0
        assert t[-1] - meta["t_last"] >= 21.0
        hidden = {p for p, v in observed.items() if np.isnan(v).any()}
        pairs = [(a, b) for i, a in enumerate(truth) for b in list(truth)[i + 1:]]
        sep = 0.5
        if name == "b":
            assert hidden == set(meta["lost"])
            pairs, sep = [("P1", "P2"), ("P3", "P4")], 1.0
            for p in meta["lost"]:
                gap_s = np.isnan(observed[p][:, 0]).sum() / 30
                assert 3.0 - 1 / 30 <= gap_s <= 5.0 + 1 / 30
        else:
            assert hidden == set(truth) - {meta["seen"]}
            assert (meta["seen"] is None) == (name == "a2")
            for p in hidden:  # «detrás de la valla» = más allá de court_margin
                assert truth[p][np.isnan(observed[p][:, 0]), 0].min() > 11.0
        for a, b in pairs:
            d = np.linalg.norm(observed[a] - observed[b], axis=1)
            assert d[np.isfinite(d)].min() >= sep


def test_generadores_no_dependen_de_fps():
    for name in SCENARIOS:
        _t30, truth30, _, meta30 = scenario(name, 0)
        t15, truth15, _, meta15 = scenario(name, 0, 15.0)
        assert meta15["t_last"] == meta30["t_last"]
        for p in truth30:
            assert np.allclose(truth15[p], truth30[p][::2][: len(t15)], atol=1e-9)


@pytest.mark.parametrize("kind", LEGIT_KINDS)
def test_legit_visit_cumple_sus_condiciones(kind):
    movers, away_s = LEGIT_KINDS[kind]
    for seed in SEEDS:
        _t, truth, observed, _ = legit_visit(seed, kind)
        assert max_speed(truth) <= 8.0
        assert not any(np.isnan(v).any() for v in observed.values())
        for i, a in enumerate(truth):
            for b in list(truth)[i + 1:]:
                assert np.linalg.norm(truth[a] - truth[b], axis=1).min() >= 1.0
        for p in movers:
            away = (truth[p][:, 1] > 10) if truth[p][0, 1] < 10 else (truth[p][:, 1] < 10)
            assert away.sum() / 30 == pytest.approx(away_s, abs=0.1)


# ------------------------------------------------------------------------------------------ SC4: el fallo existe


@pytest.mark.parametrize("name", SCENARIOS)
def test_sc4_sin_team_fix_acaban_mezcladas(name):
    mixed = 0
    for seed in SEEDS:
        t, _, observed, _ = scenario(name, seed)
        frames = mix_frames(CAM, t, observed, seed, 2.0)
        mixed += ends_mixed(t, origin_frames(track_players(CALIB, frames), frames))
    assert mixed >= 5, f"{name}: {mixed}/20"
