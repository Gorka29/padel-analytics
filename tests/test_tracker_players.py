"""T-002: tracking persistente P1–P4 con escenarios sintéticos y ground truth exacto.

Criterio de la tarea (sin ruido): 0 cambios de identidad, error medio < 5 cm, cambio de lado
detectado con ±1 s. Además se fija la robustez medida con ruido de detector.
"""

import numpy as np
import pytest
from helpers.scenarios import (
    FPS,
    GT_TO_PID,
    final_identity_ok,
    identity_metrics,
    pad,
    partners_cross,
    path,
    rally,
    side_change,
)

from padel.court import NET_Y, CourtCalibration, in_court
from padel.sim import Camera, make_frames
from padel.tracking.players import track_players

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), (CAM.width, CAM.height))
APPEARANCE = {k: np.random.default_rng(42).normal(size=16) + i for i, k in enumerate("ABCD")}


def run(gt, *, seed=0, calib=CALIB, **kw):
    n = len(next(iter(gt.values())))
    frames = make_frames(CAM, np.arange(n) / FPS, gt, rng=np.random.default_rng(seed), **kw)
    return track_players(calib, frames)


SCENARIOS = {
    "rally": rally,
    "partners_cross": partners_cross,
    "side_change": lambda: side_change()[0],
}


# ---------------------------------------------------------------- criterio T-002 (sin ruido)
@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize("with_keypoints", [False, True])
def test_no_identity_switches_and_accurate_without_noise(name, with_keypoints):
    gt = SCENARIOS[name]()
    switches, mean_err = identity_metrics(run(gt, with_keypoints=with_keypoints), gt)
    assert switches == 0
    assert mean_err < 0.05


def test_side_change_detected_for_both_teams_within_one_second():
    gt, t_t1 = side_change()
    y2 = (gt["C"][:, 1] + gt["D"][:, 1]) / 2
    near = (gt["C"][:, 1] < NET_Y) & (gt["D"][:, 1] < NET_Y) & (np.abs(y2 - NET_Y) >= 1.0)
    t_t2 = float(np.argmax(near) / FPS)
    changes = {c.team: c for c in run(gt).side_changes}
    assert set(changes) == {"T1", "T2"}
    assert changes["T1"].new_side == "far" and abs(changes["T1"].t - t_t1) <= 1.0
    assert changes["T2"].new_side == "near" and abs(changes["T2"].t - t_t2) <= 1.0


def test_no_side_change_during_normal_rally():
    assert run(rally()).side_changes == []


def test_one_second_occlusion_keeps_identity():
    gt = rally()
    seen = {k: v.copy() for k, v in gt.items()}
    seen["B"][60:90] = np.nan  # B invisible 1 s
    result = run(seen)
    switches, _ = identity_metrics(result, gt)
    assert switches == 0
    assert np.isnan(result.positions["P2"][60:90]).all()
    assert not np.isnan(result.positions["P2"][95:]).any()  # se recupera tras la oclusión


def test_people_outside_the_court_are_ignored():
    gt = rally()
    outsiders = [(-2.5, 6.0), (12.5, 14.0), (5.0, -3.0), (5.0, 23.5)]  # público / pista vecina
    result = run(gt, extra_people=outsiders)
    assert identity_metrics(result, gt)[0] == 0
    for pos in result.positions.values():
        assert all(in_court(p, margin=1.0) for p in pos if not np.isnan(p).any())


# ---------------------------------------------------------------- robustez (ruido de detector)
@pytest.mark.parametrize("name", SCENARIOS)
def test_robust_to_moderate_detector_noise(name):
    """2 px de ruido y 5 % de detecciones perdidas: 0 cambios de identidad (5 semillas)."""
    gt = SCENARIOS[name]()
    for seed in range(5):
        r = run(gt, seed=seed, player_noise_px=2.0, player_drop_rate=0.05)
        assert identity_metrics(r, gt)[0] == 0


def test_no_permanent_swaps_under_heavy_noise():
    """4 px y 15 % perdidas, sin keypoints: puede haber fotogramas sueltos cruzados, pero ninguna
    identidad queda intercambiada (regresión: velocidad sin límite tras una asignación ruidosa)."""
    gt, _ = side_change()
    for seed in range(10):
        ok = final_identity_ok(run(gt, seed=seed, player_noise_px=4.0, player_drop_rate=0.15), gt)
        assert min(ok.values()) > 0.5, (seed, ok)


def test_velocity_is_bounded_to_human_speed():
    gt, _ = side_change()
    r = run(gt, seed=9, player_noise_px=4.0, player_drop_rate=0.15)
    for pid in GT_TO_PID.values():
        pos = r.positions[pid]
        ok = ~np.isnan(pos).any(axis=1)
        idx = np.flatnonzero(ok)
        jumps = np.linalg.norm(np.diff(pos[idx], axis=0), axis=1) / (np.diff(idx) / FPS)
        assert np.median(jumps) < 8.0


def test_appearance_resolves_partners_meeting_at_the_same_spot():
    """Compañeros que coinciden en el mismo punto y se paran 0,5 s: sólo con geometría el
    intercambio es una moneda al aire (10/20 semillas medido); con apariencia, 0/20."""
    a = path([(2.0, 4.0), ("wait", 1.0), (5.0, 4.0), ("wait", 0.5), (8.0, 4.0), ("wait", 1.0)], 3.0)
    b = path([(8.0, 4.0), ("wait", 1.0), (5.0, 4.0), ("wait", 0.5), (2.0, 4.0), ("wait", 1.0)], 3.0)
    c = path([(3.0, 15.0), ("wait", 6.0)], 1.0)
    d = path([(7.0, 16.0), ("wait", 6.0)], 1.0)
    gt = pad({"A": a, "B": b, "C": c, "D": d})
    for seed in range(20):
        r = run(
            gt,
            seed=seed,
            player_noise_px=2.0,
            player_drop_rate=0.05,
            appearance=APPEARANCE,
            appearance_noise=0.3,
        )
        ok = final_identity_ok(r, gt)
        assert ok["P1"] > 0.5 and ok["P2"] > 0.5, seed
