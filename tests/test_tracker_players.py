"""T-002: tracking persistente P1–P4 con escenarios sintéticos y ground truth exacto.

Criterio de la tarea (sin ruido): 0 cambios de identidad, error medio < 5 cm, cambio de lado
detectado con ±1 s. Además se fija la robustez MEDIDA con ruido de detector (2026-11-29).
"""

import numpy as np
import pytest
from helpers.scenarios import (
    FPS,
    crossing_time,
    final_identity_ok,
    identity_metrics,
    pad,
    partners_cross,
    path,
    rally,
    side_change,
)

from padel.court import CourtCalibration, in_court
from padel.sim import Camera, make_frames
from padel.tracking.players import PlayerTracker, track_players

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), (CAM.width, CAM.height))
_APP_RNG = np.random.default_rng(42)
APPEARANCE = {k: _APP_RNG.normal(size=16) for k in "ABCD"}  # 4 apariencias independientes


def frames_for(gt, *, seed=0, **kw):
    n = len(next(iter(gt.values())))
    return make_frames(CAM, np.arange(n) / FPS, gt, rng=np.random.default_rng(seed), **kw)


def run(gt, *, seed=0, tracker_kw=None, **kw):
    return track_players(CALIB, frames_for(gt, seed=seed, **kw), **(tracker_kw or {}))


SCENARIOS = {
    "rally": rally,
    "partners_cross": partners_cross,
    "side_change": lambda: side_change()[0],
}


def sprint_and_stop_next_to_partner(speed=7.0, occlusion_s=2.0):
    """A esprinta hacia su compañero, se para a 1,1 m de él y queda oculto justo al parar."""
    a = path([(1.0, 4.0), ("wait", 0.5), (6.4, 4.0), ("wait", 3.0)], speed)
    b = path([(7.5, 4.5), ("wait", 0.5 + 5.4 / speed + 3.0)], 1.0)
    c = path([(3.0, 15.0), ("wait", 5.0)], 1.0)
    d = path([(7.0, 16.0), ("wait", 5.0)], 1.0)
    gt = pad({"A": a, "B": b, "C": c, "D": d})
    stop = int((0.5 + 5.4 / speed) * FPS)
    seen = {k: v.copy() for k, v in gt.items()}
    seen["A"][stop : stop + int(occlusion_s * FPS)] = np.nan
    return gt, seen


# ---------------------------------------------------------------- criterio T-002 (sin ruido)
@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize("with_keypoints", [False, True])
def test_no_identity_switches_and_accurate_without_noise(name, with_keypoints):
    gt = SCENARIOS[name]()
    switches, mean_err, coverage = identity_metrics(run(gt, with_keypoints=with_keypoints), gt)
    assert switches == 0
    assert mean_err < 0.05
    assert coverage == 1.0


def test_side_change_detected_within_one_second_of_physical_crossing():
    """Referencia física independiente del tracker: el último jugador de cada pareja cruza la red."""
    gt, _ = side_change()
    t1 = crossing_time(gt, ("A", "B"), to_far=True)
    t2 = crossing_time(gt, ("C", "D"), to_far=False)
    changes = {c.team: c for c in run(gt).side_changes}
    assert set(changes) == {"T1", "T2"}
    assert changes["T1"].new_side == "far" and abs(changes["T1"].t - t1) <= 1.0
    assert changes["T2"].new_side == "near" and abs(changes["T2"].t - t2) <= 1.0


def test_no_side_change_during_normal_rally():
    assert run(rally()).side_changes == []


def test_one_second_occlusion_while_crossing_partner():
    """A desaparece 1 s justo cuando se cruza con su compañero (el caso que arriesga la identidad)."""
    gt = partners_cross()
    seen = {k: v.copy() for k, v in gt.items()}
    seen["A"][30:60] = np.nan  # A y B se cruzan hacia el fotograma 45
    result = run(seen)
    switches, _, coverage = identity_metrics(result, seen)
    assert switches == 0 and coverage == 1.0
    assert np.isnan(result.positions["P1"][30:60]).all()


def test_people_outside_the_court_are_ignored():
    gt = rally()
    outsiders = [(-2.5, 6.0), (12.5, 14.0), (5.0, -3.0), (5.0, 23.5)]  # público / pista vecina
    result = run(gt, extra_people=outsiders)
    switches, _, coverage = identity_metrics(result, gt)
    assert switches == 0 and coverage == 1.0
    for pos in result.positions.values():
        assert all(in_court(p, margin=1.0) for p in pos if not np.isnan(p).any())


# ---------------------------------------------------------------- robustez (ruido de detector)
@pytest.mark.parametrize("name", SCENARIOS)
def test_robust_to_moderate_detector_noise(name):
    """2 px y 5 % de detecciones perdidas: 0 cambios, cobertura ≥ 90 % y error < 0,15 m."""
    gt = SCENARIOS[name]()
    for seed in range(5):
        switches, err, coverage = identity_metrics(
            run(gt, seed=seed, player_noise_px=2.0, player_drop_rate=0.05), gt
        )
        assert switches == 0 and coverage >= 0.90 and err < 0.15, seed


def test_heavy_noise_permanent_swap_rate():
    """4 px y 15 % perdidas, sin keypoints. Medido: ≤ 1 intercambio permanente cada 50 semillas;
    se exige ≥ 28/30 semillas sin intercambio permanente."""
    gt, _ = side_change()
    ok_seeds = sum(
        min(
            final_identity_ok(
                run(gt, seed=s, player_noise_px=4.0, player_drop_rate=0.15), gt
            ).values()
        )
        > 0.5
        for s in range(30)
    )
    assert ok_seeds >= 28


def test_track_velocity_never_exceeds_human_speed():
    """Regresión del fallo real hallado en T-002 (velocidad de 19,6 m/s tras una asignación
    ruidosa): se inspecciona la velocidad INTERNA de cada track en cada fotograma."""
    gt, _ = side_change()
    tracker = PlayerTracker(CALIB)
    max_seen = 0.0
    for fd in frames_for(gt, seed=9, player_noise_px=4.0, player_drop_rate=0.15):
        tracker.update(fd)
        max_seen = max([max_seen] + [float(np.linalg.norm(t.vel)) for t in tracker.tracks.values()])
    assert 0 < max_seen <= tracker.max_speed + 1e-9


@pytest.mark.parametrize("speed", [5.0, 7.0])
def test_damped_coasting_keeps_identity_after_sprint_and_stop(speed):
    """Con extrapolación a velocidad constante (τ = ∞, comportamiento antiguo) este escenario
    intercambia identidades en hasta 10/20 semillas; con τ = 0,2 s en 0/20 (medido)."""
    gt, seen = sprint_and_stop_next_to_partner(speed)
    bad_damped = bad_constant = 0
    for seed in range(20):
        frames = frames_for(seen, seed=seed, player_noise_px=2.0, player_drop_rate=0.05)
        bad_damped += min(final_identity_ok(track_players(CALIB, frames), gt).values()) < 0.5
        legacy = track_players(CALIB, frames, coast_tau_s=float("inf"))
        bad_constant += min(final_identity_ok(legacy, gt).values()) < 0.5
    assert bad_damped == 0
    assert bad_constant >= 3  # control: el escenario es realmente difícil


def test_sprint_continuing_through_occlusion_is_not_lost():
    """La amortiguación no debe perder a quien SIGUE corriendo mientras no se le ve."""
    a = path([(1.0, 3.0), ("wait", 0.5), (9.0, 3.0), ("wait", 1.0)], 7.0)
    b = path([(5.0, 7.0), ("wait", 4.0)], 1.0)
    c = path([(3.0, 15.0), ("wait", 4.0)], 1.0)
    d = path([(7.0, 16.0), ("wait", 4.0)], 1.0)
    gt = pad({"A": a, "B": b, "C": c, "D": d})
    seen = {k: v.copy() for k, v in gt.items()}
    seen["A"][27:57] = np.nan
    for seed in range(10):
        switches, err, coverage = identity_metrics(
            run(seen, seed=seed, player_noise_px=2.0, player_drop_rate=0.05), seen
        )
        # cobertura ≥ 0,85: incluye el 5 % de detecciones eliminadas por el simulador
        assert switches == 0 and coverage >= 0.85 and err < 0.15, seed


def test_appearance_resolves_partners_meeting_at_the_same_spot():
    """Compañeros que coinciden en el mismo punto y se paran 0,5 s: sólo con geometría el
    resultado es una moneda al aire; con apariencia, 0 intercambios."""
    a = path([(2.0, 4.0), ("wait", 1.0), (5.0, 4.0), ("wait", 0.5), (8.0, 4.0), ("wait", 1.0)], 3.0)
    b = path([(8.0, 4.0), ("wait", 1.0), (5.0, 4.0), ("wait", 0.5), (2.0, 4.0), ("wait", 1.0)], 3.0)
    c = path([(3.0, 15.0), ("wait", 6.0)], 1.0)
    d = path([(7.0, 16.0), ("wait", 6.0)], 1.0)
    gt = pad({"A": a, "B": b, "C": c, "D": d})
    with_app = without_app = 0
    for seed in range(20):
        kw = {"seed": seed, "player_noise_px": 2.0, "player_drop_rate": 0.05}
        r = run(gt, appearance=APPEARANCE, appearance_noise=0.3, **kw)
        with_app += min(final_identity_ok(r, gt).values()) < 0.5
        without_app += min(final_identity_ok(run(gt, **kw), gt).values()) < 0.5
    assert with_app == 0
    assert without_app >= 3  # control: sin apariencia el caso es ambiguo
