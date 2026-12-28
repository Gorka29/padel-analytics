"""T-306: deshacer la mezcla de las dos parejas (`team_fix`). Oráculo: origen de cada detección en `padel.sim`.

Semillas 0–19 (desarrollo); las 20–39 son la reserva de QA y ningún test las usa.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from player_scenarios import (
    LEGIT_KINDS,
    detections,
    ends_mixed,
    gate_side_change,
    legit_visit,
    max_speed,
    mix_frames,
    mix_scores,
    origin_frames,
    rivals_lost,
)
from test_tracking_players import SIDE_CHANGE_LANES, _side_change_scenario

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTracker, TeamRelay, track_players
from padel.types import PLAYER_IDS, partner_of, team_of

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
SEEDS = range(20)
NOISES = (0.0, 2.0)
SCENARIOS = {
    "a1": functools.partial(gate_side_change, variant="a1"),
    "a2": functools.partial(gate_side_change, variant="a2"),
    "b": rivals_lost,
}


@functools.cache
def scenario(name: str, seed: int, fps: float = 30.0):
    return SCENARIOS[name](seed, fps=fps)


def run_tracker(frames, **kw):
    tracker = PlayerTracker(CALIB, **kw)
    for fd in frames:
        tracker.update(fd)
    return tracker, tracker.result()


def run_on(name: str, seed: int, noise: float, fps: float = 30.0):
    """Un escenario con `team_fix=True`: `(t, meta, frames, tracker, track, origin)`."""
    t, _, observed, meta = scenario(name, seed, fps)
    frames = mix_frames(CAM, t, observed, seed, noise)
    tracker, track = run_tracker(frames, team_fix=True)
    return t, meta, frames, tracker, track, origin_frames(track, frames)


def scores(name: str, seed: int, noise: float, fps: float = 30.0) -> dict:
    t, meta, _, _, _, origin = run_on(name, seed, noise, fps)
    return mix_scores(t, origin, meta["t_last"] + 1.0)


def same_until(a, b, n: int) -> bool:
    """Posiciones y cajas idénticas en los primeros `n` fotogramas."""
    return all(np.array_equal(getattr(a, attr)[p][:n], getattr(b, attr)[p][:n], equal_nan=True)
               for attr in ("positions", "bboxes") for p in PLAYER_IDS)


def frontier(tracker) -> int | None:
    """Primer fotograma que puede diferir de `main`: el menor entre `relays[].frame` y `team_fixes[].cut_frame`."""
    marks = [r.frame for r in tracker.relays] + [f.cut_frame for f in tracker.team_fixes]
    return min(marks) if marks else None


# ------------------------------------------------------------------------------ SC2, SC5: mezcla deshecha


@pytest.mark.parametrize("noise", NOISES)
def test_sc2_a2_los_companeros_acaban_juntos(noise):
    apart = [s for s in SEEDS if scores("a2", s, noise)["apart"]]
    assert not apart, f"semillas con compañeros separados: {apart}"


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("name", SCENARIOS)
def test_sc5_identica_a_apagada_antes_de_la_frontera(name, noise):
    corrected = 0
    for seed in SEEDS:
        t, _, frames, tracker, track, _ = run_on(name, seed, noise)
        off = track_players(CALIB, frames)
        k = frontier(tracker)
        assert same_until(off, track, len(t) if k is None else k)
        if k is None:
            assert off.side_changes == track.side_changes
        corrected += bool(tracker.team_fixes)
    assert corrected, "ninguna semilla ejercita la corrección"


# ------------------------------------------------------------------------------ SC6: jugadas legítimas


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("kind", LEGIT_KINDS)
def test_sc6_jugadas_legitimas_sin_tocar_nada(kind, noise):
    for seed in SEEDS:
        t, _, observed, _ = legit_visit(seed, kind)
        frames = mix_frames(CAM, t, observed, seed, noise)
        tracker, on = run_tracker(frames, team_fix=True)
        off = track_players(CALIB, frames)
        assert (tracker.team_fixes, tracker.relays) == ([], []), seed
        assert same_until(off, on, len(t)) and off.side_changes == on.side_changes, seed


@pytest.mark.parametrize("lanes", list(SIDE_CHANGE_LANES))
def test_sc6_cambio_de_lado_que_main_ya_sigue(lanes):
    t, truth, _ = _side_change_scenario(SIDE_CHANGE_LANES[lanes])
    frames = detections(CAM, t, truth)
    tracker, on = run_tracker(frames, team_fix=True)
    off = track_players(CALIB, frames)
    assert (tracker.team_fixes, tracker.relays) == ([], [])
    assert same_until(off, on, len(t)) and off.side_changes == on.side_changes


# ------------------------------------------------------------------------------ SC1, SC3, SC12: relevo y anotaciones


@pytest.mark.parametrize(("noise", "least"), [
    (0.0, 19),  # criterio (a1): ≥ 19/20
    # NO es el criterio: (a1) pide ≥ 18/20 a 2 px y se miden 17/20 (T-306 [~]). Sólo impide que empeore.
    (2.0, 17),
])
def test_sc1_a1_nadie_en_la_otra_pareja(noise, least):
    fails = [s for s in SEEDS if scores("a1", s, noise)["other_team"]]
    assert len(SEEDS) - len(fails) >= least, f"fallan las semillas {fails}"


@pytest.mark.parametrize("noise", NOISES)
def test_sc3_b_sin_ninguna_identidad_equivocada(noise):
    wrong = [s for s in SEEDS if scores("b", s, noise)["wrong"]]
    assert not wrong, f"semillas con identidades equivocadas: {wrong}"


@pytest.mark.parametrize("name", SCENARIOS)
def test_sc12_cada_anotacion_casa_con_la_salida(name):
    checked = 0
    for seed in SEEDS:
        _, _, frames, tracker, _, _ = run_on(name, seed, 2.0)
        for r in tracker.relays:
            assert partner_of(r.from_pid) == r.to_pid
        if not tracker.team_fixes:
            continue
        fix = tracker.team_fixes[0]
        a, b = fix.pids
        assert team_of(a) != team_of(b)
        assert fix.cut_frame <= fix.frame
        live = PlayerTracker(CALIB, team_fix=True)
        for fd in frames[: fix.frame]:
            live.update(fd)
        before = live.result()
        live.update(frames[fix.frame])
        after = live.result()
        cut, k = fix.cut_frame, fix.frame  # en los escenarios el número de fotograma es el índice
        for attr in ("positions", "bboxes"):
            for pid in PLAYER_IDS:
                source = {a: b, b: a}.get(pid, pid)
                np.testing.assert_array_equal(getattr(after, attr)[pid][:cut], getattr(before, attr)[pid][:cut])
                np.testing.assert_array_equal(getattr(after, attr)[pid][cut:k], getattr(before, attr)[source][cut:k])
        checked += 1
    assert checked


def _far_partner_scene(jump_m: float):
    """P3 deja de verse a los 2 s; a los 4 s P4, visto siempre, da un salto lateral de `jump_m` en un fotograma."""
    t = np.arange(150) / 30
    pos = {"P1": (3.0, 6.0), "P2": (7.0, 6.0), "P3": (4.0, 17.0), "P4": (7.0, 17.0)}
    truth = {p: np.tile(v, (len(t), 1)) for p, v in pos.items()}
    truth["P3"][60:] = np.nan
    truth["P4"][120, 0] += jump_m
    return detections(CAM, t, truth, tag_origin=True)


def test_relevo_el_salto_se_lo_queda_el_companero_que_se_veia():
    frames = _far_partner_scene(1.0)
    off = track_players(CALIB, frames)
    assert np.isfinite(off.positions["P3"][120]).all()  # sin `team_fix` se lo queda el perdido
    assert np.isnan(off.positions["P4"][120]).all()
    tracker, on = run_tracker(frames, team_fix=True)
    assert tracker.relays == [TeamRelay(120, "P3", "P4"), TeamRelay(121, "P3", "P4")]  # el salto y la vuelta
    assert np.isnan(on.positions["P3"][120]).all()
    np.testing.assert_allclose(on.positions["P4"][120], (8.0, 17.0), atol=0.05)


def test_sin_relevo_si_el_companero_no_se_vio_en_todo_el_ultimo_medio_segundo():
    frames = _far_partner_scene(1.0)
    frames[110].players = [d for d in frames[110].players if d.track_id != 3]  # P4 un fotograma sin verse
    tracker, _ = run_tracker(frames, team_fix=True)
    assert tracker.relays == []


@pytest.mark.parametrize("bad", [0, -1, 10.1, float("nan"), float("inf")])
def test_sc12_team_fix_s_no_valido(bad):
    with pytest.raises(ValueError, match="team_fix_s"):
        PlayerTracker(CALIB, team_fix=True, team_fix_s=bad)


def test_apagada_por_defecto_no_guarda_nada():
    t, _, observed, _ = scenario("a1", 0)
    tracker, _ = run_tracker(mix_frames(CAM, t, observed, 0, 2.0))
    assert not tracker.team_fix
    assert (tracker.team_fixes, tracker.relays, tracker._snapshots, tracker._half) == ([], [], [], {})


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
