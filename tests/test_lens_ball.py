"""T-270: pelota con lente (SC2, SC3) y k1 = 0 sin cambios (SC8, parte de pelota). Ground truth con `padel.sim`.

La pelota de `cam_k` sale distorsionada del simulador, pasa por `prepare` y `track_ball` la analiza con la vista sin
distorsión; la referencia es la misma escena con `cam0`/`calib0`.
"""

from __future__ import annotations

import numpy as np
import pytest
from ball_scenarios import FPS, evaluate, shots
from lens_scenarios import SIZE, ball_arrays, calibrations, cameras, frames_with_ball

from padel.sim import player_bbox, simulate_ball
from padel.tracking.ball import track_ball
from padel.tracking.lens_input import prepare
from padel.types import FrameDetections, PlayerDetection

CAM0, CAM_K = cameras()
CALIB0, CALIB_K = calibrations()
SEEDS = range(5)


def _events(shot, calib, via_prepare: bool):
    frames = frames_with_ball(shot.t, shot.uv)
    if via_prepare:
        p = prepare(frames, calib, SIZE)
        t, uv = ball_arrays(p.frames)
        return track_ball(t, uv, p.calib).events
    return track_ball(shot.t, shot.uv, calib).events


# ---------------------------------------------------------------- SC2
def test_sc2_botes_con_lente():
    ref_shots = [shots(1, seed=s, cam=CAM0)[0] for s in SEEDS]
    k_shots = [shots(1, seed=s, cam=CAM_K)[0] for s in SEEDS]
    ev_ref = [_events(sh, CALIB0, True) for sh in ref_shots]
    ev_k = [_events(sh, CALIB_K, True) for sh in k_shots]
    ref, got = evaluate(ref_shots, ev_ref), evaluate(k_shots, ev_k)
    assert got["bounce_recall"] >= ref["bounce_recall"] - 0.05
    assert got["bounce_pos_err_mean"] <= ref["bounce_pos_err_mean"] + 0.03
    print(f"SC2 5 golpes: recall bote {got['bounce_recall']:.3f} (ref {ref['bounce_recall']:.3f}); "
          f"error medio {100 * got['bounce_pos_err_mean']:.2f} cm (ref {100 * ref['bounce_pos_err_mean']:.2f}); "
          f"paredes {got['wall_recall']:.3f} (ref {ref['wall_recall']:.3f}); falsos positivos {got['false_pos']}")


def test_sc2_control_negativo_sin_prepare_no_vale():
    """Control: la misma escena distorsionada analizada como si `k1 = 0` (sin `prepare`) pierde la mayoría de los
    botes; con `prepare` no."""
    k_shots = [shots(1, seed=s, cam=CAM_K)[0] for s in SEEDS]
    got = evaluate(k_shots, [track_ball(sh.t, sh.uv, CALIB0).events for sh in k_shots])
    good = evaluate(k_shots, [_events(sh, CALIB_K, True) for sh in k_shots])
    assert got["bounce_recall"] < 0.5 * good["bounce_recall"]
    print(f"SC2 control: recall {got['bounce_recall']:.3f}, error {100 * got['bounce_pos_err_mean']:.1f} cm, "
          f"falsos positivos {got['false_pos']}")


# ---------------------------------------------------------------- SC3
def _hit_scene(cam, calib, seed: int, via_prepare: bool):
    """Escenario de `test_racket_hit_next_to_player_is_a_hit` (T-003) con ruido `default_rng(seed)`."""
    t1, xyz1, _ = simulate_ball([5, 4, 1.0], [0.5, 9, 4.5], 1.0, fps=FPS)
    k = len(t1)
    p_hit = xyz1[-1]
    t2, xyz2, _ = simulate_ball(p_hit, [-1.0, 12.0, 3.0], 0.8, fps=FPS)
    t = np.r_[t1, t1[-1] + 1 / FPS + t2]
    xyz = np.r_[xyz1, xyz2]
    uv = cam.project(xyz) + np.random.default_rng(seed).normal(0, 1.0, (len(t), 2))
    player_xy = (p_hit[0], p_hit[1] - 0.3)
    people = [[PlayerDetection(player_bbox(cam, player_xy), 0.9)] if k - 5 <= i < k + 5 else []
              for i in range(len(t))]
    frames = frames_with_ball(t, uv, people)
    p = prepare(frames, calib, SIZE) if via_prepare else None
    use_calib, use_frames = (p.calib, p.frames) if p else (calib, frames)
    tt, uu = ball_arrays(use_frames)
    bbs = np.full((len(t), 4), np.nan)
    pos = np.full((len(t), 2), np.nan)
    for i, fd in enumerate(use_frames):
        if fd.players:
            bbs[i] = fd.players[0].bbox
            pos[i] = player_xy
    track = track_ball(tt, uu, use_calib, player_bboxes={"P3": bbs}, player_pos={"P3": pos})
    return t, k, player_xy, track


def _recall(cam, calib, via_prepare: bool = True):
    ok, xys = 0, []
    for s in SEEDS:
        t, k, player_xy, track = _hit_scene(cam, calib, s, via_prepare)
        hits = [e for e in track.events if e.kind == "hit" and e.player == "P3"]
        near = [e for e in hits if abs(e.t - t[k]) * FPS <= 1.5]
        ok += bool(near)
        xys.append((near[0].court_xy, player_xy) if near else None)
    return ok / len(SEEDS), xys


def test_sc3_golpe_junto_al_jugador_con_lente():
    ref, _ = _recall(CAM0, CALIB0)
    got, xys = _recall(CAM_K, CALIB_K)
    assert got >= ref - 0.05
    for pair in xys:
        if pair is not None:
            assert pair[0] == pytest.approx(pair[1])
    print(f"SC3 golpes de P3: {got * 5:.0f}/5 (ref {ref * 5:.0f}/5)")


# ---------------------------------------------------------------- SC8 (pelota)
def test_sc8_k1_cero_pelota_igual_con_y_sin_prepare():
    for s in range(2):
        sh = shots(1, seed=s, cam=CAM0)[0]
        frames = frames_with_ball(sh.t, sh.uv)
        p = prepare(frames, CALIB0, SIZE)
        assert p.calib is CALIB0 and p.frames is frames and p.losses.balls == 0
        assert _events(sh, CALIB0, True) == _events(sh, CALIB0, False)
        t, uv = ball_arrays(p.frames)
        assert np.array_equal(uv, sh.uv, equal_nan=True) and np.array_equal(t, sh.t)


def test_sc8_frames_vacios_no_rompen():
    assert prepare([], CALIB_K, SIZE).frames == []
    fd = FrameDetections(0, 0.0)
    assert prepare([fd], CALIB_K, SIZE).frames[0].ball is None
