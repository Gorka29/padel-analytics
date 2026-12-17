"""T-270: B-02 con distorsión (SC5) y k1 = 0 bit a bit (SC8, parte de B-02). Ground truth con `padel.sim`.

La escena distorsionada (cámara TV de `pt100_synth` con `k1 = -0,45`) es la equivalente de la de `k1 = 0`: misma
verdad de pista y mismas variables aleatorias de `simdet`; sólo cambia dónde dibuja la lente cajas y keypoints.
"""

from __future__ import annotations

import numpy as np
import pytest
from lens_scenarios import K1, write_clip_lens
from player_scenarios import times, wander

from padel.bench import b02, pt100, simdet
from padel.tracking.players import PlayerTracker
from padel.types import PLAYER_IDS, FrameDetections, PlayerDetection

DURATION = 15.0  # s del clip del gate (SC13: el diseño lo baja de 20 a 15 s si los tests nuevos suman > 20 s)
SEED = 1


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    players = wander(times(DURATION), seed=SEED)
    out = {}
    for k1 in (0.0, K1):
        d = tmp_path_factory.mktemp(f"lens_b02_{abs(k1)}")
        out[k1] = write_clip_lens(d, players, k1)
    return out


def _score(clip, ident, level):
    header, frames = simdet.simulate(clip, ident, level)
    assert header.image_size == clip.image_size
    pred = b02.track_ours(clip, frames, 20.0)
    excl = np.zeros(clip.hi - clip.lo + 1, bool)
    sc = b02.score_prediction(clip, ident, pred, 20.0, excl, 10)
    return sc["metrics"]["track_IDF1"]["value"], sc["metrics"]["track_IDSW"]["value"], pred


# ---------------------------------------------------------------- SC5
@pytest.mark.parametrize("level", ["cero", "medio"])
def test_sc5_b02_con_lente_igual_que_sin_ella(clips, level):
    (c0, i0), (ck, ik) = clips[0.0], clips[K1]
    idf1_0, idsw_0, pred0 = _score(c0, i0, level)
    idf1_k, idsw_k, predk = _score(ck, ik, level)
    assert abs(idf1_k - idf1_0) <= 0.01
    assert "lens_input" not in pred0.diag
    assert predk.diag["lens_input"]["k1"] == K1
    assert set(predk.diag["lens_input"]["losses"]) == {"balls", "keypoints", "players"}
    print(f"SC5 {level}: IDF1 ref {idf1_0:.4f} / k1 {idf1_k:.4f}; IDSW {idsw_0} / {idsw_k}; "
          f"pérdidas {predk.diag['lens_input']['losses']}")
    if level == "cero":
        assert idf1_0 == pytest.approx(1.0) and idf1_k == pytest.approx(1.0)


def test_sc5_track_external_tambien_pasa_por_prepare(clips):
    ck, ik = clips[K1]
    _, frames = simdet.simulate(ck, ik, "cero")
    ext = [FrameDetections(fd.frame, fd.t, [PlayerDetection(d.bbox, d.conf, d.keypoints, None, j)
                                            for j, d in enumerate(fd.players)], None) for fd in frames]
    pred = b02.track_external(ck, ext, 20.0)
    assert pred.diag["lens_input"]["k1"] == K1 and pred.diag["ground_position_none"] == 0


# ---------------------------------------------------------------- SC8 (B-02)
def test_sc8_b02_k1_cero_bit_a_bit(clips):
    clip, ident = clips[0.0]
    assert clip.k1 == 0.0
    _, frames = simdet.simulate(clip, ident, "medio")
    pred = b02.track_ours(clip, frames, 20.0)
    tracker = PlayerTracker(pt100.calibration(clip, 20.0))
    for fd in frames:
        tracker.update(fd)
    final = tracker.result()
    for k, frame in enumerate(final.frames):
        got = [(i, final.positions[pid][k]) for i, pid in enumerate(PLAYER_IDS)
               if not np.isnan(final.positions[pid][k]).any()]
        assert np.array_equal(pred.ids[int(frame)], np.array([i for i, _ in got], int))
        assert np.array_equal(pred.xy[int(frame)], np.array([p for _, p in got], float).reshape(-1, 2))
    assert set(pred.diag) == {"camera_recovered", "warnings", "detections", "ground_position_none",
                              "provisional_frames_changed", "tracker_config", "swaps", "side_changes"}
