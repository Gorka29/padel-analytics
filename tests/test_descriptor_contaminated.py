"""T-244: modo `contaminado` de `add_descriptors` (descriptor con vecino cercano y componente común por pareja)."""

from types import SimpleNamespace

import numpy as np
import pytest
from player_scenarios import (
    DESC_CONTAM_ON_S,
    DESC_CONTAM_R_M,
    DESC_CONTAM_W,
    DESC_MODES,
    DESC_TEAM_RHO,
    add_ankle_noise,
    add_descriptors,
    contamination_states,
    desc_latent,
    desc_latents,
    descriptor_accuracy,
    detections,
    meet_and_stop,
    wander,
)
from test_tracking_players import _crossing

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTracker, track_players

CROSS9 = {"depth_gap": 0.5997046901632633, "cross_s": 1.7870871228108085, "occ": 6, "seed": 9}


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def _people_xy(truth, extra=()):
    return list(truth.values()) + [np.tile(e, (len(next(iter(truth.values()))), 1)) for e in extra]


def _scenarios():
    """(nombre, t, truth, observado, extra) de los tres escenarios del test de identidad (SC1)."""
    t, truth, k = _crossing(CROSS9["depth_gap"], CROSS9["cross_s"])
    obs = {p: v.copy() for p, v in truth.items()}
    for back in ("P2", "P4"):
        obs[back][k - CROSS9["occ"] // 2 : k + CROSS9["occ"] // 2] = np.nan
    yield "cross9", t, truth, obs, [], CROSS9["seed"]
    t, truth = meet_and_stop(0)
    yield "meet", t, truth, truth, [], 0
    t = np.arange(120) / 30.0
    truth = wander(t, 3)
    extra = [tuple(truth["P1"][0] + (0.3, 0.0))]  # junto a P1 al empezar
    yield "wander_extra", t, truth, truth, extra, 3


def _frames(cam, t, truth, obs, extra, seed, mode, **kw):
    fr = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True, extra_people=extra or None)
    add_descriptors(fr, mode, seed, 4 + len(extra), **kw)
    return fr


def _embeddings(frames):
    return [[d.embedding for d in fd.players] for fd in frames]


def test_modes_include_contaminado():
    assert "contaminado" in DESC_MODES


def test_c1_identity_with_zero_mix_and_zero_rho_is_ruidosos(cam, calib):
    """(a1) con mix_w=0 y rho=0, `contaminado` == `ruidosos` bit a bit y el tracker da lo mismo."""
    for name, t, truth, obs, extra, seed in _scenarios():
        pxy = _people_xy(truth, extra)
        a = _frames(cam, t, truth, obs, extra, seed, "ruidosos")
        b = _frames(cam, t, truth, obs, extra, seed, "contaminado", people_xy=pxy, mix_w=0.0, rho=0.0)
        assert _embeddings(a) == _embeddings(b), name
        ta = track_players(calib, add_ankle_noise(a, 2.0, seed), appearance=True)
        tb = track_players(calib, add_ankle_noise(b, 2.0, seed), appearance=True)
        for p in ta.positions:
            assert np.array_equal(ta.positions[p], tb.positions[p], equal_nan=True), name
            assert np.array_equal(ta.bboxes[p], tb.bboxes[p], equal_nan=True), name
        assert ta.side_changes == tb.side_changes, name


def test_c1_streaks_use_their_own_generator(cam):
    """Mutación: si las rachas consumieran el generador de ruido (0xA9), el ruido cambiaría. Con vecinos cerca,
    el ruido (a mix_w=0, rho=0) sigue siendo el de `ruidosos` aunque las rachas existan."""
    t, truth = meet_and_stop(0)
    pxy = _people_xy(truth)
    assert any(len(s) for s in contamination_states(_frames_light(t), pxy, 0))  # hay pares cercanos
    a = _frames(cam, t, truth, truth, [], 0, "ruidosos")
    b = _frames(cam, t, truth, truth, [], 0, "contaminado", people_xy=pxy, mix_w=0.0, rho=0.0)
    assert _embeddings(a) == _embeddings(b)


def test_input_validation(cam):
    t, truth = meet_and_stop(0)
    fr = detections(cam, t, truth, tag_origin=True, ankles=False)
    with pytest.raises(ValueError):
        add_descriptors(fr, "contaminado", 0, 4)
    with pytest.raises(ValueError):
        add_descriptors(fr, "contaminado", 0, 4, people_xy=_people_xy(truth)[:3])
    with pytest.raises(ValueError):
        add_descriptors(fr, "contaminado", 0, 4, people_xy=[p[:-1] for p in _people_xy(truth)])
    add_descriptors(fr, "ruidosos", 0, 4, people_xy=None)  # los demás modos lo ignoran


def _near(truth, i, j):
    return np.linalg.norm(truth[i] - truth[j], axis=1) < DESC_CONTAM_R_M


def test_c2_locality(cam):
    """Sin vecino a < 0,7 m el embedding es el de `ruidosos`; con vecino alguno difiere."""
    t = np.arange(120) / 30.0
    truth = wander(t, 3)
    extra = [tuple(truth["P1"][0] + (0.3, 0.0))]
    pxy = _people_xy(truth, extra)
    a = _frames(cam, t, truth, truth, extra, 3, "ruidosos")
    b = _frames(cam, t, truth, truth, extra, 3, "contaminado", people_xy=pxy, rho=0.0, mix_w=DESC_CONTAM_W)
    n_near = n_diff_near = n_diff_far = 0
    for k, (fa, fb) in enumerate(zip(a, b, strict=True)):
        for da, db in zip(fa.players, fb.players, strict=True):
            assert da.track_id == db.track_id
            others = [np.linalg.norm(p[k] - pxy[da.track_id][k]) for n, p in enumerate(pxy) if n != da.track_id]
            near = min(others) < DESC_CONTAM_R_M
            same = da.embedding == db.embedding
            n_near += near
            n_diff_near += near and not same
            n_diff_far += (not near) and not same
    assert n_near > 0 and n_diff_near >= 1 and n_diff_far == 0


def _pair_runs(states, pair, near):
    on = [(pair in s) for s in states]
    runs, cur = [], 0
    for k, v in enumerate(on):
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return on, runs


def _frames_light(t):
    return [SimpleNamespace(t=float(x)) for x in t]


def test_c3_streaks_not_independent():
    """Rachas de varios fotogramas seguidos: fracción en [0,5; 0,95], duración media >= 0,15 s y
    P(c | c anterior) >= P(c) + 0,1 (en meet_and_stop(0), pares de compañeros)."""
    t, truth = meet_and_stop(0)
    states = contamination_states(_frames_light(t), _people_xy(truth), 0)
    cont = prev_c = c_c = n_near = 0
    runs_all = []
    for pair in ((0, 1), (2, 3)):
        near = _near(truth, f"P{pair[0] + 1}", f"P{pair[1] + 1}")
        assert near.sum() >= 30
        on, runs = _pair_runs(states, pair, near)
        runs_all += runs
        assert not any(o and not n for o, n in zip(on, near, strict=True))  # sólo encendida si está cerca
        for k in range(len(on)):
            if near[k]:
                n_near += 1
                cont += on[k]
                if k > 0 and near[k - 1] and on[k - 1]:
                    prev_c += 1
                    c_c += on[k]
    frac = cont / n_near
    assert 0.5 <= frac <= 0.95, frac
    assert np.mean(runs_all) / 30.0 >= 0.15, runs_all
    assert c_c / prev_c >= frac + 0.1, (c_c / prev_c, frac)


def test_c4_pair_correlation():
    def cos(l, i, j):
        return float(l[i] @ l[j] / np.linalg.norm(l[i]) / np.linalg.norm(l[j]))

    base, lat = desc_latents(6, 0.0), desc_latents(6, DESC_TEAM_RHO)
    for i, j in ((0, 1), (2, 3)):
        assert cos(lat, i, j) >= 0.4
        assert cos(lat, i, j) > cos(base, i, j)
    for i in (4, 5):  # público: sin componente
        assert np.array_equal(lat[i], base[i])
        assert np.array_equal(lat[i], desc_latent(i))
    for i in range(4):  # rho = 0 -> exactamente el latente fijo de T-009
        assert np.array_equal(base[i], desc_latent(i))


def test_c5_streaks_are_in_seconds():
    """El mismo recorrido a 15 y 30 fps da duraciones medias de racha (s) parecidas (±50 %)."""
    mean_s = {}
    for fps, step in ((30, 1), (15, 2)):
        runs = []
        for seed in range(5):
            t, truth = meet_and_stop(seed)
            t, truth = t[::step], {p: v[::step] for p, v in truth.items()}
            states = contamination_states(_frames_light(t), _people_xy(truth), seed)
            for pair in ((0, 1), (2, 3)):
                runs += _pair_runs(states, pair, None)[1]
        mean_s[fps] = np.mean(runs) / fps
    assert mean_s[30] >= 0.15 and mean_s[15] >= 0.15, mean_s
    assert abs(mean_s[15] / mean_s[30] - 1) <= 0.5, mean_s
    assert 0.5 * DESC_CONTAM_ON_S <= mean_s[30] <= 1.5 * DESC_CONTAM_ON_S, mean_s


def _accuracy(cam, mix_w):
    tot = {"near_ok": 0, "near_n": 0, "rest_ok": 0, "rest_n": 0}
    for seed in range(5):
        t, truth = meet_and_stop(seed)
        pxy = _people_xy(truth)
        fr = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True, ankles=False)
        add_descriptors(fr, "contaminado", seed, 4, people_xy=pxy, mix_w=mix_w)
        for k, v in descriptor_accuracy(fr, pxy, 4, DESC_TEAM_RHO).items():
            tot[k] += v
    return tot["rest_ok"] / tot["rest_n"] - tot["near_ok"] / tot["near_n"]


def test_c6_contamination_lowers_accuracy_near_neighbors(cam):
    assert _accuracy(cam, DESC_CONTAM_W) >= 0.10
    assert _accuracy(cam, 0.0) < 0.10  # control: sin mezcla no hay caída


def test_c7_appearance_stays_off_by_default(cam, calib):
    t, truth = meet_and_stop(0)
    pxy = _people_xy(truth)
    fr = detections(cam, t, truth, shuffle_seed=0, tag_origin=True)
    add_descriptors(fr, "contaminado", 0, 4, people_xy=pxy)
    fr = add_ankle_noise(fr, 2.0, 0)
    with_desc = track_players(calib, fr)
    for fd in fr:
        for d in fd.players:
            d.embedding = None
    plain = track_players(calib, fr)
    for p in with_desc.positions:
        assert np.array_equal(with_desc.positions[p], plain.positions[p], equal_nan=True)
        assert np.array_equal(with_desc.bboxes[p], plain.bboxes[p], equal_nan=True)
    assert with_desc.side_changes == plain.side_changes
    assert PlayerTracker(calib).appearance is False
