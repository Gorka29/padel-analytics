"""T-243: modos de fallo del tracker con apariencia declarados en T-009 (puntos (1)–(13) del ROADMAP).

Un test por punto, con `padel.sim` como verdad. Los escenarios que descartan un punto (la medida ya cumple) quedan
como regresión; los que fallaron sin el arreglo se anotan en `docs/progress/T-243.md` con la cifra de «rojo antes».
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from player_scenarios import (
    FPS,
    MEET_STOP_END,
    add_ankle_noise,
    add_descriptors,
    detections,
    meet_and_stop,
    origin_report,
    partner_lost_near,
)

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTracker


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def _hash(*arrs) -> str:
    m = hashlib.sha256()
    for a in arrs:
        m.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    return m.hexdigest()[:16]


def _run(calib, frames, **kw) -> PlayerTracker:
    kw.setdefault("appearance", True)
    tr = PlayerTracker(calib, **kw)
    for fd in frames:
        tr.update(fd)
    return tr


# ---------------------------------------------------------------------- T-0: la infraestructura no cambia la salida
# Huellas de `meet_and_stop` (t + verdad) y de los descriptores `ruidosos` calculadas con la versión de `main`
# (constantes 15/30/30 y `desc_latent(i)`), semillas 0–4.
GOLDEN = {
    0: ("6a63a8d0ec9ef9a3", "2031ba745e60ee6b"),
    1: ("1cd9f62f304d053f", "9b3c644863265951"),
    2: ("f1d961c46829588c", "da672e96cd4f6769"),
    3: ("2b0c579600861c9f", "7aa9ec1471edde50"),
    4: ("1f9fb473728042b6", "55f89622d0e620b5"),
}


@pytest.mark.parametrize("seed", range(5))
def test_t0_scenario_defaults_are_unchanged(cam, seed):
    """T-0: `meet_and_stop` y `add_descriptors(latents=None)` dan, a 30 fps, la salida de `main`."""
    t, truth = meet_and_stop(seed)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4, latents=None)
    emb = [d.embedding for fd in frames for d in fd.players]
    assert (_hash(t, *[truth[p] for p in sorted(truth)]), _hash(emb)) == GOLDEN[seed]
    assert len(t) == 15 + 30 + 30 + 30 + 15
    t15, truth15 = meet_and_stop(seed, fps=15.0)
    assert len(t15) == round(0.5 * 15) * 2 + 15 + 15 + 15 and t15[1] == pytest.approx(1 / 15)
    assert len(next(iter(truth15.values()))) == len(t15)


# ---------------------------------------------------------------------- (12) F12: descriptor antipodal
def test_f12_antipodal_descriptor_does_not_poison_prototype(cam, calib):
    """F12: un track con `n_emb = 1` y prototipo `p` que recibe una detección aislada con `e = −p` no se
    llena de NaN: `p + (e − p)/2 = 0` y la normalización dividía por 0. No se aprende nada."""
    t, truth = meet_and_stop(0)
    frames = detections(cam, t, truth, shuffle_seed=0, tag_origin=True)
    tr = PlayerTracker(calib, appearance=True)
    tr.update(frames[0])
    assert tr.initialized
    track = tr.tracks["P1"]
    p = np.arange(1.0, 17.0)
    p /= np.linalg.norm(p)
    track.embedding, track.n_emb = p.copy(), 1
    far = {q: np.array([2.0 + 2.0 * i, 3.0 + 4.0 * i]) for i, q in enumerate(tr.tracks)}  # nadie cerca
    dets = [(np.array([5.0, 5.0]), 0.9, -p, (0, 0, 1, 1), True)]
    tr._learn(track, -p, 0, dets, far)
    assert np.isfinite(track.embedding).all()
    assert np.array_equal(track.embedding, p) and track.n_emb == 1
    assert abs(np.linalg.norm(track.embedding) - 1.0) < 1e-12


# ---------------------------------------------------------------------- (9) F9: segundos frente a fotogramas
# Semillas de `meet_and_stop` en las que la geometría sola (`swap_amb_m=0`) da `origin > 0` con 2 px (medido en 0–19).
F9_SEEDS = {15.0: (0, 2, 5, 6), 25.0: (0, 2, 3, 6)}


def _meet_fps(cam, seed, fps, noise=2.0):
    t, truth = meet_and_stop(seed, fps)
    frames = detections(cam, t, truth, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    return t, truth, add_ankle_noise(frames, noise, seed)


@pytest.mark.parametrize("fps", [15.0, 25.0])
def test_f9_correction_works_at_other_frame_rates(cam, calib, fps):
    """F9: T-A3 (sólo corrección de intercambios, `appearance_weight=0`) a 15 y 25 fps. Con el umbral en
    fotogramas (10) a 15 fps caben ≤ 9 de evidencia posterior en 0,5 s y no se decide nunca."""
    for seed in F9_SEEDS[fps]:
        _, truth, frames = _meet_fps(cam, seed, fps)
        geo = _run(calib, frames, appearance_weight=0.0, swap_amb_m=0.0)
        assert origin_report(geo.result(), frames, truth)["origin"] > 0, (fps, seed)  # el escenario ejerce el fallo
        tr = _run(calib, frames, appearance_weight=0.0)
        assert tr.swaps, (fps, seed)
        assert origin_report(tr.result(), frames, truth)["origin"] == 0, (fps, seed)


def test_f9_min_obs_follows_the_measured_period(cam, calib):
    """F9: `swap_min_obs_s` = 1/3 s se convierte con el periodo medido: 5 / 8 / 10 observaciones a 15 / 25 / 30 fps."""
    got = {}
    for fps in (15.0, 25.0, 30.0):
        _, _, frames = _meet_fps(cam, 0, fps)
        tr = _run(calib, frames[:20])
        got[fps] = tr._swap_min_obs(0)
    assert got == {15.0: 5, 25.0: 8, 30.0: 10}
    _, _, frames = _meet_fps(cam, 0, 4.0)  # 4 fps: por debajo del suelo de 2 observaciones
    assert _run(calib, frames[:20])._swap_min_obs(0) == 2


# ---------------------------------------------------------------------- (1)/(10) F1: compañero perdido cerca
F1_SEEDS = range(5)


def _f1_frames(cam, seed, noise=2.0):
    t, truth, obs = partner_lost_near(seed)
    frames = detections(cam, t, obs, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "ruidosos", seed, 4)
    return t, truth, add_ankle_noise(frames, noise, seed)


def _f1_measure(calib, t, truth, frames):
    """(a) s entre la última detección de P2 y el cierre del episodio T1; (b) fotogramas en que el prototipo de
    P1 cambia (aprende) en los últimos 0,5 s de la ausencia (`n_emb` está en su tope 30 y no sirve);
    (c) `origin`."""
    k0, k1 = MEET_STOP_END, MEET_STOP_END + round(4.0 * FPS)
    tr = PlayerTracker(calib, appearance=True)
    closed_t, learned = None, 0
    for k, fd in enumerate(frames):
        before = tr.tracks["P1"].embedding.copy() if tr.initialized else None
        tr.update(fd)
        if k0 <= k < k1 and closed_t is None and "T1" not in tr._episodes:
            closed_t = fd.t
        if k1 - round(0.5 * FPS) <= k < k1 and not np.array_equal(tr.tracks["P1"].embedding, before):
            learned += 1
    rep = origin_report(tr.result(), frames, truth)
    a = (closed_t if closed_t is not None else t[-1] + 1.0) - t[k0 - 1]
    return a, learned, rep


@pytest.mark.parametrize("seed", F1_SEEDS)
def test_f1_lost_partner_closes_episode_and_lets_mate_learn(cam, calib, seed):
    """F1: P2 desaparece 4 s junto a P1 (a < 0,8 m del punto de encuentro). Un track perdido más de
    `max_missing_s` no mantiene el episodio ni bloquea el aprendizaje del compañero que se queda."""
    t, truth, frames = _f1_frames(cam, seed)
    a, learned, rep = _f1_measure(calib, t, truth, frames)
    max_missing_s, swap_post_s = 3.0, 0.5
    assert a <= max_missing_s + swap_post_s + 0.1, a
    assert learned > 0, learned
    assert rep["origin"] == 0 and rep["ambiguous"] == 0, rep
