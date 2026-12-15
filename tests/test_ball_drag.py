"""T-027: arrastre del aire en el modelo de arcos de `ball_events` y segunda cámara (ADR-028).

Gate reducido de la medida completa (`scripts/experiments/ball_events_drag_eval.py`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from ball_hashes import ball_events_hash
from ball_scenarios import evaluate, shots
from test_ball_events import _n_workers, _random_chains

from padel.court import BALL_DRAG_K, CourtCalibration, G
from padel.sim import Camera
from padel.tracking._chain_kernel import fit_chain_drag_kernel, fit_chain_kernel
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import (
    FREE,
    Contact,
    EventParams,
    _encode_contacts,
    _fit_chain_drag_numpy,
    chain_residuals,
    fit_chain,
)

# SC8: huellas de los eventos de `track_ball` (EventParams por defecto) sobre `shots(5, seed=1)`, calculadas en
# `origin/main` ANTES de tocar `ball_events.py`.
_SC8_TRACK = (
    "876a581d028edc5c450e4446fc1ec8c1065227fe9ceafd016d04d9d41d37cc40",
    "87b53660c9ee8636c272abf56bbc041e8eff67100a81ba74f0085ac84d0525ae",
    "5d2a82f365d3a1bf81d03a0412b362ce65ca9a104cd368eab383dcc4924a3f2f",
    "ac75b70753224dfbdc81f3559191695f9a63f00c3e010cae016750c0392c146c",
    "76ccacfc2084bd0e14b7daf9fb125f8c36d9c91d758f56bc7d7a9df473dd2944",
)


@pytest.fixture(scope="module")
def cam():
    return Camera.default()


@pytest.fixture(scope="module")
def calib(cam):
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720))


def test_sc8_track_ball_default_params_is_bit_identical_to_main(calib):
    """T-027 SC8: con `EventParams()` (arrastre apagado) los eventos de `track_ball` son los de `origin/main`."""
    got = tuple(ball_events_hash(track_ball(s.t, s.uv, calib).events) for s in shots(5, seed=1))
    assert got == _SC8_TRACK
    assert EventParams().drag_k == 0.0 and EventParams().drag_iters == 2


def test_sc7_drag_kernel_matches_numpy_reference(cam):
    """T-027 SC7 (ADR-012): `fit_chain_drag_kernel` da el mismo ajuste que `_fit_chain_drag_numpy` (rss rel 1e-8,
    vectores 1e-7, también la c por tramo) en cadenas aleatorias, con y sin anclajes, con 1 y 2 reponderaciones."""
    pc = CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720)).camera()
    rng = np.random.default_rng(11)
    n_ok = n_unanchored = 0
    for s in shots(6, seed=3, drag_k=BALL_DRAG_K):
        m = ~np.isnan(s.uv[:, 0])
        tv, uv = s.t[m], s.uv[m]
        for contacts in _random_chains(rng, tv, 40):
            for iters in (1, 2):
                a = fit_chain(pc, tv, uv, contacts, iters, drag_k=BALL_DRAG_K)
                b = _fit_chain_drag_numpy(pc, tv, uv, contacts, iters, BALL_DRAG_K)
                assert a.ok == b.ok and a.n_rows == b.n_rows
                if not a.ok:
                    continue
                n_ok += 1
                n_unanchored += all(c.plane == FREE for c in contacts)
                assert a.rss == pytest.approx(b.rss, rel=1e-8, abs=1e-9)
                np.testing.assert_allclose(a.drag_c, b.drag_c, rtol=1e-7, atol=1e-9)
                assert a.drag_c.shape == (len(contacts) + 1,) and a.drag_c[0] > 0
                for ca, cb in zip(a.contacts, b.contacts, strict=True):
                    for x, y in ((ca.point, cb.point), (ca.v_in, cb.v_in), (ca.v_out, cb.v_out)):
                        np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-7)
    assert n_ok > 300 and n_unanchored > 30


def test_sc8_drag_kernel_with_k_zero_is_the_main_kernel(cam):
    """T-027 SC8: con k = 0 el núcleo de arrastre da lo mismo que `fit_chain_kernel` (rel ≤ 1e-11), y
    `fit_chain(drag_k=0)` ni siquiera lo llama (devuelve `drag_c=None`)."""
    pc = CourtCalibration.from_points(cam.reference_image_points(), image_size=(1280, 720)).camera()
    rng = np.random.default_rng(5)
    n_ok = 0
    for s in shots(4, seed=3, drag_k=BALL_DRAG_K):
        m = ~np.isnan(s.uv[:, 0])
        tv, uv = np.ascontiguousarray(s.t[m]), np.ascontiguousarray(s.uv[m])
        for contacts in _random_chains(rng, tv, 25):
            ct, caxis, cval, ckap = _encode_contacts(contacts)
            ref = fit_chain_kernel(pc.P, tv, uv, ct, caxis, cval, ckap, 1, G)
            got = fit_chain_drag_kernel(pc.P, tv, uv, ct, caxis, cval, ckap, 1, G, 0.0, 2)
            assert ref[0] == got[0] and ref[2] == got[2]
            assert not np.any(got[6])
            if not ref[0]:
                continue
            n_ok += 1
            assert got[1] == pytest.approx(ref[1], rel=1e-11, abs=1e-12)
            for x, y in zip(ref[3:6], got[3:6], strict=True):
                np.testing.assert_allclose(y, x, rtol=1e-11, atol=1e-11)
            assert fit_chain(pc, tv, uv, contacts, 1).drag_c is None
    assert n_ok > 50


def _cam_calib(name):
    cam = Camera.default() if name == "default" else Camera.corner()
    return cam, CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


@pytest.mark.parametrize("name", ["default", "corner"])
def test_sc9_exact_model_fits_the_true_contacts_at_noise_level(name):
    """T-027 SC9: con el arrastre del simulador y los contactos REALES, el modelo con k conocido explica los datos
    al nivel del ruido (rss ≤ 1,15 × el RSS del ruido; sólo gravedad: mediana 5,6×) y `chain_residuals` con
    `drag_c` reproduce el rss del ajuste (Σr² = rss a rel 1e-9)."""
    cam, calib = _cam_calib(name)
    pc = calib.camera()
    worst = 0.0
    for s in shots(10, seed=3, cam=cam, drag_k=BALL_DRAG_K):
        ok = ~np.isnan(s.uv[:, 0])
        tv, uv = s.t[ok], s.uv[ok]
        contacts = [Contact(e.t, e.wall or "floor") for e in s.events]
        fit = fit_chain(pc, tv, uv, contacts, drag_k=BALL_DRAG_K)
        noise_rss = float(np.sum((uv - cam.project(s.xyz[ok])) ** 2))
        assert fit.ok
        worst = max(worst, fit.rss / noise_rss)
        r = chain_residuals(pc, tv, uv, fit.contacts, drag_c=fit.drag_c)
        assert float(np.sum(r**2)) == pytest.approx(fit.rss, rel=1e-9)
    assert worst <= 1.15, worst


def _events_drag(args):
    t, uv, calib, prm = args
    return track_ball(t, uv, calib, params=prm).events


def _eval_cam(name, prm, shot_list=None):
    cam, calib = _cam_calib(name)
    S = shot_list or (shots(5, seed=0, cam=cam, drag_k=BALL_DRAG_K) + shots(5, seed=2, cam=cam, drag_k=BALL_DRAG_K))
    with ProcessPoolExecutor(max_workers=_n_workers()) as pool:
        events = list(pool.map(_events_drag, [(s.t, s.uv, calib, prm) for s in S]))
    return evaluate(S, events)


def test_sc6_detector_with_known_drag_meets_t003_criterion_in_both_cameras():
    """T-027 SC6: con arrastre en el simulador y `EventParams(drag_k=BALL_DRAG_K)`, en cada cámara (por defecto y
    esquina) 10 golpes cumplen el criterio de T-003 (recall de botes ≥ 95 %, error < 0,25 m, ≤ 2 f, paredes
    ≥ 85 % y bien nombradas) con ≤ 2 falsos positivos entre las dos. Medida completa: 80 golpes en
    `scripts/experiments/ball_events_drag_eval.py`."""
    prm = EventParams(drag_k=BALL_DRAG_K)
    fp = 0
    for name in ("default", "corner"):
        r = _eval_cam(name, prm)
        assert r["bounce_recall"] >= 0.95, (name, r)
        assert r["bounce_pos_err_mean"] < 0.25, (name, r)
        assert r["bounce_time_err_max"] <= 2, (name, r)
        assert r["wall_recall"] >= 0.85 and r["wall_name_acc"] >= 0.95, (name, r)
        fp += r["false_pos"]
    assert fp <= 2, fp


def test_sc6_control_without_the_fix_does_not_meet_the_criterion():
    """T-027 SC6 (control): con el mismo escenario y `EventParams()` (modelo de sólo gravedad) el criterio NO se
    cumple (medida en 80 golpes: recall de botes 56 %, 97 falsos positivos): el arreglo es lo que lo logra."""
    cam, _ = _cam_calib("default")
    r = _eval_cam("default", EventParams(), shots(5, seed=0, cam=cam, drag_k=BALL_DRAG_K))
    assert r["false_pos"] > 2 or r["bounce_recall"] < 0.95, r
