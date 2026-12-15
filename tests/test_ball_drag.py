"""T-027: arrastre del aire en el modelo de arcos de `ball_events` y segunda cámara (ADR-028).

Gate reducido de la medida completa (`scripts/experiments/ball_events_drag_eval.py`).
"""

from __future__ import annotations

import numpy as np
import pytest
from ball_hashes import ball_events_hash
from ball_scenarios import shots
from test_ball_events import _random_chains

from padel.court import BALL_DRAG_K, CourtCalibration, G
from padel.sim import Camera
from padel.tracking._chain_kernel import fit_chain_drag_kernel, fit_chain_kernel
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import (
    FREE,
    EventParams,
    _encode_contacts,
    _fit_chain_drag_numpy,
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
