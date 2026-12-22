"""T-140 · SC-A1 («las cajas caen sobre la pelota», con control de desfase) y SC-C2 (cortes de plano)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, render_frame, scaled_camera

from padel.bench import b03
from padel.detection import ball_data
from padel.sim import simulate_rally

W, H = 1920, 1080
BOX = 10.0


@pytest.fixture(scope="module")
def clip():
    cam = scaled_camera(W, H)
    uv: list[tuple[float, float] | None] = []
    for seed in range(20):
        uv += ball_uv_series(cam, simulate_rally(seed, cam=cam, detections=False).ball_xyz, border=60)
    return uv


def _patch_fn(uv, trail=False):
    def get_patch(i, x0, y0, x1, y1):
        if not 0 <= i < len(uv):
            return None
        rng = np.random.default_rng([5, i])
        player = (500.0 + 4.0 * (i % 700), 760.0, 45.0, 110.0, 0.30)  # mancha grande móvil tipo jugador
        prev = uv[i - 1] if (trail and i > 0 and uv[i] is not None) else None
        return render_frame(W, H, uv[i], trail_from=prev, noise=0.02, rng=rng, background=0.3, blobs=[player],
                            window=(x0, y0, x1, y1))

    return get_patch


def _gt(uv, shift=0, shift_range=None, shift_in_range=2):
    """Cajas de la etiqueta `t` = pelota en `t + shift` (y, en `shift_range`, en `t + shift_in_range`)."""
    pts = {}
    for t in range(len(uv)):
        s = shift_in_range if (shift_range and shift_range[0] <= t < shift_range[1]) else shift
        if 0 <= t + s < len(uv) and uv[t + s] is not None:
            pts[t] = uv[t + s]
    return pts


def _measure(uv, pts, trail=False):
    sample = ball_data.select_sample(pts, len(uv))
    boxes = {t: (p[0], p[1], BOX, BOX) for t, p in pts.items()}
    return ball_data.gt_motion_probe(_patch_fn(uv, trail), boxes, sample, (W, H)), sample


def test_sc_a1_gt_correcta_pasa_con_medidas_sanas(clip):
    m, sample = _measure(clip, _gt(clip))
    assert len(sample) == 300  # 10 tramos de 30
    g = m["global"]
    assert g["0"]["hit"] >= 0.70 and g["0"]["med"] <= 4.0
    assert all(g["0"]["med"] < g[str(d)]["med"] for d in ball_data.OFFSETS if d != 0)
    v = b03.gt_check_verdict(m)
    assert v["passed"], v


def test_sc_a1_gt_correcta_con_estela_tambien_pasa(clip):
    m, _ = _measure(clip, _gt(clip), trail=True)
    assert b03.gt_check_verdict(m)["passed"], m["global"]["0"]


@pytest.mark.parametrize("shift", [1, 5])
def test_sc_a1_gt_desplazada_falla(clip, shift):
    m, _ = _measure(clip, _gt(clip, shift=shift))
    v = b03.gt_check_verdict(m)
    assert not v["passed"] and v["failures"]


def test_sc_a1_tramo_desfasado_falla_por_ese_tramo(clip):
    n = len(clip)
    bad = (3 * n // 10, 4 * n // 10)  # el tramo 3 de 10 va 2 fotogramas tarde
    pts = _gt(clip, shift_range=bad)
    m, _ = _measure(clip, pts)
    assert m["global"]["0"]["hit"] >= 0.70  # globalmente aún pasaría: sólo lo cazan los tramos
    v = b03.gt_check_verdict(m)
    assert not v["passed"]
    assert any(f.startswith("tramo 3:") for f in v["failures"]) and not any(
        f.startswith("tramo ") and not f.startswith("tramo 3:") for f in v["failures"]
    )


def test_sc_a1_la_muestra_son_diez_tramos_con_semilla_y_pelota_en_movimiento(clip):
    pts = _gt(clip)
    a = ball_data.select_sample(pts, len(clip))
    assert a == ball_data.select_sample(pts, len(clip))
    assert a != ball_data.select_sample(pts, len(clip), seed=1)
    assert {s for s, _ in a} == set(range(10))
    for _, t in a:
        assert t in pts and t - 2 in pts and t + 2 in pts and 20 <= t < len(clip) - 20
        assert min(np.hypot(*(np.subtract(pts[t], pts[t + k])) ) for k in (-2, 2)) >= 12.0


def test_sc_a1_tramos_sin_candidatos_dan_menos_y_el_veredicto_no_cuenta_los_cortos():
    pts = {t: (100.0 + 20.0 * t, 200.0) for t in range(100)}  # sólo hay pelota en el primer décimo de 1000
    s = ball_data.select_sample(pts, 1000)
    assert {seg for seg, _ in s} == {0} and len(s) < 100
    m = {"global": {"0": {"n": 30, "hit": 0.9, "med": 1.0}, "1": {"n": 30, "hit": 0.1, "med": 9.0}},
         "per_segment": {"0": {"0": {"n": 5, "hit": 0.0, "med": 30.0}}}}
    assert b03.gt_check_verdict(m)["passed"]  # un tramo con 5 fotogramas no cuenta
    m["per_segment"]["0"]["0"]["n"] = 20
    assert not b03.gt_check_verdict(m)["passed"]
    assert not b03.gt_check_verdict({"global": {"0": {"n": 0, "hit": None, "med": None}}, "per_segment": {}})["passed"]


def test_sc_a1_los_umbrales_del_veredicto_son_los_del_diseno():
    base = {"0": {"n": 100, "hit": 0.70, "med": 4.0}, "1": {"n": 100, "hit": 0.1, "med": 9.0}}
    assert b03.gt_check_verdict({"global": base, "per_segment": {}})["passed"]
    low = {**base, "0": {"n": 100, "hit": 0.69, "med": 4.0}}
    assert not b03.gt_check_verdict({"global": low, "per_segment": {}})["passed"]
    far = {**base, "0": {"n": 100, "hit": 0.9, "med": 4.01}}
    assert not b03.gt_check_verdict({"global": far, "per_segment": {}})["passed"]
    tie = {**base, "1": {"n": 100, "hit": 0.1, "med": 4.0}}
    assert not b03.gt_check_verdict({"global": tie, "per_segment": {}})["passed"]  # med(0) < med(d) estricto


# --- SC-C2 ---------------------------------------------------------------------------------------------------------
def test_sc_c2_exactamente_dos_cortes_con_movimiento_normal():
    rng = np.random.default_rng(0)
    cam = scaled_camera(64, 36)
    uv = ball_uv_series(cam, simulate_rally(2, cam=cam, detections=False).ball_xyz)
    n = 300
    frames = []
    for i in range(n):
        bg = 0.25 if i < 100 else (0.62 if i < 200 else 0.15)  # dos cambios bruscos de plano
        f = render_frame(64, 36, uv[i % len(uv)], background=bg, noise=0.02, rng=rng,
                         blobs=[(10.0 + 0.1 * i % 40, 20.0, 6.0, 9.0, 0.1)])
        frames.append(f * 255.0)
    d = ball_data.frame_diffs(np.stack(frames))
    assert ball_data.cuts_from_diffs(d) == [100, 200]


def test_sc_c2_sin_cortes_y_con_clip_corto():
    rng = np.random.default_rng(1)
    flat = np.stack([np.full((36, 64), 100.0) + rng.normal(0, 2, (36, 64)) for _ in range(50)])
    assert ball_data.cuts_from_diffs(ball_data.frame_diffs(flat)) == []
    assert ball_data.cuts_from_diffs(np.array([0.0])) == []
    # un salto de 15 niveles no es un corte (< 20), uno de 40 sí aunque la mediana sea ~0
    step = np.concatenate([np.full((10, 36, 64), 50.0), np.full((10, 36, 64), 65.0)])
    assert ball_data.cuts_from_diffs(ball_data.frame_diffs(step)) == []
    step = np.concatenate([np.full((10, 36, 64), 50.0), np.full((10, 36, 64), 90.0)])
    assert ball_data.cuts_from_diffs(ball_data.frame_diffs(step)) == [10]
