"""T-140 · SC-H1 (geometría de la diana), SC-G2 (imagen ↔ geometría) y SC-H2 (decodificación)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, render_frame, scaled_camera

from padel.detection.ball_heatmap import (
    CAND_THRESHOLD,
    Letterbox,
    decode,
    gaussian_target,
)
from padel.sim import simulate_rally

CAMS = {"1080p": (1920, 1080), "PV": (3626, 1960)}
INPUTS = {"288x512": ((288, 512), 2.0), "576x1024": ((576, 1024), 4.0)}


def _truth(cam_name: str, step: int):
    w, h = CAMS[cam_name]
    cam = scaled_camera(w, h)
    pts = []
    for seed in range(20):
        r = simulate_rally(seed, cam=cam, detections=False)
        pts += [p for p in ball_uv_series(cam, r.ball_xyz)[::step] if p is not None]
    return np.array(pts)


@pytest.mark.parametrize("inp", list(INPUTS))
@pytest.mark.parametrize("cam_name", list(CAMS))
def test_sc_h1_error_de_ida_y_vuelta_en_px_de_1080p(cam_name, inp):
    (ih, iw), sigma = INPUTS[inp]
    w, h = CAMS[cam_name]
    box = Letterbox(w, h, iw, ih)
    uv = _truth(cam_name, step=17)
    x = box.to_input(uv)
    keep = (x[:, 0] >= 3 * sigma) & (x[:, 0] <= iw - 1 - 3 * sigma) & (x[:, 1] >= 3 * sigma) & (x[:, 1] <= ih - 1 - 3 * sigma)
    assert keep.sum() > 100
    errs = []
    for p, xi in zip(uv[keep], x[keep], strict=True):
        cands = decode(gaussian_target((ih, iw), xi, sigma), box)
        assert len(cands) == 1
        errs.append(np.hypot(cands[0][0] - p[0], cands[0][1] - p[1]) * 1080.0 / h)
    errs = np.array(errs)
    assert np.percentile(errs, 99) <= 0.5 and errs.max() <= 1.0, (np.percentile(errs, 99), errs.max())


def test_sc_h1_la_ida_y_vuelta_de_puntos_es_exacta():
    for w, h in CAMS.values():
        box = Letterbox(w, h, 512, 288)
        p = np.array([[0.0, 0.0], [w - 1.0, h - 1.0], [w / 2, h / 2], [123.4, 567.8]])
        assert np.allclose(box.to_original(box.to_input(p)), p, atol=1e-9)
    b = Letterbox(1920, 1080, 512, 288)
    assert b.content == (512, 288) and b.offset == (0, 0)
    pv = Letterbox(3626, 1960, 512, 288)
    assert pv.content[0] == 512 and pv.content[1] < 288 and pv.offset[1] > 0  # letterbox con relleno vertical


# --- SC-G2 ---------------------------------------------------------------------------------------------------------
def _centroid(img: np.ndarray, near, r: int = 6):
    i0, j0 = max(0, int(near[1]) - r), max(0, int(near[0]) - r)
    win = img[i0 : int(near[1]) + r + 1, j0 : int(near[0]) + r + 1].astype(np.float64)
    ys, xs = np.mgrid[i0 : i0 + win.shape[0], j0 : j0 + win.shape[1]]
    return np.array([(win * xs).sum() / win.sum(), (win * ys).sum() / win.sum()])


def _g2_errors(offset=(0.0, 0.0)):
    out = []
    for w, h in CAMS.values():
        box = Letterbox(w, h, 512, 288)
        cam = scaled_camera(w, h)
        pts = []
        for seed in (3, 4, 5):
            r = simulate_rally(seed, cam=cam, detections=False)
            pts += [p for p in ball_uv_series(cam, r.ball_xyz, border=40)[::23] if p is not None]
        for p in pts[:12]:
            img = box.apply(render_frame(w, h, p, background=0.0))
            gt = box.to_input(p) + np.asarray(offset)
            out.append(np.hypot(*(_centroid(img, gt) - gt)))
    return np.array(out)


def test_sc_g2_imagen_y_geometria_casan_y_medio_pixel_a_proposito_lo_rompe():
    e = _g2_errors()
    assert len(e) >= 20
    assert np.median(e) <= 0.25 and e.max() <= 0.5, (np.median(e), e.max())
    off = _g2_errors(offset=(0.5, 0.0))  # control negativo: la geometría desplazada ½ px
    assert np.median(off) > 0.25 or off.max() > 0.5


def test_apply_rechaza_imagen_de_otro_tamano_y_rellena_el_letterbox():
    box = Letterbox(3626, 1960, 512, 288)
    img = np.ones((1960, 3626), np.float32)
    out = box.apply(img)
    assert out.shape == (288, 512)
    ox, oy = box.offset
    assert out[oy, ox] == pytest.approx(1.0) and out[0, 0] == 0.0
    with pytest.raises(ValueError):
        box.apply(np.ones((10, 10), np.float32))


# --- SC-H2 ---------------------------------------------------------------------------------------------------------
def test_sc_h2_dos_manchas_dan_exactamente_dos_candidatos_por_score():
    box = Letterbox(1920, 1080, 512, 288)
    a = gaussian_target((288, 512), (100.3, 50.7), 2.0) * 0.9
    b = gaussian_target((288, 512), (400.0, 200.0), 2.0) * 0.6
    rng = np.random.default_rng(0)
    noise = rng.uniform(0.0, CAND_THRESHOLD * 0.99, (288, 512)).astype(np.float32)
    heat = np.maximum(np.maximum(a, b), noise)
    c = decode(heat, box)
    assert len(c) == 2
    assert c[0][2] == pytest.approx(float(a.max()), abs=1e-7)  # score = pico muestreado de su mancha
    assert c[1][2] == pytest.approx(float(b.max()), abs=1e-7) and c[1][2] == pytest.approx(0.6, abs=1e-6)
    assert c[0][2] >= c[1][2]
    assert np.allclose(box.to_input([c[0][0], c[0][1]]), [100.3, 50.7], atol=0.1)
    assert decode(np.zeros((288, 512), np.float32), box) == []
    assert decode(noise, box) == []


def test_sc_h2_solo_cinco_candidatos_y_conectividad_8():
    box = Letterbox(1920, 1080, 512, 288)
    heat = np.zeros((288, 512), np.float32)
    for k in range(7):
        heat[20, 20 + 10 * k] = 0.2 + 0.1 * k
    c = decode(heat, box)
    assert len(c) == 5 and [x[2] for x in c] == sorted((x[2] for x in c), reverse=True)
    diag = np.zeros((10, 10), np.float32)
    diag[3, 3] = diag[4, 4] = 0.5  # vecinos en diagonal: una sola componente
    assert len(decode(diag, Letterbox(10, 10, 10, 10))) == 1
    with pytest.raises(ValueError):
        decode(np.zeros((2, 3, 4), np.float32), box)
