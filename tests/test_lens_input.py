"""T-270: entrada del análisis con lente (`lens_input.prepare`) y jugadores. Ground truth con `padel.sim`.

SC1 (T-010 con lente), SC4 (bordes sólo con bbox, T-007), SC8 (k1 = 0 bit a bit, parte de jugadores), SC10
(resolución distinta), SC11 (pérdidas), SC12 (guardas y bordes), SC13 (núcleo ligero).
"""

from __future__ import annotations

import copy
import dataclasses
import random
import subprocess
import sys

import numpy as np
import pytest
from lens_scenarios import SIZE, calibrations, cameras, look_cam
from player_scenarios import add_ankle_noise, detections, identity_report, times, wander

from padel.analytics.report import match_report, report_json
from padel.analytics.serve_judge import SERVE_BANDS_NOISE1, judge_bounce, locate_serve_bounce
from padel.court import CourtCalibration, ServiceBox, distort_points
from padel.sim import player_bbox
from padel.tracking.ball import track_ball
from padel.tracking.lens_input import LensLosses, prepare
from padel.tracking.players import PlayerTracker, _edges, ground_position, track_players
from padel.tracking.smoothing import smooth_tracks
from padel.types import BallDetection, FrameDetections, PlayerDetection

SEEDS = range(5)
CAM0, CAM_K = cameras()
CALIB0, CALIB_K = calibrations()
FPS = 25.0
PIDS = ("P1", "P2", "P3", "P4")


def _smoothed_error(smoothed, truth) -> float:
    errs = []
    for pid in PIDS:
        e = np.linalg.norm(smoothed.positions[pid] - truth[pid], axis=1)
        errs.append(e[np.isfinite(e)])
    return float(np.concatenate(errs).mean())


def _scene(cam, seed):
    t = times(20, FPS)
    truth = wander(t, seed)
    frames = detections(cam, t, truth)
    add_ankle_noise(frames, 2.0, seed)
    return truth, frames


# ---------------------------------------------------------------- SC1
@pytest.mark.parametrize("seed", SEEDS)
def test_sc1_jugadores_con_lente(seed):
    truth, frames0 = _scene(CAM0, seed)
    _, frames_k = _scene(CAM_K, seed)
    ref = track_players(CALIB0, frames0)
    p = prepare(frames_k, CALIB_K, SIZE)
    assert p.losses == LensLosses()
    trk = track_players(p.calib, p.frames)
    e_ref = _smoothed_error(smooth_tracks(ref, CALIB0), truth)
    e_k = _smoothed_error(smooth_tracks(trk, p.calib), truth)
    assert e_k - e_ref <= 0.02  # sonda: +0,21 cm
    rep_ref, rep_k = identity_report(ref, truth, far_m=1.0), identity_report(trk, truth, far_m=1.0)
    assert rep_k["switches"] <= rep_ref["switches"] and rep_k["wrong"] == 0
    # control negativo: la misma escena como si k1 = 0 (sin corregir)
    ctrl = track_players(CALIB0, frames_k)
    e_ctrl = _smoothed_error(smooth_tracks(ctrl, CALIB0), truth)
    assert e_ctrl > 0.15  # sonda: 30,0–30,7 cm
    print(f"SC1 seed={seed}: ref {100 * e_ref:.2f} cm, k1 {100 * e_k:.2f} cm, control {100 * e_ctrl:.2f} cm")


# ---------------------------------------------------------------- SC4
GRID = [(x, y) for x in np.linspace(0, 10, 21) for y in np.linspace(0, 20, 41)]


def _grid_errors(cam, calib):
    """Error de `ground_position` sólo con bbox, tras `prepare` si hay lente; None -> descartada."""
    det_frames = [FrameDetections(0, 0.0, [PlayerDetection(player_bbox(cam, xy), 0.9)]) for xy in GRID]
    out = []
    p = prepare(det_frames, calib, SIZE)
    pc = p.calib.camera()
    for xy, fd in zip(GRID, p.frames):
        if not fd.players:
            out.append(None)
            continue
        g = ground_position(fd.players[0], p.calib, pc)
        out.append(None if g is None else float(np.linalg.norm(g - np.array(xy))))
    return out


@pytest.mark.parametrize("k1", [-0.45, 0.2])
def test_sc4_rejilla_solo_bbox(k1):
    cam0, cam_k = cameras(k1)
    calib0, calib_k = calibrations(k1)
    ref = _grid_errors(cam0, calib0)
    got = _grid_errors(cam_k, calib_k)
    pairs = [(a, b) for a, b in zip(ref, got) if a is not None and b is not None]
    assert len(pairs) >= 0.95 * len(GRID)
    mean_ref = np.mean([a for a, _ in pairs])
    mean_k = np.mean([b for _, b in pairs])
    assert mean_k <= mean_ref + 0.005 and max(b for _, b in pairs) < 0.15
    print(f"SC4 rejilla k1={k1}: media {100 * mean_k:.2f} cm (ref {100 * mean_ref:.2f}), "
          f"máx {100 * max(b for _, b in pairs):.2f} cm, descartadas {sum(g is None for g in got)}")


def _look_case(target, f):
    real0 = look_cam([5, -3, 6], target, f=f)
    real_k = dataclasses.replace(real0, k1=-0.45)
    calib0 = CourtCalibration.from_points(real0.reference_image_points(), SIZE)
    return real0, real_k, calib0, dataclasses.replace(calib0, k1=-0.45)


def test_sc4_cabezas_fuera():
    _, real_k, _, calib_k = _look_case([5, 3, 0], 600.0)
    frames = [FrameDetections(0, 0.0, [PlayerDetection(player_bbox(real_k, xy), 0.9)]) for xy in GRID]
    p = prepare(frames, calib_k, SIZE)
    pc = p.calib.camera()
    top, rest = [], []
    for xy, fd0, fd in zip(GRID, frames, p.frames):
        assert fd.players  # nadie visible se pierde
        e = float(np.linalg.norm(ground_position(fd.players[0], p.calib, pc) - np.array(xy)))
        # recortada arriba = y1 real == 0. Una caja a 0 < y1 ≤ 1 px (cabeza visible) la regla `EDGE_PX` la toma por
        # recortada: pierde la altura y da 6,08 cm; va con «el resto» (< 15 cm), como en la sonda del diseño.
        (top if fd0.players[0].bbox[1] == 0.0 else rest).append(e)
    assert top and max(top) < 0.05 and max(rest) < 0.15  # sonda: 2,09 cm / 6,08 cm
    print(f"SC4 cabezas: recortadas máx {100 * max(top):.2f} cm ({len(top)}), resto máx {100 * max(rest):.2f} cm")


def test_sc4_pies_fuera_y_control_sin_marco():
    _, real_k, _, calib_k = _look_case([5, 12, 0], 700.0)
    grid = [(x, y) for x in np.linspace(0, 10, 41) for y in np.linspace(0, 20, 81)]  # la rejilla de T-007
    frames = [FrameDetections(0, 0.0, [PlayerDetection(player_bbox(real_k, xy), 0.9)]) for xy in grid]
    p = prepare(frames, calib_k, SIZE)
    pc = p.calib.camera()
    dropped, rest = 0, []
    for xy, fd in zip(grid, p.frames):
        g = ground_position(fd.players[0], p.calib, pc) if fd.players else None
        if g is None:
            dropped += 1
            # de verdad tiene los pies fuera: el pie más bajo (el cuerpo mide 0,7 m) a ≤ 2 px del borde o más allá
            assert real_k.project([[xy[0] - 0.35, xy[1], 0.0], [xy[0] + 0.35, xy[1], 0.0]])[:, 1].max() > SIZE[1] - 2
        else:
            rest.append(float(np.linalg.norm(g - np.array(xy))))
    assert dropped > 100 and max(rest) < 0.06  # sonda: 263 descartadas, resto máx 4,41 cm
    print(f"SC4 pies: {dropped} descartadas, resto máx {100 * max(rest):.2f} cm")
    # control: la vista sin marco (bordes en [0, W]×[0, H]) pierde a jugadores visibles
    nolens = dataclasses.replace(p.calib, lens=None)
    lost = 0
    for xy, fd in zip(grid, p.frames):
        if not fd.players or real_k.project([[xy[0], xy[1], 0.0]])[0, 1] > SIZE[1] - 2:
            continue
        g = ground_position(fd.players[0], nolens, nolens.camera())
        lost += g is None or float(np.linalg.norm(g - np.array(xy))) > 0.15
    print(f"SC4 control sin marco: {lost} jugadores visibles descartados o a > 15 cm")
    assert lost > 0


# ---------------------------------------------------------------- SC8 (jugadores)
def test_sc8_k1_cero_es_identidad_y_bit_a_bit():
    _, frames = _scene(CAM0, 0)
    p = prepare(frames, CALIB0, SIZE)
    assert p.calib is CALIB0 and p.frames is frames and p.losses == LensLosses()
    a = track_players(CALIB0, frames)
    b = track_players(p.calib, p.frames)
    for pid in PIDS:
        assert np.array_equal(a.positions[pid], b.positions[pid], equal_nan=True)
        assert np.array_equal(a.bboxes[pid], b.bboxes[pid], equal_nan=True)


# ---------------------------------------------------------------- SC10
def _scene_small():
    t = times(2, FPS)
    return detections(CAM0, t, wander(t, 0))


@pytest.mark.parametrize("k1", [0.0, -0.45])
def test_sc10_resolucion_distinta(k1, tmp_path):
    calib = dataclasses.replace(CALIB0, image_size=(1920, 1080), k1=k1)
    frames = _scene_small()
    with pytest.raises(ValueError) as exc:
        p = prepare(frames, calib, (1280, 720))
        smoothed = smooth_tracks(track_players(p.calib, p.frames), p.calib)  # no se llega
        (tmp_path / "informe.json").write_text(report_json(match_report(smoothed)))
    msg = str(exc.value)
    assert "1920×1080" in msg and "1280×720" in msg and "resolución" in msg
    assert list(tmp_path.iterdir()) == []


def test_sc10_k1_sin_image_size_de_las_detecciones():
    with pytest.raises(ValueError):
        prepare(_scene_small(), CALIB_K, None)


# ---------------------------------------------------------------- SC11
def test_sc11_perdidas_contadas_y_entrada_sin_mutar():
    kps = [(100.0, 100.0, 0.9)] * 17
    kps[15] = (-3000.0, 0.0, 0.9)
    people = [PlayerDetection((500.0, 200.0, 560.0, 400.0), 0.9, kps),
              PlayerDetection((-3000.0, 100.0, 50.0, 300.0), 0.9)]
    fd = FrameDetections(0, 0.0, people, BallDetection(-3000.0, 0.0, 0.8))
    before = copy.deepcopy([fd])
    p = prepare([fd], CALIB_K, SIZE)
    out = p.frames[0]
    assert out.ball is None
    assert len(out.players) == 1
    k15 = out.players[0].keypoints[15]
    assert np.isnan(k15[0]) and np.isnan(k15[1]) and k15[2] == 0.0
    assert p.losses == LensLosses(1, 1, 1)
    assert [fd] == before  # sin mutar
    assert out is not fd and out.players[0] is not people[0]
    assert out.players[0].conf == 0.9


# ---------------------------------------------------------------- SC12
def test_sc12_guardas():
    frames = _scene_small()
    box = ServiceBox.for_server((2.0, 1.5))
    t = np.arange(10) / 30.0
    uv = np.full((10, 2), 300.0)
    calls = [
        lambda: track_players(CALIB_K, frames),
        lambda: PlayerTracker(CALIB_K),
        lambda: ground_position(frames[0].players[0], CALIB_K, CALIB_K.camera()),
        lambda: track_ball(t, uv, CALIB_K),
        lambda: judge_bounce((300.0, 300.0), CALIB_K, box, SERVE_BANDS_NOISE1),
        lambda: locate_serve_bounce(t, uv, CALIB_K, 0.0),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="prepare"):
            call()


def test_sc12_borde_con_k1_positivo():
    _, calib_k = calibrations(0.2)

    def left_edge(x1):
        det = PlayerDetection((x1, 300.0, x1 + 60.0, 500.0), 0.9)
        p = prepare([FrameDetections(0, 0.0, [det])], calib_k, SIZE)
        return bool(_edges(p.frames[0].players[0].bbox, p.calib)[0])

    assert left_edge(0.5) is True
    assert left_edge(1.3) is False  # con EDGE_PX en el espacio sin distorsión se confundiría con un recorte


# ---------------------------------------------------------------- QA T-270: fuera del dominio de la lente
def test_meas_cov_finita_fuera_del_dominio_con_k1_positivo():
    """Con k1 > 0 una posición predicha fuera de pista sale del dominio de `distort_points`: es pérdida de lente, no
    covarianza NaN. Respaldo: jacobiano sin lente en ese punto (simétrico, definido positivo)."""
    _, calib_k = calibrations(0.2)
    view = calib_k.undistorted()
    trk = PlayerTracker(view)
    fuera = 0
    for x in np.linspace(-15, 25, 21):
        for y in np.linspace(-15, 35, 26):
            cov = trk._meas_cov((x, y))
            assert np.isfinite(cov).all(), (x, y)
            assert np.linalg.eigvalsh(cov).min() > 0.0, (x, y)
            fuera += not np.isfinite(distort_points(view.to_image((x, y)), 0.2, SIZE)).all()
    assert fuera > 0  # la malla sí cruza el borde del dominio: el test ejerce el respaldo
    # cota de ESCALA, no distingue lente de respaldo: en (5, 5) k1 = +0,2, k1 = -0,45 y el respaldo sin lente dan el
    # mismo autovalor máximo (0,0108056 hasta 1e-7); sólo comprueba que la covarianza dentro de pista es la esperable
    # (m² para 2 px, medido 0,0108) y no, p. ej., una escala errónea del jacobiano
    dentro = np.linalg.eigvalsh(trk._meas_cov((5.0, 5.0))).max()
    assert 0.0095 < dentro < 0.0125


def _qa_f1_run(k1):
    """Escena de QA (ruido 5 px, 20 % de personas perdidas al azar) con la lente `k1`; devuelve (informe, error)."""
    cam, (_, calib) = cameras(k1)[1], calibrations(k1)
    t = times(8, FPS)
    truth = wander(t, 5)
    frames = detections(cam, t, truth)
    add_ankle_noise(frames, 5.0, 5)
    rng = random.Random(5)
    for fd in frames:
        fd.players = [p for p in fd.players if rng.random() >= 0.2]
    p = prepare(frames, calib, SIZE)
    trk = track_players(p.calib, p.frames)  # con k1 > 0 antes: ValueError en linear_sum_assignment (covarianza NaN)
    return identity_report(trk, truth, far_m=1.0), _smoothed_error(smooth_tracks(trk, p.calib), truth)


def test_tracker_completo_con_k1_positivo_y_personas_perdidas():
    ref, e_ref = _qa_f1_run(0.0)
    rep, err = _qa_f1_run(0.2)
    # la lente no empeora al tracker respecto de la misma escena sin lente (medido, k1 = +0,2 vs 0: wrong 29 vs 32,
    # switches 3 vs 4, tracked 407 vs 394, mean_err 19,8 vs 19,9 cm, error suavizado 41,3 vs 53,4 cm)
    assert rep["wrong"] <= ref["wrong"] + 2 and rep["switches"] <= ref["switches"] + 2
    assert rep["tracked"] >= 0.9 * ref["tracked"] and rep["far"] <= ref["far"] + 2
    assert abs(rep["mean_err"] - ref["mean_err"]) <= 0.02 and err <= e_ref + 0.02
    # cotas absolutas con margen (la referencia sola no basta: si degenera, comparar contra ella no restringe)
    total = 4 * len(times(8, FPS))  # observaciones posibles: 4 jugadores por fotograma
    assert rep["tracked"] >= 0.3 * total  # medido 0,42
    assert rep["wrong"] <= 0.12 * rep["tracked"]  # medido 0,071
    assert rep["switches"] <= 8 and rep["mean_err"] <= 0.30 and err <= 0.60  # medido 3, 0,198 m, 0,413 m
    print(f"QA F1 k1=+0,2: {rep} error suavizado {100 * err:.1f} cm (k1=0: {ref}, {100 * e_ref:.1f} cm)")


# ---------------------------------------------------------------- SC13 (núcleo)
def test_sc13_el_nucleo_no_importa_cv2_torch_pil():
    code = ("import sys, padel.tracking.lens_input; "
            "bad = [m for m in ('cv2', 'torch', 'PIL') if m in sys.modules]; "
            "print(','.join(bad)); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
