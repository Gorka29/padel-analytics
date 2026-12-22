"""T-140 · SC-S1 (selección con tracker frente a cruda) y la parte de SC-D2 que toca a la selección (cortes)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, scaled_camera

from padel.detection.ball_select import GATE_PX, MAX_GAP, select_raw, select_tracker
from padel.sim import simulate_rally

CAM = scaled_camera(1920, 1080)


def _scenario(seed: int, lock_frames: int = 6, fps: float = 60.0):
    """Candidatos por fotograma: la verdad (σ = 1 px), una pelota de pista vecina y un reflejo.

    Se simula a 60 fps: con la cámara «1080p» del simulador la pelota llega a ~100 px por fotograma a 30 fps (p95 65 px),
    por encima de la puerta de 80 px (fijada para los pasos de PT100), y tras perderla el tracker se reengancha por
    `score` (medido: 0,93 de acierto a 30 fps, 0,965 a 45 y 0,997 a 60). El propio test mide el control sin tracker.

    El distractor tiene más `score` en el 30 % de los fotogramas (no en los `lock_frames` primeros: sin historia el
    tracker elige por `score`, y engancharse mal al principio es el límite conocido de la regla) y la verdad falta en
    el 10 %.
    """
    rng = np.random.default_rng([seed, 99])
    truth = ball_uv_series(CAM, simulate_rally(seed, fps=fps, cam=CAM, detections=False).ball_xyz)
    neighbour = ball_uv_series(
        CAM, simulate_rally(seed + 100, fps=fps, cam=CAM, detections=False).ball_xyz + np.array([12.0, 0.0, 0.0])
    )
    cands, truth_pos, last_q = [], [], None
    for t, p in enumerate(truth):
        fc = []
        has_truth = p is not None and rng.random() >= 0.10
        distractor_wins = t >= lock_frames and rng.random() < 0.30
        if has_truth:
            fc.append((p[0] + rng.normal(0, 1.0), p[1] + rng.normal(0, 1.0), 0.60 + 0.05 * rng.random()))
            fc.append((p[0] + 110.0, p[1] + 30.0, 0.35))  # reflejo atenuado, fuera de la puerta pero cerca
        q = neighbour[t % len(neighbour)] or last_q
        last_q = q
        if q is not None:
            fc.append((q[0], q[1], 0.9 if distractor_wins else 0.45))
        cands.append(fc)
        truth_pos.append((p[0], p[1]) if has_truth else None)
    return cands, truth_pos


def _hit_rate(sel, truth_pos, tol=6.0):
    n = ok = 0
    for s, g in zip(sel, truth_pos, strict=True):
        if g is None:
            continue
        n += 1
        ok += s is not None and np.hypot(s[0] - g[0], s[1] - g[1]) <= tol
    return ok / n


def test_sc_s1_tracker_gana_a_la_seleccion_cruda_con_distractores():
    raw_rates, trk_rates = [], []
    for seed in range(10):
        cands, truth = _scenario(seed)
        raw = select_raw(cands, 0.3)
        trk = select_tracker(cands, 0.3)
        for s, fc in zip(trk, cands, strict=True):  # toda salida es un candidato de la entrada
            assert s is None or s in fc
        raw_rates.append(_hit_rate(raw, truth))
        trk_rates.append(_hit_rate(trk, truth))
    assert np.mean(trk_rates) >= 0.97, trk_rates
    assert np.mean(raw_rates) <= 0.75, raw_rates


def test_sc_s1_sin_candidatos_validos_es_none_y_nunca_se_emite_la_prediccion():
    cands = [[(100.0 + 10 * t, 200.0, 0.9)] for t in range(8)]
    cands[5] = []  # hueco
    cands[6] = [(0.0, 0.0, 0.1)]  # bajo el umbral
    sel = select_tracker(cands, 0.5)
    assert sel[5] is None and sel[6] is None
    assert sel[4] == cands[4][0] and sel[7] == cands[7][0]  # la predicción de 7 sigue vigente (hueco de 2 < MAX_GAP)
    assert all(s is None or s in c for s, c in zip(sel, cands, strict=True))
    assert select_raw([[], None, [(1.0, 1.0, 0.2)]], 0.5) == [None, None, None]


def test_sc_s1_la_puerta_son_80_px_de_1080p_y_escala_con_la_altura():
    # velocidad constante 10 px/fotograma; en el fotograma 4 aparece un candidato a `d` px de la predicción
    def run(d, h=1080):
        cands = [[(100.0 + 10 * t, 100.0, 0.9)] for t in range(4)]
        cands.append([(140.0, 100.0 + d, 0.9)])
        return select_tracker(cands, 0.5, image_height=h)[4]

    assert run(GATE_PX - 1) is not None
    assert run(GATE_PX + 1) is None
    assert run(GATE_PX + 1, h=1960) is not None  # 80 px de 1080p = 145 px de 1960
    assert run(GATE_PX * 1960 / 1080 + 1, h=1960) is None


def test_sc_s1_la_historia_caduca_a_los_max_gap_fotogramas():
    cands = [[(100.0 + 10 * t, 100.0, 0.9)] for t in range(3)]
    cands += [[] for _ in range(MAX_GAP + 1)]
    far = (900.0, 700.0, 0.8)
    cands.append([far])
    assert select_tracker(cands, 0.5)[-1] == far  # sin predicción vigente: el de mayor score
    cands2 = [[(100.0 + 10 * t, 100.0, 0.9)] for t in range(3)] + [[far]]
    assert select_tracker(cands2, 0.5)[-1] is None  # con predicción vigente, fuera de la puerta


def test_sc_s1_aceleracion_constante_con_tres_posiciones():
    # trayectoria parabólica: con 3 posiciones se predice la curvatura (la velocidad constante sola se saldría de la puerta)
    path = [(100.0 + 20 * t, 100.0 + 15.0 * t * t) for t in range(7)]
    cands = [[(x, y, 0.9)] for x, y in path]
    sel = select_tracker(cands, 0.5)
    assert all(s == c[0] for s, c in zip(sel, cands, strict=True))


def test_sc_d2_el_tracker_se_reinicia_tras_un_corte():
    a = [[(100.0 + 10 * t, 100.0, 0.9)] for t in range(5)]
    b = [[(900.0 + 10 * t, 800.0, 0.8)] for t in range(5)]
    cands = a + b
    sin_corte = select_tracker(cands, 0.5)
    assert sin_corte[5] is None  # el salto de plano queda fuera de la puerta
    con_corte = select_tracker(cands, 0.5, cuts=[5])
    assert con_corte[5] == cands[5][0] and all(s == c[0] for s, c in zip(con_corte, cands, strict=True))


def test_sc_d2_fotogramas_sin_ventana_no_tienen_salida():
    cands = [None, [(1.0, 1.0, 0.9)], None]
    assert select_raw(cands, 0.5) == [None, (1.0, 1.0, 0.9), None]
    assert select_tracker(cands, 0.5) == [None, (1.0, 1.0, 0.9), None]
    assert pytest.approx(GATE_PX) == 80.0
