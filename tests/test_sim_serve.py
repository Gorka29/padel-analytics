"""Simulador de saques (T-263): SC1 (distribución y física del generador) y SC2 (no toca `simulate_rally`)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from padel.court import BALL_DRAG_K, NET_Y, SERVICE_Y_FAR, SERVICE_Y_NEAR, ServiceBox, side_of
from padel.sim import NET_HEIGHT, simulate_rally, simulate_serve

# --------------------------------------------------------------------------------------------- SC2
# Huellas de las detecciones (`frames`) de `simulate_rally`, semillas 0-4, calculadas en `main` ANTES de
# tocar `sim.py` (T-263). Uv de la pelota (o None), conf, y cajas de jugadores, redondeados a 1e-6 (el último bit
# de exp/sin cambia con la plataforma; ver `tests/ball_hashes.py`).
_RALLY_FRAMES_HASHES = (
    "256bf758270c7f15ecbf98a4e786d0ae47c4fda826ede0b1b59361bd069624ac",
    "e0ca783a904a977ac9771bed064682e443983515126f1d3885fbff6d15d88dca",
    "af1e2f91f006ae544423f8dea8fd11dfb72dd944623e4ba26e281e51c0544220",
    "faabe47ada20f8bcd21793a319a05364892f59b7ee9723be60cd6e15b9982cfe",
    "59c233c5ad46ca2cb461bdfc39efd6c184732c9452837bdb51d63c9509a18da5",
)


def _frames_hash(rally) -> str:
    rows = []
    for fd in rally.frames:
        b = fd.ball
        ball = None if b is None else [round(b.u, 6) + 0.0, round(b.v, 6) + 0.0, round(b.conf, 6) + 0.0]
        pl = [[round(float(c), 6) + 0.0 for c in p.bbox] for p in fd.players]
        rows.append([fd.frame, round(fd.t, 6) + 0.0, ball, pl])
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def test_sc2_las_detecciones_de_simulate_rally_no_cambian():
    got = tuple(_frames_hash(simulate_rally(s)) for s in range(5))
    assert got == _RALLY_FRAMES_HASHES


def test_sc2_simulate_serve_es_determinista_y_el_ruido_no_cambia_la_verdad():
    a = simulate_serve(7)
    b = simulate_serve(7)
    assert np.array_equal(a.ball_xyz, b.ball_xyz) and np.array_equal(a.t, b.t)
    assert [(f.ball.u, f.ball.v) if f.ball else None for f in a.frames] == \
        [(f.ball.u, f.ball.v) if f.ball else None for f in b.frames]
    c = simulate_serve(7, noise_px=2.0, drop=0.2)
    assert np.array_equal(a.ball_xyz, c.ball_xyz) and a.bounce_xy == c.bounce_xy
    d = simulate_serve(7, detections=False)
    assert d.frames is None and np.array_equal(a.ball_xyz, d.ball_xyz)
    e = simulate_serve(8)
    assert not np.array_equal(a.ball_xyz[:5], e.ball_xyz[:5])


def test_sc2_las_detecciones_se_anulan_si_se_pierden():
    sv = simulate_serve(3, drop=1.0)
    assert all(f.ball is None for f in sv.frames)
    sv = simulate_serve(3)
    assert len(sv.frames) == len(sv.t)
    assert sum(f.ball is not None for f in sv.frames) > 0.9 * len(sv.t)


# --------------------------------------------------------------------------------------------- SC1
def _flight(sv):
    """Ajuste exacto de la parábola entre el golpe y el primer bote (sin arrastre): `(coef_z, coef_x, coef_y,
    n)` con t relativo a `t_hit`; sólo usa fotogramas de vuelo libre."""
    m = (sv.t >= sv.t_hit - 1e-12) & (sv.t < sv.t_bounce)
    tt = sv.t[m] - sv.t_hit
    p = sv.ball_xyz[m]
    return np.polyfit(tt, p[:, 2], 2), np.polyfit(tt, p[:, 0], 1), np.polyfit(tt, p[:, 1], 1), int(m.sum())


def _check_serve(sv):
    """Comprobaciones por saque de SC1 (devuelve la lista de fallos, vacía si todo va bien)."""
    bad = []
    near = sv.server_half == "near"
    ys = sv.server_xy[1]
    if not ((ys <= SERVICE_Y_NEAR - 0.1) if near else (ys >= SERVICE_Y_FAR + 0.1)):
        bad.append("sacador no está detrás de su línea de saque")
    drop0 = sv.ball_xyz[0]
    if not ((drop0[1] < SERVICE_Y_NEAR) if near else (drop0[1] > SERVICE_Y_FAR)):
        bad.append("la suelta no está detrás de su línea de saque")
    if side_of(sv.drop_bounce_xy[1]) != sv.server_half:
        bad.append("bote previo fuera de su mitad")
    if not (0.5 - 1e-9 <= sv.hit_xyz[2] <= 0.95 + 1e-9):
        bad.append(f"golpe a z={sv.hit_xyz[2]:.3f}")
    if not (sv.t_drop_bounce < sv.t_hit):
        bad.append("el golpe no es posterior al bote previo")
    if sv.box != ServiceBox.for_server(sv.server_xy):
        bad.append("cuadro distinto del diagonal al sacador")
    cz, cx, cy, nfl = _flight(sv)
    if nfl < 3:
        bad.append("menos de 3 fotogramas de vuelo")
        return bad
    # primer contacto tras el golpe = bote declarado, a 1e-9
    t_land = float(max(r.real for r in np.roots(cz)))
    land = (np.polyval(cx, t_land), np.polyval(cy, t_land))
    if (abs(sv.t_hit + t_land - sv.t_bounce) > 1e-9
            or np.hypot(land[0] - sv.bounce_xy[0], land[1] - sv.bounce_xy[1]) > 1e-9):
        bad.append("el primer contacto tras el golpe no es el bote declarado")
    if sv.kind == "net":
        if sv.call != "net" or side_of(sv.bounce_xy[1]) != sv.server_half:
            bad.append("saque net: el bote no está en la mitad del sacador")
        if not (0.5 - 1e-9 <= abs(sv.bounce_xy[1] - NET_Y) <= 3.0 + 1e-9):
            bad.append("saque net: bote fuera de 0,5-3,0 m antes de la red")
        if sv.line is not None or sv.signed_distance_m is not None:
            bad.append("saque net con línea o distancia")
        return bad
    tc = (NET_Y - sv.hit_xyz[1]) / cy[0]
    z_net = float(np.polyval(cz, tc))
    if not (z_net >= NET_HEIGHT + 0.05 - 1e-9):
        bad.append(f"paso de red a {z_net:.3f} m")
    if side_of(sv.bounce_xy[1]) != sv.box.half:
        bad.append("el bote no está en la mitad del receptor")
    if sv.call != ("in" if sv.box.contains(sv.bounce_xy) else "out"):
        bad.append("call incoherente con el cuadro")
    ds, dc = sv.box.distances(sv.bounce_xy)
    line, sd = ("service", ds) if ds <= dc else ("center", dc)
    if sv.line != line or abs(sv.signed_distance_m - sd) > 1e-12:
        bad.append("línea o distancia firmada incoherentes")
    return bad


@pytest.fixture(scope="module")
def serves_truth():
    return [simulate_serve(s, detections=False) for s in range(200)]


def test_sc1_distribucion_de_los_botes_en_0_199(serves_truth):
    n = len(serves_truth)
    out = sum(sv.call == "out" for sv in serves_truth) / n
    assert out >= 0.25, f"fuera {out:.1%}"
    cerca = sum(sv.signed_distance_m is not None and abs(sv.signed_distance_m) <= 0.20
                for sv in serves_truth) / n
    assert cerca >= 0.30, f"cerca de línea {cerca:.1%}"
    combos = {(h, s): 0 for h in ("near", "far") for s in ("left", "right")}
    for sv in serves_truth:
        combos[(sv.server_half, sv.server_side)] += 1
    assert min(combos.values()) >= 0.10 * n, combos
    assert {sv.kind for sv in serves_truth} == {"net", "near_line", "clear_out", "clear_in"}


def test_sc1_comprobaciones_por_saque_en_0_199(serves_truth):
    fallos = {sv.seed: _check_serve(sv) for sv in serves_truth}
    fallos = {s: f for s, f in fallos.items() if f}
    assert not fallos, fallos


def test_sc1_control_negativo_un_bote_movido_5_cm_rompe_la_comprobacion(serves_truth):
    sv = next(s for s in serves_truth if s.kind != "net")
    assert _check_serve(sv) == []
    mal = replace(sv, bounce_xy=(sv.bounce_xy[0], sv.bounce_xy[1] + 0.05))
    assert _check_serve(mal)


def test_sc1_el_sacador_esta_a_mas_de_medio_metro_de_la_central(serves_truth):
    assert all(abs(sv.server_xy[0] - 5.0) >= 0.5 - 1e-12 for sv in serves_truth)
    assert all((sv.server_xy[0] < 5.0) == (sv.server_side == "left") for sv in serves_truth)


def test_simulate_serve_fps_invalido_y_arrastre():
    with pytest.raises(ValueError):
        simulate_serve(0, fps=0.0)
    with pytest.raises(ValueError):
        simulate_serve(0, fps=float("nan"))
    base = simulate_serve(5, detections=False)
    drag = simulate_serve(5, detections=False, drag_k=BALL_DRAG_K)
    assert drag.t_bounce != base.t_bounce  # la verdad es el bote real con arrastre
    assert drag.bounce_xy != base.bounce_xy
    assert drag.call in ("in", "out", "net")


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_simulate_serve_otros_fps(fps):
    for s in range(10):
        sv = simulate_serve(s, fps=fps, detections=False)
        assert sv.t_hit == pytest.approx(round(sv.t_hit * fps) / fps, abs=1e-12)
        assert abs(sv.t[1] - sv.t[0] - 1.0 / fps) < 1e-12
        assert _check_serve(sv) == []
