"""T-020: simulador de rallies completos (`padel.sim.simulate_rally`) contra su propia verdad exacta."""

from __future__ import annotations

import dataclasses
import functools
import json
import time

import numpy as np
import pytest
from ball_hashes import combined, rally_hashes, shot_hashes
from ball_scenarios import shots

from padel.detections_io import (
    DetectionsHeader,
    frame_from_dict,
    frame_to_dict,
    read_detections,
    write_detections,
)
from padel.sim import (
    END_CAUSES,
    NET_HEIGHT,
    SIM_VERSION,
    V_RUN,
    Camera,
    Rally,
    RallyEvent,
    simulate_rally,
    team_of,
    wall_height,
)

SEEDS = range(100)
EPS = 1e-9


@functools.lru_cache(maxsize=4)
def _seeds(n: int, detections: bool):
    """Las `n` primeras semillas (30 fps) y lo que tardó cada una; una vez por proceso. La verdad no depende
    de las detecciones, así que los tests de (a)-(c) las piden sin ellas (lo caro son las detecciones)."""
    out, times = [], []
    for s in SEEDS[:n]:
        t0 = time.process_time()
        out.append(simulate_rally(s, detections=detections))
        times.append(time.process_time() - t0)
    return out, times


def _hundred():
    """Las 100 semillas sin detecciones (una sola clave de caché)."""
    return _seeds(len(SEEDS), False)


def _other(team):
    return "T2" if team == "T1" else "T1"


def _hits(r):
    return [e for e in r.events if e.kind == "hit"]


def _segments(r):
    """(golpe anterior, golpe siguiente o None, eventos estrictamente entre ambos / hasta el fin)."""
    hits = _hits(r)
    for i, h in enumerate(hits):
        nxt = hits[i + 1] if i + 1 < len(hits) else None
        t_hi = nxt.t if nxt else r.t_end - EPS
        yield h, nxt, [e for e in r.events if h.t < e.t < t_hi and e.kind in ("bounce", "wall")]


# ---------------------------------------------------------------------------- comprobaciones (a)-(c)

def check_sc1(r):
    for h in _hits(r):
        k = round(h.t * r.fps)
        d = float(np.hypot(*(r.players_xy[h.player][k] - np.array(h.xyz[:2]))))
        assert d <= 1.0, (r.seed, h, d)
        assert (h.xyz[1] > 10.0) == (h.team == "T2"), (r.seed, h)  # golpea desde su mitad
        assert h.xyz == tuple(float(c) for c in r.ball_xyz[k]), (r.seed, h)  # el golpe está donde la pelota


def check_sc2(r):
    hits = _hits(r)
    assert len(hits) >= 2
    for i, h in enumerate(hits):
        assert h.team == team_of(h.player)
        if i:
            assert h.team == _other(hits[i - 1].team), (r.seed, i)


def check_sc3(r):
    for h, nxt, evs in _segments(r):
        recv = nxt.team if nxt else _other(h.team)
        bounces = [e for e in evs if e.kind == "bounce"]
        walls = [e for e in evs if e.kind == "wall"]
        assert len(bounces) <= 1, (r.seed, h.t)
        if bounces:
            b = bounces[0]
            assert (b.xyz[1] > 10.0) == (recv == "T2")
            assert all(w.t > b.t for w in walls)
        else:
            assert not walls
            if nxt:
                assert abs(nxt.xyz[1] - 10.0) <= 4.0 + EPS
        if nxt and evs:
            assert nxt.t - evs[-1].t >= 0.2 - EPS, (r.seed, h.t)


def _assert_net_clear(seed, p):
    """Todo cruce de y = 10 (por interpolación lineal entre fotogramas) pasa por encima de la red."""
    d = p[:, 1] - 10.0
    for i in np.nonzero(d[:-1] * d[1:] < 0)[0]:
        a = d[i] / (d[i] - d[i + 1])
        assert p[i, 2] + a * (p[i + 1, 2] - p[i, 2]) > NET_HEIGHT, (seed, i)


def check_sc4(r):
    live = r.t < r.t_end - EPS
    p = r.ball_xyz[live]
    assert (p[:, 0] >= -EPS).all() and (p[:, 0] <= 10 + EPS).all()
    assert (p[:, 1] >= -EPS).all() and (p[:, 1] <= 20 + EPS).all()
    assert (p[:, 2] >= -EPS).all()
    _assert_net_clear(r.seed, p)
    if r.end_cause != "net":
        _assert_net_clear(r.seed, r.ball_xyz)  # también la cola posterior a t_end
    else:
        sg = 1.0 if _hits(r)[-1].team == "T1" else -1.0  # el que golpea: T1 está en y<10 y manda hacia y>10
        tail = r.ball_xyz[r.t >= r.t_end - EPS]
        assert ((tail[:, 1] - 10.0) * sg <= EPS).all(), (r.seed, "la pelota cruza la red tras el evento net")
        net = [e for e in r.events if e.kind == "net"]
        assert len(net) == 1 and net[0].t - _hits(r)[-1].t >= 0.2 - EPS, (r.seed, net)
    for e in r.events:
        if e.kind == "wall" and e.t < r.t_end - EPS:
            assert e.xyz[2] <= wall_height(e.wall, e.xyz[1] if e.wall in ("left", "right") else e.xyz[0])


def test_sc4_control_negativo_cola_que_atraviesa_la_red():
    """Una cola mutada que cruza y = 10 a 0,5 m (< red) debe hacer fallar la comprobación de red."""
    r = next(x for x in _hundred()[0] if x.end_cause != "net")  # sin detecciones
    check_sc4(r)
    ball = r.ball_xyz.copy()
    ball[-2] = (5.0, 9.0, 0.5)
    ball[-1] = (5.0, 11.0, 0.5)
    with pytest.raises(AssertionError):
        check_sc4(dataclasses.replace(r, ball_xyz=ball))


def test_sc4_control_negativo_rama_net():
    """En una causa `net`, una cola que cruza la red o un evento net a < 0,2 s del último golpe hacen fallar."""
    r = next(x for x in _hundred()[0] if x.end_cause == "net")
    check_sc4(r)
    sg = 1.0 if _hits(r)[-1].team == "T1" else -1.0
    ball = r.ball_xyz.copy()
    ball[-1] = (5.0, 10.0 + 2.0 * sg, 1.0)  # al otro lado de la red tras el evento net
    with pytest.raises(AssertionError):
        check_sc4(dataclasses.replace(r, ball_xyz=ball))
    last_hit = _hits(r)[-1]
    evs = [dataclasses.replace(e, t=last_hit.t + 0.1) if e.kind == "net" else e for e in r.events]
    with pytest.raises(AssertionError):
        check_sc4(dataclasses.replace(r, events=evs))


V_BALL_MAX = 40.0  # m/s, cota holgada de la pelota (el máximo medido entre fotogramas es ~30,5 m/s)


def check_truth_vs_path(r, tail=True):
    """Los botes y paredes de la verdad (`r.events`) casan con la trayectoria muestreada `ball_xyz`, y al revés.

    (i) cada `bounce` (z == 0) y `wall` cae entre los fotogramas k = floor(t*fps) y k+1, a <= min(v_max/fps,
    1,5 x el mayor paso entre fotogramas vecinos) de ambos (el bote en el suelo; la pared sobre su plano).
    (ii) todo mínimo local de z (y toda inversión de Δx/Δy junto a x en {0,10} / y en {0,20}) que no esté a +-1
    fotograma de un golpe tiene un `bounce` (`wall`) en [t[k-1], t[k+1]]. Con `tail` se aplica también a la
    cola posterior a `t_end`; ahí un `out` deja la pelota en el suelo FUERA de la pista sin evento de bote
    (el simulador no modela ese bote), por lo que los mínimos fuera de [0,10]x[0,20] no se exigen."""
    n, fps, p = len(r.t), r.fps, r.ball_xyz
    lim = r.t[-1] + 1.0 if tail else r.t_end - EPS
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    for e in r.events:
        if e.kind not in ("bounce", "wall") or e.t > lim:
            continue
        k = int(np.floor(e.t * fps + 1e-9))
        assert k + 1 < n, (r.seed, e)
        local = 1.5 * step[max(0, k - 1):k + 2].max()
        for j in (k, k + 1):
            d = float(np.linalg.norm(p[j] - np.array(e.xyz)))
            assert d <= min(V_BALL_MAX / fps, local) + 1e-6, (r.seed, e, j, d)
        if e.kind == "bounce":
            assert abs(e.xyz[2]) <= EPS, (r.seed, e)
        else:
            axis, value = {"left": (0, 0.0), "right": (0, 10.0), "back_near": (1, 0.0), "back_far": (1, 20.0)}[e.wall]
            assert abs(e.xyz[axis] - value) <= 1e-6, (r.seed, e)
    hit_k = [round(e.t * fps) for e in r.events if e.kind == "hit"]
    z = p[:, 2]
    for k in range(1, n - 1):
        if r.t[k + 1] > lim:
            break
        if any(abs(k - h) <= 1 for h in hit_k):
            continue
        near = [e for e in r.events if r.t[k - 1] - EPS <= e.t <= r.t[k + 1] + EPS]
        in_court = 0 <= p[k, 0] <= 10 and 0 <= p[k, 1] <= 20
        if z[k] < z[k - 1] and z[k] <= z[k + 1] and in_court:
            assert any(e.kind == "bounce" for e in near), (r.seed, "bote sin evento", k)
        for ax, planes in ((0, (0.0, 10.0)), (1, (0.0, 20.0))):
            a = p[:, ax]
            if (a[k] - a[k - 1]) * (a[k + 1] - a[k]) < 0 and min(abs(a[k] - v) for v in planes) <= V_BALL_MAX / fps:
                assert any(e.kind == "wall" for e in near), (r.seed, "pared sin evento", ax, k)


def check_sc7(r):
    for name, xy in r.players_xy.items():
        assert np.isfinite(xy).all()
        v = np.hypot(*np.diff(xy, axis=0).T) * r.fps
        assert v.max() <= 8.0, (r.seed, name, v.max())
        assert v.max() <= V_RUN + 1e-6
        assert (xy[:, 1] < 10).all() if name in ("P1", "P2") else (xy[:, 1] > 10).all()


# ---------------------------------------------------------------------------- tarea 1: tipos

def test_wall_height_tramos():
    assert wall_height("back_near", 5.0) == 4.0 and wall_height("back_far", 0.0) == 4.0
    for wall in ("left", "right"):
        assert wall_height(wall, 0.0) == 4.0 and wall_height(wall, 1.99) == 4.0
        assert wall_height(wall, 2.0) == 3.0 and wall_height(wall, 10.0) == 3.0 and wall_height(wall, 18.0) == 3.0
        assert wall_height(wall, 18.01) == 4.0 and wall_height(wall, 20.0) == 4.0
    with pytest.raises(ValueError):
        wall_height("techo", 1.0)


def test_to_meta_ida_y_vuelta_por_json_con_rally_a_mano():
    cam = Camera.default()
    t = np.arange(3) / 30.0
    ball = np.array([[1.0, 2.0, 0.5], [1.1, 2.2, 0.4 + 1 / 3], [1.2, 2.4, 0.1]])
    pl = {n: np.array([[x, y]] * 3) + np.arange(3)[:, None] * 0.01 for n, (x, y) in
          zip(("P1", "P2", "P3", "P4"), [(2, 3), (7, 4), (3, 15), (6, 16)])}
    evs = [RallyEvent(0.0, "hit", (1.0, 2.0, 0.5), player="P1", team="T1"),
           RallyEvent(0.05, "wall", (0.0, 3.0, 1.0), wall="left"),
           RallyEvent(0.0667, "end", (1.2, 2.4, 0.1), team="T1", cause="net")]
    r = Rally(seed=3, fps=30.0, cam=cam, t=t, ball_xyz=ball, players_xy=pl, events=evs,
              end_cause="net", winner="T1", t_end=0.0667)
    meta = json.loads(json.dumps(r.to_meta()))
    back = Rally.from_meta(meta)
    assert back.frames is None and back.events == evs
    assert np.array_equal(back.ball_xyz, ball) and np.array_equal(back.t, t)
    assert all(np.array_equal(back.players_xy[k], pl[k]) for k in pl)
    assert np.array_equal(back.cam.K, cam.K) and np.array_equal(back.cam.R, cam.R)
    assert np.array_equal(back.cam.C, cam.C) and back.cam.width == cam.width
    assert (back.end_cause, back.winner, back.t_end, back.seed, back.fps) == ("net", "T1", 0.0667, 3, 30.0)
    assert back.to_meta() == meta


# ---------------------------------------------------------------------------- (a)-(c) con 100 semillas

# Las 100 semillas se recorren UNA sola vez (un único test, `test_sc1_a_sc9t_cien_semillas`): con xdist cada
# worker regenera lo que usa, y repartir SC1-SC7 en tests sueltos multiplicaba el coste (T-257).

def _sc5_cuatro_causas_y_ganador(rallies):
    counts = {c: sum(r.end_cause == c for r in rallies) for c in END_CAUSES}
    assert all(n >= 5 for n in counts.values()), counts
    for r in rallies:
        ends = [e for e in r.events if e.kind == "end"]
        assert len(ends) == 1 and abs(ends[0].t - r.t_end) <= EPS and ends[0].cause == r.end_cause
        last = _hits(r)[-1].team
        assert r.winner == (last if r.end_cause == "double_bounce" else _other(last)), r.seed
        assert ends[0].team == r.winner
        assert [e.t for e in r.events] == sorted(e.t for e in r.events)
        assert r.end_cause in END_CAUSES


def check_end_event(r):
    """El evento que cierra el punto coincide con su causa (altura de pared, mitad del receptor)."""
    cause_kind = {"net": "net", "out": "out", "direct_wall": "wall"}.get(r.end_cause, "bounce")
    at_end = [e for e in r.events if abs(e.t - r.t_end) <= EPS and e.kind == cause_kind]
    assert at_end, (r.seed, r.end_cause)
    e = at_end[0]
    sg = 1 if _hits(r)[-1].team == "T1" else -1  # T1 golpea hacia y > 10; el receptor está en esa mitad
    along = e.xyz[1] if e.wall in ("left", "right") else e.xyz[0]
    if e.wall is not None:  # la etiqueta de pared casa con la coordenada
        axis, value = {"left": (0, 0.0), "right": (0, 10.0), "back_near": (1, 0.0), "back_far": (1, 20.0)}[e.wall]
        assert abs(e.xyz[axis] - value) <= 1e-6, (r.seed, e)
    if r.end_cause == "net":
        assert e.xyz[1] == 10.0 and 0.3 <= e.xyz[2] <= 0.8
    if r.end_cause == "out":
        assert e.wall and e.xyz[2] > wall_height(e.wall, along)
        assert (e.xyz[1] - 10.0) * sg > 0, (r.seed, e)
    if r.end_cause == "direct_wall":
        assert not any(b.kind == "bounce" and _hits(r)[-1].t < b.t < r.t_end - EPS for b in r.events)
        assert 0 < e.xyz[2] <= wall_height(e.wall, along), (r.seed, e)
        assert (e.xyz[1] - 10.0) * sg > 0, (r.seed, e)
    if r.end_cause == "double_bounce":
        entre = [b for b in r.events if b.kind == "bounce" and _hits(r)[-1].t < b.t < r.t_end - EPS]
        assert len(entre) == 1, (r.seed, len(entre))  # el de cierre es el segundo bote
        assert (e.xyz[1] - 10.0) * sg > 0, (r.seed, e)


def _sc5_evento_causa_coherente(rallies):
    for r in rallies:
        check_end_event(r)


def _con_evento_final(r, **cambios):
    """Copia de `r` con el evento de cierre (el de la causa en `t_end`) modificado."""
    cause_kind = {"net": "net", "out": "out", "direct_wall": "wall"}.get(r.end_cause, "bounce")
    evs = [dataclasses.replace(e, **cambios) if abs(e.t - r.t_end) <= EPS and e.kind == cause_kind else e
           for e in r.events]
    return dataclasses.replace(r, events=evs)


def test_sc5_control_negativo_el_oraculo_detecta_el_evento_final_incoherente():
    rallies, _ = _hundred()
    for cause in ("direct_wall", "out", "double_bounce"):
        r = next(x for x in rallies if x.end_cause == cause)
        check_end_event(r)  # el rally íntegro pasa
        cause_kind = {"out": "out", "direct_wall": "wall"}.get(cause, "bounce")
        e = next(e for e in r.events if abs(e.t - r.t_end) <= EPS and e.kind == cause_kind)
        x, y, z = e.xyz
        wrong_y = 10.0 - (y - 10.0)  # la mitad contraria
        with pytest.raises(AssertionError):
            check_end_event(_con_evento_final(r, xyz=(x, wrong_y, z)))
        if cause == "direct_wall":
            along = y if e.wall in ("left", "right") else x
            with pytest.raises(AssertionError):
                check_end_event(_con_evento_final(r, xyz=(x, y, wall_height(e.wall, along) + 0.5)))
            with pytest.raises(AssertionError):  # cota inferior 0 < z
                check_end_event(_con_evento_final(r, xyz=(x, y, 0.0)))
        if cause == "out":
            along = y if e.wall in ("left", "right") else x
            with pytest.raises(AssertionError):  # `out` debe quedar por encima de la pared
                check_end_event(_con_evento_final(r, xyz=(x, y, wall_height(e.wall, along) - 0.5)))
        if cause == "double_bounce":  # el cierre sería el primer y único bote
            sin_primero = [b for b in r.events
                           if not (b.kind == "bounce" and _hits(r)[-1].t < b.t < r.t_end - EPS)]
            with pytest.raises(AssertionError):
                check_end_event(dataclasses.replace(r, events=sin_primero))
        if e.wall is not None:  # etiqueta de pared que no casa con la coordenada
            otra = {"left": "right", "right": "left", "back_near": "back_far", "back_far": "back_near"}[e.wall]
            with pytest.raises(AssertionError):
                check_end_event(_con_evento_final(r, wall=otra))


def _sc6_duracion(rallies):
    for r in rallies:
        d = r.t_end - _hits(r)[0].t
        assert 2.0 <= d <= 30.0, (r.seed, d)


def test_sc8_misma_semilla_mismo_rally():
    for s in (3, 7):
        a = simulate_rally(s)
        simulate_rally(s + 1)
        b = simulate_rally(s)
        assert np.array_equal(a.t, b.t) and np.array_equal(a.ball_xyz, b.ball_xyz)
        assert all(np.array_equal(a.players_xy[k], b.players_xy[k]) for k in a.players_xy)
        assert a.to_meta() == b.to_meta()
        assert [frame_to_dict(f) for f in a.frames] == [frame_to_dict(f) for f in b.frames]
    assert not np.array_equal(simulate_rally(3).ball_xyz, simulate_rally(4).ball_xyz)


def test_sc8_la_verdad_no_depende_del_ruido_ni_de_las_detecciones():
    a = simulate_rally(11, detections=False)
    b = simulate_rally(11, noise_px=5.0, drop=0.3, keypoints=True)
    assert a.frames is None and b.frames is not None
    assert a.to_meta() == b.to_meta()


def test_oraculo_trayectoria_control_negativo_bote_desplazado_o_quitado():
    """Mover 3 fotogramas un bote/pared, o quitarlo de `r.events`, hace fallar el oráculo de trayectoria."""
    rallies, _ = _hundred()
    quitados = {"bounce": [0, 0], "wall": [0, 0]}
    for r in rallies[:20]:
        check_truth_vs_path(r)
        for i, e in enumerate(r.events):
            if e.kind not in ("bounce", "wall") or e.t >= r.t_end - EPS:
                continue
            if any(abs(h.t - e.t) < 0.5 for h in _hits(r)):  # junto a un golpe, 3 fotogramas caben en la cota
                continue
            mover = dataclasses.replace(e, t=e.t + 3 / r.fps)
            with pytest.raises(AssertionError):
                check_truth_vs_path(dataclasses.replace(r, events=r.events[:i] + [mover] + r.events[i + 1:]))
            quitados[e.kind][1] += 1
            try:
                check_truth_vs_path(dataclasses.replace(r, events=r.events[:i] + r.events[i + 1:]))
            except AssertionError:
                quitados[e.kind][0] += 1
    assert quitados["bounce"][0] == quitados["bounce"][1] > 20, quitados  # todo bote quitado se detecta
    assert quitados["wall"][0] >= 0.9 * quitados["wall"][1] > 20, quitados  # la inversión puede caer junto a un golpe


@pytest.mark.parametrize("fps", [0.0, -30.0, float("nan"), float("inf")])
def test_fps_invalido_da_value_error(fps):
    with pytest.raises(ValueError, match="fps"):
        simulate_rally(1, fps=fps, detections=False)


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_sc8b_otros_fps(fps):
    for s in range(10):
        r = simulate_rally(s, fps=fps, detections=False)
        assert np.allclose(r.t, np.arange(len(r.t)) / fps)
        check_sc1(r)
        check_sc2(r)
        check_sc3(r)
        check_sc4(r)
        check_truth_vs_path(r)
        check_sc7(r)


# ---------------------------------------------------------------------------- (d) e (e)

def test_sc9_escritura_y_relectura_con_verdad_en_meta(tmp_path):
    r = simulate_rally(5, noise_px=1.0, drop=0.1)
    cam = r.cam
    path = tmp_path / "r.jsonl"
    write_detections(path, DetectionsHeader(r.fps, (cam.width, cam.height), {"sim_truth": r.to_meta()}),
                     r.frames)
    header, frames = read_detections(path)
    assert header.fps == r.fps and header.image_size == (cam.width, cam.height)
    assert len(frames) == len(r.frames)
    for f0, f1 in zip(r.frames, frames):
        assert frame_to_dict(f1) == frame_to_dict(frame_from_dict(frame_to_dict(f0)))
        if f0.ball is None:
            assert f1.ball is None
        else:
            assert abs(f0.ball.u - f1.ball.u) <= 0.0005 and abs(f0.ball.v - f1.ball.v) <= 0.0005
        assert len(f0.players) == len(f1.players) == 4
        for p0, p1 in zip(f0.players, f1.players):
            assert np.allclose(p0.bbox, p1.bbox, atol=0.0005)
    back = Rally.from_meta(header.meta["sim_truth"])
    assert np.array_equal(back.t, r.t) and np.array_equal(back.ball_xyz, r.ball_xyz)
    assert all(np.array_equal(back.players_xy[k], r.players_xy[k]) for k in r.players_xy)
    assert back.events == r.events and back.to_meta() == r.to_meta()
    assert sum(f.ball is None for f in r.frames) > 0  # pérdidas del 10 %


def test_sc1_a_sc9t_cien_semillas():
    """SC1-SC7 sobre las 100 semillas, generadas una sola vez y sin detecciones (la verdad no las usa)."""
    rallies, _ = _hundred()
    for r in rallies:
        check_sc1(r)
        check_sc2(r)
        check_sc3(r)
        check_sc4(r)
        check_truth_vs_path(r)
        check_sc7(r)
    _sc5_cuatro_causas_y_ganador(rallies)
    _sc5_evento_causa_coherente(rallies)
    _sc6_duracion(rallies)


def test_sc9_sc9t_veinte_semillas_con_detecciones():
    """Con drop = 0 hay fotogramas sin pelota sólo porque la detección cae fuera de la imagen (SC9); se mide
    lo que tarda cada rally con detecciones (SC9t). 20 semillas y no 100 por tiempo de gate."""
    rallies, times = _seeds(20, True)
    n_none = sum(f.ball is None for r in rallies for f in r.frames)
    assert n_none > 0
    for r in rallies:
        for f, xyz in zip(r.frames, r.ball_xyz):
            if f.ball is None:
                uv = r.cam.project(xyz)[0]
                behind = ((xyz - r.cam.C) @ r.cam.R.T)[2] <= 0
                assert behind or not (-6 <= uv[0] < r.cam.width + 6 and -6 <= uv[1] < r.cam.height + 6)
            else:
                assert 0 <= f.ball.u < r.cam.width and 0 <= f.ball.v < r.cam.height
    worst = max(times)
    print(f"SC9t: peor rally {worst:.4f} s, media {np.mean(times):.4f} s, None={n_none}")
    assert worst < 1.0, worst  # peor caso medido ~0,08 s (process_time): >10x de margen


# T-027 SC1: huellas calculadas en `origin/main` ANTES de añadir el arrastre a `simulate_ball`. Una por caso:
# SHA-256 de (SHA-256 de `xyz` redondeado a 1e-6 + SHA-256 de los eventos en JSON, también redondeados): el último
# bit de las funciones transcendentes cambia entre macOS y Linux, así que una huella bit a bit fallaba en la CI.
# Ver `tests/ball_hashes.py`.
_SC1_SHOTS = (
    "19339972b6d0566bbbe6b232609c675fd3fe39edbb18bcae521cc34ea828130c",
    "02e9cdbd69c15b9f5fefd8f23fc9b48c6b45ab9da820ddd99438a530508293c9",
    "ebefa4c19dc334246b7a90a075f6d0c29aeb6371e5cbc162159514dc62ff03c1",
    "e45092f19aeb242f424d9ccc7b8e6d488a4f2ad264d86af1f69511b1fc9d7c04",
    "b3bde3e79b59cb6fc03ef14bbe8ec5afe6db421d938abc5a637e6bf3f0391d1c",
    "5421846df1072860a106f0123437217845de76e67b544e6e99be60f2304668cf",
    "d5d468b78871147b80a03febb8b745007549a4104e0f187fe80e8c673d15cc71",
    "29fa3663346b6d2043cfefffad23702a894f927eb8ff51594278fdc6a97d8c44",
    "4575f2f0feb277448545b66e44a3ba47e9e52880c577dee740b605bd20786b42",
    "30dfb5d9eb5c33d569b1ed5ed7e0b6a24cfa3f02bfd0e4dd48a7af69537a07cc",
    "ce28d217c0ea9225cd7f570ea5b57c7f3f40753a147e26f01022acab4ae37e68",
    "a181fa34575f4b2ccc86006074ab11c214fbff6aa491684019fa798b67c339d9",
    "73504d6b8bea798037a55e3d727fae1870b0a82925944980e59d5caf7ef65381",
    "613d5d32bc35222662d6b357487060e269d4a45e62ceaf09b38b79ce3fcdf532",
    "9bba5f4c39199c4572b6d277fd367372c65a0019b8108e1ddd045e409effc29a",
    "68b330e9c4394695bfbb663e77fe415b635ebecd23ed4a16bfea172875d8d9e0",
    "519d9e0cd03b3e65d48ebfbb78c8cc479fa1dc70aec5dfac3df1f206b3afd2f4",
    "02c1b1aadbad591ea4afd8c0680cbd417dda5c4dc815363fcf97c2b11349085c",
    "f7641073fddf2439ab2bc2da0344e78ecb46cd8268ba283e2fb74e5e619e3b9d",
    "410ceea81cd66889299297fc87012f5a9fb176616db89e27d378311445104774",
)
_SC1_RALLIES = (
    "b1e17005570afa4b47973ae375cfc2ad51088b94d6e0ae2785005c7da0512100",
    "59c582ca6c2a5262dcadc3b47fefea5f8186a2b00f76ff40f8c5ddad28629ad2",
    "a6ea899a574579ec1bd015b2fe72d49c3b3a4a2d28705a634805c67aab972c10",
)


def test_t027_sc1_truth_without_drag_is_bit_identical_to_main():
    """T-027 SC1: con el arrastre apagado (por defecto) la verdad de `simulate_ball` (los 20 tiros de
    `shots(20, seed=0)`) y de `simulate_rally` (semillas 0-2) es bit a bit la de `origin/main`."""
    assert SIM_VERSION == 1
    assert tuple(combined(shot_hashes(shots(20, seed=0)))) == _SC1_SHOTS
    rallies = [simulate_rally(s, detections=False) for s in range(3)]
    assert tuple(combined(rally_hashes(rallies))) == _SC1_RALLIES
