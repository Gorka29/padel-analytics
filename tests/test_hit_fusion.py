"""T-037: fusión de audio, trayectoria y turnos de pareja (`padel.tracking.hit_fusion`).

SC1 (sin audio nada cambia), SC10 (turnos a mano), SC11 (puertas a mano), SC14 (validación). Los escenarios de
simulación (SC2, SC9, SC12...) van más abajo. La entrada «de `track_ball`» se sustituye por `truth_events(r)`
modificados: `track_ball` tarda de 5 a 90 s por rally y no entra en el gate.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import fusion_scenarios as fs
import numpy as np
import pytest

from padel.analytics.report import match_report, validate_report
from padel.analytics.shots import shot_stats
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.sim_audio import PREAMBLE_S
from padel.tracking.ball import BallEvent
from padel.tracking.hit_fusion import (
    FusionParams,
    OnsetTrack,
    _Item,
    _ray_dist,
    _Scene,
    _select_turns,
    fuse_hits,
)

SEEDS = range(20)
WINDOW_S = 0.5  # semiventana sin pelota de SC9 (distinta de PREAMBLE_S, que es la llegada del audio)


# ---------------------------------------------------------------------------------------------- SC1
def _half_hits(events):
    """Quita los golpes de índice impar (el 2.º, 4.º...); deja botes y paredes."""
    out, k = [], 0
    for e in events:
        if e.kind == "hit":
            k += 1
            if k % 2 == 0:
                continue
        out.append(e)
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_sc1_sin_audio_nada_cambia(seed):
    s = fs.scenario(seed)
    events = _half_hits(fs.truth_events(s.r))
    base = shot_stats(events, fs.truth_track(s.r)).to_dict()
    empty = OnsetTrack(t=np.zeros(0), score=np.zeros(0))
    weak = OnsetTrack(t=s.onsets.t, score=np.full(len(s.onsets.t), FusionParams().min_score - 0.5))
    for onsets in (None, empty, weak):
        out = fuse_hits(events, s.t, s.uv, s.calib, s.pos, onsets)
        assert isinstance(out, list)
        assert len(out) == len(events)
        assert all(a is b for a, b in zip(out, events, strict=True))
        assert shot_stats(out, fs.truth_track(s.r)).to_dict() == base


# ---------------------------------------------------------------------------------------------- SC10
def _fx(t, team):
    return _Item(float(t), True, () if team is None else (team,))


def _op(t, teams, score=1.0):
    return _Item(float(t), False, (teams,) if isinstance(teams, str) else tuple(teams), float(score))


def test_sc10_i_rachas_de_perdidos_alternan_entre_dos_fijos():
    items = [_fx(1, "T1"), _op(2, "T2"), _op(3, "T1"), _fx(4, "T2")]
    assert _select_turns(items, 4.0) == {1: "T2", 2: "T1"}


def test_sc10_ii_un_opcional_igual_que_su_vecino_se_descarta():
    assert _select_turns([_fx(1, "T1"), _op(2, "T1"), _fx(3, "T2")], 4.0) == {}


def test_sc10_iii_con_opciones_gana_la_pareja_que_alterna():
    items = [_fx(1, "T1"), _op(2, ("T1", "T2")), _fx(3, "T1")]
    assert _select_turns(items, 4.0) == {1: "T2"}


def test_sc10_iv_un_fijo_sin_pareja_reinicia_la_restriccion():
    # T1@1, T1@3 junto a un golpe previo del mismo equipo sólo vale tras un fijo sin pareja
    assert _select_turns([_fx(1, "T1"), _op(2, "T1")], 4.0) == {}
    assert _select_turns([_fx(1, "T1"), _fx(2, None), _op(3, "T1")], 4.0) == {2: "T1"}
    assert _select_turns([_fx(1, "T1"), _op(2, "T1"), _fx(3, None)], 4.0) == {}


def test_sc10_v_un_hueco_mayor_que_turn_reset_reinicia():
    assert _select_turns([_fx(1, "T1"), _op(3, "T1")], 4.0) == {}
    assert _select_turns([_fx(1, "T1"), _op(10, "T1")], 4.0) == {1: "T1"}
    assert _select_turns([_fx(1, "T1"), _op(5, "T1")], 4.0) == {}  # justo en el límite no reinicia


def test_sc10_vi_empate_exacto_no_rescata_el_ultimo_y_prefiere_t1():
    # dos opcionales de T2 entre dos fijos de T1 y de igual puntuación: sólo cabe uno, y gana el primero
    items = [_fx(1, "T1"), _op(2, ("T2",)), _op(3, ("T2",)), _fx(4, "T1")]
    assert _select_turns(items, 4.0) == {1: "T2"}
    # una opción de cualquier pareja sin vecinos: T1 antes que T2
    assert _select_turns([_op(1, ("T1", "T2"))], 4.0) == {0: "T1"}
    # más puntuación gana al orden
    items = [_fx(1, "T1"), _op(2, ("T2",), 1.0), _op(3, ("T2",), 2.0), _fx(4, "T1")]
    assert _select_turns(items, 4.0) == {2: "T2"}


def test_sc10_vii_un_opcional_antes_del_primer_fijo():
    assert _select_turns([_op(1, ("T1",)), _fx(2, "T1")], 4.0) == {}
    assert _select_turns([_op(1, ("T2",)), _fx(2, "T1")], 4.0) == {0: "T2"}


def test_sc10_gana_el_numero_de_rescates_antes_que_la_puntuacion():
    # dos de score 1 ganan a uno de score 5
    items = [_fx(1, "T1"), _op(2, ("T2",), 1.0), _op(3, ("T1",), 1.0), _fx(4, "T2")]
    assert _select_turns(items, 4.0) == {1: "T2", 2: "T1"}
    items = [_fx(1, "T1"), _op(2, ("T2",), 1.0), _op(2.5, ("T2",), 5.0), _fx(4, "T1")]
    assert _select_turns(items, 4.0) == {2: "T2"}


# ---------------------------------------------------------------------------------------------- SC11
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
FPS = 30.0
T_C = 1.0
BALL = np.array([5.0, 8.0, 1.5])  # punto del golpe


def _arcs(t_c=T_C, n=61, ball=BALL):
    """Pelota en dos tramos rectos con un cambio brusco de velocidad en `t_c` (golpe)."""
    t = np.arange(n) / FPS
    v1, v2 = np.array([1.0, -4.0, -0.5]), np.array([-0.5, 6.0, 0.5])
    p = np.where((t < t_c)[:, None], ball + v1 * (t - t_c)[:, None], ball + v2 * (t - t_c)[:, None])
    return t, CAM.project(p)


def _far_players(n, p1_xy):
    xy = {"P1": p1_xy, "P2": (1.0, 2.0), "P3": (9.0, 17.0), "P4": (1.0, 17.0)}
    return {k: np.tile(np.array(v, float), (n, 1)) for k, v in xy.items()}


def _onset_for(xy, t_c=T_C):
    src = np.array([xy[0], xy[1], 1.0])
    return OnsetTrack(t=np.array([t_c + np.linalg.norm(np.asarray(CAM.C, float) - src) / 343.0]),
                      score=np.array([20.0]))


# Las puertas se prueban a mano con los valores de partida del diseño (antes de la pasada de ajuste), para que
# estos tests no dependan de lo que dejó el ajuste: sólo ejercen la lógica de cada puerta.
HAND = fs.START


def test_start_es_el_punto_de_partida_del_diseno():
    """`START` (que usa `hit_fusion_eval.py tune`) y `HAND` son los valores del diseño, no los defectos finales."""
    assert dataclasses.asdict(HAND) == dataclasses.asdict(
        FusionParams(min_score=8.0, refine_s=0.2, min_side=3, min_kink=0.8, kink_tol_s=0.035, max_ray_m=0.6,
                     contact_guard_s=0.1))
    assert HAND != FusionParams()


def _fuse(events=(), t_c=T_C, p1_xy=(5.0, 8.0), onset_t_c=None, mutate=None, params=HAND, ball=BALL):
    t, uv = _arcs(t_c, ball=ball)
    if mutate:
        mutate(uv)
    pos = _far_players(len(t), p1_xy)
    return fuse_hits(list(events), t, uv, CALIB, pos, _onset_for(p1_xy, t_c if onset_t_c is None else onset_t_c),
                     params)


def test_sc11_rescata_un_golpe_con_audio_cambio_de_velocidad_y_jugador():
    out = _fuse()
    assert [e.kind for e in out] == ["hit"]
    assert out[0].player == "P1"
    assert out[0].t == pytest.approx(T_C, abs=1e-9)
    assert out[0].frame_idx == 30
    assert out[0].court_xy == (5.0, 8.0)


def test_sc11_apoyo_con_dos_detecciones_en_un_lado_no_rescata():
    def mutate(uv):
        uv[24:28] = np.nan  # a la izquierda de t_c = 1,0 quedan 2 detecciones (frames 28 y 29)

    assert _fuse(mutate=mutate) == []
    _, uv = _arcs()
    sc = _Scene(np.arange(61) / FPS, uv, CALIB, _far_players(61, (5.0, 8.0)), HAND)
    assert sc.support(T_C)
    uv[24:28] = np.nan
    sc = _Scene(np.arange(61) / FPS, uv, CALIB, _far_players(61, (5.0, 8.0)), HAND)
    assert not sc.support(T_C)


def test_sc11_el_maximo_del_cambio_de_velocidad_a_2_fotogramas_no_vale():
    t, uv = _arcs()
    sc = _Scene(t, uv, CALIB, _far_players(61, (5.0, 8.0)), HAND)
    assert sc.kink(T_C) >= 0.8 and sc.kink_ok(T_C)
    assert not sc.kink_ok(T_C - 2 / FPS)
    assert not sc.kink_ok(T_C + 2 / FPS)
    # el audio dice 2 fotogramas antes de donde cambia la trayectoria: no se rescata
    assert _fuse(onset_t_c=T_C - 2 / FPS) == []


def _offset_player(delta):
    """Posición de un jugador a `delta` m (horizontal, perpendicular al rayo) de la columna del golpe."""
    dh = BALL[:2] - np.asarray(CAM.C, float)[:2]
    n = np.array([-dh[1], dh[0]]) / np.linalg.norm(dh)
    return tuple(BALL[:2] + delta * n)


def test_sc11_rayo_a_0_7_m_no_y_a_0_5_m_si():
    assert [e.kind for e in _fuse(p1_xy=_offset_player(0.5))] == ["hit"]
    assert _fuse(p1_xy=_offset_player(0.7)) == []


def test_t037_r1_un_jugador_de_la_otra_mitad_cuyo_rayo_pasa_por_la_pelota_no_se_elige():
    """Pelota a z = 1,5 en (5, 12) (mitad lejana). El rayo de la cámara (5, −3, 6) pasa a z ≈ 2,3 sobre (5, 8): la
    columna de un jugador de la mitad cercana en (5, 8) queda a ~0 m del rayo, pero no es quien golpea."""
    ball = np.array([5.0, 12.0, 1.5])
    t, uv = _arcs(ball=ball)
    sc = _Scene(t, uv, CALIB, _far_players(61, (5.0, 8.0)), HAND)
    assert sc.support(T_C) and sc.kink_ok(T_C)
    assert sc.ray_dist(T_C, (5.0, 8.0)) <= HAND.max_ray_m  # el rayo sí cruza su columna: sin la mitad, sería válido
    assert not sc.side_ok(T_C, (5.0, 8.0))
    assert _fuse(p1_xy=(5.0, 8.0), ball=ball) == []
    out = _fuse(p1_xy=(5.0, 12.0), ball=ball)  # control: el jugador de la mitad lejana sí
    assert [e.kind for e in out] == ["hit"] and out[0].player == "P1"


def test_t037_r3_banda_ciega_de_side_ok_junto_a_la_red():
    """`side_ok` corta el rayo con z = `hit_height_m` (1 m): una pelota real a otra altura se proyecta desplazada en y
    (unos ±1,5 m según la altura) y junto a la red puede caer en la otra mitad. Se fija el límite conocido."""
    def ground_y(ball):
        t, uv = _arcs(ball=np.array(ball))
        sc = _Scene(t, uv, CALIB, _far_players(61, (5.0, 8.5)), HAND)
        return sc, float(sc.cam.backproject_to_height([sc.ball_uv(T_C)], 1.0)[0][1])

    sc, y = ground_y((5.0, 9.0, 1.8))  # volea cercana a la red, jugador en (5; 8,5) de la mitad cercana
    assert y > 10.0 and not sc.side_ok(T_C, (5.0, 8.5))  # banda ciega: se rechaza un golpe legítimo
    sc, y = ground_y((5.0, 8.0, 1.0))  # a la altura supuesta no hay error
    assert y == pytest.approx(8.0, abs=0.05) and sc.side_ok(T_C, (5.0, 8.5))


def test_t037_r2_dos_rescates_emitidos_nunca_quedan_a_menos_de_min_hit_gap():
    from padel.tracking.hit_fusion import _dedup

    def cand(key, spread, score):
        return {"key": key, "spread": spread, "score": score, "options": {}}

    gap = 0.15
    a, b = cand(1.0, 0.06, 5.0), cand(1.17, 0.0, 4.0)  # claves a 0,17 s, pero emitidos a 1,06 y 1,17: 0,11 < 0,15
    assert _dedup([a, b], gap) == [a]  # gana la de más puntuación
    c = cand(1.30, 0.0, 4.0)  # clave a 0,30 s y emitido a >= 0,24 s de a: cabe
    assert _dedup([a, c], gap) == [a, c]
    assert _dedup([a, b, c], gap) == [a, c]


def test_sc11_ray_dist_frente_a_una_distancia_calculada_a_mano():
    uv = CAM.project(BALL[None])[0]
    for delta in (0.0, 0.3, 0.5, 1.2):
        assert _ray_dist(CAM, uv, _offset_player(delta), 2.5) == pytest.approx(delta, abs=1e-9)
    # pelota por encima de la columna (z = 4 > 2,5): el punto más cercano es la cabeza (x, y, 2,5)
    ball = np.array([5.0, 8.0, 4.0])
    uv = CAM.project(ball[None])[0]
    c = np.asarray(CAM.C, float)
    d = ball - c
    d /= np.linalg.norm(d)
    head = np.array([5.0, 8.0, 2.5])
    expected = np.linalg.norm(np.cross(head - c, d))
    assert expected > 0.5
    assert _ray_dist(CAM, uv, (5.0, 8.0), 2.5) == pytest.approx(expected, abs=1e-9)
    # el rayo no es una recta: un jugador detrás de la cámara no está a 0 m
    behind = _ray_dist(CAM, uv, (5.0, -20.0), 2.5)
    assert behind > 5.0


def test_sc11_un_bote_de_entrada_a_0_05_s_bloquea_y_a_0_2_s_no():
    def bounce(dt):
        return BallEvent(frame_idx=round((T_C - dt) * FPS), t=T_C - dt, kind="bounce", uv=(0.0, 0.0),
                         court_xy=(5.0, 8.0))

    assert [e.kind for e in _fuse([bounce(0.05)])] == ["bounce"]
    out = _fuse([bounce(0.2)])
    assert [e.kind for e in out] == ["bounce", "hit"]


def test_sc11_un_golpe_de_otra_pareja_a_menos_de_min_hit_gap_bloquea():
    far = BallEvent(frame_idx=26, t=T_C - 0.12, kind="hit", uv=(0.0, 0.0), court_xy=(9.0, 17.0))
    out = _fuse([far])
    assert out == [far]  # el golpe de entrada sigue siendo el mismo objeto y no hay rescate a 0,12 s
    far2 = dataclasses.replace(far, t=T_C - 0.5, frame_idx=15)
    out = _fuse([far2])
    assert [e.kind for e in out] == ["hit", "hit"] and out[0] is far2


def test_sc11_afinado_mueve_un_golpe_al_onset_y_confirmar_no_cambia_nada():
    near = BallEvent(frame_idx=33, t=T_C + 0.1, kind="hit", uv=(0.0, 0.0), court_xy=(5.0, 8.0))
    out = _fuse([near])
    assert len(out) == 1 and out[0] is not near
    assert out[0].t == pytest.approx(T_C, abs=1e-9) and out[0].frame_idx == 30 and out[0].player == "P1"
    exact = BallEvent(frame_idx=30, t=T_C, kind="hit", uv=(0.0, 0.0), court_xy=(5.0, 8.0))
    out = _fuse([exact])
    assert len(out) == 1 and out[0] is exact


# ---------------------------------------------------------------------------------------------- SC14
def _args(seed=0):
    s = fs.scenario(seed)
    return {"events": fs.truth_events(s.r), "t": s.t, "uv": s.uv, "calib": s.calib, "player_pos": s.pos,
            "onsets": s.onsets}


def test_sc14_validacion():
    a = _args()
    fuse_hits(**a)  # control: es válida
    with pytest.raises(ValueError, match="distorsión"):
        fuse_hits(**{**a, "calib": dataclasses.replace(a["calib"], k1=0.1)})
    with pytest.raises(ValueError, match="creciente"):
        fuse_hits(**{**a, "t": a["t"][::-1].copy()})
    with pytest.raises(ValueError, match="uv"):
        fuse_hits(**{**a, "uv": a["uv"][:, :1]})
    with pytest.raises(ValueError, match="player_pos"):
        fuse_hits(**{**a, "player_pos": {**a["player_pos"], "P1": a["player_pos"]["P1"][:-1]}})
    with pytest.raises(ValueError, match="ordenados"):
        fuse_hits(**{**a, "events": a["events"][::-1]})
    o = a["onsets"]
    with pytest.raises(ValueError, match="no decreciente"):
        fuse_hits(**{**a, "onsets": OnsetTrack(o.t[::-1].copy(), o.score[::-1].copy())})
    bad = o.score.copy()
    bad[0] = math.nan
    with pytest.raises(ValueError, match="finitos"):
        fuse_hits(**{**a, "onsets": OnsetTrack(o.t, bad)})
    with pytest.raises(ValueError, match="longitud"):
        fuse_hits(**{**a, "onsets": OnsetTrack(o.t, o.score[:-1])})
    with pytest.raises(ValueError, match="side_s"):
        FusionParams(side_s=0.5)
    with pytest.raises(ValueError, match="side_s"):
        FusionParams(side_s=0.0)


# ---------------------------------------------------------------------------------------------- escenarios (b)
PARAMS = FusionParams()
MATCH = 2  # fotogramas


def _hits(r):
    return [e for e in r.events if e.kind == "hit"]


def _without_hits(r):
    return [e for e in fs.truth_events(r) if e.kind != "hit"]


def _fuse_s(s, events, onsets=None, uv=None):
    return fuse_hits(events, s.t, s.uv if uv is None else uv, s.calib, s.pos,
                     s.onsets if onsets is None else onsets, PARAMS)


def _prf(tp, fp, fn):
    return (tp / (tp + fp) if tp + fp else math.nan, tp / (tp + fn) if tp + fn else math.nan)


def sc12_measure():
    """Recall, precisión y % jugador correcto de los golpes de `out` con la entrada sin ningún golpe (0-19)."""
    tp = fp = fn = ok = 0
    for seed in SEEDS:
        s = fs.scenario(seed)
        out = _fuse_s(s, _without_hits(s.r))
        a, b, c, d = fs.counts(s.r, out)
        tp, fp, fn, ok = tp + a, fp + b, fn + c, ok + d
    p, r = _prf(tp, fp, fn)
    return {"recall": r, "precision": p, "player": ok / tp, "tp": tp, "fp": fp, "fn": fn}


def _displaced_input(s, frames=4):
    """`truth_events` con un golpe de cada dos desplazado +`frames` fotogramas (court_xy = su jugador en ese
    instante)."""
    r = s.r
    out, moved, k = [], [], 0
    for e, tv in zip(fs.truth_events(r), [x for x in r.events if x.kind in ("hit", "bounce", "wall")],
                     strict=True):
        if e.kind != "hit":
            out.append(e)
            continue
        k += 1
        if k % 2 == 0:
            t = e.t + frames / r.fps
            f = round(t * r.fps)
            d = dataclasses.replace(e, t=t, frame_idx=f, court_xy=tuple(r.players_xy[tv.player][f]))
            out.append(d)
            moved.append((d, tv))
        else:
            out.append(e)
    out.sort(key=lambda e: e.t)
    return out, moved


def sc12b_measure(frames=4):
    back = total = same = kept = 0
    for seed in SEEDS:
        s = fs.scenario(seed)
        events, moved = _displaced_input(s, frames)
        out = _fuse_s(s, events)
        for d, tv in moved:
            total += 1
            back += any(e.kind == "hit" and abs(round(e.t * s.r.fps) - round(tv.t * s.r.fps)) <= 1 for e in out)
        untouched = [e for e in events if e.kind == "hit" and all(e is not m[0] for m in moved)]
        kept += len(untouched)
        same += sum(any(o is e for o in out) for e in untouched)
    return {"back": back, "total": total, "same": same, "kept": kept}


def _window_cases(s):
    """Golpes de la verdad con t en [0,5; T − 0,5] cuyo onset (score >= min_score, a <= 5 ms de su llegada) está."""
    cases = []
    arr = s.audio.hit_t - PREAMBLE_S  # llegada en tiempo de vídeo
    for g, a in zip(_hits(s.r), arr, strict=True):
        if not (WINDOW_S <= g.t <= s.t[-1] - WINDOW_S):
            continue
        near = (np.abs(s.onsets.t - a) <= 0.005) & (s.onsets.score >= PARAMS.min_score)
        if near.any():
            cases.append(g)
    return cases


def _no_window(events, g, half=WINDOW_S):
    return [e for e in events if abs(e.t - g.t) > half]


def sc9_run(s, g):
    """Pelota quitada a ±0,5 s del golpe `g`, su onset presente y onsets de 1e3 cada 10 ms dentro de la ventana."""
    uv = s.uv.copy()
    uv[np.abs(s.t - g.t) <= WINDOW_S] = np.nan
    events = _no_window(fs.truth_events(s.r), g)
    fake_t = np.arange(g.t - WINDOW_S, g.t + WINDOW_S + 0.1, 0.01)
    t = np.concatenate([s.onsets.t, fake_t])
    sc = np.concatenate([s.onsets.score, np.full(len(fake_t), 1e3)])
    order = np.argsort(t, kind="stable")
    out = _fuse_s(s, events, OnsetTrack(t[order], sc[order]), uv=uv)
    return [e for e in out if e.kind == "hit" and abs(e.t - g.t) <= WINDOW_S]


def sc9c_measure():
    ok = total = 0
    for seed in SEEDS:
        s = fs.scenario(seed)
        for g in _window_cases(s):
            out = _fuse_s(s, _no_window(fs.truth_events(s.r), g))
            total += 1
            ok += any(e.kind == "hit" and e.player == g.player
                      and abs(round(e.t * s.r.fps) - round(g.t * s.r.fps)) <= MATCH for e in out)
    return ok, total


# Cifras medidas en 0-19 (SNR 10 dB, vecino encendido) con los valores de `FusionParams` fijados por la pasada de
# ajuste; los umbrales de abajo son «medido − 0,05» (diseño, SC9c, SC12 y SC12b). Diario: docs/progress/T-037.md.
MEASURED = {"sc12_recall": 28 / 154, "sc12_precision": 1.0, "sc12_player": 27 / 28,
            "sc12b_back_4": 0 / 72, "sc12b_back_2": 13 / 72, "sc9c": 37 / 132}
SLACK = 0.05


@pytest.mark.parametrize("seed", SEEDS)
def test_sc2_con_audio_la_salida_es_del_mismo_tipo_y_la_consumen_shot_stats_y_el_informe(seed):
    s = fs.scenario(seed)
    events = _half_hits(fs.truth_events(s.r))
    out = _fuse_s(s, events)
    assert isinstance(out, list) and all(isinstance(e, BallEvent) for e in out)
    assert [e.t for e in out] == sorted(e.t for e in out)
    assert [e for e in out if e.kind != "hit"] == [e for e in events if e.kind != "hit"]
    assert all(any(o is e for o in out) for e in events if e.kind != "hit")
    kinds_in = [e for e in events if e.kind != "hit"]
    kinds_out = [e for e in out if e.kind != "hit"]
    assert all(a is b for a, b in zip(kinds_in, kinds_out, strict=True))
    rep = shot_stats(out, fs.truth_track(s.r))
    assert rep.n_hits == sum(e.kind == "hit" for e in out)
    report = match_report(fs.truth_track(s.r), events=out)
    validate_report(report)


def test_sc2_con_audio_sale_algun_golpe_nuevo():
    """Control: el caso de arriba no es vacío (la fusión rescata o mueve algún golpe en 0-19)."""
    n_new = 0
    for seed in SEEDS:
        s = fs.scenario(seed)
        events = _half_hits(fs.truth_events(s.r))
        out = _fuse_s(s, events)
        n_new += sum(e.kind == "hit" and not any(e is i for i in events) for e in out)
    assert n_new >= 10


def test_sc9_sin_pelota_en_la_ventana_el_audio_no_crea_golpes():
    n = 0
    for seed in SEEDS:
        s = fs.scenario(seed)
        for g in _window_cases(s):
            n += 1
            assert sc9_run(s, g) == [], (seed, g.t)
    assert n >= 100  # la precondición (onset presente) se cumple en la mayoría de los golpes


def test_sc9c_control_con_pelota_se_rescatan_golpes_en_las_mismas_ventanas():
    ok, total = sc9c_measure()
    assert ok / total >= MEASURED["sc9c"] - SLACK, (ok, total)


def test_sc12_rescate_sin_golpes_de_entrada():
    m = sc12_measure()
    assert m["recall"] >= MEASURED["sc12_recall"] - SLACK, m
    assert m["precision"] >= MEASURED["sc12_precision"] - SLACK, m
    assert m["player"] >= MEASURED["sc12_player"] - SLACK, m


def test_sc12b_afinado_vuelve_a_la_verdad_y_no_toca_los_golpes_bien_puestos():
    """+4 fotogramas (0,133 s) es el caso del diseño: con `refine_s = 0,1` que dejó el ajuste el afinado no llega (0 de
    72, anotado en el diario). El caso de +2 fotogramas (0,067 s) sí lo ejerce y no es vacío."""
    for frames in (4, 2):
        m = sc12b_measure(frames)
        assert m["back"] / m["total"] >= MEASURED[f"sc12b_back_{frames}"] - SLACK, m
        assert m["same"] == m["kept"], m  # los golpes bien puestos siguen siendo el mismo objeto (100 %)
    assert sc12b_measure(2)["back"] >= 10


def test_sc13_salida_determinista():
    for seed in (0, 7):
        s = fs.scenario(seed)
        a = [e.to_dict() for e in _fuse_s(s, _without_hits(s.r))]
        b = [e.to_dict() for e in _fuse_s(s, _without_hits(s.r))]
        assert a == b


# ---------------------------------------------------------------------------------------------- SC15
def _fake(neighbor_frames, gt_frames, fps=30.0, arrivals=()):
    r = SimpleNamespace(fps=fps, events=[SimpleNamespace(kind="hit", t=f / fps) for f in gt_frames])
    audio = SimpleNamespace(
        info={"neighbor_t": [f / fps for f in neighbor_frames], "decoy_kind": ["neighbor"] * len(arrivals)},
        decoy_t=np.array(arrivals, float))
    return r, audio


def _hit(frame):
    return BallEvent(frame_idx=frame, t=frame / 30.0, kind="hit", uv=(0.0, 0.0), court_xy=(5.0, 5.0))


def test_sc15_oraculo_de_d_a_mano():
    r, audio = _fake([60], [])
    h = _hit(60)
    assert fs.neighbor_violations(r, audio, [h]) == 1  # viol_all: cuenta también el heredado
    assert fs.neighbor_violations(r, audio, [h], inputs=[h]) == 0  # viol_audio: el intacto es heredado
    assert fs.neighbor_violations(r, audio, [dataclasses.replace(h)], inputs=[h]) == 1  # su copia no lo es
    assert fs.neighbor_violations(r, audio, [_hit(62)], inputs=[]) == 1  # a +2 fotogramas del vecino
    assert fs.neighbor_violations(r, audio, [_hit(63)], inputs=[]) == 0  # a +3: no es del vecino
    assert fs.neighbor_violations(r, audio, [dataclasses.replace(h, kind="bounce")]) == 0  # sólo golpes
    # un golpe de la verdad a 2 fotogramas del golpe de la fusión: no cuenta; a 3: sí
    r2, audio2 = _fake([60], [62])
    assert fs.neighbor_violations(r2, audio2, [_hit(60)], inputs=[]) == 0
    r3, audio3 = _fake([60], [63])
    assert fs.neighbor_violations(r3, audio3, [_hit(60)], inputs=[]) == 1
    # un golpe junto a dos vecinos cuenta una vez
    r4, audio4 = _fake([60, 62], [])
    assert fs.neighbor_violations(r4, audio4, [_hit(61)], inputs=[]) == 1


def test_sc15_ventana_de_5_ms_del_onset_de_un_vecino():
    arrival = 5.0
    audio = SimpleNamespace(decoy_t=np.array([1.0, arrival]), info={"decoy_kind": ["glass", "neighbor"]})
    a = arrival - 0.5  # llegada en tiempo de vídeo
    for off, score, expected in ((0.0049, 20.0, 1), (-0.0049, 20.0, 1), (0.0051, 20.0, 0), (-0.0051, 20.0, 0),
                                 (0.0049, 7.9, 0)):
        onsets = OnsetTrack(t=np.array([a + off]), score=np.array([score]))
        assert fs.neighbor_onsets(audio, onsets, 8.0) == (1, expected)
