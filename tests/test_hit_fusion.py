"""T-037: fusión de audio, trayectoria y turnos de pareja (`padel.tracking.hit_fusion`).

SC1 (sin audio nada cambia), SC10 (turnos a mano), SC11 (puertas a mano), SC14 (validación). Los escenarios de
simulación (SC2, SC9, SC12...) van más abajo. La entrada «de `track_ball`» se sustituye por `truth_events(r)`
modificados: `track_ball` tarda de 5 a 90 s por rally y no entra en el gate.
"""

from __future__ import annotations

import dataclasses
import math

import fusion_scenarios as fs
import numpy as np
import pytest

from padel.analytics.shots import shot_stats
from padel.court import CourtCalibration
from padel.sim import Camera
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


def _arcs(t_c=T_C, n=61):
    """Pelota en dos tramos rectos con un cambio brusco de velocidad en `t_c` (golpe)."""
    t = np.arange(n) / FPS
    v1, v2 = np.array([1.0, -4.0, -0.5]), np.array([-0.5, 6.0, 0.5])
    p = np.where((t < t_c)[:, None], BALL + v1 * (t - t_c)[:, None], BALL + v2 * (t - t_c)[:, None])
    return t, CAM.project(p)


def _far_players(n, p1_xy):
    xy = {"P1": p1_xy, "P2": (1.0, 2.0), "P3": (9.0, 17.0), "P4": (1.0, 17.0)}
    return {k: np.tile(np.array(v, float), (n, 1)) for k, v in xy.items()}


def _onset_for(xy, t_c=T_C):
    src = np.array([xy[0], xy[1], 1.0])
    return OnsetTrack(t=np.array([t_c + np.linalg.norm(np.asarray(CAM.C, float) - src) / 343.0]),
                      score=np.array([20.0]))


def _fuse(events=(), t_c=T_C, p1_xy=(5.0, 8.0), onset_t_c=None, mutate=None, params=None):
    t, uv = _arcs(t_c)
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
    sc = _Scene(np.arange(61) / FPS, uv, CALIB, _far_players(61, (5.0, 8.0)), FusionParams())
    assert sc.support(T_C)
    uv[24:28] = np.nan
    sc = _Scene(np.arange(61) / FPS, uv, CALIB, _far_players(61, (5.0, 8.0)), FusionParams())
    assert not sc.support(T_C)


def test_sc11_el_maximo_del_cambio_de_velocidad_a_2_fotogramas_no_vale():
    t, uv = _arcs()
    sc = _Scene(t, uv, CALIB, _far_players(61, (5.0, 8.0)), FusionParams())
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
