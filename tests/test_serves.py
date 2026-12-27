"""T-300: detector de saques (`padel.analytics.serves`): entrada, salida, «sin datos» y apoyo de la pelota."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import serve_detect_scenarios as sc

from padel.analytics.serves import (
    NO_DATA_REASONS,
    Serve,
    ServeParams,
    ServeResult,
    ServeTrace,
    _armed,
    _isolated,
    _number,
    _player_candidates,
    detect_serves,
    feet_from_frames,
    player_tracks,
    serves_from_tracks,
)
from padel.bench.serve_marks import PointMark
from padel.bench.serves_real import Inputs, emissions_of, load_config, profile_params, score_points
from padel.bench.serves_study import classify, summarize
from padel.court import CourtCalibration
from padel.sim import Camera, make_frames
from padel.tracking.ball import BallEvent

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
FPS = 25.0
# sacador, compañero y restadores: saca la mitad cercana
P0 = np.array([[7.0, 1.5], [2.5, 7.0], [2.5, 18.0], [7.5, 18.0]])


def scene(dur_s: float = 8.0, t_hit: float = 4.0, movers=(0, 1, 2, 3), speed: float = 3.0):
    """Quietos en `P0` y, desde `t_hit` + 0,2 s, los de `movers` se desplazan `speed` m/s hacia la red."""
    t = np.arange(round(dur_s * FPS)) / FPS
    feet = np.repeat(P0[None], len(t), axis=0)
    go = np.clip(t - t_hit - 0.2, 0.0, 1.5) * speed
    for i in movers:
        feet[:, i, 1] += go * (1.0 if P0[i, 1] < 10 else -1.0)
    return t, feet


def ev(t: float, kind: str, xy) -> BallEvent:
    return BallEvent(frame_idx=round(t * FPS), t=t, kind=kind, uv=(np.nan, np.nan), court_xy=tuple(xy))


ON = {"server_still_scale": 1.25, "receiver_still_scale": 1.1}  # T-303 D2: los valores del diseño


def drift_scene(drift: dict[int, float], movers=(0, 1, 2, 3), half: str = "near"):
    """`scene()` con una deriva lateral constante (m/s) de los jugadores de `drift` hasta 4,2 s (T-303). Con
    `half="far"`, la escena reflejada en la red: saca la mitad lejana y los papeles no cambian."""
    t, feet = scene(movers=movers)
    for player, speed in drift.items():
        feet[:, player, 0] += speed * np.minimum(t - 4.2, 0.0)
    if half == "far":
        feet[:, :, 1] = 20.0 - feet[:, :, 1]
    return t, feet


# ----------------------------------------------------------------------------------- T-302 SC1 (salida fijada)
ROOT = Path(__file__).resolve().parents[1]
# SHA-256 de los `to_dict()` de los partidos 0–9 × `rep` 0–4, calculados con el código anterior a T-302
T302_SHA = {
    ("sim", True): "b60c1b37f4da03886bf31d0ace45cb972a26cee0400aa88b2d0e99d0ab0302fb",
    ("sim", False): "e8c56c7aa3756e32c121a62b1c0b4bf4f0c0483047ab2abe8e89c8cf85c86a4a",
    ("perfil", True): "4c017acd6d274a3783fd81a03bfa8dd14b261021fc17ebb55c0719b06d21ddf2",
    ("perfil", False): "51e7ba1f3b16f26336ea03cd2c697f9364ceb071ab4841e0679322d4fb9e3c7e",
}


def _t302_combos() -> dict:
    profile = profile_params(load_config(ROOT / "benchmarks/serves/t300.json"))
    return {(name, ball): p for name, p in (("sim", ServeParams()), ("perfil", profile)) for ball in (True, False)}


def _t302_runs():
    """(partido, rep, tracks, eventos) del escenario de T-300, con los jugadores preparados una sola vez."""
    for m in range(10):
        mt = sc.match(m, 25.0)
        for rep in range(5):
            tracks = player_tracks(mt.t, sc.observe_players(m, 25.0, rep))  # la limpieza es la misma en ambos perfiles
            yield mt, rep, tracks, sc.degraded(m, 25.0, rep)


def _t302_check_trace(t, tracks, result, trace, params):
    """SC2: la traza cuadra con la salida."""
    kept = [(e.t, e.role) for e in trace.emitted if e.role is not None]
    assert kept == [(s.t, s.kind) for s in result.serves]
    assert [r.t_p for r in trace.runs if r.t_p is not None] == [c.t for c in _player_candidates(t, tracks, params)]
    # el código no cuenta como rechazados los golpes lejanos de D5.2
    vetoes = sum(a.stop == "vista" or (a.stop == "golpes" and a.rule != 2) for a in trace.attempts)
    assert vetoes + sum(e.role is None for e in trace.emitted) == result.rejected
    assert sum(a.stop == "emitido" for a in trace.attempts) == sum(e.attempt is not None for e in trace.emitted)
    assert trace.armed.shape == t.shape and all(trace.armed[r.i0] and trace.armed[r.i] for r in trace.runs)


def _t302_marks(mt) -> list[PointMark]:
    """Marcas de simulación: una por punto, `inicio` = su primer saque y `fin` = el final del rally."""
    starts: dict[int, float] = {}
    for s in mt.serves:
        starts.setdefault(s.point, s.t)
    return [PointMark(k + 1, starts[k], mt.truth[k].t_end, "cercana", "", "", "") for k in sorted(starts)]


# ----------------------------------------------------------------------------------- T-303 SC10 (casos fijados)
# SHA-256 de los casos de `classify` (decimales a 6 cifras) con las reglas apagadas, calculados antes de tocar
# `serves.py` en T-303
T303_CASES_SHA = {
    ("sim", True): "df7282a59ea0ad77a44e95268c525473a957922dacb2986e8cd0857a573c282e",
    ("sim", False): "7e8bac94a797495c60215299d452f6dc6e8dbc8e6b8cba6e7af84c7fc8808c69",
    ("perfil", True): "244f4b6ab245a955d00f208ed9cdc6f58f8fe04e778d10de1c93655a94dcd45f",
    ("perfil", False): "dc6921f78abc5765f6017446803168d37963204cdf5afa6d843473785f575dd8",
}


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return round(float(value), 6) if isinstance(value, float) else value


def _t302_check_study(mt, tracks, events, params, marks, result):
    """SC11: las causas suman los FN de `score_points` y regla × contexto los FP, con una causa por caso."""
    data = Inputs(mt.t, np.arange(len(mt.t)), None, events, mt.seen if events is not None else None)
    cases = classify(data, params, marks, events is not None, -1.0, 1.0, 1.0, "measure", tracks)
    score = score_points(marks, emissions_of(result), -1.0, 1.0, 0.5, 1.0, "measure")
    assert (len(cases["fn"]), len(cases["fp"])) == (score["fn"], score["fp"])
    out = summarize(cases)
    assert out["unexplained"]["fn_otra"] == 0 and sum(v["num"] for v in out["fn_causes"].values()) == score["fn"]
    assert sum(c["num"] for row in out["fp_rule_context"].values() for c in row.values()) == score["fp"]
    return cases, (score["fn"], score["fp"])


def _t303_without_new_params(doc: dict) -> dict:
    """T-303 D4: las huellas de T-302 se calculan sin las dos claves nuevas, que apagadas valen 1,0."""
    assert doc["params"].pop("server_still_scale") == 1.0 and doc["params"].pop("receiver_still_scale") == 1.0
    return doc


def _t303_check_isolation(t, tracks, params) -> int:
    """SC7: todo armado estricto sigue y cada armado nuevo está a más de 1,2 s de todo estricto."""
    strict, relaxed = _armed(t, tracks, params), _armed(t, tracks, replace(params, **ON))
    assert relaxed[strict].all()
    new = t[relaxed & ~strict]
    if len(new) and strict.any():
        assert np.abs(new[:, None] - t[strict][None, :]).min() > 1.2 + 1e-9
    return len(new)


def _t303_check_b(counts: dict) -> None:
    """SC11 (b): los umbrales de T-300 siguen y ninguna de las ocho cifras baja más de 1 punto."""
    per_rep = {key: [sc.total(by_rep[rep]) for rep in range(5)] for key, by_rep in counts.items()}
    assert sc.failures(per_rep["on", False], per_rep["on", True]) == {}
    for ball in (False, True):
        off, on = sc.mean_rates(per_rep["off", ball]), sc.mean_rates(per_rep["on", ball])
        drops = {k: off[k] - on[k] for k in (*sc.SIX, "close", "faults") if off[k] - on[k] > 0.01 + 1e-12}
        assert drops == {}, (ball, drops)


def test_t302_sc1_sc2_sc11_salida_fijada_traza_y_cuadre():
    """SC1, SC2 y SC11 de T-302 y SC7, SC9, SC10 y SC11 de T-303 comparten partidos: una sola función, o cada proceso
    los genera otra vez."""
    combos = _t302_combos()
    digests = {key: hashlib.sha256() for key in combos}
    case_digests = {key: hashlib.sha256() for key in combos}
    total = np.zeros(2, int)
    counts_b = {(mode, ball): [[] for _ in range(5)] for mode in ("off", "on") for ball in (False, True)}
    new_armed = 0
    armed_modes: set = set()
    for mt, rep, tracks, events in _t302_runs():
        marks = _t302_marks(mt)
        for name, ball in combos:
            if ball:
                new_armed += _t303_check_isolation(mt.t, tracks, combos[name, ball])
        for key, params in combos.items():
            ball = key[1]
            args = (mt.t, tracks, events if ball else None, mt.seen if ball else None, params)
            result = serves_from_tracks(*args)
            digests[key].update(json.dumps(_t303_without_new_params(result.to_dict()), sort_keys=True).encode())
            trace = ServeTrace()
            traced = serves_from_tracks(*args, trace=trace)
            assert json.dumps(traced.to_dict(), sort_keys=True) == json.dumps(result.to_dict(), sort_keys=True)
            _t302_check_trace(mt.t, tracks, traced, trace, params)
            cases, counts = _t302_check_study(mt, tracks, events if ball else None, params, marks, result)
            case_digests[key].update(json.dumps(_rounded(cases), sort_keys=True).encode())
            total += counts
            # T-303 SC12: encendidas, las causas y regla × contexto siguen cuadrando con `score_points`
            on_params = replace(params, **ON)
            on = serves_from_tracks(*args[:-1], on_params)
            on_cases, _ = _t302_check_study(mt, tracks, events if ball else None, on_params, marks, on)
            for case in on_cases["fp"]:
                assert ("armado" in case["attrs"]) == (case["rule"] in (1, 3))
                armed_modes.add(case["attrs"].get("armado"))
            if key[0] == "sim":  # T-303 SC11: apagadas y encendidas con `ServeParams()`
                counts_b["off", ball][rep].append(sc.evaluate_serves(mt, result))
                counts_b["on", ball][rep].append(sc.evaluate_serves(mt, on))
    assert {key: d.hexdigest() for key, d in digests.items()} == T302_SHA
    assert {key: d.hexdigest() for key, d in case_digests.items()} == T303_CASES_SHA
    assert total.min() > 0  # el escenario no está vacío: el perfil, sin calibrar para la simulación, da FN y FP
    assert new_armed > 0  # las reglas arman algo en este escenario
    assert "estricto" in armed_modes and armed_modes <= {None, "estricto", "sacador", "restadores"}
    _t303_check_b(counts_b)


# ------------------------------------------------------------------------------------------------- entrada
def test_feet_from_frames_da_los_pies_en_pista_con_huecos_nan():
    xy = {"P1": np.array([[2.0, 1.5], [2.0, 1.5]]), "P2": np.array([[7.5, 7.0], [np.nan, np.nan]]),
          "P3": np.array([[2.5, 18.0], [2.5, 18.0]]), "P4": np.array([[7.5, 18.0], [7.5, 18.0]])}
    frames = make_frames(CAM, np.array([0.0, 0.04]), xy, keypoints=True)
    feet = feet_from_frames(frames, CALIB)
    assert feet.shape == (2, 4, 2)
    got = feet[0][np.argsort(feet[0, :, 1] * 100 + feet[0, :, 0])]
    want = np.array([[2.0, 1.5], [7.5, 7.0], [2.5, 18.0], [7.5, 18.0]])
    np.testing.assert_allclose(got, want, atol=0.02)
    assert np.isfinite(feet[1]).all(axis=1).sum() == 3 and np.isnan(feet[1]).all(axis=1).sum() == 1


def test_feet_from_frames_con_quinta_persona_amplia_k():
    xy = {f"P{i}": np.array([[2.0 + i, 3.0 * i]]) for i in range(1, 5)}
    frames = make_frames(CAM, np.array([0.0]), xy, extra_people=[(9.0, 12.0)])
    assert feet_from_frames(frames, CALIB).shape == (1, 5, 2)


def test_entradas_no_validas():
    t, feet = scene()
    with pytest.raises(ValueError, match="creciente"):
        detect_serves(t[::-1], feet)
    with pytest.raises(ValueError, match="feet"):
        detect_serves(t, feet[:, :3])


# ------------------------------------------------------------------------------------------------- jugadores
def test_formacion_quietud_y_ruptura_dan_un_saque():
    t, feet = scene()
    res = detect_serves(t, feet, frame_idx=np.arange(len(t)) + 100)
    assert res.status == "ok" and res.reason is None and len(res.serves) == 1
    s = res.serves[0]
    assert abs(s.t - 4.0) <= 0.5 and s.frame == 100 + int(np.argmin(np.abs(t - s.t)))
    assert (s.half, s.side, s.kind, s.point, s.evidence) == ("near", "right", "first", 0, "players")
    assert 0.0 <= s.confidence <= 1.0
    np.testing.assert_allclose(s.server_xy, P0[0], atol=0.05)


def test_un_solo_jugador_que_se_va_no_es_saque():
    t, feet = scene(movers=(0,))
    res = detect_serves(t, feet)
    assert res.status == "ok" and res.serves == []


def test_sin_formacion_no_se_arma():
    t, feet = scene()
    feet[:, 1] += [0.0, -5.5]  # el compañero también al fondo
    assert detect_serves(t, feet).serves == []


def test_ruido_de_pie_no_impide_la_quietud():
    t, feet = scene()
    feet = feet + np.random.default_rng(1).normal(0.0, [0.08, 0.22], feet.shape)
    (s,) = detect_serves(t, feet).serves
    assert abs(s.t - 4.0) <= 0.5


def test_pasear_en_formacion_no_es_quietud():
    t, feet = scene()
    feet[:, :, 0] += (0.6 * np.minimum(t, 6.0) - 2.4)[:, None]  # 0,6 m/s de paseo
    assert detect_serves(t, feet).serves == []
    assert len(detect_serves(t, feet, params=ServeParams(still_speed_ms=1.0)).serves) == 1


def test_sin_calma_previa_no_se_arma():
    t, feet = scene(t_hit=3.5)
    run = np.where((t >= 0.2) & (t < 1.0), np.sin((t - 0.2) / 0.8 * np.pi) * 2.5, 0.0)  # carrera de ~10 m/s
    feet[:, 2, 0] += run
    feet[:, 3, 0] -= run
    assert detect_serves(t, feet).serves == []
    off = detect_serves(t, feet, params=ServeParams(calm_speed_ms=99.0)).serves  # sin calma, el saque sí sale
    assert any(abs(s.t - 3.5) <= 0.5 for s in off)


def test_el_sacador_que_sale_y_vuelve_es_un_saque():
    t, feet = scene(movers=())
    out = 1.2 * np.clip(1.0 - np.abs(t - 5.0) / 0.8, 0.0, 1.0)  # sale 1,2 m y vuelve; los demás no se mueven
    feet[:, 0, 1] += out
    (s,) = detect_serves(t, feet).serves
    assert abs(s.t - 4.2) <= 0.5
    feet[:, 0, 1] += np.where(t > 5.0, 1.2 - out, 0.0)  # sale y no vuelve: bota y se va
    assert detect_serves(t, feet).serves == []


def test_golpe_con_formacion_recupera_el_saque_sin_quietud():
    t, feet = scene(movers=())
    feet[:, :, 0] += (0.6 * t - 2.4)[:, None]  # nunca quietos
    assert detect_serves(t, feet).serves == []
    hit = ev(4.0, "hit", (7.1, 1.6))
    (s,) = detect_serves(t, feet, events=[hit]).serves
    assert (s.t, s.evidence, s.half) == (4.0, "both", "near")
    assert detect_serves(t, feet, events=[ev(4.0, "hit", (2.0, 1.6))]).serves == []  # lejos del sacador
    assert detect_serves(t, feet, events=[ev(3.0, "hit", (3.0, 17.0)), hit]).serves == []  # hay rally


# ------------------------------------------------------------------------------------------ T-303: la quietud
def _serve_times(t, feet, **params) -> list[float]:
    return [s.t for s in detect_serves(t, feet, params=ServeParams(**params)).serves]


def _off_quiet_case(t, feet) -> tuple[str, str]:
    """Con las reglas apagadas: sin saque, y la causa del FN según el clasificador de T-302."""
    data = Inputs(t, np.arange(len(t)), feet, None, None)
    (case,) = classify(data, ServeParams(), [PointMark(1, 4.0, 5.0, "cercana", "", "", "")], False, -1.0, 1.0, 1.0,
                       "measure")["fn"]
    return case["cause"], case["detail"]


HALVES = ("near", "far")  # mitad que saca


@pytest.mark.parametrize("half", HALVES)
@pytest.mark.parametrize(("drift", "role"), [
    ({0: 0.48}, "sacador"),  # SC1: la regla 1 admite hasta 0,50 m/s
    ({2: 0.42}, "restador"),  # SC2: la regla 2 admite hasta 0,44 m/s
    ({2: 0.42, 3: 0.42}, "restador"),
])
def test_t303_sc1_sc2_la_regla_recupera_un_fn_por_quietud(drift, role, half):
    t, feet = drift_scene(drift, half=half)
    assert _serve_times(t, feet) == []
    assert _off_quiet_case(t, feet) == ("quietud", role)
    (serve,) = detect_serves(t, feet, params=ServeParams(**ON)).serves
    assert serve.half == half and abs(serve.t - 4.0) <= 0.5


@pytest.mark.parametrize("half", HALVES)
@pytest.mark.parametrize(("drift", "movers"), [
    ({0: 0.55}, (0, 1, 2, 3)),  # SC3: el sacador pasa de 0,50
    ({2: 0.48}, (0, 1, 2, 3)),  # SC3: el restador pasa de 0,44
    ({0: 0.42, 2: 0.42}, (0, 1, 2, 3)),  # SC4: las dos reglas no se suman
    ({1: 0.42}, (0, 1, 2, 3)),  # SC4: el compañero no tiene margen
    ({0: 0.48}, ()),  # SC4: armar no basta, sin ruptura no hay saque
])
def test_t303_sc3_sc4_mas_de_lo_que_admite_la_regla_no_sale(drift, movers, half):
    assert _serve_times(*drift_scene(drift, movers, half), **ON) == []


@pytest.mark.parametrize("half", HALVES)
@pytest.mark.parametrize(("rule", "own", "other"), [("server_still_scale", {0: 0.42}, {2: 0.42}),
                                                    ("receiver_still_scale", {2: 0.42}, {0: 0.42})])
def test_t303_sc5_cada_regla_solo_afecta_a_su_rol(rule, own, other, half):
    params = {rule: ON[rule]}
    assert len(_serve_times(*drift_scene(own, half=half), **params)) == 1
    assert _serve_times(*drift_scene(other, half=half), **params) == []


def test_t303_sc6_aislado_se_mide_en_segundos():
    t = np.arange(100) / FPS
    k = 50
    for offset, want in ((29, False), (30, False), (31, True)):  # 1,16, 1,20 y 1,24 s
        for j in (k - offset, k + offset):
            strict = np.zeros(len(t), bool)
            strict[j] = True
            assert bool(_isolated(t, strict, 1.2)[k]) is want, (offset, j)
    assert _isolated(t, np.zeros(len(t), bool), 1.2).all()  # un borde del vídeo no bloquea
    gap = np.r_[np.arange(10) / FPS, 1.5 + np.arange(10) / FPS]  # hueco: faltan fotogramas, no segundos
    strict = np.zeros(len(gap), bool)
    strict[9] = True  # t = 0,36
    got = _isolated(gap, strict, 1.2)
    assert not got[10] and got[12]  # 1,50 (a 1,14 s) y 1,58 (a 1,22 s)


@pytest.mark.parametrize("drift", [{0: 0.48}, {2: 0.42}])
def test_t303_sc8_no_depende_del_orden_de_los_pies(drift):
    t, feet = drift_scene(drift)
    rng = np.random.default_rng(0)
    shuffled = np.stack([f[rng.permutation(4)] for f in feet])
    params = ServeParams(**ON)
    a, b = (detect_serves(t, x, params=params).to_dict() for x in (feet, shuffled))
    assert a == b and len(a["serves"]) == 1


def test_t303_sc21_apagadas_por_defecto_y_salidas_antiguas_legibles():
    params = ServeParams()
    assert (params.server_still_scale, params.receiver_still_scale) == (1.0, 1.0)
    old = _t303_without_new_params(detect_serves(*scene()).to_dict())
    assert ServeResult.from_dict(old).params == params


# ------------------------------------------------------------------------------------------------- pelota
def test_el_golpe_junto_al_sacador_fecha_el_saque():
    t, feet = scene()
    res = detect_serves(t, feet, events=[ev(3.9, "hit", (7.1, 1.6))], ball_seen=np.ones(len(t), bool))
    (s,) = res.serves
    assert (s.t, s.evidence) == (3.9, "both")
    assert s.confidence > detect_serves(t, feet).serves[0].confidence
    far = detect_serves(t, feet, events=[ev(4.1, "hit", (2.0, 1.6))])  # golpe lejos del sacador
    assert far.serves[0].evidence == "players"


def test_un_golpe_lejano_suelto_no_veta_y_dos_si():
    t, feet = scene()
    serve_hit = ev(3.9, "hit", (7.1, 1.6))
    one = [ev(2.0, "hit", (3.0, 17.0))]
    assert [s.evidence for s in detect_serves(t, feet, events=[*one, serve_hit]).serves] == ["both"]
    assert [s.evidence for s in detect_serves(t, feet, events=one).serves] == ["players"]  # ni sin golpe (SC19)
    two = [ev(1.0, "hit", (3.0, 17.0)), *one]
    for events in (two, [*two, serve_hit]):  # dos sí, con y sin golpe del saque
        res = detect_serves(t, feet, events=events)
        assert res.serves == [] and res.rejected == 1


# ------------------------------------------------------------------------------------- SC19 (primero y segundo)
@pytest.mark.parametrize(("hits", "kinds", "points"), [
    # un saque suelto delante (bote sin saque, let) sale como punto propio y no parte el fallado y su segundo
    ((3.0, 10.0, 17.0), ["first", "first_fault", "second"], [0, 1, 1]),
    ((3.0, 10.0, 17.0, 24.0), ["first_fault", "second", "first_fault", "second"], [0, 0, 1, 1]),
    ((3.0, 15.0), ["first", "first"], [0, 1]),  # sin enlace (hueco > 9 s)
])
def test_sc19_se_empareja_desde_el_ultimo_saque(hits, kinds, points):
    t = np.arange(round(30 * FPS)) / FPS
    events = [e for h in hits for e in (ev(h - 0.7, "bounce", (7.3, 1.8)), ev(h, "hit", (7.0, 1.5)))]
    serves = detect_serves(t, None, events=events).serves
    assert [s.t for s in serves] == list(hits)
    assert [s.kind for s in serves] == kinds
    assert [s.point for s in serves] == points


def test_sc20_golpe_con_formacion_sin_pelota_vista_despues_no_emite():
    t, feet = scene(movers=())
    feet[:, :, 0] += (0.6 * t - 2.4)[:, None]  # nunca quietos: sólo queda el golpe con formación
    hit = ev(4.0, "hit", (7.1, 1.6))
    res = detect_serves(t, feet, events=[hit], ball_seen=np.zeros(len(t), bool))
    assert res.serves == [] and res.rejected == 1
    (s,) = detect_serves(t, feet, events=[hit], ball_seen=np.ones(len(t), bool)).serves
    assert (s.t, s.evidence) == (4.0, "both")


# ------------------------------------------------------------------------------------------------ SC20 (tríos)
_FORMED, _PLAYERS_ONLY, _WITH_HIT = 0, 1, 2  # de menor a mayor evidencia: reglas 2, 3 y 1 de D5


def _emitted(*times: float) -> list[Serve]:
    return [Serve(t=t, frame=0, half="near", side="right", kind="first", point=0, evidence="both", confidence=0.9,
                  server_xy=(7.0, 1.5)) for t in times]


@pytest.mark.parametrize(("ranks", "times", "kinds", "points", "dropped"), [
    # el débil en medio: se descarta y los otros dos son un punto
    ((_WITH_HIT, _FORMED, _WITH_HIT), (10.0, 14.0, 17.0), ["first_fault", "second"], [0, 0], 1),
    # el débil delante o detrás: queda suelto y los otros dos son un punto
    ((_FORMED, _WITH_HIT, _WITH_HIT), (10.0, 14.0, 17.0), ["first", "first_fault", "second"], [0, 1, 1], 0),
    ((_WITH_HIT, _WITH_HIT, _FORMED), (10.0, 14.0, 17.0), ["first_fault", "second", "first"], [0, 0, 1], 0),
    ((_WITH_HIT, _PLAYERS_ONLY, _WITH_HIT), (10.0, 14.0, 17.0), ["first_fault", "second"], [0, 0], 1),
    ((_PLAYERS_ONLY, _FORMED, _PLAYERS_ONLY), (10.0, 14.0, 17.0), ["first_fault", "second"], [0, 0], 1),
    # iguales: el primero suelto
    ((_WITH_HIT,) * 3, (10.0, 14.0, 17.0), ["first", "first_fault", "second"], [0, 1, 1], 0),
    # sin enlace directo entre el primero y el tercero no hay trío
    ((_WITH_HIT, _FORMED, _WITH_HIT), (10.0, 17.0, 24.0), ["first", "first_fault", "second"], [0, 1, 1], 0),
])
def test_sc20_de_tres_enlazados_sobra_el_de_evidencia_mas_debil(ranks, times, kinds, points, dropped):
    out, n_dropped = _number(_emitted(*times), list(ranks), None, ServeParams())
    assert [s.kind for s in out] == kinds
    assert [s.point for s in out] == points
    assert n_dropped == dropped


def test_sin_pelota_vista_despues_el_candidato_de_jugadores_se_descarta():
    t, feet = scene()
    res = detect_serves(t, feet, events=[], ball_seen=np.zeros(len(t), bool))
    assert res.serves == [] and res.rejected == 1


def test_solo_pelota_emite_unicamente_sin_jugadores():
    t, feet = scene()
    events = [ev(3.3, "bounce", (7.3, 1.8)), ev(4.0, "hit", (7.0, 1.5))]
    lost = feet.copy()
    lost[(t >= 1.0) & (t <= 6.0)] = np.nan
    (s,) = detect_serves(t, lost, events=events).serves
    assert (s.t, s.evidence, s.half, s.side) == (4.0, "ball", "near", "right")
    (s,) = detect_serves(t, None, events=events).serves
    assert s.evidence == "ball"
    feet[:, 1] += [0.0, -5.5]  # con jugadores (sin formación) la pelota sola no emite
    assert detect_serves(t, feet, events=events).serves == []


def test_segundo_saque_por_posicion_hueco_y_sin_resto():
    t = np.arange(round(20 * FPS)) / FPS
    events = [ev(2.3, "bounce", (7.3, 1.8)), ev(3.0, "hit", (7.0, 1.5)), ev(9.3, "bounce", (7.3, 1.8)),
              ev(10.0, "hit", (7.0, 1.5))]
    a, b = detect_serves(t, None, events=events).serves
    assert (a.kind, b.kind, a.point, b.point) == ("first_fault", "second", 0, 0)
    one = events[:2] + [ev(4.0, "hit", (3.0, 17.0))] + events[2:]  # un golpe suelto puede ser falso
    a, b = detect_serves(t, None, events=one).serves
    assert (a.kind, b.kind, b.point) == ("first_fault", "second", 0)
    rest = events[:2] + [ev(4.0, "hit", (3.0, 17.0)), ev(5.0, "hit", (7.0, 3.0)), ev(5.8, "hit", (3.0, 17.0))]
    rest += events[2:]  # hubo resto e intercambio: punto nuevo
    a, b = detect_serves(t, None, events=rest).serves
    assert (a.kind, b.kind, a.point, b.point) == ("first", "first", 0, 1)
    a, b = detect_serves(t, None, events=events, params=ServeParams(second_max_gap_s=6.0)).serves
    assert (a.kind, b.kind, b.point) == ("first", "first", 1)


# ------------------------------------------------------------------------------------- SC6 y SC7 (salida)
def test_sc6_salida_determinista_serializable_e_independiente_del_orden():
    t, feet = scene()
    events = [ev(3.9, "hit", (7.1, 1.6))]
    a = detect_serves(t, feet, events=events)
    text = json.dumps(a.to_dict(), sort_keys=True)
    assert a.to_dict()["schema"] == "padel.serves/1"
    assert text == json.dumps(detect_serves(t, feet, events=events).to_dict(), sort_keys=True)
    assert text == json.dumps(ServeResult.from_dict(json.loads(text)).to_dict(), sort_keys=True)
    rng = np.random.default_rng(0)
    shuffled = np.stack([f[rng.permutation(4)] for f in feet])
    assert text == json.dumps(detect_serves(t, shuffled, events=events).to_dict(), sort_keys=True)


def test_sc7_sin_datos_con_motivo_y_nunca_cero_saques():
    t = np.arange(100) / FPS
    empty = np.full((100, 4, 2), np.nan)
    for res, reason in (
        (detect_serves(t, empty), "no_players_no_ball"),
        (detect_serves(t, None, events=[]), "no_players_no_ball"),
        (detect_serves(t[:25], empty[:25]), "no_players_no_ball"),
        (detect_serves(t[:1], scene()[1][:1]), "too_short"),
        (detect_serves(t[:10], scene()[1][:10]), "too_short"),
    ):
        assert (res.status, res.reason, res.serves) == ("no_data", reason, [])
        assert reason in NO_DATA_REASONS


def test_con_mas_de_seis_personas_no_hay_datos_y_nunca_cero_saques():
    t, feet = scene(dur_s=20.0)
    crowd = np.concatenate([feet, np.tile([(1.0, 5.0), (9.0, 5.0), (5.0, 15.0)], (len(t), 1, 1))], axis=1)
    res = detect_serves(t, crowd)  # 7 personas en todos los fotogramas: ninguno da pies (D2)
    assert (res.status, res.reason, res.serves) == ("no_data", "no_players_no_ball", [])
    part = crowd.copy()
    part[(t < 8.0) | (t >= 15.0), 4:] = np.nan  # sólo sobran personas entre 8 y 15 s
    res = detect_serves(t, part)
    assert res.status == "ok" and len(res.serves) == 1
    np.testing.assert_allclose(res.no_data_intervals, [(8.0, 14.96)], atol=1e-9)


def test_con_mas_de_seis_personas_un_golpe_con_bote_previo_sale_solo_por_pelota():
    t, feet = scene()
    crowd = np.concatenate([feet, np.tile([(1.0, 5.0), (9.0, 5.0), (5.0, 15.0)], (len(t), 1, 1))], axis=1)
    events = [ev(3.3, "bounce", (7.3, 1.8)), ev(4.0, "hit", (7.0, 1.5))]
    res = detect_serves(t, crowd, events=events)  # sin fotogramas con jugadores, la pelota sola emite (D2, D5.4)
    assert res.status == "ok"
    assert [(s.t, s.evidence, s.half) for s in res.serves] == [(4.0, "ball", "near")]


def test_longitud_de_ball_seen_y_frame_idx():
    t, feet = scene()
    for kwargs in ({"ball_seen": np.ones(len(t) - 1, bool)}, {"ball_seen": np.ones(len(t) + 1, bool)},
                   {"frame_idx": np.arange(len(t) - 1)}, {"frame_idx": np.arange(len(t) + 1)}):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            detect_serves(t, feet, events=[], **kwargs)


def test_un_golpe_sin_posicion_no_veta_ni_cuenta_como_resto():
    t, feet = scene()
    nan = (np.nan, np.nan)
    res = detect_serves(t, feet, events=[ev(1.0, "hit", nan), ev(2.0, "hit", nan), ev(3.9, "hit", (7.1, 1.6))])
    assert [s.evidence for s in res.serves] == ["both"] and res.rejected == 0
    t = np.arange(round(20 * FPS)) / FPS
    events = [ev(2.3, "bounce", (7.3, 1.8)), ev(3.0, "hit", (7.0, 1.5)), ev(4.0, "hit", nan), ev(5.0, "hit", nan),
              ev(9.3, "bounce", (7.3, 1.8)), ev(10.0, "hit", (7.0, 1.5))]
    assert [s.kind for s in detect_serves(t, None, events=events).serves] == ["first_fault", "second"]


def test_tramos_sin_datos_declarados():
    t, feet = scene(dur_s=20.0)
    feet[(t >= 8.0) & (t < 15.0)] = np.nan
    res = detect_serves(t, feet)
    assert len(res.no_data_intervals) == 1
    np.testing.assert_allclose(res.no_data_intervals[0], (8.0, 14.96), atol=1e-9)
    assert detect_serves(t, feet, events=[ev(11.0, "bounce", (5, 5))]).no_data_intervals == []
