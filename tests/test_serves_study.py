"""T-302: estudio de los fallos del detector de saques, con escenas construidas (ground truth exacto)."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_serves import FPS, ON, P0, drift_scene, ev, scene
from test_serves_diagnose import _stage_scene
from test_serves_real import _SERVE_T, _clock, _git, _real_setup, _write_marks, mark

from padel.analytics.serves import ServeParams
from padel.bench import serves_real as sr
from padel.bench import serves_study as st

ROOT = Path(__file__).resolve().parents[1]


def _classify(t, feet, marks, events=None, ball_seen=None, params=None, ball=None, tramo="measure", cut_s=-1.0):
    params = params or ServeParams()
    feet = np.full((len(t), 4, 2), np.nan) if feet is None else feet
    data = sr.Inputs(t, np.arange(len(t)), feet, events, ball_seen)
    ball = events is not None if ball is None else ball
    out = st.classify(data, params, marks, ball, cut_s, 1.0, 1.0, tramo)
    score = sr.score_points(marks, sr.emissions_of(sr._detect(data, params, ball)), cut_s, 1.0, 0.5, 1.0, tramo)
    assert (len(out["fn"]), len(out["fp"])) == (score["fn"], score["fp"])
    st.summarize(out)  # las causas suman los FN, y regla × contexto los FP
    return out


def _fn(t, feet, inicio, **kwargs) -> dict:
    """El caso del FN de la marca que empieza en `inicio` (la única, o la última de `others` + ella)."""
    others = kwargs.pop("others", ())
    marks = [mark(i + 1, s, s + 1.0) for i, s in enumerate((*others, inicio))]
    (case,) = [c for c in _classify(t, feet, marks, **kwargs)["fn"] if c["inicio"] == inicio]
    return case


def _check(case, cause, detail, value=None, threshold=None, atol=1e-6):
    assert (case["cause"], case["detail"]) == (cause, detail), case
    if value is None:
        assert case["value"] is None and case["threshold"] is None
    else:
        assert case["value"] == pytest.approx(value, abs=atol), case
        assert case["threshold"] == pytest.approx(threshold), case


def _still(dur_s: float = 8.0):
    return scene(dur_s=dur_s, movers=())


def _at(**moves):
    """Escena quieta con posiciones cambiadas: `y1=13.0` pone al jugador 1 a y = 13."""
    t, feet = _still()
    for key, value in moves.items():
        feet[:, int(key[1]), 0 if key[0] == "x" else 1] = value
    return t, feet


def _out_and_back(t, at: float):
    """Todos salen 1,5 m hacia la red desde `at` y vuelven en 1 s."""
    return 1.5 * np.clip(1.0 - np.abs(t - at - 0.5) / 0.5, 0.0, 1.0)[:, None] * np.where(P0[:, 1] < 10, 1.0, -1.0)


# ------------------------------------------------------------------------------------- SC4: una escena por causa
def test_sc4_pies():
    t, feet = scene()
    feet[(t >= 1.0) & (t <= 6.0)] = np.nan
    _check(_fn(t, feet, 4.0), "pies", "ninguno", 0, 1)
    t, feet = scene()
    crowd = np.concatenate([feet, np.tile([(1.0, 5.0), (9.0, 5.0), (5.0, 15.0)], (len(t), 1, 1))], axis=1)
    _check(_fn(t, crowd, 4.0), "pies", "mas_de_6", 7, 6)


def test_sc4_hueco_de_posicion_y_de_quietud():
    t, feet = _still()
    feet[25:151, 3] = np.nan  # de 1 a 6 s falta un jugador
    case = _fn(t, feet, 4.0)
    _check(case, "hueco", "posicion", 5.0, 1.2)
    assert case["param"] == "gap_max_s"
    t, feet = _still()
    feet[25:116, 3] = np.nan  # vuelve a 4,64 s: la formación llega antes de que la ventana de quietud esté limpia
    _check(_fn(t, feet, 4.0), "hueco", "quietud", 3.6, 1.2)


@pytest.mark.parametrize(("moves", "detail", "value", "threshold"), [
    ({"y1": 13.0}, "mitad_cambiada", 1, 2),
    ({"y0": 5.0, "y2": 15.0, "y3": 15.0}, "sacador", 5.0, 6.45),
    ({"y1": 4.0}, "companero", 6.0, 5.0),
    ({"y2": 15.0, "y3": 15.0}, "restador", 5.0, 6.0),
])
def test_sc4_formacion_por_rol(moves, detail, value, threshold):
    _check(_fn(*_at(**moves), 4.0), "formacion", detail, value, threshold)


def test_sc4_formacion_en_menos_de_form_frac():
    t, feet = _still()
    feet[:125, 1, 1] = 1.5  # el compañero llega a la red a los 5 s: 10 de los 21 fotogramas de la ventana
    _check(_fn(t, feet, 4.0), "form_frac", None, 10 / 21, 0.8)


@pytest.mark.parametrize(("player", "role"), [(0, "sacador"), (1, "companero"), (2, "restador")])
def test_sc4_quietud_por_rol(player, role):
    t, feet = _still()
    feet[:, player, 0] += 0.6 * (t - 4.0)
    _check(_fn(t, feet, 4.0), "quietud", role, 0.6, 0.4)


def test_sc4_calma():
    t, feet = _still()
    run = 6.4 * np.clip(1.0 - np.abs(t - 1.0) / 0.8, 0.0, 1.0)  # los restadores van y vuelven a 8 m/s
    feet[:, 2:, 1] -= run[:, None]
    _check(_fn(t, feet, 3.0), "calma", None, 8.0, 5.0)


def test_sc4_refractario_de_d4_y_de_d5():
    t, feet = _still(10.0)
    second = 3.0 * np.clip(t - 8.2, 0.0, 1.5)[:, None] * np.where(P0[:, 1] < 10, 1.0, -1.0)
    feet[:, :, 1] += _out_and_back(t, 4.2) + second
    case = _fn(t, feet, 8.2, params=ServeParams(refractory_s=10.0))
    _check(case, "refractario", "d4", 4.0, 10.0, atol=0.3)  # último armado (≈ 8,2) − candidato anterior (≈ 4,2)
    assert case["attrs"] == {"bloqueante_emitido": True, "fp_a_5s": True}
    t, feet = scene()  # el golpe de 3,0 emite por D5.2 y a 1,2 s el candidato de jugadores está en refractario
    case = _fn(t, feet, 4.3, events=[ev(3.0, "hit", (7.1, 1.6))])
    _check(case, "refractario", "d5", 1.2, 2.0, atol=0.1)


def _step(t, at: float, player: int | slice, dx: float, feet):
    feet[t >= at - 1e-9, player, 0] += dx


def test_sc4_ruptura_ningun_movido_y_sigue_armado():
    t, feet = _still()
    _step(t, 4.2, slice(None), 0.3, feet)  # un paso de 0,3 m: rompe la quietud sin llegar a `break_disp_m`
    _check(_fn(t, feet, 4.0), "ruptura", "ninguno", 0.3, 0.55, atol=0.05)
    case = _fn(*_still(12.0), 4.0)  # nadie se mueve y el tramo se cierra a 8 s de la marca
    _check(case, "ruptura", "sigue_armado")
    assert case["param"] is None


def test_sc4_ruptura_uno_no_vuelve_y_segundo_tarde():
    t, feet = scene(movers=(1,))
    _step(t, 4.2, 2, 0.3, feet)
    _check(_fn(t, feet, 4.0), "ruptura", "uno", 0.3, 0.55, atol=0.05)
    t, feet = _still()
    _step(t, 4.2, 0, -0.58, feet)  # sale pero no llega a `return_disp_m`
    _check(_fn(t, feet, 4.0), "ruptura", "no_vuelve", 0.58, 0.6, atol=0.01)
    case = _fn(*scene(movers=(0,)), 4.0)  # sale 4,5 m y no vuelve
    _check(case, "ruptura", "no_vuelve", 4.5, 0.3, atol=0.05)
    assert case["param"] == "return_to_m"
    t, feet = _still()
    _step(t, 4.2, 0, -1.0, feet)
    _step(t, 5.2, 1, 1.0, feet)
    _check(_fn(t, feet, 4.0), "ruptura", "segundo_tarde", 1.0, 0.6, atol=0.05)


def test_sc4_veto_de_golpes_y_de_pelota_vista():
    far = [ev(1.0, "hit", (3.0, 17.0)), ev(2.0, "hit", (3.0, 17.0))]
    _check(_fn(*scene(), 4.0, events=far), "veto", "golpes", 2, 2)
    t, feet = scene()
    _check(_fn(t, feet, 4.0, events=[], ball_seen=np.zeros(len(t), bool)), "veto", "vista", 0.0, 0.2)


def _trio():
    """Saques a 4,2 (jugadores), 7,6 (sólo golpe con formación) y 12,9 (jugadores): sobra el de en medio. El tercero
    queda a más de 5 s del segundo: su tramo no habla de la marca de en medio."""
    t, feet = _still(16.0)
    feet[:, :, 1] += _out_and_back(t, 4.2) + _out_and_back(t, 12.9)
    return t, feet, [ev(7.6, "hit", (7.1, 1.6))]


def test_sc4_d6_trio_y_otra_marca():
    t, feet, events = _trio()
    case = _fn(t, feet, 7.6, others=(4.2, 12.9), events=events)
    _check(case, "d6", "trio")
    assert case["attrs"]["evidencia"] == 2  # es la regla D5 que lo emitió, no la clase de evidencia de D6
    case = _fn(*scene(), 4.9, others=(4.2,))  # dos marcas y una sola emisión
    _check(case, "d6", "otra_marca")
    assert case["attrs"]["otro_saque"] is False


def _two_serves():
    """Sólo pelota: un primero fallado a 3,0 y su segundo a 10,0, unidos en una emisión."""
    t = np.arange(round(20 * FPS)) / FPS
    events = [ev(2.3, "bounce", (7.3, 1.8)), ev(3.0, "hit", (7.0, 1.5)), ev(9.3, "bounce", (7.3, 1.8)),
              ev(10.0, "hit", (7.0, 1.5))]
    return t, events


def test_sc4_marca_casada_por_el_otro_saque_de_la_emision():
    t, events = _two_serves()
    case = _fn(t, None, 9.5, others=(3.0,), events=events)
    _check(case, "d6", "otra_marca")
    assert case["attrs"]["otro_saque"] is True


def test_sc4_emitido_lejos():
    case = _fn(*scene(), 5.5)
    _check(case, "emitido_lejos", None, -1.3, 1.0, atol=0.1)
    assert case["value"] < 0 and case["attrs"]["fp_a_5s"] is True


# ----------------------------------------------------------------------------------------------- SC5: «otra»
def test_sc5_otra_con_su_nota():
    _check(_fn(*scene(), 100.0), "otra", "sin_fotogramas")
    t, feet = _still()
    feet[:] = [[7.0, 1.5], [2.5, 7.0], [2.5, 13.0], [7.5, 18.5]]  # las dos mitades cumplen y empatan
    _check(_fn(t, feet, 4.0), "otra", "empate_de_mitades")
    _check(_fn(*_still(), 1.0, params=ServeParams(still_s=3.0)), "otra", "inicio_del_video")
    t, events = _two_serves()
    _check(_fn(t, None, 3.0, events=events, tramo="fit", cut_s=9.0), "otra", "emision_cruza_el_corte")


# ------------------------------------------------------------------------------------------- SC6: la vía D5.2
def _walking():
    t, feet = _still()
    feet[:, :, 0] += (0.6 * t - 2.4)[:, None]  # nunca quietos; en t = 4 el sacador pasa por x = 7
    return t, feet


def test_sc6_via_del_golpe_con_formacion():
    hit = ev(4.0, "hit", (7.1, 1.6))
    case = _fn(*_walking(), 4.0, events=[ev(2.0, "hit", (3.0, 17.0)), hit])
    _check(case, "veto", "golpes", 1, 1)  # D5.2 veta con un solo golpe lejano; los jugadores pararon en quietud
    case = _fn(*_walking(), 4.0, events=[ev(4.0, "hit", (2.0, 1.6))])
    assert (case["cause"], case["attrs"]["d52"]) == ("quietud", "distancia")
    far = [ev(1.0, "hit", (3.0, 17.0)), ev(2.0, "hit", (3.0, 17.0))]
    case = _fn(*scene(), 4.0, events=[*far, ev(3.9, "hit", (7.1, 1.6))])
    _check(case, "veto", "golpes", 2, 2)  # los jugadores ya estaban en D5: manda su vía
    assert "d52" not in case["attrs"]


def test_sc6_el_golpe_amplia_la_ventana():
    t, feet = _still()
    feet[:140, 1, 1] = 1.5  # el compañero llega a los 5,6 s, fuera de la ventana de la fila (ii)
    hit = ev(4.9, "hit", (5.0, 1.5))
    assert _fn(t, feet, 4.0, events=[hit], ball=False)["cause"] == "formacion"
    case = _fn(t, feet, 4.0, events=[hit])
    assert (case["cause"], case["attrs"]["d52"]) == ("form_frac", "formacion")


# ------------------------------------------------------------------------------------- SC7: qué intento gana
def test_sc7_gana_el_nivel_mas_alto_y_despues_el_mas_cercano():
    t, feet = scene(t_hit=4.8)
    _step(t, 3.0, slice(None), 0.3, feet)  # primer tramo: nadie se mueve; segundo: rompe y lo veta la pelota
    case = _fn(t, feet, 4.0, events=[], ball_seen=np.zeros(len(t), bool))
    _check(case, "veto", "vista", 0.0, 0.2)
    t, feet = scene(t_hit=4.8, movers=(1,))
    _step(t, 3.0, slice(None), 0.3, feet)  # dos abortos: «uno» llega más lejos que «ninguno»
    assert _fn(t, feet, 4.0)["detail"] == "uno"
    t, feet = _still()
    _step(t, 4.2, slice(None), 0.3, feet)  # dos tramos en «ninguno»: el primero acaba junto a la marca
    assert _fn(t, feet, 4.0)["value"] > 0.2
    assert _fn(t, feet, 7.0)["value"] == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------------------------------ SC8: contextos
def test_sc8_contexto_de_un_fp():
    t, feet = scene(dur_s=20.0, t_hit=12.0)

    def context(*spans):
        (fp,) = _classify(t, feet, [mark(i + 1, a, b) for i, (a, b) in enumerate(spans)])["fp"]
        return fp["context"], fp["attrs"].get("marca_cercana")

    assert context((14.0, 15.0)) == (1, "fn")
    assert context((10.0, 15.0)) == (1, "fn")  # a ≤ 5 s y además dentro del punto: gana el 1
    assert context((2.0, 15.0)) == (2, None)
    assert context((1.0, 3.0), (19.0, 19.5)) == (3, None)
    assert context((19.0, 19.5)) == (4, None)
    marks = [mark(1, 10.0, 20.0)]
    assert [st._context(s, marks) for s in (5.0, 15.0, 4.99, 15.01, 20.0, 20.01)] == [1, 1, 4, 2, 2, 4]
    assert st._context(3.0, []) == 4


# --------------------------------------------------------------------------------------- SC9: dos saques
def test_sc9_un_fp_con_dos_saques_cuenta_una_vez():
    t, events = _two_serves()
    for inicio, role, other in ((12.0, "segundo", "primero_fallado"), (6.5, "primero_fallado", "segundo")):
        (fp,) = _classify(t, None, [mark(1, inicio, 19.0)], events=events)["fp"]
        assert (fp["rule"], fp["role"], fp["attrs"]["dos_saques"]) == (4, role, True)
        assert (fp["attrs"]["otro_regla"], fp["attrs"]["otro_papel"]) == (4, other)
    t, feet = _still(16.0)
    feet[:, :, 1] += _out_and_back(t, 4.2) + _out_and_back(t, 10.2)
    (fp,) = _classify(t, feet, [mark(1, 13.0, 15.0)], events=[ev(10.1, "hit", (7.1, 1.6))])["fp"]
    assert (fp["rule"], fp["role"], fp["attrs"]["otro_regla"]) == (1, "segundo", 3)


# -------------------------------------------------------------------------------- SC10: regla y margen
def _fp(t, feet, **kwargs) -> dict:
    (fp,) = _classify(t, feet, [mark(1, 7.0, 7.9)], **kwargs)["fp"]
    return fp


def test_sc10_regla_de_cada_fp():
    hit = ev(4.1, "hit", (7.1, 1.6))
    fp = _fp(*scene(), events=[hit])
    assert fp["rule"] == 1 and fp["attrs"]["golpes_lejanos"] == 0
    fp = _fp(*_walking(), events=[ev(4.0, "hit", (7.1, 1.6))])
    # golpe a 0,14 m del sacador (x = 7): lo más justo es el compañero a 3 m de la red (5 − 3) / 5
    assert (fp["rule"], fp["condition"]) == (2, "companero") and fp["slack"] == pytest.approx(0.4)
    assert _fp(*scene())["rule"] == 3
    events = [ev(3.3, "bounce", (7.3, 1.8)), ev(4.0, "hit", (7.0, 1.5))]
    fp = _fp(np.arange(round(8 * FPS)) / FPS, None, events=events)
    assert (fp["rule"], fp["condition"]) == (4, "franja")
    assert (fp["value"], fp["slack"]) == pytest.approx((8.5, 2.05 / 4.05))


def test_sc10_la_condicion_mas_justa_es_el_companero_y_no_form_frac():
    t, feet = scene(movers=(0, 2, 3))  # el compañero no se mueve: su distancia es la misma en todo el armado
    feet[:, 1, 1] -= 1.9  # el compañero a 4,9 m de la red y todo lo demás holgado
    fp = _fp(t, feet)
    assert (fp["rule"], fp["condition"]) == (3, "companero")
    assert (fp["value"], fp["threshold"], fp["slack"]) == pytest.approx((4.9, 5.0, 0.02))
    assert _fp(*scene())["condition"] != "form_frac"  # form_frac = 1 es la mejor posible: nunca la más justa


def test_sc6_refractario_en_la_via_del_golpe():
    # el golpe de 3,0 emite por D5.2; el de 4,5, a 1,5 s, queda en refractario (los jugadores, en quietud)
    events = [ev(3.0, "hit", (6.4, 1.6)), ev(4.5, "hit", (7.3, 1.6))]
    _check(_fn(*_walking(), 4.5, events=events), "refractario", "d5", 1.5, 2.0)


# ---------------------------------------------------------------- SC10: valor, umbral y holgura de cada condición
def _conditions(monkeypatch, t, feet, **kwargs) -> dict[str, tuple[float, float, float]]:
    seen = []
    original = st._fp_conditions
    monkeypatch.setattr(st, "_fp_conditions", lambda *a: seen.append(original(*a)) or seen[-1])
    _fp(t, feet, **kwargs)
    (conditions,) = seen
    return {c["condition"]: (c["value"], c["threshold"], c["slack"]) for c in conditions}


def _assert_conditions(got, want):
    assert set(got) == set(want)
    for name, expected in want.items():
        assert got[name] == pytest.approx(expected, abs=1e-6), name


# formación de `P0`: sacador a 8,5 m de la red, restador a 8 y compañero a 3
_FORMATION = {"sacador": (8.5, 6.45, 2.05 / 4.05), "restador": (8.0, 6.0, 2.0 / 4.5), "companero": (3.0, 5.0, 0.4)}
_ARMING = {**_FORMATION, "form_frac": (1.0, 0.8, 1.0), "quietud": (0.0, 0.4, 1.0), "calma": (0.0, 5.0, 1.0)}
_HIT_DIST = float(np.hypot(0.1, 0.1))  # el golpe en (7,1, 1,6), el sacador en (7,0, 1,5)


def _stepped():
    """Quietos en `P0` y, a 4,2 s, los cuatro dan un paso de 1 m en x: el arranque se fecha en 4,04 s."""
    t, feet = _still()
    _step(t, 4.2, slice(None), 1.0, feet)
    return t, feet


def test_sc10_condiciones_de_las_reglas_1_y_3(monkeypatch):
    t, feet = _stepped()
    broke = {"desplazamiento": (1.0, 0.55, 0.45 / 0.55), "retraso": (0.0, 0.6, 1.0)}
    got = _conditions(monkeypatch, t, feet, events=[ev(4.1, "hit", (7.1, 1.6))])
    _assert_conditions(got, {**_ARMING, **broke, "hit_dist": (_HIT_DIST, 1.0, 1.0 - _HIT_DIST),
                             "hit_dt": (0.06, 0.8, 1.0 - 0.06 / 0.8)})
    got = _conditions(monkeypatch, t, feet, events=[], ball_seen=np.ones(len(t), bool))
    _assert_conditions(got, {**_ARMING, **broke, "seen_min": (1.0, 0.2, 1.0)})


def test_sc10_condiciones_del_sacador_que_sale_y_vuelve(monkeypatch):
    t, feet = _still()
    # sale 0,9 m de golpe a los 5,0 s y a los 5,8 s vuelve hasta 0,1 m de donde estaba
    feet[t >= 5.0, 0, 0] -= 0.9
    feet[t >= 5.8, 0, 0] += 0.8
    got = _conditions(monkeypatch, t, feet)
    _assert_conditions(got, {**_ARMING, "desplazamiento": (0.9, 0.55, 0.35 / 0.55),
                             "return_disp": (0.9, 0.6, 0.3 / 0.6), "return_to": (0.1, 0.3, 0.2 / 0.3)})


def test_sc10_condiciones_de_las_reglas_2_y_4(monkeypatch):
    t, feet = _walking()
    got = _conditions(monkeypatch, t, feet, events=[ev(4.0, "hit", (7.1, 1.6))], ball_seen=np.ones(len(t), bool))
    _assert_conditions(got, {**_FORMATION, "hit_form_frac": (1.0, 0.5, 1.0), "seen_min": (1.0, 0.2, 1.0),
                             "calma": (0.6, 5.0, 0.88), "hit_dist": (_HIT_DIST, 1.0, 1.0 - _HIT_DIST),
                             "franja": (8.4, 6.45, 1.95 / 4.05)})
    events = [ev(3.3, "bounce", (7.3, 1.8)), ev(4.0, "hit", (7.0, 1.5))]
    got = _conditions(monkeypatch, np.arange(round(8 * FPS)) / FPS, None, events=events)
    dist = float(np.hypot(0.3, 0.3))
    _assert_conditions(got, {"franja": (8.5, 6.45, 2.05 / 4.05), "sin_jugadores": (1.0, 0.5, 1.0),
                             "hueco_golpe": (6.0, 3.0, 1.0), "bote_dist": (dist, 1.0, 1.0 - dist),
                             "bote_tiempo": (0.7, 0.2, 0.5 / 0.65)})


def test_sc14_cuartiles_del_margen_a_mano():
    def case(name, value, threshold):
        return {"param": name, "value": value, "threshold": threshold}

    cases = [case("a", 0.5, 0.4), case("a", 0.7, 0.4), case("a", -1.2, 0.4), case("a", None, None),
             case("b", 0.5, 0.4), case("b", 0.7, 0.4)]
    out = st._margins(cases, "param", ["a", "b", "c"])
    # incumplimientos de «a»: 0,1, 0,3 y 0,8 (el desfase negativo cuenta por su módulo): 25 %, 75 % y 200 % del umbral
    assert out["b"] == {"n": 2} and set(out) == {"a", "b"}
    assert (out["a"]["n"], out["a"]["sin_margen"]) == (4, 1)
    assert out["a"]["units"] == pytest.approx({"q1": 0.2, "median": 0.3, "q3": 0.55})
    assert out["a"]["pct"] == pytest.approx({"q1": 50.0, "median": 75.0, "q3": 137.5})


# -------------------------------------------------------------------------------- SC12: loss_stages y bordes
def test_sc12_el_contraste_con_loss_stages_coincide():
    data, marks = _stage_scene()
    fn = st.classify(data, ServeParams(), marks, False, 140.0, 1.0, 1.0, "fit")["fn"]
    stages = sr.loss_stages(data, ServeParams(), marks, cut_s=140.0, tol_s=1.0)["counts"]
    got = st.stage_contrast(fn, stages)
    assert got == {"pies": 1, "formacion": 1, "quietud": 1, "calma": 1, "ruptura_o_emparejado": 2}
    assert [c["cause"] for c in fn] == ["hueco", "formacion", "quietud", "calma", "ruptura", "d6"]
    assert fn[3]["inicio"] == pytest.approx(90.2)  # un fotograma armado cae justo en el borde de su ventana
    with pytest.raises(sr.RealError, match="loss_stages"):
        st.stage_contrast(fn, {**stages, "calma": 0})


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_sc12b_un_desfase_justo_por_encima_de_la_tolerancia_es_emitido_lejos(side):
    t, feet = scene()
    (serve,) = sr._detect(sr.Inputs(t, np.arange(len(t)), feet, None, None), ServeParams(), False).serves
    inicio, seen = serve.t + side, 0
    for _ in range(4):
        inicio = float(np.nextafter(inicio, side * np.inf))
        if abs(serve.t - inicio) <= 1.0:
            continue  # todavía casa
        _check(_fn(t, feet, inicio), "emitido_lejos", None, -side, 1.0)
        seen += 1
    assert seen


# ----------------------------------------------------------------- T-303: el clasificador con las reglas encendidas
@pytest.mark.parametrize(("drift", "role", "value", "threshold"), [
    ({0: 0.55}, "sacador", 0.55, 0.5),  # SC3: el sacador se juzga contra su límite de la regla 1
    ({2: 0.48}, "restador", 0.48, 0.44),  # SC3: el restador, contra el de la regla 2
    ({1: 0.42}, "companero", 0.42, 0.4),  # el compañero no tiene margen
])
def test_t303_sc3_causa_y_umbral_del_modo_que_menos_incumple(drift, role, value, threshold):
    case = _fn(*drift_scene(drift), 4.0, params=ServeParams(**ON))
    _check(case, "quietud", role, value, threshold, atol=0.01)  # el fotograma elegido es el de menor exceso
    assert case["param"] == "still_speed_ms"


@pytest.mark.parametrize(("drift", "role"), [({0: 0.48}, "sacador"), ({2: 0.42}, "restador")])
def test_t303_sc1_sc2_apagadas_la_causa_es_la_de_t302(drift, role):
    _check(_fn(*drift_scene(drift), 4.0), "quietud", role, max(drift.values()), 0.4, atol=0.005)


@pytest.mark.parametrize(("drift", "armed", "value", "threshold"), [
    ({}, "estricto", None, None),
    ({0: 0.48}, "sacador", 0.48, 0.5),
    ({2: 0.42}, "restadores", 0.42, 0.44),
])
def test_t303_sc12_el_fp_dice_como_armo_y_su_margen(drift, armed, value, threshold):
    fp = _fp(*drift_scene(drift), params=ServeParams(**ON))
    assert (fp["rule"], fp["attrs"]["armado"]) == (3, armed)
    if value is not None:  # la condición más justa es la quietud contra el límite del modo que armó
        assert (fp["condition"], fp["value"], fp["threshold"]) == pytest.approx(("quietud", value, threshold), abs=0.005)


def test_t303_sc12_sin_reglas_no_hay_atributo_y_el_golpe_con_formacion_tampoco():
    assert "armado" not in _fp(*scene())["attrs"]
    fp = _fp(*_walking(), events=[ev(4.0, "hit", (7.1, 1.6))], params=ServeParams(**ON))
    assert fp["rule"] == 2 and "armado" not in fp["attrs"]  # la regla 2 no arma
    fp = _fp(*drift_scene({0: 0.48}), events=[ev(4.1, "hit", (7.1, 1.6))], params=ServeParams(**ON))
    assert (fp["rule"], fp["attrs"]["armado"]) == (1, "sacador")


def test_t303_sc13_el_contraste_con_loss_stages_coincide_encendidas():
    data, marks = _stage_scene()
    params = ServeParams(**ON)
    fn = st.classify(data, params, marks, False, 140.0, 1.0, 1.0, "fit")["fn"]
    stages = sr.loss_stages(data, params, marks, cut_s=140.0, tol_s=1.0)["counts"]
    st.stage_contrast(fn, stages)
    t, feet = drift_scene({0: 0.48})
    one = sr.Inputs(t, np.arange(len(t)), feet, None, None)
    for p, quiet in ((ServeParams(), 1), (params, 0)):
        assert sr.loss_stages(one, p, [mark(1, 4.0, 5.0)], cut_s=8.0, tol_s=1.0)["counts"]["quietud"] == quiet


# ------------------------------------------------------------------------------- SC14: el agregado versionado
_TOP = {"schema", "commit", "sha256", "stage_contrast", "rows"}
_ROW = {"tramo", "label", "tp", "fp", "fn", "emissions_two_serves", "fn_causes", "fn_details", "fn_thresholds",
        "fn_sin_margen", "fn_attrs", "fp_rule_context", "fp_rule", "fp_context", "fp_role", "fp_margins", "fp_attrs",
        "fp_two_serves", "unexplained"}
_RATIO = {"num", "den", "value", "ci95"}
_FN_ATTR = r"(d52|fp_a_5s|otro_saque|bloqueante_emitido|evidencia)=\w+"
_FP_ATTR = r"(dos_saques|marca_cercana|golpes_lejanos)=\w+"
_THRESHOLDS = {"pies_min", "pies_max", "gap_max_s", "jugadores_por_mitad", "server_min_net_m", "partner_max_net_m",
               "receiver_min_net_m", "form_frac", "still_speed_ms", "calm_speed_ms", "refractory_s", "break_disp_m",
               "break_window_s", "return_disp_m", "return_to_m", "far_hit_veto", "seen_min", "tol_s"}


def test_sc14_el_agregado_versionado_no_lleva_tiempos_ni_recall():
    text = (ROOT / "benchmarks/serves/t302_study.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    assert set(doc) == _TOP and doc["schema"] == st.SCHEMA and not re.search(r"\d:\d\d", text)
    cfg = sr.load_config(ROOT / "benchmarks/serves/t300.json")
    measure = json.loads((ROOT / "benchmarks/serves/t300_measure.json").read_text(encoding="utf-8"))
    assert doc["sha256"] == {"marks": cfg["profile"]["marks_sha256"], "cache": cfg["profile"]["cache_sha256"],
                             **{n: cfg["inputs"][n]["sha256"] for n in ("detections", "calib", "report")}}
    assert doc["stage_contrast"] == st._T300_STAGES and set(doc["rows"]) == set(st.ROWS)
    expected = {"i_medir": measure["rows"]["i"], "ii_medir": measure["rows"]["ii"], "ii_ajuste": cfg["profile"]["fit"]}
    for name, row in doc["rows"].items():
        assert set(row) == _ROW, name
        for key in ("tp", "fp", "fn", "emissions_two_serves"):
            assert row[key] == expected[name][key], (name, key)
        cross = [row["fp_rule_context"][str(r)][str(c)] for r in st.RULES for c in st.CONTEXTS]
        assert sum(v["num"] for v in row["fn_causes"].values()) == row["fn"]
        assert sum(v["num"] for v in cross) == row["fp"] == sum(v["num"] for v in row["fp_context"].values())
        assert set(row["fn_causes"]) == set(st.CAUSES)
        assert set(row["fn_details"]) <= {f"{c}/{d}" for c, ds in st.CAUSES.items() for d in ds}
        for section in ("fn_causes", "fn_details", "fp_rule", "fp_context", "fp_role"):
            assert all(set(v) == _RATIO for v in row[section].values()), section
        assert all(set(v) == _RATIO for v in cross)
        assert set(row["fn_thresholds"]) <= _THRESHOLDS and set(row["fp_margins"]) <= set(st.CONDITIONS)
        for entry in (*row["fn_thresholds"].values(), *row["fp_margins"].values()):
            assert set(entry) <= {"n", "sin_margen", "units", "pct"} and (entry["n"] >= 3 or set(entry) == {"n"})
            assert all(set(entry[k]) == {"q1", "median", "q3"} for k in ("units", "pct") if k in entry)
        assert all(re.fullmatch(_FN_ATTR, k) for k in row["fn_attrs"])
        assert all(re.fullmatch(_FP_ATTR, k) for k in row["fp_attrs"])
        assert set(row["fp_two_serves"]) == {"num", "other"} and set(row["unexplained"]) == {"fn_otra", "fp_context_3"}
        assert all(re.fullmatch(r"r[1-4]_(primero|primero_fallado|segundo)", k) for k in row["fp_two_serves"]["other"])


# ------------------------------------------------------------------------------------------------- SC13: study
def _study_setup(tmp_path, monkeypatch, starts=None):
    """Datos en `data/` (con su perfil y su medida) y el código con su configuración en otro repo, `code/`."""
    monkeypatch.setattr(sr, "report_points", lambda raw: [{"start": s + 0.3} for s in _SERVE_T])
    root, code = tmp_path / "data", tmp_path / "code"
    root.mkdir()
    cfg = _real_setup(root)
    if starts:
        _write_marks(root / "runs/marks.csv", starts)
    sr.fit(cfg, root, workers=1)
    _git(root, "add", "t300.json")
    _git(root, "commit", "-q", "-m", "perfil")
    sr.measure(cfg, root)
    code.mkdir()
    shutil.copy(cfg, code / "t300.json")
    shutil.copy(root / "runs/T-300/measure.json", code / "t300_measure.json")
    _git(code, "init", "-q")
    _git(code, "add", ".")
    _git(code, "commit", "-q", "-m", "código")
    return code / "t300.json", root, code


def _commit(code):
    _git(code, "add", ".")
    _git(code, "commit", "-q", "-m", "x")


def test_sc13_study_se_niega_y_no_escribe(tmp_path, monkeypatch):
    cfg, root, code = _study_setup(tmp_path, monkeypatch)
    out_dir = root / "runs/T-302"

    def refused(match):
        with pytest.raises(sr.RealError, match=match):
            st.study(cfg, root, code)
        assert not out_dir.exists() or sorted(p.name for p in out_dir.iterdir()) == ["summary.json"]

    (code / "suelto.py").write_text("", encoding="utf-8")
    refused("sin commit")
    (code / "suelto.py").unlink()
    for path, name in (("runs/T-294/calib.json", "calib"), ("runs/marks.csv", "marks"),
                       ("runs/T-294/detections.jsonl", "detections"), ("runs/T-294/report.json", "report"),
                       ("runs/T-300/inputs.npz", "cache")):
        original = (root / path).read_bytes()
        (root / path).write_bytes(original + b"\n")
        refused(name)
        (root / path).write_bytes(original)

    text = cfg.read_text(encoding="utf-8")
    cfg.write_text(json.dumps({**json.loads(text), "profile": None}), encoding="utf-8")
    _commit(code)
    refused("perfil")
    cfg.write_text(text, encoding="utf-8")

    reference = code / "t300_measure.json"
    good = reference.read_text(encoding="utf-8")
    bad = json.loads(good)
    bad["rows"]["ii"]["fp"] += 1
    reference.write_text(json.dumps(bad), encoding="utf-8")
    _commit(code)
    monkeypatch.setattr(st, "classify", lambda *a, **k: pytest.fail("clasificó sin reproducir"))
    refused("no se reproduce")
    reference.write_text(good, encoding="utf-8")
    _commit(code)

    out_dir.mkdir()
    (out_dir / "summary.json").write_text("{}", encoding="utf-8")
    refused("ya existe")


def test_sc13_study_escribe_solo_agregados_con_el_commit_del_codigo(tmp_path, monkeypatch, capsys):
    # una marca de cada tramo, lejos de su saque: hay FN y FP que clasificar y, por tanto, instantes que filtrar
    cfg, root, code = _study_setup(tmp_path, monkeypatch, starts=(4.0, 14.73, 27.37, 36.0))
    spec = importlib.util.spec_from_file_location("serves_study_cli", ROOT / "scripts/experiments/serves_study.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "ROOT", code)
    capsys.readouterr()
    assert cli.main(["study", "--root", str(root), "--config", str(cfg)]) == 0
    stdout = capsys.readouterr().out
    doc = json.loads((root / "runs/T-302/summary.json").read_text(encoding="utf-8"))
    assert json.loads(stdout) == doc and (root / "runs/T-302/cases.json").is_file()
    assert doc["commit"] == sr.git_info(code)["sha"] != sr.git_info(root)["sha"]
    assert set(doc["rows"]) == {"i_medir", "ii_medir", "ii_ajuste"}  # la fila (i) de ajuste no se calcula
    cases = json.loads((root / "runs/T-302/cases.json").read_text(encoding="utf-8"))["rows"]
    assert all(row["fn"] and row["fp"] for row in cases.values())
    instants = {c["inicio"] for row in cases.values() for c in row["fn"]} | {c["t"] for row in cases.values()
                                                                             for c in row["fp"]}
    assert {14.73, 27.37} <= instants

    def numbers(node):
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, list):
            return [x for v in node for x in numbers(v)]
        return [node] if isinstance(node, float) else []

    text = (root / "runs/T-302/summary.json").read_text(encoding="utf-8")
    assert not [s for s in instants for x in numbers(doc) if abs(x - s) < 1e-3]
    for s in instants | set(_SERVE_T):
        for out in (stdout, text):
            assert _clock(s) not in out and f": {s}," not in out and f"[{s}" not in out
    for key in ('"t":', '"inicio":', '"mark":', '"recall":', '"precision":'):
        assert key not in stdout and key not in text
    assert cli.main(["--root", str(root), "--config", str(cfg)]) == 1
    assert "ya existe" in capsys.readouterr().err
