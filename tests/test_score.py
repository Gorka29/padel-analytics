"""Marcador propuesto y revisión humana (T-023): motor, correcciones, lados y escenario de T-022 (b)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from score_scenarios import (
    REPS,
    build_matches,
    chained_points,
    games_correct,
    oracle_corrections,
    oracle_identical,
    pair_with_truth,
    points_doc,
    table,
    truth_corrections,
    winner_correct,
)

from padel.analytics.points import _EVIDENCE as _POINT_RULES
from padel.analytics.score import (
    LOW_CONFIDENCE_RULES,
    REVIEW_REASONS,
    MatchFormat,
    load_corrections,
    parse_corrections,
    play,
    review_markdown,
    score_match,
)
from padel.tracking.players import SideChange

OROS = MatchFormat(golden_point=True)
VENT = MatchFormat(golden_point=False)
SUPER = MatchFormat(golden_point=True, final_set="super_tiebreak")
COMBOS = [MatchFormat(g, f) for g in (True, False) for f in ("normal", "super_tiebreak")]


def game(w: str, n: int = 1) -> list[str]:
    """`n` juegos seguidos de `w` sin que el rival puntúe (4 puntos cada uno)."""
    return [w] * (4 * n)


def alt_games(n: int) -> list[str]:
    """`n` juegos alternados T1, T2, T1, … (T1 abre)."""
    out: list[str] = []
    for i in range(n):
        out += game("T1" if i % 2 == 0 else "T2")
    return out


def disp(p, i: int) -> str:
    return p.states[i]["score"]["display"]


def break_games(p) -> list[int]:
    """Índices de juego (globales) cuyo último punto tiene cambio de lado."""
    return [g["index"] for g in p.games if g["last_point"] in p.break_after]


# --------------------------------------------------------------------------- SC1: casos a mano


def test_sc1_punto_de_oro_40_40_y_siguiente_punto():
    p = play(["T1", "T2", "T1", "T2", "T1", "T2", "T2"], OROS)
    assert [disp(p, i) for i in range(6)] == ["15-0", "15-15", "30-15", "30-30", "40-30", "40-40"]
    assert p.games[0]["winner"] == "T2" and p.games[0]["last_point"] == 6
    assert p.states[6]["score"]["games"] == [0, 1] and disp(p, 6) == "0-0"


def test_sc1_ventaja_y_vuelta_a_iguales():
    p = play(["T1", "T2", "T1", "T2", "T1", "T2", "T1", "T2", "T2", "T2"], VENT)
    assert [disp(p, i) for i in range(10)] == ["15-0", "15-15", "30-15", "30-30", "40-30", "40-40", "AD-40",
                                                "40-40", "40-AD", "0-0"]
    assert p.games[0]["winner"] == "T2" and p.states[9]["score"]["games"] == [0, 1]


def test_sc1_set_7_5():
    p = play(alt_games(10) + game("T1", 2), OROS)
    assert p.sets == [{"games": [7, 5], "tiebreak_points": None, "winner": "T1"}]
    assert p.sets_won == [1, 0] and not p.finished
    assert p.games[-1]["games_after"] == [7, 5] and p.games[-1]["winner"] == "T1"
    # 6-5 no cierra el set
    q = play(alt_games(10) + game("T1"), OROS)
    assert q.sets == [] and q.current["games"] == [6, 5]


def test_sc1_tiebreak_7_6_siete_cinco():
    p = play(alt_games(12) + ["T1", "T2"] * 5 + ["T1", "T1"], OROS)
    assert p.sets == [{"games": [7, 6], "tiebreak_points": [7, 5], "winner": "T1"}]
    g = p.games[-1]
    assert g["mode"] == "tiebreak" and g["number"] == 13 and g["games_after"] == [7, 6]
    assert [disp(p, i) for i in (len(p.states) - 3, len(p.states) - 2)] == ["5-5", "6-5"]  # tie-break: números


def test_sc1_tiebreak_7_6_nueve_siete():
    tb = ["T1", "T2"] * 6  # 6-6
    p = play(alt_games(12) + tb, OROS)
    assert p.current["games"] == [6, 6] and p.current["display"] == "6-6" and p.current["mode"] == "tiebreak"
    p = play(alt_games(12) + tb + ["T2", "T1", "T1", "T1"], OROS)  # 6-7, 7-7, 8-7, 9-7
    n = len(p.states)
    assert [disp(p, i) for i in (n - 4, n - 3, n - 2)] == ["6-7", "7-7", "8-7"]
    assert p.sets == [{"games": [7, 6], "tiebreak_points": [9, 7], "winner": "T1"}]


def test_sc1_super_tiebreak_10_8():
    base = game("T1", 6) + game("T2", 6)  # sets 1-1
    p = play(base + ["T1", "T2"] * 8 + ["T1", "T1"], SUPER)
    assert p.sets == [{"games": [6, 0], "tiebreak_points": None, "winner": "T1"},
                      {"games": [0, 6], "tiebreak_points": None, "winner": "T2"},
                      {"games": [1, 0], "tiebreak_points": [10, 8], "winner": "T1"}]
    assert p.finished and p.winner == "T1" and p.sets_won == [2, 1]
    assert p.games[-1]["mode"] == "super_tiebreak" and p.games[-1]["number"] == 1
    # con tercer set normal, los mismos ganadores no son un super tie-break
    q = play(base + ["T1", "T2"] * 8 + ["T1", "T1"], OROS)
    assert not q.finished and q.sets_won == [1, 1]


def test_sc1_partido_2_0_y_2_1():
    s1 = alt_games(6) + game("T1", 3)  # 6-3
    s2 = alt_games(8) + game("T1", 2)  # 6-4
    p = play(s1 + s2, OROS)
    assert p.finished and p.winner == "T1" and p.sets_won == [2, 0]
    assert [s["games"] for s in p.sets] == [[6, 3], [6, 4]]
    set1 = alt_games(8) + game("T2", 2)  # 4-6
    set2 = alt_games(6) + game("T1", 3)  # 6-3
    set3 = alt_games(12) + ["T1", "T2"] * 5 + ["T1", "T1"]  # 7-6 (7-5)
    q = play(set1 + set2 + set3, OROS)
    assert q.finished and q.winner == "T1" and q.sets_won == [2, 1]
    assert [s["games"] for s in q.sets] == [[4, 6], [6, 3], [7, 6]]
    assert [s["winner"] for s in q.sets] == ["T2", "T1", "T1"]


def test_sc1_nada_suma_tras_el_final():
    p = play(game("T1", 6) + game("T1", 6) + ["T2"] * 4, OROS)
    assert p.finished and p.after_end[-4:] == [True] * 4 and p.states[-1] is None
    assert not any(p.after_end[:-4])


# --------------------------------------------------------------------------- SC2: cambios de lado en los casos


def test_sc2_lados_set_6_3_y_6_4():
    p = play(alt_games(6) + game("T1", 3) + game("T1"), OROS)  # 6-3 y primer juego del set siguiente
    assert break_games(p) == [0, 2, 4, 6, 8, 9]
    q = play(alt_games(8) + game("T1", 2) + game("T1"), OROS)  # 6-4 no cambia al cerrar; sí tras el 1.º
    assert break_games(q) == [0, 2, 4, 6, 8, 10]


def test_sc2_lados_tiebreak_nueve_siete_y_siete_cinco():
    tb = ["T1", "T2"] * 6 + ["T2", "T1", "T1", "T1"]  # 9-7
    p = play(alt_games(12) + tb, OROS)
    base = 48
    assert p.break_after == [1 * 4 - 1, 11, 19, 27, 35, 43, base + 5, base + 11, base + 15]
    assert break_games(p) == [0, 2, 4, 6, 8, 10, 12]  # el 13.º (7-6) cambia al cerrar, una sola vez
    q = play(alt_games(12) + ["T1", "T2"] * 5 + ["T1", "T1"], OROS)  # 7-5: suma 12 = cierre, una vez
    assert q.break_after.count(len(q.states) - 1) == 1 and q.break_after[-1] == len(q.states) - 1
    assert q.break_after[-2] == 48 + 5  # suma 6


def test_sc2_lados_super_tiebreak_cada_seis_y_no_al_final():
    base = game("T1", 6) + game("T2", 6)
    p = play(base + ["T1", "T2"] * 8 + ["T1", "T1"], SUPER)
    n0 = len(base)
    assert p.break_after[-2:] == [n0 + 5, n0 + 11]  # sumas 6 y 12; no tras el 10-8
    assert len(p.states) - 1 not in p.break_after


# --------------------------------------------------------------------------- SC3: invariantes con ganadores aleatorios


def _independent_breaks(p, winners):
    """Cambios de lado según el reglamento, recalculados a partir de los juegos cerrados."""
    out = set()
    for i, g in enumerate(p.games):
        n = sum(g["games_after"])
        last_match = p.finished and i == len(p.games) - 1
        if g["mode"] == "super_tiebreak":
            n = 1
        if n % 2 == 1 and not last_match:
            out.add(g["last_point"])
        if g["mode"] != "game":
            for k in range(g["first_point"], g["last_point"]):
                if (k - g["first_point"] + 1) % 6 == 0:
                    out.add(k)
    return sorted(out)


@pytest.mark.parametrize("fmt", COMBOS, ids=lambda f: f"oro={f.golden_point},{f.final_set}")
def test_sc3_invariantes_200_partidos_aleatorios(fmt):
    combo = COMBOS.index(fmt)
    rng = np.random.default_rng([23, combo])
    n_points = []
    for _ in range(200):
        pt = rng.uniform(0.3, 0.7)
        winners = ["T1" if x < pt else "T2" for x in rng.random(400)]
        p = play(winners, fmt)
        assert p.finished and max(p.sets_won) == 2 and len(p.sets) <= 3
        assert sum(p.sets_won) == len(p.sets)
        last_applied = max(i for i, s in enumerate(p.states) if s is not None)
        assert all(a for a in p.after_end[last_applied + 1:]) and not any(p.after_end[:last_applied + 1])
        n_points.append(last_applied + 1)
        for s_i, s in enumerate(p.sets):
            a, b = s["games"]
            third_super = fmt.final_set == "super_tiebreak" and s_i == 2
            if third_super:
                x, y = s["tiebreak_points"]
                assert (a, b) in ((1, 0), (0, 1)) and max(x, y) >= 10 and abs(x - y) >= 2
            elif max(a, b) == 7:
                assert (min(a, b)) in (5, 6)
                if min(a, b) == 6:
                    x, y = s["tiebreak_points"]
                    assert max(x, y) >= 7 and abs(x - y) >= 2
            else:
                assert max(a, b) == 6 and min(a, b) <= 4 and s["tiebreak_points"] is None
        for g in p.games:
            if g["mode"] != "game":
                continue
            idx = range(g["first_point"], g["last_point"] + 1)
            a = sum(winners[k] == g["winner"] for k in idx)
            b = len(idx) - a
            if fmt.golden_point:
                assert a == 4 and b <= 3
            else:
                assert a >= 4 and a - b >= 2 and (a == 4 or a - b == 2)
        assert p.break_after == _independent_breaks(p, winners)
    assert min(n_points) >= 40


# --------------------------------------------------------------------------- SC4: puntos que no suman


def test_sc4_none_no_cambia_el_marcador():
    flow = alt_games(6) + game("T1", 3) + alt_games(8) + game("T1", 2)
    base = play(flow, OROS)
    withn: list[str | None] = []
    ids = []
    for w in flow:
        withn.append(None)
        withn.append(w)
        ids.append(len(withn) - 1)
    p = play(withn, OROS)
    assert p.sets == base.sets and p.finished and p.sets_won == base.sets_won
    assert [p.states[i]["score"] for i in ids] == [s["score"] for s in base.states]
    assert all(p.states[i] is None for i in range(0, len(withn), 2))


def test_json_estable_de_play_sin_tipos_numpy():
    p = play(alt_games(6), OROS)
    json.dumps(p.games, allow_nan=False)


# --------------------------------------------------------------------------- score_match: revisión y correcciones


def make_doc(winners, rules=None, spacing=10.0):
    """JSON de T-022 a mano: el punto i empieza en `spacing·i` y dura 3 s."""
    pts = []
    for i, w in enumerate(winners):
        pts.append({"start": spacing * i, "end": spacing * i + 3.0, "closed_at": spacing * i + 4.0,
                    "cause": "double_bounce", "loser_half": None, "winner": w,
                    "rule": (rules or {}).get(i, "second_bounce"), "evidence": "observed"})
    return {"rules": {"restitution": 0.75}, "points": pts}


def dump(doc) -> str:
    return json.dumps(doc, allow_nan=False, sort_keys=True)


def test_baja_confianza_son_reglas_de_points():
    assert LOW_CONFIDENCE_RULES <= set(_POINT_RULES)
    assert REVIEW_REASONS == ("unknown_winner", "low_confidence_rule")


def test_marcado_exacto_por_regla():
    unknown_rules = {"single_receiver_bounce", "lost_ball", "inconsistent", "inconsistent_tail", "unknown_side"}
    rules = sorted(_POINT_RULES)
    winners = ["unknown" if r in unknown_rules else "T1" for r in rules]
    doc = score_match(make_doc(winners, dict(enumerate(rules))))
    for r, p in zip(rules, doc["points"], strict=True):
        want = ["unknown_winner"] if r in unknown_rules else (["low_confidence_rule"] if r in LOW_CONFIDENCE_RULES else [])
        assert p["review"] == want, r
    assert doc["review"] == [p["id"] for p in doc["points"] if p["review"]]
    assert doc["low_confidence_rules"] == sorted(LOW_CONFIDENCE_RULES)


def test_unknown_no_suma_y_la_correccion_lo_aplica():
    w = ["T1", "T1", "unknown", "T1", "T1"]
    d = score_match(make_doc(w, {2: "lost_ball"}))
    assert d["points"][2]["status"] == "skipped_unknown" and d["points"][2]["score"] is None
    assert d["points"][2]["winner"] is None and d["review"] == [2]
    assert d["games"][0]["last_point"] == 4  # 4 puntos T1 + uno sin sumar
    c = score_match(make_doc(w, {2: "lost_ball"}), corrections={2: "T2"})
    assert c["points"][2]["status"] == "applied" and c["points"][2]["winner"] == "T2"
    assert c["points"][2]["correction"] == "T2" and c["points"][2]["review"] == ["unknown_winner"]
    assert [g["last_point"] for g in c["games"]] == [4] and c["final"]["current"]["display"] == "0-0"
    assert c["points"][3]["score"]["display"] == "40-15"
    v = score_match(make_doc(w, {2: "lost_ball"}), corrections={2: "void"})
    assert v["points"][2]["status"] == "void" and v["points"][2]["winner"] is None


def test_correccion_de_un_punto_ya_decidido_recalcula_todo():
    w = ["T1"] * 4 + ["T2"] * 4
    base = score_match(make_doc(w))
    assert [g["winner"] for g in base["games"]] == ["T1", "T2"]
    fixed = score_match(make_doc(w), corrections={0: "T2", 1: "T2", 2: "T2", 3: "T2"})
    assert [g["winner"] for g in fixed["games"]] == ["T2", "T2"]
    assert fixed["points"][0]["proposed"] == "T1" and fixed["points"][0]["winner"] == "T2"


def test_puntos_tras_el_final_no_suman_y_abren_una_incoherencia():
    w = game("T1", 6) + game("T1", 6) + ["T2", "T2"]
    d = score_match(make_doc(w))
    n = len(w)
    assert d["final"]["finished"] and d["points"][n - 1]["status"] == "after_end"
    assert d["points"][n - 1]["score"] is None and d["points"][n - 1]["set"] is None
    assert d["review"] == []  # no cuentan como «a revisar»
    assert [(i["kind"], i["after_point"]) for i in d["incoherences"]] == [("points_after_end", n - 2)]
    assert d["side_check"] == "not_evaluated"


def test_sin_puntos_y_partido_sin_terminar():
    d = score_match({"rules": {}, "points": []})
    assert d["points"] == [] and d["final"] == {"finished": False, "winner": None, "sets_won": [0, 0],
                                                "current": None}
    e = score_match(make_doc(["T1", "T2"]))
    assert e["final"]["current"]["display"] == "15-15" and not e["final"]["finished"]


def test_formato_y_marcador_por_punto():
    w = ["T1", "T2"] * 3 + ["T1", "T2", "T2", "T2"]
    d = score_match(make_doc(w), fmt=MatchFormat(golden_point=False))
    assert d["format"]["golden_point"] is False and d["format"]["final_set"] == "normal"
    assert [p["score"]["display"] for p in d["points"]][5:] == ["40-40", "AD-40", "40-40", "40-AD", "0-0"]
    assert d["points"][-1]["score"]["games"] == [0, 1] and d["games"][0]["winner"] == "T2"


def test_correcciones_json_estable_y_orden_irrelevante(tmp_path):
    w = ["T1", "unknown", "T2", "T1", "T1", "T1", "T2"]
    pd = make_doc(w, {1: "lost_ball"})
    items = [{"point": 1, "start": 10.0, "winner": "T1"}, {"point": 6, "start": 60.0, "winner": "void"},
             {"point": 2, "start": 20.0, "winner": "T1"}]
    outs = []
    for order in (items, items[::-1], [items[1], items[2], items[0]]):
        f = tmp_path / "c.json"
        f.write_text(json.dumps({"schema_version": "1.0", "corrections": order}))
        outs.append(dump(score_match(pd, corrections=load_corrections(f, pd))))
    assert outs[0] == outs[1] == outs[2] == dump(score_match(pd, corrections=parse_corrections(
        {"schema_version": "1.3", "corrections": items}, pd)))
    doc = json.loads(outs[0])
    assert json.loads(dump(doc)) == doc
    assert doc["points"][6]["status"] == "void" and doc["games"][0]["winner"] == "T1"


def test_markdown_lista_los_marcados_y_es_estable():
    w = ["T1", "unknown", "T2", "T1"]
    pd = make_doc(w, {1: "lost_ball", 3: "net_after_wall"})
    d = score_match(pd, corrections={1: "T1"})
    md = review_markdown(d)
    assert md == review_markdown(score_match(pd, corrections={1: "T1"}))
    rows = [ln for ln in md.splitlines() if ln.startswith(("| 1 ", "| 3 "))]
    assert len(rows) == 2
    assert "10.00–13.00" in rows[0] and "double_bounce" in rows[0] and "lost_ball" in rows[0] and "| T1 |" in rows[0]
    assert "30.00–33.00" in rows[1] and "net_after_wall" in rows[1] and "| — |" in rows[1]
    assert "Cambios de lado no evaluados" in md
    none = review_markdown(score_match(make_doc(["T1", "T2"]), side_changes=[]))
    assert "Sin puntos a revisar" in none and "Sin incoherencias" in none


# --------------------------------------------------------------------------- SC11: validación


def test_sc11_entradas_malas_lanzan_value_error():
    ok = make_doc(["T1", "T2", "T1"])

    def bad(mut):
        d = json.loads(json.dumps(ok))
        mut(d)
        return d

    cases = [
        bad(lambda d: d["points"][1].update(start=-1.0)),  # decreciente
        bad(lambda d: d["points"][1].update(start=float("nan"))),
        bad(lambda d: d["points"][1].update(start=float("inf"))),
        bad(lambda d: d["points"][1].update(winner="T3")),
        bad(lambda d: d["points"][1].update(rule="inventada")),
        {"rules": {}},
    ]
    for d in cases:
        with pytest.raises(ValueError):
            score_match(d)
    with pytest.raises(ValueError):
        score_match(ok, fmt=MatchFormat(final_set="best_of_5"))
    for corr in ({5: "T1"}, {-1: "T1"}, {0: "T3"}, {0: "unknown"}):
        with pytest.raises(ValueError):
            score_match(ok, corrections=corr)
    good = {"schema_version": "1.0", "corrections": [{"point": 0, "start": 0.0, "winner": "T1"}]}
    assert parse_corrections(good, ok) == {0: "T1"}
    malas = [
        {"schema_version": "1.0", "corrections": [{"point": 7, "start": 0.0, "winner": "T1"}]},
        {"schema_version": "1.0", "corrections": [{"point": 0, "start": 0.5, "winner": "T1"}]},
        {"schema_version": "1.0", "corrections": [{"point": 0, "start": 0.0, "winner": "unknown"}]},
        {"schema_version": "1.0", "corrections": [{"point": 0, "winner": "T1"}]},
        {"schema_version": "1.0", "corrections": [{"point": 0, "start": 0.0, "winner": "T1"},
                                                   {"point": 0, "start": 0.0, "winner": "T2"}]},
        {"schema_version": "1.0", "corrections": [{"point": 0, "start": 0.0, "winner": "T1", "x": 1}]},
        {"schema_version": "2.0", "corrections": []},
        {"schema_version": "1.0", "corrections": [], "extra": 1},
        {"corrections": []},
    ]
    for obj in malas:
        with pytest.raises(ValueError):
            parse_corrections(obj, ok)


def test_sc11_points_doc_invalido_en_correcciones_y_marcador():
    ok = make_doc(["T1", "T2"])
    corr = {"schema_version": "1.0", "corrections": [{"point": 0, "start": 0.0, "winner": "T1"}]}

    def bad(mut):
        d = json.loads(json.dumps(ok))
        mut(d)
        return d

    def sin_start(d):
        del d["points"][0]["start"]

    docs = [
        bad(sin_start),
        {"points": "no"},
        {"points": 3},
        {},
        [],
        bad(lambda d: d["points"][0].update(start="x")),
        bad(lambda d: d["points"][0].update(start=None)),
    ]
    for d in docs:
        with pytest.raises(ValueError):
            parse_corrections(corr, d)
        with pytest.raises(ValueError):
            score_match(d)


def test_sc11_regla_no_hashable_y_fin_anterior_al_inicio():
    ok = make_doc(["T1", "T2"])
    for mut in (lambda p: p.update(rule=["x"]), lambda p: p.update(rule={"a": 1}),
                lambda p: p.update(end=p["start"] - 1.0)):
        d = json.loads(json.dumps(ok))
        mut(d["points"][1])
        with pytest.raises(ValueError):
            score_match(d)


def test_sc11_rules_de_points_validadas_y_copia_profunda():
    ok = make_doc(["T1", "T2"])
    for rules in ([1, 2], "x", 5, {"a": float("nan")}, {"a": float("inf")}, {"a": {1, 2}}):
        d = json.loads(json.dumps(ok))
        d["rules"] = rules
        with pytest.raises(ValueError):
            score_match(d)
    d = json.loads(json.dumps(ok))
    d["rules"] = {"a": {"n": 1}}
    out = score_match(d)
    assert out["points_rules"] == {"a": {"n": 1}}
    d["rules"]["a"]["n"] = 99
    assert out["points_rules"] == {"a": {"n": 1}}
    d2 = json.loads(json.dumps(ok))
    d2.pop("rules", None)
    assert score_match(d2)["points_rules"] == {}
    json.dumps(out, allow_nan=False)


def test_correcciones_con_nan_en_fichero_fallan(tmp_path):
    ok = make_doc(["T1"])
    f = tmp_path / "c.json"
    f.write_text('{"schema_version": "1.0", "corrections": [{"point": 0, "start": NaN, "winner": "T1"}]}')
    with pytest.raises(ValueError):
        load_corrections(f, ok)


def test_sc11_cambios_de_lado_invalidos():
    pd = make_doc(["T1", "T1"])
    for sc in ([SideChange(t=1.0, frame=0, team="T3", new_side="near")],
               [SideChange(t=float("nan"), frame=0, team="T1", new_side="near")],
               [{"t": float("inf"), "team": "T1", "new_side": "near"}]):
        with pytest.raises(ValueError):
            score_match(pd, side_changes=sc)


# --------------------------------------------------------------------------- SC7: coherencia de lados


def flow(spec):
    """`spec` = [(ganador, puntos del perdedor)]: el perdedor puntúa primero y el ganador cierra con 4 (oro)."""
    out: list[str] = []
    for w, lose in spec:
        other = "T2" if w == "T1" else "T1"
        out += [other] * lose + [w] * 4
    return out


SET_A = [(("T1", "T2")[i % 2], 0) for i in range(6)] + [("T1", 0)] * 3  # 6-3
SET_B = [(("T1", "T2")[i % 2], 0) for i in range(8)] + [("T1", 0)] * 2  # 6-4


def hand_match():
    """2-1: 6-4, 3-6, 7-6 (9-7): 32 juegos."""
    s1 = alt_games(8) + game("T1", 2)
    s2 = alt_games(6) + game("T2", 3)
    tb = ["T1", "T2"] * 6 + ["T2", "T1", "T1", "T1"]
    s3 = alt_games(12) + tb
    return s1 + s2 + s3


def sc_events(doc, ids, teams=("T1", "T2")):
    """Un `SideChange` por pareja a mitad del descanso tras cada punto de `ids` (-1 = antes del primero)."""
    out = []
    for pid in ids:
        pts = doc["points"]
        if pid == -1:
            t = -1.0
        elif pid + 1 < len(pts):
            t = (pts[pid]["end"] + pts[pid + 1]["start"]) / 2
        else:
            t = pts[pid]["end"] + 1.0
        for team in teams:
            out.append(SideChange(t=t, frame=0, team=team, new_side="near"))
    return out


def structure(d):
    return {k: d[k] for k in ("points", "games", "sets", "final")}


@pytest.mark.parametrize("fmt", [OROS, VENT], ids=["oro", "ventaja"])
def test_sc7_lados_completos_sin_incoherencias_y_con_huecos(fmt):
    w = hand_match()
    pd = make_doc(w)
    base = score_match(pd, fmt=fmt)
    assert base["final"]["finished"] and len(base["games"]) >= 25
    exp = base["expected_side_changes"]
    ok = score_match(pd, fmt=fmt, side_changes=sc_events(pd, exp))
    assert ok["incoherences"] == [] and ok["side_check"] == "evaluated"
    assert structure(ok) == structure(base)  # (v): los lados no tocan el marcador
    game_of = {g["last_point"]: g["index"] for g in base["games"]}
    for pid in exp:
        gi = game_of.get(pid)
        if gi is None:  # punto de tie-break a mitad: pertenece al juego del tie-break
            gi = base["points"][pid]["game_index"]
        for teams, missing in ((("T2",), ["T1"]), (("T1",), ["T2"]), ((), ["T1", "T2"])):
            evs = [e for e in sc_events(pd, [x for x in exp if x != pid])] + sc_events(pd, [pid], teams)
            d = score_match(pd, fmt=fmt, side_changes=evs)
            got = [i for i in d["incoherences"] if i["kind"] == "missing_side_change"]
            assert sorted(i["team"] for i in got) == sorted(missing)
            assert all(i["after_point"] == pid and abs(i["game_index"] - gi) <= 1 for i in got)
            assert not [i for i in d["incoherences"] if i["kind"] != "missing_side_change"]
            assert structure(d) == structure(base)


def test_sc7_cambios_de_mas_en_descansos_que_no_tocan():
    w = hand_match()
    pd = make_doc(w)
    base = score_match(pd)
    exp = set(base["expected_side_changes"])
    cands = [-1] + [g["last_point"] for g in base["games"] if g["last_point"] not in exp][:8]
    tb_mid = next(p["id"] for p in base["points"] if p["game"] == 13 and p["set"] == 3 and p["id"] not in exp)
    cands.append(tb_mid)
    assert len(cands) >= 10 and -1 in cands
    for pid in cands:
        evs = sc_events(pd, sorted(exp)) + sc_events(pd, [pid], ("T1",))
        d = score_match(pd, side_changes=evs)
        extra = [i for i in d["incoherences"] if i["kind"] == "unexpected_side_change"]
        gi = 0 if pid == -1 else base["points"][pid]["game_index"]
        assert len(extra) == 1 and extra[0]["team"] == "T1" and abs(extra[0]["game_index"] - gi) <= 1
        assert extra[0]["after_point"] == (None if pid == -1 else pid)
        assert not [i for i in d["incoherences"] if i["kind"] == "missing_side_change"]
        assert structure(d) == structure(base)
    # un segundo cambio de la misma pareja en un descanso que sí toca también es de más
    pid = sorted(exp)[2]
    d = score_match(pd, side_changes=sc_events(pd, sorted(exp)) + sc_events(pd, [pid], ("T2",)))
    assert [(i["kind"], i["team"], i["after_point"]) for i in d["incoherences"]] == [
        ("unexpected_side_change", "T2", pid)]


def with_flip(winners, idx, to):
    out = list(winners)
    assert out[idx] != to
    out[idx] = to
    return out


def _dup_check(true_w, prop_w, affected, fmt):
    """Con los cambios verdaderos y una propuesta con un punto mal: señala el juego afectado (± 1)."""
    truth = score_match(make_doc(true_w), fmt=fmt)
    sc = sc_events(make_doc(true_w), truth["expected_side_changes"])
    pd = make_doc(prop_w)
    d = score_match(pd, fmt=fmt, side_changes=sc)
    near = [i for i in d["incoherences"] if i["kind"] != "points_after_end" and abs(i["game_index"] - affected) <= 1]
    assert near, d["incoherences"]
    assert d["games"] != truth["games"] or d["final"] != truth["final"]  # el marcador sigue siendo la propuesta
    return d


def test_sc7_juego_mal_asignado_a_mano():
    # (a) el juego 1 se cierra un punto antes (el punto del perdedor se atribuye al ganador)
    true_a = flow([("T1", 1)] + SET_B[1:])
    _dup_check(true_a, with_flip(true_a, 0, "T1"), 0, OROS)
    # (b) un juego 3 alargado a iguales sin oro: el punto 2 del juego 3 pasa al rival
    true_b = flow(SET_A)
    _dup_check(true_b, with_flip(true_b, 4 * 2 + 1, "T2"), 2, VENT)
    # (c) el juego 2 se cierra antes y arrastra el cierre del 3 (mismo ganador en los dos: no se resincroniza)
    true_c = flow([("T1", 0), ("T2", 1), ("T2", 0)] + SET_A[3:])
    _dup_check(true_c, with_flip(true_c, 4 + 0, "T2"), 1, OROS)
    # (d) un punto del tie-break que lo cierra un punto antes: mueve el cambio del cierre (13 juegos)
    tb = ["T1", "T2"] * 5 + ["T1", "T1"]  # 7-5
    true_d = alt_games(12) + tb + game("T1", 6)
    d = _dup_check(true_d, with_flip(true_d, 48 + 9, "T1"), 12, OROS)
    assert d["sets"][0]["tiebreak_points"] == [7, 4]


def test_sc7_la_propuesta_nunca_se_corrige_sola():
    w = flow([("T1", 1)] + SET_B[1:])
    pd = make_doc(w)
    base = score_match(pd)
    sc = sc_events(pd, [3, 11, 19])  # lados que no cuadran con el marcador
    d = score_match(pd, side_changes=sc)
    assert d["incoherences"] and structure(d) == structure(base)
    assert [p["winner"] for p in d["points"]] == w


def test_sc7_dos_ejecuciones_dan_los_mismos_bytes_con_lados():
    pd = make_doc(hand_match())
    exp = score_match(pd)["expected_side_changes"]
    sc = sc_events(pd, exp[:-1]) + sc_events(pd, [-1], ("T2",))
    a = dump(score_match(pd, side_changes=sc))
    b = dump(score_match(pd, side_changes=list(reversed(sc))))
    assert a == b
    m = review_markdown(json.loads(a))
    assert "missing_side_change" in m and "unexpected_side_change" in m


# --------------------------------------------------------------------------- escenario (b): partidos de padel.sim


@pytest.fixture(scope="module")
def scenario_b():
    """Los 10 partidos y las 5 `rep` se generan una vez (~3 s): SC5, SC6, SC8, SC9 y SC10 (b) salen de aquí."""
    matches = build_matches()
    out = {}
    for rep in REPS:
        pts, truth = chained_points(matches, rep)
        doc = points_doc(pts)
        out[rep] = {"pts": pts, "truth": truth, "doc": doc, "pairing": pair_with_truth(pts, truth)}
    return out


def _pct(rows):
    return 100.0 * float(np.mean([a / b for a, b in rows]))


def test_escenario_b_sc5_sc6_sc8_sc9_en_las_4_combinaciones(scenario_b):
    for fmt in COMBOS:
        name = f"oro={fmt.golden_point},{fmt.final_set}"
        flagged, winners, games, oracle = [], [], [], []
        for rep in REPS:
            s = scenario_b[rep]
            doc, pairing, truth = s["doc"], s["pairing"], s["truth"]
            prop = score_match(doc, fmt)
            # SC5: marcado exacto por regla y por ganador
            for p in prop["points"]:
                want = p["proposed"] == "unknown" or p["rule"] in LOW_CONFIDENCE_RULES
                assert bool(p["review"]) == want
            flagged.append((len(prop["review"]), len(prop["points"])))
            # SC6 y SC9: se corrige con la verdad sólo lo marcado
            fixed = score_match(doc, fmt, corrections=truth_corrections(prop, pairing, truth))
            winners.append(winner_correct(fixed, pairing, truth))
            games.append(games_correct(fixed, truth, fmt))
            # SC8: oráculo
            orc = score_match(doc, fmt, corrections=oracle_corrections(prop, pairing, truth))
            oracle.append(oracle_identical(orc, pairing, truth, fmt))
        tab = table({"marcados": flagged, "ganador": winners, "juegos": games})
        assert _pct(flagged) <= 20.0, f"{name}: marcados {_pct(flagged):.1f} % ({tab})"
        assert _pct(winners) >= 95.0, f"{name}: ganador correcto {_pct(winners):.1f} % ({tab})"
        umbral = 75.0 if fmt.golden_point else 70.0
        assert _pct(games) >= umbral, f"{name}: juegos correctos {_pct(games):.1f} % < {umbral} ({tab})"
        assert all(oracle), f"{name}: oráculo idéntico {oracle}"


def test_escenario_b_sc10_determinismo_con_correcciones_y_lados(scenario_b):
    s = scenario_b[0]
    doc, pairing, truth = s["doc"], s["pairing"], s["truth"]
    prop = score_match(doc)
    corr = truth_corrections(prop, pairing, truth)
    shuffled = dict(reversed(list(corr.items())))
    exp = prop["expected_side_changes"]
    sc = sc_events(doc, exp[:-1])
    a = score_match(doc, corrections=corr, side_changes=sc)
    b = score_match(doc, corrections=shuffled, side_changes=list(reversed(sc)))
    assert dump(a) == dump(b) and json.loads(dump(a)) == a
    md = review_markdown(a)
    assert md == review_markdown(b)
    for pid in a["review"]:
        p = a["points"][pid]
        assert f"{p['start']:.2f}–{p['end']:.2f}" in md and p["rule"] in md
