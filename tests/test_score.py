"""Marcador propuesto y revisión humana (T-023): motor, correcciones, lados y escenario de T-022 (b)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from padel.analytics.score import MatchFormat, play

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
