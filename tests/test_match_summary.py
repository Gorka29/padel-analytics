"""T-268: resumen del partido en texto con plantillas deterministas (`padel.analytics.match_summary`).

Oráculo: informes de `match_report` sobre los partidos sintéticos de T-020 con eventos de la verdad (semillas 0-4) y
sobre `rally(fps=25)` sin eventos. El test cuenta sus propios recuentos (`DERIVED`) sobre el JSON y resuelve los
punteros con su propio resolutor: nada se compara contra el código bajo prueba.
"""

from __future__ import annotations

import ast
import copy
import json
import re
from functools import cache
from pathlib import Path

import pytest
from clear_report_scenarios import VIEW_CASES, marks_report, view_report
from rally_scenarios import SIDES_SIM
from report_scenarios import (
    match_sm,
    rally_sm,
    recompute_attribution,
    to_v10,
    to_v11,
    to_v12,
    with_players,
)
from test_report_view import BALL_WHOLE, SC4B, WINNERS_NOT_MARKS

import padel.analytics.match_summary as ms
import padel.analytics.report_view as rv
from padel.analytics.match_summary import (
    DECIMALS,
    DERIVED,
    KEYS,
    fmt,
    summary_sentences,
    summary_text,
)
from padel.analytics.report import match_report, report_json
from padel.types import PLAYER_IDS, TEAMS

NUM = re.compile(r"(?<!\w)\d+(?:,\d+)?(?!\w)")
SEEDS = range(5)
SINGULAR = re.compile(r"(?<![\d,])1 (puntos|golpes|rallies|errores|winners)\b")


# ------------------------------------------------------------------------------------------------------------
# Informes
# ------------------------------------------------------------------------------------------------------------


@cache
def _rep(m: int) -> dict:
    mt, sm = match_sm(m)
    return match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)


def REP(m: int) -> dict:
    return copy.deepcopy(_rep(m))


@cache
def _rally(n: float) -> dict:
    return match_report(rally_sm(n, 0))


def RALLY(n: float) -> dict:
    return copy.deepcopy(_rally(n))


def F(v, d):
    return str(v) if d is None else f"{v:.{d}f}".replace(".", ",")


def numbers(text: str) -> list[str]:
    return NUM.findall(text)


def resolve(report: dict, src: str):
    """Valor de un puntero RFC 6901 o recuento de `DERIVED` contado por el test."""
    pts = (report.get("points") or {}).get("points", [])
    if src.startswith("#"):
        assert src in DERIVED, src
        if src.startswith("#points_won/"):
            return sum(1 for p in pts if p["point"]["winner"] == src.split("/")[1])
        if src == "#points_unknown":
            return sum(1 for p in pts if p["point"]["winner"] == "unknown")
        return len(report["ball"]["rallies"]["rallies"])
    assert src.startswith("/"), src
    node = report
    for tok in src[1:].split("/"):
        tok = tok.replace("~1", "/").replace("~0", "~")
        node = node[int(tok)] if isinstance(node, list) else node[tok]
    return node


def leaves(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from leaves(v)
    elif isinstance(node, list):
        for v in node:
            yield from leaves(v)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield node


def allowed_numbers(report: dict) -> set[str]:
    out = set()
    for v in leaves(report):
        if isinstance(v, int):
            out.add(str(v))
        else:
            out |= {F(v, d) for d in set(DECIMALS.values())}
    for code in DERIVED:
        out.add(str(resolve(report, code)))
    return out


FORBIDDEN = ("none", "nan", "null", "{}", "[]", "—", "  ", " ,", " .", "..")


def check_clean(text: str) -> None:
    low = text.lower()
    for bad in FORBIDDEN:
        assert bad not in low, (bad, text)
    assert not re.search(r"\binf\b", low), text
    for line in text.splitlines():
        assert line.endswith("."), line
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert not SINGULAR.search(text), text


def body(report: dict) -> str:
    """El texto sin las frases fijas de ámbito (T-308), que hablan de puntos aunque no haya cifra de puntos."""
    return " ".join(s.text for s in summary_sentences(report) if s.key != "scope").lower()


def check_origin(report: dict) -> None:
    """SC1b: cada número del texto tiene origen declarado y coincide con el valor del JSON."""
    sents = summary_sentences(report)
    joined = []
    for s in sents:
        got = numbers(s.text)
        want = [F(resolve(report, v.source), v.decimals) for v in s.values]
        assert got == want, (s.key, s.text, got, want)
        for v in s.values:
            val = resolve(report, v.source)
            assert isinstance(val, (int, float)) and not isinstance(val, bool), v
            if v.source.startswith("/"):
                assert not re.search(r"/players/[^/]+/movement/.*speed", v.source), v.source
        joined += got
    assert joined == numbers(summary_text(report))


def check_speed(report: dict) -> None:
    """SC5: toda frase de velocidad lleva «horizontal media estimada»; nada de 3D."""
    for s in summary_sentences(report):
        low = s.text.lower()
        if any(w in low for w in ("velocidad", "km/h", "m/s", "rápid")):
            assert "horizontal media estimada" in low, s.text
        assert "3d" not in low, s.text


def check_all(report: dict) -> str:
    text = summary_text(report)
    check_clean(text)
    check_origin(report)
    check_speed(report)
    return text


def keys_of(report: dict) -> list[str]:
    return [s.key for s in summary_sentences(report)]


def by_key(report: dict) -> dict[str, str]:
    return {s.key: s.text for s in summary_sentences(report)}


# ------------------------------------------------------------------------------------------------------------
# Ediciones del JSON (siguen pasando validate_report)
# ------------------------------------------------------------------------------------------------------------


def set_missing(r: dict, entries: dict[str, str]) -> None:
    r["missing"] = sorted(
        [e for e in r["missing"] if e["path"] not in entries]
        + [{"path": p, "reason": why} for p, why in entries.items()],
        key=lambda e: e["path"],
    )


# ------------------------------------------------------------------------------------------------------------
# SC1, SC1b, SC1c, SC2: cifras, origen, selección, frases
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", SEEDS)
def test_sc1_numbers_come_from_json(m):
    r = REP(m)
    text = check_all(r)
    ok = allowed_numbers(r)
    nums = numbers(text)
    assert nums
    assert all(n in ok for n in nums), [n for n in nums if n not in ok]


@pytest.mark.parametrize("m", SEEDS)
def test_sc1c_selection(m):
    r = REP(m)
    t = by_key(r)
    pts = r["points"]["points"]
    w = {k: sum(1 for p in pts if p["point"]["winner"] == k) for k in TEAMS}
    if w["T1"] == w["T2"]:
        assert t["result"].endswith("empate.")
    else:
        top = "T1" if w["T1"] > w["T2"] else "T2"
        assert t["result"].endswith(f"ganó más puntos {top} ({' y '.join(TEAMS[top])}).")
    for field, label in (("winners", "Más winners:"), ("errors", "Más errores:")):
        vals = {p: r["players"][p]["winners_errors"][field] for p in PLAYER_IDS}
        top = max(vals.values())
        ids = [p for p in PLAYER_IDS if vals[p] == top]
        if top == 0:
            assert f"Ningún jugador tiene {field if field == 'winners' else 'errores'} atribuidos." in t["players_we"]
        else:
            who = ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " y " + ids[-1]
            tail = f"({top})" if len(ids) == 1 else f"({top} cada uno)"
            assert f"{label} {who} {tail}." in t["players_we"]
    dist = {p: r["players"][p]["play"]["movement"]["distance_m"] for p in PLAYER_IDS}
    best = [p for p in PLAYER_IDS if dist[p] == max(dist.values())]
    assert t["distance"].endswith(f"la mayor, {' y '.join(best)}.")
    sp = {p: r["players"][p]["shots"]["max_speed_kmh"] for p in PLAYER_IDS}
    best = [p for p in PLAYER_IDS if sp[p] == max(sp.values())]
    assert f" km/h, de {' y '.join(best)} (" in t["speed"]
    rl = r["ball"]["rallies"]["rallies"]
    i = min(range(len(rl)), key=lambda k: (-rl[k]["n_hits"], rl[k]["start"]))
    sent = next(s for s in summary_sentences(r) if s.key == "rallies")
    assert [v.source for v in sent.values] == [
        "#n_rallies", f"/ball/rallies/rallies/{i}/n_hits", f"/ball/rallies/rallies/{i}/start",
    ]  # fmt: skip


@pytest.mark.parametrize("m", SEEDS)
def test_sc2_all_sentences_and_variants(m):
    r = REP(m)
    assert keys_of(r) == [k for k in KEYS if k != "reliability"]
    t = by_key(r)
    assert ("(1 sin ganador conocido)" in t["result"]) == (m == 2)
    assert t["result"].endswith("empate.") == (m == 3)
    nobody = all(r["players"][p]["winners_errors"]["winners"] == 0 for p in PLAYER_IDS)
    assert ("Ningún jugador tiene winners atribuidos." in t["players_we"]) == nobody
    assert nobody == (m == 0)


def test_example_shape_match0():
    t = by_key(REP(0))
    assert t["result"] == "Resultado por puntos: T1 4, T2 6, de 10 puntos jugados; ganó más puntos T2 (P3 y P4)."
    assert t["players_we"].startswith("Ningún jugador tiene winners atribuidos. Más errores: P1 (4).")
    assert t["team_T2"].startswith("T2 (P3 y P4): ganó 6 puntos (winners propios: 0; errores de T1: 6); en ataque el ")


# ------------------------------------------------------------------------------------------------------------
# SC3 determinismo, SC4 sin eventos, SC5 velocidades
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*(f"m{m}" for m in SEEDS), "rally0"])
def test_sc3_deterministic(name):
    r = RALLY(0.0) if name == "rally0" else REP(int(name[1:]))
    assert summary_text(r).encode() == summary_text(r).encode()
    assert summary_text(json.loads(report_json(r))) == summary_text(r)


@pytest.mark.parametrize("n", [0.0, 2.0])
def test_sc4_no_events(n):
    r = RALLY(n)
    check_all(r)
    ks = keys_of(r)
    for k in ("result", "players_we", "rallies", "speed"):
        assert k not in ks
    low = body(r)
    for w in ("golpe", "rally", "rallies", "winner", "error", "punto"):
        assert w not in low, w
    t = by_key(r)
    want = [F(r["players"][p]["movement"]["distance_m"], 1) for p in PLAYER_IDS]
    assert numbers(t["distance"]) == want
    assert {"header", "scope", "distance", "team_T1", "team_T2"} == set(ks)
    for k in ("team_T1", "team_T2"):
        assert "en ataque el" in t[k] and "separación media" in t[k] and "ganó" not in t[k]


def test_sc5_no_player_speed_sources():
    for m in SEEDS:
        for s in summary_sentences(REP(m)):
            assert all("movement" not in v.source for v in s.values if "speed" in v.source)
            assert "en el suelo" not in s.text or s.key == "distance"


# ------------------------------------------------------------------------------------------------------------
# SC6 casos límite
# ------------------------------------------------------------------------------------------------------------


def test_sc6_1_player_absent():
    mt, sm = match_sm(0)
    r = match_report(with_players(sm, blank=("P2",)), events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
    check_all(r)
    t = by_key(r)
    assert len(numbers(t["distance"])) == 3 and "P2" not in t["distance"]
    assert "P2" not in t["players_we"]
    # sin posición de P2, T1 queda marcada (T-308) y la frase lo dice
    assert re.fullmatch(r"T1 \(P1 y P2\): ganó \d+ puntos\. Son poco fiables las cifras de T1\.", t["team_T1"])


def test_sc6_2_no_sides():
    mt, sm = match_sm(0)
    r = match_report(sm, events=mt.events, ball_seen=mt.seen)
    text = check_all(r)
    ks = keys_of(r)
    assert "result" not in ks and "players_we" not in ks
    assert "rallies" in ks and "speed" in ks
    assert "winner" not in text.lower() and "punto" not in body(r)
    assert "ganó" not in by_key(r)["team_T1"]


def test_sc6_3_empty_events():
    mt, sm = match_sm(0)
    r = match_report(sm, events=[], ball_seen=mt.seen, sides=SIDES_SIM)
    check_all(r)
    t = by_key(r)
    assert t["result"] == "No se detectó ningún punto."
    assert t["rallies"] == "No se detectó ningún rally."
    assert "players_we" not in t and "speed" not in t
    assert "ganó" not in t["team_T1"]


def test_sc6_4_no_presence():
    mt, sm = match_sm(0)
    r = match_report(sm, events=mt.events, sides=SIDES_SIM)
    check_all(r)
    ks = keys_of(r)
    assert "rallies" not in ks and "result" not in ks and "speed" in ks


def test_sc6_5_schema_10():
    r = to_v10(REP(0))
    check_all(r)
    ks = keys_of(r)
    assert "result" not in ks and "players_we" not in ks
    assert "ganó" not in by_key(r)["team_T1"]
    assert "rallies" in ks


def test_sc6_6_singulars():
    r = REP(0)
    r["points"]["points"] = [
        next(p for p in r["points"]["points"] if p["player"] is not None and p["point"]["winner"] != "unknown")
    ]
    recompute_attribution(r)
    r["ball"]["rallies"]["rallies"] = r["ball"]["rallies"]["rallies"][:1]
    r["ball"]["rallies"]["rallies"][0]["n_hits"] = 1
    text = check_all(r)
    t = by_key(r)
    assert "de 1 punto jugado" in t["result"]
    assert t["rallies"].startswith("Rallies: 1, de 1 golpe, que empezó a los ")
    assert not SINGULAR.search(text)
    assert "ganó 1 punto " in text or "ganó 1 punto." in text


def test_sc6_6_singular_rally_many_hits():
    r = REP(0)
    r["ball"]["rallies"]["rallies"] = r["ball"]["rallies"]["rallies"][:1]
    r["ball"]["rallies"]["rallies"][0]["n_hits"] = 5
    check_all(r)
    assert by_key(r)["rallies"].startswith("Rallies: 1, de 5 golpes, que empezó a los ")


def test_sc6_7_ties():
    r = REP(0)
    for p, n in (("P1", 2), ("P2", 0), ("P3", 2), ("P4", 1)):
        r["players"][p]["winners_errors"]["winners"] = n
    r["players"]["P1"]["shots"]["max_speed_kmh"] = r["players"]["P2"]["shots"]["max_speed_kmh"]
    rl = r["ball"]["rallies"]["rallies"]
    rl[-1]["n_hits"] = 20
    rl[3]["n_hits"] = 20
    check_all(r)
    t = by_key(r)
    assert "Más winners: P1 y P3 (2 cada uno)." in t["players_we"]
    assert " km/h, de P1 y P2 (" in t["speed"]
    sent = next(s for s in summary_sentences(r) if s.key == "rallies")
    first = min((3, len(rl) - 1), key=lambda k: rl[k]["start"])
    assert sent.values[1].source == f"/ball/rallies/rallies/{first}/n_hits"
    assert F(rl[first]["start"], 1) in t["rallies"]


def test_sc6_7_three_way_tie():
    r = REP(0)
    for p, n in (("P1", 2), ("P2", 2), ("P3", 2), ("P4", 0)):
        r["players"][p]["winners_errors"]["winners"] = n
    check_all(r)
    assert "Más winners: P1, P2 y P3 (2 cada uno)." in by_key(r)["players_we"]


def test_sc6_8_unattributed_points():
    r = REP(0)
    pt = next(p for p in r["points"]["points"] if p["point"]["winner"] == "T2" and p["player"] is not None)
    pt["player"] = None
    pt["kind"] = None
    pt["reason"] = "last_hit_inferred"
    recompute_attribution(r)
    check_all(r)
    t = by_key(r)
    assert "; el resto, sin atribuir a un jugador)" in t["team_T2"]
    assert "sin atribuir" not in t["team_T1"]


def test_sc6_9_null_clause_figures():
    r = REP(0)
    miss = {}
    for k in ("attack", "defense", "mixed"):
        r["teams"]["T1"]["play"]["positioning"]["pct"][k] = None
        miss[f"/teams/T1/play/positioning/pct/{k}"] = "no_pair_data"
    r["teams"]["T1"]["play"]["partners"]["separation"]["mean_m"] = None
    miss["/teams/T1/play/partners/separation/mean_m"] = "no_common_frames"
    set_missing(r, miss)
    check_all(r)
    t = by_key(r)
    assert "en ataque" not in t["team_T1"] and "separación" not in t["team_T1"]
    assert t["team_T1"] == "T1 (P1 y P2): ganó 4 puntos (winners propios: 0; errores de T2: 4)."
    assert "en ataque" in t["team_T2"]
    # sin sides tampoco hay cláusula de puntos: la frase no sale
    mt, sm = match_sm(0)
    r2 = match_report(sm, events=mt.events, ball_seen=mt.seen)
    miss = {}
    for k in ("attack", "defense", "mixed"):
        r2["teams"]["T1"]["positioning"]["pct"][k] = None
        miss[f"/teams/T1/positioning/pct/{k}"] = "no_pair_data"
    r2["teams"]["T1"]["partners"]["separation"]["mean_m"] = None
    miss["/teams/T1/partners/separation/mean_m"] = "no_common_frames"
    set_missing(r2, miss)
    check_all(r2)
    assert "team_T1" not in keys_of(r2) and "team_T2" in keys_of(r2)


# ------------------------------------------------------------------------------------------------------------
# SC7 aislamiento, SC8 fallos, formato
# ------------------------------------------------------------------------------------------------------------


def test_sc7_imports_isolated():
    tree = ast.parse(Path(ms.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module)
    allowed = {"__future__", "dataclasses", "padel.analytics.report", "padel.analytics.report_view", "padel.types"}
    assert mods <= allowed, mods - allowed


def test_sc8_invalid_reports():
    r = REP(0)
    del r["meta"]
    with pytest.raises(ValueError):
        summary_text(r)
    r = REP(0)
    r["schema_version"] = "2.0"
    with pytest.raises(ValueError):
        summary_sentences(r)


def test_sc8_negative_remainder():
    r = REP(0)
    r["teams"]["T2"]["winners_errors"]["winners"] += 100
    with pytest.raises(ValueError, match="incoherente"):
        summary_text(r)


def test_fmt():
    assert fmt(3, None) == "3"
    assert fmt(4.5310033, 2) == "4,53"
    assert fmt(1234.56, 1) == "1234,6"
    assert fmt(27.25, 1) == f"{27.25:.1f}".replace(".", ",")


# ------------------------------------------------------------------------------------------------------------
# T-308: ámbito, avisos, marcas y nombres
# ------------------------------------------------------------------------------------------------------------

IDENTIFIERS = re.compile(r"(?<!\w)(?:P[1-4]|T[12])(?!\w)")


@pytest.mark.parametrize("case", VIEW_CASES)
def test_t308_scope_warnings_and_distance_are_the_views(case):
    r = json.loads(view_report(case, "short"))
    check_all(r)
    view = rv.view(r)
    t = by_key(r)
    ball, winners = SC4B[case]
    want_scope = [*view.scope_warnings, *([BALL_WHOLE] if ball else []), *([WINNERS_NOT_MARKS] if winners else [])]
    assert t["scope"] == " ".join(want_scope)
    assert ("reliability" in t) == bool(view.reliability_warnings)
    assert t.get("reliability", "") == " ".join(view.reliability_warnings)
    assert keys_of(r)[:2] == ["header", "scope"]
    sent = next(s for s in summary_sentences(r) if s.key == "distance")
    want = [rv.player_paths(view.scope, p)[0] + ("distance_m",) for p in PLAYER_IDS]
    assert [v.source for v in sent.values] == ["/" + "/".join(w) for w in want]


def check_sc4b_scope(r: dict, ball: bool, winners: bool) -> None:
    scope = next(s for s in summary_sentences(r) if s.key == "scope")
    assert scope.values == ()
    text = summary_text(r)
    for note, on in ((BALL_WHOLE, ball), (WINNERS_NOT_MARKS, winners)):
        assert (text.count(note), scope.text.count(note)) == (int(on), int(on)), note
    if ball and winners:
        assert scope.text.endswith(f"{BALL_WHOLE} {WINNERS_NOT_MARKS}")


@pytest.mark.parametrize("case", VIEW_CASES)
def test_t308_sc4b_scope_says_what_is_not_only_play(case):
    check_sc4b_scope(json.loads(view_report(case, "short")), *SC4B[case])


@pytest.mark.parametrize(("events", "sides", "winners"),
                         [("all", True, True), ("none", True, True), ("all", False, False)])
def test_t308_sc4b_scope_with_marks(events, sides, winners):
    check_sc4b_scope(json.loads(marks_report(events, sides)), True, winners)


@pytest.mark.parametrize("older", [to_v10, to_v11, to_v12], ids=["1.0", "1.1", "1.2"])
def test_t308_sc4b_scope_of_old_reports(older):
    check_sc4b_scope(older(json.loads(view_report("marks", "short"))), False, False)


@pytest.mark.parametrize("named", ["short", "long"])
@pytest.mark.parametrize("case", VIEW_CASES)
def test_t308_no_identifiers_with_names(case, named):
    text = summary_text(json.loads(view_report(case, named)))
    assert not IDENTIFIERS.search(text), IDENTIFIERS.findall(text)
    assert "—" not in text and "None" not in text


@pytest.mark.parametrize("case", ["mezcla", "mezcla sin puntos"])
def test_t308_mixed_pairs_give_no_pair_figures(case):
    r = json.loads(view_report(case, "short"))
    assert rv.view(r).mixed
    t = by_key(r)
    assert "team_T1" not in t and "team_T2" not in t
    if "result" in t:
        assert re.fullmatch(r"Puntos jugados: \d+\.", t["result"])
    assert "Ana y Bea" not in summary_text(r).split(t["reliability"])[1]


@pytest.mark.parametrize("case", VIEW_CASES)
def test_t308_sentences_with_marked_figures_say_whose(case):
    r = json.loads(view_report(case, "short"))
    view = rv.view(r)
    t = by_key(r)
    who = [view.labels[p] for p in PLAYER_IDS if p in view.marked]
    if who:
        tail = t["distance"].split("Son poco fiables las cifras de ")[1]
        assert all(w in tail for w in who)
    else:
        assert "poco fiables" not in t["distance"]
    for key in ("players_we", "speed", "team_T1", "team_T2"):
        if key in t and not view.marked:
            assert "poco fiables" not in t[key]


_TAIL = " Son poco fiables las cifras de "
_PAIRS_NAMED = "Ana y Bea; Carla y Dani"


def _listed(sentence: str) -> str:
    """«A», «A y B»… con los nombres que la frase cita, en orden P1–P4."""
    who = [n for n in ("Ana", "Bea", "Carla", "Dani") if re.search(rf"\b{n}\b", sentence.split(_TAIL)[0])]
    assert who, sentence
    return who[0] if len(who) == 1 else ", ".join(who[:-1]) + " y " + who[-1]


@pytest.mark.parametrize("case", ["marks", "mezcla", "perdido"])
def test_t308_every_sentence_with_figures_of_someone_marked_says_it(case):
    """Con los cuatro jugadores marcados, toda frase con cifras de alguien lo dice (SC9)."""
    r = json.loads(view_report(case, "short"))
    for pid in PLAYER_IDS:
        r["reliability"]["play"]["players"][pid]["low"] = True
    t = by_key(r)
    keys = ["players_we", "distance", "speed"]
    if case == "mezcla":  # sin cifras de pareja: el resultado no se reparte y no hay frases de pareja
        assert "team_T1" not in t and "team_T2" not in t and _TAIL not in t["result"]
    else:
        keys += ["result", "team_T1", "team_T2"]
    for key in keys:
        want = _PAIRS_NAMED if key in ("result", "team_T1", "team_T2") else _listed(t[key])
        assert t[key].endswith(f"{_TAIL}{want}."), (key, t[key])


def test_t308_lost_player_is_named_in_result_and_both_team_sentences():
    """Sólo T1 marcada: la frase de T2 cita errores de T1 y lo dice igual."""
    t = by_key(json.loads(view_report("perdido", "short")))
    for key in ("result", "team_T1", "team_T2"):
        assert t[key].endswith(f"{_TAIL}Ana y Bea."), (key, t[key])


def test_t308_lost_marks_player_and_pair_not_partner():
    r = json.loads(view_report("perdido", "short"))
    view = rv.view(r)
    low = {p for p in PLAYER_IDS if r["reliability"]["play"]["players"][p]["low"]}
    assert low and view.marked == low | {team for team in TEAMS if low & set(TEAMS[team])}
