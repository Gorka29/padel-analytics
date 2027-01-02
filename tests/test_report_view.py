"""T-308: ámbito, avisos, marcas y etiquetas, y el Markdown (SC4, SC7, SC11, SC11b y SC16 del diseño).

Los textos fijos se escriben aquí a mano: son el oráculo de `report_view`, del Markdown, del resumen y de la página.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
from clear_report_scenarios import (
    LONG_NAMES,
    MATCHES,
    NAMES,
    OLD_SUMMARY,
    PIDS,
    SUMMARY_CASES,
    VIEW_CASES,
    marks_report,
    match_views,
    never_together_report,
    summary_truth,
    view_report,
)
from report_scenarios import report_text, to_v10, to_v11, to_v12

import padel.analytics.report_view as rv
from padel.analytics.report import validate_report
from padel.analytics.report_md import escape_name, report_markdown

SCOPE_PLAY = "Cifras de sólo juego: cuenta lo que pasa dentro de los puntos."
PLAY_AUTO = ("Los puntos se han detectado automáticamente: faltan puntos y se cuelan pausas, así que los totales "
             "pueden quedarse cortos o pasarse.")
SCOPE_WHOLE = "Cifras del partido entero: incluyen las pausas entre puntos."
BALL_NONE = "Sin datos de la pelota: no hay golpes, rallies ni winners."
BALL_WHOLE = "Golpes y rallies cuentan todo el vídeo, no sólo los puntos."
WINNERS_NOT_MARKS = ("Los puntos detectados, los winners y los errores salen de la detección automática, no de las "
                     "marcas del usuario: el número de puntos puede no coincidir.")
# SC4b (diseño, «Decisiones durante la implementación»): caso -> (¿BALL_WHOLE?, ¿WINNERS_NOT_MARKS?)
SC4B = {
    "marks": (True, True),
    "rallies": (True, False),
    "serves": (True, False),
    "sin puntos": (False, False),
    "marks sin pelota": (False, False),
    "sin puntos ni pelota": (False, False),
    "mezcla": (True, True),
    "mezcla sin puntos": (False, False),
    "perdido": (True, True),
    "perdido sin puntos": (False, False),
}
ID_RE = re.compile(r"\b(P[1-4]|T[12])\b")
VETOED = ("esquema", "fotograma", "fps", "casco convexo", "puerta de parada", "punto de apoyo", "suavizado",
          "interpolado", "percentil", "homografía", "píxel", "parámetro", "tracker", "json")


def mixed_text(pct: float) -> str:
    return (f"Las dos parejas salen mezcladas durante el {f'{pct:.1f}'.replace('.', ',')} % del tiempo: los datos de "
            "los cuatro jugadores son poco fiables y no se dan cifras de pareja.")


def low_text(name: str, pct: float, pair: str) -> str:
    return (f"No se sabe dónde está {name} durante el {f'{pct:.1f}'.replace('.', ',')} % del tiempo: sus datos y los "
            f"de la pareja {pair} son poco fiables.")


def pair_of(rep: dict, pid: str, labels: dict) -> str:
    """Cómo se llama la pareja de `pid`: «Ana y Bea», o «T1» sin nombres."""
    tid = "T1" if pid in ("P1", "P2") else "T2"
    a, b = ("P1", "P2") if tid == "T1" else ("P3", "P4")
    return tid if labels[a] == a else f"{labels[a]} y {labels[b]}"


def expected_warnings(rep: dict, labels=None) -> list[str]:
    """Avisos de un informe 1.3, escritos aquí desde el JSON."""
    labels = labels or rep["names"] or {p: p for p in PIDS}
    play = bool(rep["play"]["n_points"])
    out = [SCOPE_PLAY] + ([PLAY_AUTO] if play and rep["play"]["source"] != "marks" else [])
    if not play:
        out = [SCOPE_WHOLE]
    block = rep["reliability"]["play" if play else "match"]
    if block["mixed"]:
        out.append(mixed_text(block["mixed_pct"]))
    out += [low_text(labels[p], block["players"][p]["no_position_pct"], pair_of(rep, p, labels))
            for p in PIDS if block["players"][p]["low"]]
    return out


def load(case: str, named: str = "short") -> dict:
    rep = json.loads(view_report(case, named))
    validate_report(rep)
    return rep


def fmt(v, d: int) -> str:
    return str(v) if isinstance(v, int) else f"{v:.{d}f}".replace(".", ",")


def main_part(md: str) -> str:
    """Lo anterior a «## Detalles técnicos»."""
    assert md.count("\n## Detalles técnicos\n") == 1
    return md.split("\n## Detalles técnicos\n")[0]


def table_after(md: str, title: str) -> dict[str, list[str]]:
    """Primera tabla tras `title`: {primera celda sin marca: resto}."""
    lines = md.split("\n")
    i = lines.index(title) + 1
    while not lines[i].startswith("|"):
        i += 1
    rows = {}
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows[cells[0].removesuffix(" (Poco fiable)")] = cells[1:]
    return rows


# --------------------------------------------------------------------------------------------------------------
# Ámbito, avisos y marcas
# --------------------------------------------------------------------------------------------------------------


def test_the_texts_are_the_ones_of_the_design():
    assert (rv.SCOPE_PLAY, rv.PLAY_AUTO, rv.SCOPE_WHOLE, rv.BALL_NONE) == (SCOPE_PLAY, PLAY_AUTO, SCOPE_WHOLE,
                                                                          BALL_NONE)
    assert (rv.UNRELIABLE, rv.NOT_RELIABLE, rv.NO_DATA) == ("Poco fiable", "No fiable", "Sin dato")


@pytest.mark.parametrize("case", VIEW_CASES)
def test_sc4_scope_and_warnings(case):
    rep = load(case)
    view = rv.view(rep)
    play = case not in ("sin puntos", "sin puntos ni pelota", "mezcla sin puntos", "perdido sin puntos")
    assert view.scope == ("play" if play else "whole") and not view.old
    assert list(view.warnings) == expected_warnings(rep)
    md = report_markdown(rep)
    lines = main_part(md).split("\n")
    assert [ln for ln in lines if ln in set(view.warnings)] == list(view.warnings)
    assert lines.index(view.warnings[-1]) < lines.index("## Jugadores")
    assert (PLAY_AUTO in md.split("\n")) == (rep["play"]["source"] != "marks" and play)


@pytest.mark.parametrize("case", VIEW_CASES)
def test_sc4_main_figures_are_the_ones_of_the_scope(case):
    rep = load(case)
    view = rv.view(rep)
    rows = table_after(report_markdown(rep), "## Jugadores")
    for pid in PIDS:
        player = rep["players"][pid]
        node = player["play"] if view.scope == "play" else player
        movement, zones = node["movement"], node["zone_pct"]
        want = [fmt(movement["distance_m"], 1), fmt(movement["mean_speed"], 2), fmt(movement["max_speed"], 2)]
        want += [fmt(zones[z], 1) for z in ("net", "transition", "defense")]
        assert rows[NAMES[pid]] == want, pid
    teams = table_after(report_markdown(rep), "## Parejas")
    for tid, label in (("T1", "Ana y Bea"), ("T2", "Carla y Dani")):
        team = rep["teams"][tid]
        node = team["play"] if view.scope == "play" else team
        if view.mixed:
            assert teams[label] == ["No fiable"] * 6
            continue
        pct = node["positioning"]["pct"]
        want = [fmt(node["partners"]["separation"]["mean_m"], 2), fmt(node["partners"]["area_m2"], 1)]
        want += [fmt(pct[s], 1) for s in ("attack", "mixed", "defense")]
        assert teams[label] == [*want, str(len(node["positioning"]["transitions"]))]


def test_sc7_mixed_teams_give_no_pair_figure_but_the_json_keeps_them():
    rep = load("mezcla")
    view = rv.view(rep)
    assert view.mixed and view.marked == {"P1", "P2", "P3", "P4", "T1", "T2"}
    assert rep["teams"]["T1"]["play"]["positioning"]["pct"]["attack"] is not None
    md = report_markdown(rep)
    for title in ("## Parejas", "### Parejas, partido entero"):
        for label, cells in table_after(md, title).items():
            figures = cells if title == "## Parejas" else cells[1:]
            assert figures and set(figures) == {"No fiable"}, label
    winners = table_after(md, "## Winners y errores")
    assert winners["Ana y Bea"] == winners["Carla y Dani"] == ["No fiable"] * 2
    for name in NAMES.values():
        assert f"| {name} (Poco fiable) |" in md


def test_sc8_a_lost_player_marks_him_and_his_team_only():
    rep = load("perdido")
    view = rv.view(rep)
    assert view.marked == {"P1", "T1"} and not view.mixed
    md = report_markdown(rep)
    assert "| Ana (Poco fiable) |" in md and "| Ana y Bea (Poco fiable) |" in md
    assert "Bea (Poco fiable) |" not in md.replace("Ana y Bea (Poco fiable)", "")
    assert "Carla (Poco fiable)" not in md and "Dani (Poco fiable)" not in md


def test_the_warning_only_looks_at_the_scope_that_is_shown():
    rep = load("marks")
    block = rep["reliability"]["match"]
    block["mixed"], block["players"]["P2"]["low"] = True, True
    view = rv.view(rep)
    assert view.marked == set() and not view.mixed


def test_no_data_in_the_main_view_says_why_and_the_details_keep_the_dash():
    rep = json.loads(view_report("marks"))
    player = rep["players"]["P2"]
    player["play"]["map"] = player["play"]["movement"] = player["play"]["zone_pct"] = None
    rep["teams"]["T1"]["play"] = None
    rep["missing"] = sorted(
        [*rep["missing"],
         *({"path": f"/players/P2/play/{k}", "reason": "no_play_position"} for k in ("map", "movement", "zone_pct")),
         {"path": "/teams/T1/play", "reason": "no_play_position"}], key=lambda e: e["path"])
    validate_report(rep)
    md = report_markdown(rep)
    rows = table_after(md, "## Jugadores")
    assert rows["Bea"] == ["Sin dato"] * 6 and rows["Ana"][0] != "Sin dato"
    assert table_after(md, "## Parejas")["Ana y Bea"] == ["Sin dato"] * 6
    main = main_part(md)
    assert "Sin dato de Bea: no se le ha localizado dentro de los puntos." in main
    assert "Sin dato de Ana y Bea: a uno de los dos no se le ha localizado dentro de los puntos." in main
    assert "—" not in main


def test_no_data_in_winners_says_why():
    md = report_markdown(json.loads(report_text("W0P2")))
    section = md.split("\n## Winners y errores\n")[1].split("\n## ")[0].split("\n")
    assert "Sin dato de P2: no se le ha localizado en ningún momento." in section
    assert "Sin dato de T1: a uno de los dos no se le ha localizado en ningún momento." in section
    assert sum(ln.startswith("Sin dato de ") for ln in section) == 2


def test_a_pair_never_located_together_has_no_transition_count():
    rep = json.loads(never_together_report())
    validate_report(rep)
    positioning = rep["teams"]["T1"]["play"]["positioning"]
    assert set(positioning["pct"].values()) == {None} and positioning["transitions"] == []
    md = report_markdown(rep)
    cells = table_after(md, "## Parejas")["Ana y Bea"]
    assert [cells[0], *cells[2:]] == ["Sin dato"] * 5  # separación, ataque, mixto, defensa y transiciones
    assert "Sin dato de Ana y Bea: los dos nunca están localizados a la vez." in main_part(md)
    assert table_after(md, "## Parejas")["Carla y Dani"][-1].isdigit()
    whole = rep["teams"]["T1"]["positioning"]
    whole["pct"] = dict.fromkeys(whole["pct"])
    whole["time_s"], whole["transitions"] = dict.fromkeys(whole["time_s"], 0.0), []
    rep["missing"] = sorted(
        [*rep["missing"], *({"path": f"/teams/T1/positioning/pct/{s}", "reason": "no_pair_data"}
                            for s in ("attack", "mixed", "defense"))], key=lambda e: e["path"])
    validate_report(rep)
    assert table_after(report_markdown(rep), "### Parejas, partido entero")["Ana y Bea"][-1] == "—"


# --------------------------------------------------------------------------------------------------------------
# SC4b: lo que no es de sólo juego se dice junto a su cifra
# --------------------------------------------------------------------------------------------------------------


def section(md: str, title: str) -> list[str]:
    """Líneas no vacías de la sección `## title`, o ninguna si no existe."""
    if f"\n## {title}\n" not in md:
        return []
    return [ln for ln in md.split(f"\n## {title}\n")[1].split("\n## ")[0].split("\n") if ln]


def check_sc4b(rep: dict, ball: bool, winners: bool) -> None:
    view = rv.view(rep)
    assert (view.ball_note, view.winners_note) == (BALL_WHOLE if ball else None,
                                                   WINNERS_NOT_MARKS if winners else None)
    assert not {BALL_WHOLE, WINNERS_NOT_MARKS} & set(view.warnings + view.scope_warnings)
    md = report_markdown(rep)
    assert (md.count(BALL_WHOLE), md.count(WINNERS_NOT_MARKS)) == (int(ball), int(winners))
    if ball:
        assert section(md, "Golpes")[0] == BALL_WHOLE
    if winners:
        assert section(md, "Winners y errores")[0] == WINNERS_NOT_MARKS


@pytest.mark.parametrize("case", VIEW_CASES)
def test_sc4b_what_is_not_only_play_is_said_next_to_its_figure(case):
    check_sc4b(load(case), *SC4B[case])


@pytest.mark.parametrize(("events", "n_points"), [("all", 12), ("none", 0)])
def test_sc4b_with_marks_the_winners_say_where_they_come_from(events, n_points):
    rep = json.loads(marks_report(events))
    validate_report(rep)
    assert rep["play"]["source"] == "marks" and rep["play"]["n_points"] == 10
    assert rep["points"]["n_points"] == n_points  # no son los 10 de las marcas
    check_sc4b(rep, True, True)


def test_sc4b_marks_without_sides_has_no_winners_to_explain():
    rep = json.loads(marks_report("all", sides=False))
    validate_report(rep)
    assert rep["points"] is None and rep["ball"]["shots"] is not None
    check_sc4b(rep, True, False)


@pytest.mark.parametrize("older", [to_v10, to_v11, to_v12], ids=["1.0", "1.1", "1.2"])
def test_sc4b_old_reports_say_it_with_the_scope_only(older):
    rep = older(json.loads(view_report("marks")))
    validate_report(rep)
    check_sc4b(rep, False, False)
    assert SCOPE_WHOLE in report_markdown(rep).split("\n")


@pytest.mark.parametrize("named", ["short", "none"])
def test_sc8_the_low_warning_names_the_pair(named):
    rep = load("perdido", named)
    pct = f"{rep['reliability']['play']['players']['P1']['no_position_pct']:.1f}".replace(".", ",")
    name, pair = ("Ana", "Ana y Bea") if named == "short" else ("P1", "T1")
    want = (f"No se sabe dónde está {name} durante el {pct} % del tiempo: sus datos y los de la pareja {pair} son "
            "poco fiables.")
    assert rv.view(rep).reliability_warnings == (want,)
    assert want in report_markdown(rep).split("\n")


@pytest.mark.parametrize("named", ["short", "none"])
def test_sc8_the_low_warning_of_a_player_of_the_other_pair(named):
    rep = load("marks", named)
    player = rep["reliability"]["play"]["players"]["P4"]
    player["low"], player["no_position_pct"] = True, 45.0
    name, pair = ("Dani", "Carla y Dani") if named == "short" else ("P4", "T2")
    assert rv.view(rep).reliability_warnings == (
        (f"No se sabe dónde está {name} durante el 45,0 % del tiempo: sus datos y los de la pareja {pair} son "
         "poco fiables."),)


def test_the_pair_of_the_low_warning_is_escaped_in_markdown():
    rep = load("perdido", "long")
    md = report_markdown(rep)
    assert "de la pareja " + escape_name(LONG_NAMES["P1"]) + " y " + escape_name(LONG_NAMES["P2"]) in md
    rep = load("marks", "long")
    rep["reliability"]["play"]["players"]["P3"]["low"] = True
    md = report_markdown(rep)
    assert "de la pareja " + escape_name(LONG_NAMES["P3"]) + " y " + escape_name(LONG_NAMES["P4"]) in md
    assert "<b>" not in md


# --------------------------------------------------------------------------------------------------------------
# SC4: sin pelota
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["marks sin pelota", "sin puntos ni pelota", "mezcla sin puntos"])
def test_without_ball_there_is_one_sentence_and_no_ball_table(case):
    md = report_markdown(load(case))
    assert md.split("\n").count(BALL_NONE) == 1
    for bad in ("## Golpes", "## Rallies", "## Winners y errores"):
        assert bad not in md


@pytest.mark.parametrize("case", ["marks", "rallies", "serves", "sin puntos"])
def test_with_ball_the_three_sections_are_there(case):
    md = main_part(report_markdown(load(case)))
    assert BALL_NONE not in md
    heads = [ln for ln in md.split("\n") if ln.startswith("## ")]
    assert heads == ["## Resumen", "## Jugadores", "## Parejas", "## Táctica", "## Golpes", "## Rallies",
                     "## Winners y errores"]


# --------------------------------------------------------------------------------------------------------------
# SC11, SC11b: nombres
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", VIEW_CASES)
def test_sc11_no_identifier_in_the_markdown_and_each_name_with_its_figures(case):
    rep = load(case)
    md = report_markdown(rep)
    assert ID_RE.findall(md) == []
    view = rv.view(rep)
    assert view.labels == {**NAMES, "T1": "Ana y Bea", "T2": "Carla y Dani"}
    assert set(table_after(md, "## Jugadores")) == set(NAMES.values())
    assert set(table_after(md, "## Parejas")) == {"Ana y Bea", "Carla y Dani"}
    whole = table_after(md, "### Jugadores, partido entero")
    for pid in PIDS:
        movement = rep["players"][pid]["movement"]
        if movement is not None:
            assert whole[NAMES[pid]][1] == fmt(movement["distance_m"], 1)
    for name in NAMES.values():  # ninguna línea empieza por un nombre
        assert not any(ln.startswith(name) for ln in md.split("\n"))


def test_without_names_the_identifiers_of_today():
    md = report_markdown(load("marks", "none"))
    assert set(table_after(md, "## Jugadores")) == set(PIDS)
    assert set(table_after(md, "## Parejas")) == {"T1", "T2"}
    assert "T1: P1 y P2. T2: P3 y P4." in md.split("\n")


def unescape(md: str) -> str:
    return re.sub(r"\\([\\`*_\[\]<>&~#])", r"\1", md)


def test_sc11b_long_names_are_escaped_in_markdown():
    assert all(len(n) == 30 for n in LONG_NAMES.values())
    rep = load("marks", "long")
    assert rep["names"] == LONG_NAMES
    md = report_markdown(rep)
    assert "<b>" not in md and "*x*" not in md and "\\<b\\>Carla" in md and "\\*x\\*" in md
    for name in LONG_NAMES.values():
        assert name in unescape(md)
        assert not any(unescape(ln).startswith(name) for ln in md.split("\n"))
    # sin signos sin escapar fuera de la barra
    bare = re.sub(r"\\[\\`*_\[\]<>&~#]", "", md)
    assert not re.search(r"[`*\[\]<>&~]", bare)


# --------------------------------------------------------------------------------------------------------------
# SC16 (Markdown): palabras técnicas sólo en los detalles
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", VIEW_CASES)
def test_sc16_no_technical_word_in_the_main_part(case):
    main = main_part(report_markdown(load(case))).lower()
    assert [w for w in VETOED if w in main] == []


# --------------------------------------------------------------------------------------------------------------
# T-310: resumen de una o dos frases (SC10–SC12 en el Markdown)
# --------------------------------------------------------------------------------------------------------------


def summary_of(md: str) -> list[str]:
    """Frases de `## Resumen`, que va tras los avisos y antes de `## Jugadores`."""
    heads = [ln for ln in md.split("\n") if ln.startswith("## ")]
    assert heads[:2] == ["## Resumen", "## Jugadores"], heads
    return section(md, "Resumen")


@pytest.mark.parametrize("m", MATCHES)
@pytest.mark.parametrize("scope", ["marks", "sin puntos"])
def test_t310_sc10_summary_of_the_matches(m, scope):
    rep = json.loads(match_views(m)[scope])
    validate_report(rep)
    assert rv.scope_of(rep) == ("play" if scope == "marks" else "whole")
    assert not rv.view(rep).marked
    md = report_markdown(rep)
    assert summary_of(md) == summary_truth(rep)
    assert md.index(rv.view(rep).warnings[-1]) < md.index("## Resumen")


@pytest.mark.parametrize("case", SUMMARY_CASES)
def test_t310_sc11_summary_by_hand(case):
    mutate, want = SUMMARY_CASES[case]
    rep = mutate(json.loads(view_report("marks")))
    validate_report(rep)
    assert summary_of(report_markdown(rep)) == want


@pytest.mark.parametrize("older", [to_v10, to_v11, to_v12], ids=["1.0", "1.1", "1.2"])
def test_t310_sc11_old_reports_affirm_nothing(older):
    rep = older(json.loads(view_report("marks")))
    validate_report(rep)
    assert summary_of(report_markdown(rep)) == OLD_SUMMARY


@pytest.mark.parametrize("name", ["{nombre}", "{m} {lista}", "*x*", "<b>"])
def test_t310_sc12_names_are_escaped_and_never_substituted(name):
    mutate, want = SUMMARY_CASES["ganador claro"]
    rep = mutate(json.loads(view_report("marks")))
    rep["names"]["P4"] = name
    validate_report(rep)
    got = [unescape(ln) for ln in summary_of(report_markdown(rep))]
    assert got == [ln.replace("Dani", name) for ln in want]
    assert "<b>" not in report_markdown(rep)


@pytest.mark.parametrize("named", ["short", "long", "none"])
@pytest.mark.parametrize("case", VIEW_CASES)
def test_t310_sc12_no_summary_line_starts_with_a_name(case, named):
    rep = load(case, named)
    lines = summary_of(report_markdown(rep))
    assert 1 <= len(lines) <= 2
    labels = rv.view(rep, escape_name).labels
    assert not any(ln.startswith(label) for ln in lines for label in labels.values())
    if rv.view(rep).marked:  # nunca un ganador con un aviso de fiabilidad
        assert all(ln.startswith("No se puede saber") for ln in lines)


def test_report_view_only_uses_the_stdlib_and_the_types():
    tree = ast.parse(Path(rv.__file__).read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods == {"__future__", "collections.abc", "dataclasses", "padel.types"}
