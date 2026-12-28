"""T-276: winners y errores en el resumen Markdown (`report_markdown`, sección «Winners y errores»).

Oráculo: informes de `match_report` sobre los partidos sintéticos 0-4 de T-026 (eventos de la verdad, con `sides`) y
los informes `W*`/`R*` de `report_scenarios`. El test construye la tabla y la nota esperadas desde el JSON con `str()`
y las constantes; no llama a `_we_section`.
"""

from __future__ import annotations

import ast
import copy
import json
from functools import cache
from pathlib import Path

import pytest
from rally_scenarios import SIDES_SIM
from report_scenarios import (
    REPORT_NAMES,
    WE_REPORT_NAMES,
    match_sm,
    recompute_attribution,
    report_text,
)
from test_report import sc3_reports

import padel.analytics.report_md as rm
from padel.analytics import report, winners
from padel.analytics.report import match_report, report_json, validate_report
from padel.analytics.report_md import (
    UNATTRIBUTED_LABELS,
    WE_HEADER,
    WE_NOTE_TAIL,
    WE_SCHEMA_10,
    WE_TITLE,
    WE_UNAVAILABLE,
    report_markdown,
)
from padel.analytics.report_view import BALL_NONE

MATCHES = range(5)
TITLE_LINE = f"## {WE_TITLE}"
ROWS = ["P1", "P2", "P3", "P4", "T1", "T2"]


@cache
def _rep(m: int) -> dict:
    mt, sm = match_sm(m)
    return match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)


def REP(m: int) -> dict:
    return copy.deepcopy(_rep(m))


def W(name: str) -> dict:
    return json.loads(report_text(name))


def section(md: str) -> list[str]:
    """Líneas de `## Winners y errores` hasta «Detalles técnicos» (única y la última de la parte principal)."""
    lines = md.split("\n")
    assert lines.count(TITLE_LINE) == 1
    return lines[lines.index(TITLE_LINE):lines.index("## Detalles técnicos")]


def expected_note(r: dict) -> str:
    pts = r["points"]
    parts = [f"{label} {pts['unattributed'][k]}" for k, label in UNATTRIBUTED_LABELS.items()
             if pts["unattributed"][k] > 0]
    return (f"Puntos detectados: {pts['n_points']}; atribuidos a un jugador: {pts['n_attributed']}; "
            f"sin atribuir por motivo: {', '.join(parts) or 'ninguno'}. {WE_NOTE_TAIL}")


def expected_rows(r: dict) -> list[list[str]]:
    out = []
    for key in ("players", "teams"):
        for pid in (r["players"] if key == "players" else r["teams"]):
            we = r[key][pid]["winners_errors"]
            out.append([pid, "Sin dato", "Sin dato"] if we is None
                       else [pid, str(we["winners"]), str(we["errors"])])
    return out


def check_section(r: dict) -> list[str]:
    sec = section(report_markdown(r))
    assert sec[1] == ""
    assert sec[2] == "| " + " | ".join(WE_HEADER) + " |"
    assert sec[3] == "|---|---|---|"
    rows = [[c.strip().removesuffix(" (Poco fiable)") for c in ln.strip("|").split("|")] for ln in sec[4:10]]
    assert [x[0] for x in rows] == ROWS
    assert rows == expected_rows(r)
    assert sec[10] == ""
    missing = [ln for ln in sec[11:] if ln.startswith("Sin dato de ")]  # el porqué de cada «Sin dato» (T-308)
    assert bool(missing) == any("Sin dato" in x for x in rows)
    rest = sec[11 + len(missing) + bool(missing) :]
    assert sec[11 : 11 + len(missing)] == missing and rest[0] == expected_note(r)
    assert rest[1:] == [""]  # nada más antes de «Detalles técnicos»
    return sec


# --------------------------------------------------------------------------------------------------------------
# SC1, SC2: tabla y nota iguales al JSON
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", MATCHES)
def test_sc1_table_cells_equal_json(m):
    r = REP(m)
    check_section(r)
    assert r["points"]["n_points"] > 0


@pytest.mark.parametrize("m", MATCHES)
def test_sc2_note_equals_json(m):
    r = REP(m)
    sec = section(report_markdown(r))
    pts = r["points"]
    assert f"Puntos detectados: {pts['n_points']}; atribuidos a un jugador: {pts['n_attributed']}; " in sec[11]


def test_sc2_degraded_match_shows_both_reasons():
    sec = check_section(W("W0D"))
    assert ("Puntos detectados: 10; atribuidos a un jugador: 8; sin atribuir por motivo: punto sin causa o ganador "
            "conocidos 1, último golpe en la mitad contraria 1. ") in sec[11]


def test_sc2_zero_points_are_data_from_the_json():
    r = W("W0E")
    assert r["points"]["n_points"] == 0
    sec = check_section(r)
    assert [ln.replace(" (Poco fiable)", "") for ln in sec[4:10]] == [f"| {p} | 0 | 0 |" for p in ROWS]
    assert "sin atribuir por motivo: ninguno. " in sec[11]


def test_sc2_all_six_reasons_are_listed_in_label_order():
    r = W("W0")
    for pt, reason in zip(r["points"]["points"], winners.UNATTRIBUTED_REASONS, strict=False):
        pt["player"], pt["kind"], pt["reason"] = None, None, reason
    recompute_attribution(r)
    assert all(v > 0 for v in r["points"]["unattributed"].values())
    validate_report(r)
    sec = check_section(r)
    want = ", ".join(f"{lab} {r['points']['unattributed'][k]}" for k, lab in UNATTRIBUTED_LABELS.items())
    assert f"sin atribuir por motivo: {want}. " in sec[11]


def test_player_absent_is_a_dash_not_a_zero():
    r = W("W0P2")
    assert r["players"]["P2"]["winners_errors"] is None and r["teams"]["T1"]["winners_errors"] is None
    sec = check_section(r)
    assert "| P2 (Poco fiable) | Sin dato | Sin dato |" in sec
    assert "| T1 (Poco fiable) | Sin dato | Sin dato |" in sec


# --------------------------------------------------------------------------------------------------------------
# SC4: sin datos
# --------------------------------------------------------------------------------------------------------------


def _no_data_report(name: str) -> dict:
    if name in ("R2", "R1", "R5"):
        return json.loads(report_text(name))
    return W(name)


@pytest.mark.parametrize(
    ("name", "phrase"),
    [("R1", WE_UNAVAILABLE["no_sides"]),
     ("R5", WE_UNAVAILABLE["no_ball_presence"]), ("W10", WE_SCHEMA_10)],
)
def test_sc4_unavailable(name, phrase):
    r = _no_data_report(name)
    md = report_markdown(r)
    sec = section(md)
    assert sec == [TITLE_LINE, "", phrase, ""]
    assert phrase.startswith("No disponibles")
    text = "\n".join(sec)
    for bad in ("None", "nan", "undefined", "|"):
        assert bad not in text
    digits = {c for c in text if c.isdigit()}
    assert digits == set()


def test_sc4_without_ball_one_sentence_replaces_the_section():
    md = report_markdown(_no_data_report("R2"))
    assert md.split("\n").count(BALL_NONE) == 1 and TITLE_LINE not in md
    assert md.index(BALL_NONE) < md.index("## Detalles técnicos")


def test_unknown_missing_reason_without_phrase_is_error():
    r2 = _no_data_report("R1")
    assert "/points" in {e["path"] for e in r2["missing"]}
    r2["missing"] = [{"path": e["path"], "reason": "no_time" if e["path"] == "/points" else e["reason"]}
                     for e in r2["missing"]]
    with pytest.raises(ValueError, match="/points"):
        rm._we_section(r2)


# --------------------------------------------------------------------------------------------------------------
# SC5: el resto del Markdown no cambia
# --------------------------------------------------------------------------------------------------------------


def _all_reports() -> dict[str, dict]:
    out = {n: json.loads(report_text(n)) for n in (*REPORT_NAMES, *WE_REPORT_NAMES)}
    out |= {f"t015-{k}": v for k, v in sc3_reports().items()}
    return out


@pytest.mark.parametrize("name", [*REPORT_NAMES, *WE_REPORT_NAMES, "t015-sc1", "t015-sc2", "t015-sc5i",
                                  "t015-sc5ii", "t015-sc5iii", "t015-sc5iv", "t015-sc5v", "t015-sc5vi"])
def test_sc5_winners_is_the_last_main_section_and_only_it_copies_winners_errors(name):
    r = _all_reports()[name]
    md = report_markdown(r)
    if r["ball"]["shots"] is None:
        assert md.split("\n").count(BALL_NONE) == 1 and TITLE_LINE not in md
        return
    lines = md.split("\n")
    start, end = lines.index(TITLE_LINE), lines.index("## Detalles técnicos")
    assert md.count("## Winners y errores") == 1 and lines[start - 1] == "" and lines[end - 1] == ""
    assert [ln for ln in lines[start + 1:end] if ln.startswith("## ")] == []
    other = copy.deepcopy(r)
    for group in ("players", "teams"):
        for node in other[group].values():
            if node.get("winners_errors") is not None:
                node["winners_errors"] = {k: v + 1000 for k, v in node["winners_errors"].items()}
    changed = [k for k, (a, b) in enumerate(zip(lines, report_markdown(other).split("\n"), strict=True)) if a != b]
    assert set(changed) <= set(range(start, end))


# --------------------------------------------------------------------------------------------------------------
# SC7: determinismo; SC8: etiquetas; SC9: imports
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["W0", "W0D", "W10"])
def test_sc7_deterministic_and_independent_of_key_order(name):
    r = W(name)
    md = report_markdown(r)
    assert report_markdown(r) == md
    assert report_markdown(json.loads(json.dumps(r, sort_keys=False))) == md
    assert report_markdown(json.loads(report_json(r))) == md


def test_sc8_labels_cover_the_closed_reason_lists():
    assert list(UNATTRIBUTED_LABELS) == list(winners.UNATTRIBUTED_REASONS)
    assert list(WE_UNAVAILABLE) == ["no_ball_events", "no_ball_presence", "no_sides"]
    assert set(WE_UNAVAILABLE) <= set(report.REASONS)
    # los motivos que `match_report` pone en /points
    for name, reason in (("R2", "no_ball_events"), ("R5", "no_ball_presence"), ("R1", "no_sides")):
        miss = {e["path"]: e["reason"] for e in json.loads(report_text(name))["missing"]}
        assert miss["/points"] == reason


def test_sc9_report_md_imports_only_report_and_report_view_from_padel():
    tree = ast.parse(Path(rm.__file__).read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(n.module or "")
    assert {m for m in mods if m.startswith("padel")} == {"padel.analytics", "padel.analytics.report"}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "padel.analytics"
             for a in n.names}
    assert names == {"report_view"}
