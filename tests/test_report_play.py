"""T-305: mapa de juego en el informe 1.2 (escenarios SC5b, SC6, SC6b y SC8 del diseño).

Oráculo: `play_scenarios` (verdad por fotograma que no importa `play_map` ni `heatmap`).
"""

from __future__ import annotations

import json
import re
from functools import cache

import numpy as np
import pytest
from play_scenarios import PIDS, auto_points, deviation, sm_of, truth_marks, truth_play
from rally_scenarios import SIDES_SIM
from report_scenarios import (
    PLAY_REPORT_NAMES,
    REPORT_NAMES,
    report_text,
    smoothed_of,
)
from serve_detect_scenarios import match

from padel.analytics.match_summary import summary_text
from padel.analytics.play_map import PlayPoints
from padel.analytics.profile import MatchInput, player_profiles
from padel.analytics.report import REASONS, SCHEMA, check_schema, match_report, validate_report
from padel.analytics.report_md import (
    PLAY_AUTO,
    PLAY_CAPTION,
    PLAY_HEADER,
    PLAY_OLD_SCHEMA,
    PLAY_SOURCE_LABELS,
    PLAY_UNAVAILABLE,
    ZONES_CAPTION,
    report_markdown,
)

NAMES = {"P1": "Ana", "P2": "Bea", "P3": "Carla", "P4": "Dani"}


def play_of(rep: dict) -> dict:
    """La parte de juego del informe con la forma de `PlayOccupancyReport.to_dict()`."""
    return {"inside_s": rep["play"]["inside_s"], "outside_s": rep["play"]["outside_s"],
            "players": {pid: rep["players"][pid]["play"] for pid in PIDS}}


def missing_of(rep: dict) -> dict[str, str]:
    return {e["path"]: e["reason"] for e in rep["missing"]}


def play_missing(rep: dict) -> dict[str, str]:
    return {p: r for p, r in missing_of(rep).items() if p.startswith("/play/") or "play" in p.split("/")}


@cache
def base():
    mt = match(0)
    return mt, smoothed_of(mt), tuple(truth_marks(mt))


# --------------------------------------------------------------------------------------------------------------
# SC5, SC5b (partido 0; los 100 casos, en `play_map_eval.py eval`)
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("source", ["rallies", "serves"])
@pytest.mark.parametrize("rep_n", range(5))
def test_sc5_report_of_match_0(rep_n, source):
    mt, events, points = auto_points(0, rep_n, source)
    sm = smoothed_of(mt)
    intervals = tuple((p.start, p.end) for p in points)
    extra = {} if source == "rallies" else {"points": points, "play": PlayPoints("serves", intervals)}
    rep = match_report(sm, events=events, ball_seen=mt.seen, sides=SIDES_SIM, **extra)
    assert rep["schema_version"] == "1.4" and rep["play"]["source"] == source
    assert rep["play"]["n_points"] == len(points) == rep["points"]["n_points"]
    assert [p["point"]["start"] for p in rep["points"]["points"]] == [a for a, _ in intervals]
    assert deviation(play_of(rep), truth_play(mt.t, mt.players_xy, intervals)) <= 1e-6
    assert play_missing(rep) == {}
    assert rep["meta"]["params"]["play"] == {"cell_m": 0.5, "nx": 20, "ny": 20}


def test_play_marks_change_nothing_else_of_the_report():
    mt, sm, marks = base()
    kw = {"events": mt.events, "ball_seen": mt.seen, "sides": SIDES_SIM}
    plain = match_report(sm, **kw)
    marked = match_report(sm, play=PlayPoints("marks", marks), **kw)
    assert plain["play"]["source"] == "rallies" and marked["play"]["source"] == "marks"
    assert plain["play"]["inside_s"] != marked["play"]["inside_s"]
    for rep in (plain, marked):  # lo único que cambia con las marcas es lo que sale del tiempo de juego
        del rep["play"], rep["reliability"]["play"]
        for p in rep["players"].values():
            del p["play"]
        for t in rep["teams"].values():
            del t["play"]
    assert plain == marked


def test_points_without_play_and_rallies_as_play_are_errors():
    mt, sm, marks = base()
    with pytest.raises(ValueError, match="play"):
        match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM, points=[])
    with pytest.raises(ValueError, match="serves"):
        match_report(sm, play=PlayPoints("rallies", marks))


# --------------------------------------------------------------------------------------------------------------
# SC6, SC6b: sin puntos no hay mapa
# --------------------------------------------------------------------------------------------------------------


def _null_play(reason: str) -> dict[str, str]:
    return {**{f"/play/{k}": reason for k in ("n_points", "inside_s", "outside_s")},
            **{f"/players/{p}/play": reason for p in PIDS},
            **{f"/teams/{t}/play": reason for t in ("T1", "T2")}, "/reliability/play": reason}


def _no_map(pid: str, reason: str) -> dict[str, str]:
    return {f"/players/{pid}/play/{k}": reason for k in ("map", "movement", "zone_pct", "tactics")}


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        pytest.param({}, "no_ball_events", id="sin pelota"),
        pytest.param({"events": True}, "no_ball_presence", id="sin presencia"),
        pytest.param({"events": True, "ball_seen": True}, "no_sides", id="sin sides"),
    ],
)
def test_sc6_points_not_computable(kw, reason):
    mt, sm, _ = base()
    args = {}
    if "events" in kw:
        args["events"] = mt.events
    if "ball_seen" in kw:
        args["ball_seen"] = mt.seen
    rep = match_report(sm, **args)
    assert rep["play"] == {"source": "rallies", "n_points": None, "inside_s": None, "outside_s": None}
    assert all(rep["players"][p]["play"] is None for p in PIDS)
    assert play_missing(rep) == _null_play(reason)


def test_sc6_zero_points_has_no_map_but_outside_is_data():
    mt, sm, _ = base()
    rep = match_report(sm, events=[], ball_seen=mt.seen, sides=SIDES_SIM)
    assert rep["play"]["n_points"] == 0 and rep["play"]["inside_s"] == 0.0
    assert abs(rep["play"]["outside_s"] - len(mt.t) / mt.fps) <= 1e-6
    assert play_missing(rep) == {
        **{k: v for p in PIDS for k, v in _no_map(p, "no_points").items()},
        "/teams/T1/play": "no_points", "/teams/T2/play": "no_points", "/reliability/play": "no_points"}
    for p in PIDS:
        play = rep["players"][p]["play"]
        assert play["map"] is None and play["inside_s"] == 0.0 and play["outside_s"] > 60


def test_sc6_player_seen_only_in_pauses():
    rep = json.loads(report_text("J0P2"))
    validate_report(rep)
    assert play_missing(rep) == {**_no_map("P2", "no_play_position"), "/teams/T1/play": "no_play_position",
                                 "/reliability/play/mixed_pct": "no_four_players"}
    p2 = rep["players"]["P2"]["play"]
    assert p2["map"] is None and p2["inside_s"] == 0.0 and p2["outside_s"] > 60
    assert all(rep["players"][p]["play"]["map"] is not None for p in ("P1", "P3", "P4"))
    assert rep["play"]["n_points"] == 10 and rep["players"]["P2"]["occupancy"] is not None


def test_sc6_absent_player_reason_wins():
    mt, _, marks = base()
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    players["P2"][:] = np.nan
    sm = sm_of(mt.t, players)
    rep = match_report(sm, play=PlayPoints("marks", marks))
    assert rep["players"]["P2"]["play"] is None
    assert play_missing(rep) == {"/players/P2/play": "player_absent", "/teams/T1/play": "player_absent",
                                 "/reliability/play/mixed_pct": "no_four_players"}
    assert play_missing(match_report(sm)) == {**_null_play("no_ball_events"), "/players/P2/play": "player_absent",
                                              "/teams/T1/play": "player_absent"}
    zero = match_report(sm, play=PlayPoints("marks", ()))
    assert play_missing(zero)["/players/P2/play"] == "player_absent"
    assert play_missing(zero)["/players/P1/play/map"] == "no_points" and zero["play"]["n_points"] == 0


@pytest.mark.parametrize("source", ["marks", "serves"])
def test_sc6b_with_marks_or_serves_there_is_a_map_without_ball(source):
    mt, sm, marks = base()
    rep = match_report(sm, play=PlayPoints(source, marks))
    assert rep["points"] is None and missing_of(rep)["/points"] == "no_ball_events"
    assert rep["play"]["source"] == source and play_missing(rep) == {}
    assert deviation(play_of(rep), truth_play(mt.t, mt.players_xy, marks)) <= 1e-6


# --------------------------------------------------------------------------------------------------------------
# SC8: las versiones anteriores siguen valiendo
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*REPORT_NAMES, "W0", "W10", *PLAY_REPORT_NAMES])
def test_sc8_every_version_validates(name):
    validate_report(json.loads(report_text(name)))


def test_sc8_profile_and_summary_of_old_versions_are_the_same():
    reps = {n: json.loads(report_text(n)) for n in ("W10", "W11", "W12", "W0")}
    assert [r["schema_version"] for r in reps.values()] == ["1.0", "1.1", "1.2", "1.4"]
    profiles = {n: player_profiles([MatchInput("m0", report_text(n).encode(), NAMES)]) for n in reps}
    for n, prof in profiles.items():
        assert prof["matches"][0]["report_schema_version"] == reps[n]["schema_version"]
        del prof["matches"]
    assert profiles["W10"] == profiles["W11"] == profiles["W12"] == profiles["W0"]  # todas las cifras
    # T-308: el informe anterior enseña el partido entero y lo dice; el 1.3 con puntos, sólo el juego
    assert "Cifras del partido entero" in summary_text(reps["W11"])
    assert "Cifras de sólo juego" in summary_text(reps["W0"])
    assert summary_text(reps["W11"]) == summary_text(reps["W12"])
    # 1.0 no tiene puntos ni winners/errores: sin esas frases y cláusulas, el texto es el mismo línea a línea
    without_points = [
        re.sub(r"ganó \d+ puntos? \([^)]*\); ", "", line)
        for line in summary_text(reps["W12"]).splitlines()
        if not line.startswith(("Resultado por puntos:", "Ningún jugador tiene winners"))
    ]
    assert len(without_points) >= 5
    assert summary_text(reps["W10"]).splitlines() == without_points


def test_sc8_new_fields_are_tied_to_1_2():
    old = json.loads(report_text("W11"))
    old["play"] = json.loads(report_text("W0"))["play"]
    with pytest.raises(ValueError, match="/play"):
        validate_report(old)
    new = json.loads(report_text("W0"))
    del new["play"]
    with pytest.raises(ValueError, match="/play"):
        validate_report(new)
    assert {"no_points", "no_play_position"} <= set(REASONS)
    check_schema(SCHEMA)
    for version in ("1.0", "1.1"):
        rep = json.loads(report_text("W10" if version == "1.0" else "W11"))
        rep["missing"] = [{"path": "/x", "reason": "no_points"}]
        with pytest.raises(ValueError, match="/missing/0/reason"):
            validate_report(rep)


# --------------------------------------------------------------------------------------------------------------
# Markdown del tiempo de juego (SC6, SC8b)
# --------------------------------------------------------------------------------------------------------------


def players_section(name: str) -> list[str]:
    lines = report_markdown(json.loads(report_text(name))).split("\n")
    end = lines.index("### Fiabilidad") if "### Fiabilidad" in lines else len(lines)
    return lines[lines.index(ZONES_CAPTION):end]


def play_rows(lines: list[str]) -> dict[str, list[str]]:
    i = lines.index("| " + " | ".join(PLAY_HEADER) + " |")
    rows = [[c.strip().removesuffix(" (Poco fiable)") for c in ln.strip("|").split("|")] for ln in lines[i + 2:i + 6]]
    return {r[0]: r[1:] for r in rows}


def f1(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


@pytest.mark.parametrize(("name", "source"), [("J0", "marks"), ("W0", "rallies"), ("J0P2", "marks")])
def test_markdown_play_note_and_table_copy_the_json(name, source):
    rep = json.loads(report_text(name))
    lines = players_section(name)
    note = next(ln for ln in lines if ln.startswith(PLAY_CAPTION))
    assert PLAY_SOURCE_LABELS[source] in note and (PLAY_AUTO in note) == (source != "marks")
    play = rep["play"]
    assert f"Puntos: {play['n_points']};" in note
    assert f"dentro de los puntos: {f1(play['inside_s'])}; fuera: {f1(play['outside_s'])}." in note
    for pid, row in play_rows(lines).items():
        p = rep["players"][pid]["play"]
        zones = ["—"] * 3 if p["map"] is None else [f1(p["map"]["zones_s"][z]) for z in ("net", "transition", "defense")]
        assert row == [*zones, f1(p["inside_s"]), f1(p["outside_s"])], pid
    missing = [ln for ln in lines if ": No disponible: " in ln]
    assert missing == (["- P2: " + PLAY_UNAVAILABLE["no_play_position"]] if name == "J0P2" else [])


@pytest.mark.parametrize(("name", "reason"), [("R1", "no_sides"), ("R2", "no_ball_events"), ("R5", "no_ball_presence")])
def test_sc6_markdown_without_points_is_one_sentence_and_no_table(name, reason):
    lines = players_section(name)
    assert lines[-2] == f"{PLAY_UNAVAILABLE[reason]} Origen de los puntos: rallies detectados. {PLAY_AUTO}"
    assert not any("Juego en red" in ln for ln in lines)


def test_sc6_markdown_zero_points_and_absent_player_are_dashes():
    lines = players_section("W0E")
    rows = play_rows(lines)
    assert all(r[:3] == ["—"] * 3 and r[3] == "0,0" for r in rows.values())
    assert [ln for ln in lines if ": No disponible" in ln] == [
        f"- {p}: {PLAY_UNAVAILABLE['no_points']}" for p in PIDS]
    lines = players_section("W0P2")
    assert play_rows(lines)["P2"] == ["—"] * 5
    assert "- P2: " + PLAY_UNAVAILABLE["player_absent"] in lines


@pytest.mark.parametrize("name", ["W10", "W11"])
def test_markdown_of_old_schemas_asks_to_generate_again(name):
    lines = players_section(name)
    assert lines[-2] == PLAY_OLD_SCHEMA
    assert not any("Juego en red" in ln for ln in lines)


def test_markdown_reason_without_phrase_is_an_error():
    rep = json.loads(report_text("R1"))
    for e in rep["missing"]:
        if e["path"] == "/play/n_points":
            e["reason"] = "no_time"
    with pytest.raises(ValueError, match="no_time"):
        report_markdown(rep)
