"""T-308: esquema 1.3 del informe (SC1, SC2, SC5 y nombres de SC12 del diseño)."""

from __future__ import annotations

import copy
import json
from functools import cache

import numpy as np
import pytest
from clear_report_scenarios import (
    MATCHES,
    PAIRS,
    PIDS,
    report_figures,
    sc5_case,
    scene,
    truth_figures,
)
from play_scenarios import sm_of
from rally_scenarios import SIDES_SIM
from report_scenarios import report_text, to_v10, to_v11, to_v12

from padel.analytics.movement import player_movement
from padel.analytics.play_map import PlayPoints
from padel.analytics.report import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    check_player_names,
    match_report,
    report_json,
    validate_report,
)

NAMES = {"P1": "Ana", "P2": "Bea", "P3": "Carla", "P4": "Dani"}


@cache
def marked(m: int) -> dict:
    mt, sm, marks, _ = scene(m)
    return match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM, play=PlayPoints("marks", marks))


def missing_of(rep: dict) -> dict[str, str]:
    return {e["path"]: e["reason"] for e in rep["missing"]}


def test_the_report_is_1_4():  # T-308 trajo 1.3; T-321, 1.4 sin quitarle nada
    assert SCHEMA_VERSION == "1.4" and SUPPORTED_SCHEMA_VERSIONS == ("1.0", "1.1", "1.2", "1.3", "1.4")
    rep = marked(0)
    assert rep["schema_version"] == "1.4"
    assert rep["meta"]["params"]["reliability"] == {"mixed_run_s": 5.0, "mixed_pct": 5.0, "no_position_pct": 20.0}
    assert rep["names"] is None and missing_of(rep)["/names"] == "no_names"
    assert report_json(rep) == report_json(json.loads(report_json(rep)))


@pytest.mark.parametrize("m", MATCHES)
def test_sc1_sc2_play_figures_of_the_report_are_the_truth(m):
    rep = marked(m)
    got, want = report_figures(rep), truth_figures(m, scene(m)[3])
    assert got.keys() == want.keys()
    for key in want:
        assert got[key] == pytest.approx(want[key], abs=1e-6), key
    for pid in PIDS:  # las del partido entero siguen siendo las de T-011
        whole = player_movement(scene(m)[1]).players[pid]
        assert rep["players"][pid]["movement"]["distance_m"] == whole.distance_m
        assert rep["players"][pid]["play"]["movement"]["distance_m"] < whole.distance_m
    for tid, members in PAIRS.items():
        assert rep["teams"][tid]["play"]["partners"]["players"] == list(members)


@pytest.mark.parametrize("source", ["rallies", "serves"])
@pytest.mark.parametrize(("m", "rep_n"), [(m, m % 5) for m in MATCHES])
def test_sc5_figures_come_from_the_emitted_points(m, rep_n, source):
    """Los 100 casos, en `python tests/clear_report_scenarios.py sc5`."""
    assert sc5_case(m, rep_n, source)[0] <= 1e-6


def test_without_points_there_are_no_play_figures():
    rep = match_report(scene(0)[1])
    missing = missing_of(rep)
    assert rep["reliability"]["play"] is None and missing["/reliability/play"] == "no_ball_events"
    for tid in PAIRS:
        assert rep["teams"][tid]["play"] is None and missing[f"/teams/{tid}/play"] == "no_ball_events"
    assert rep["reliability"]["match"]["total_s"] == pytest.approx(len(scene(0)[0].t) / 25.0)


def test_zero_points_have_no_play_figures():
    mt, sm, *_ = scene(0)
    rep = match_report(sm, events=[], ball_seen=mt.seen, sides=SIDES_SIM)
    missing = missing_of(rep)
    assert rep["reliability"]["play"] is None and missing["/reliability/play"] == "no_points"
    for pid in PIDS:
        play = rep["players"][pid]["play"]
        assert play["movement"] is None and play["zone_pct"] is None
        for key in ("map", "movement", "zone_pct"):
            assert missing[f"/players/{pid}/play/{key}"] == "no_points"
    assert all(missing[f"/teams/{t}/play"] == "no_points" for t in PAIRS)


def test_team_play_reasons_and_a_player_seen_only_in_pauses():
    rep = json.loads(report_text("J0P2"))
    assert rep["teams"]["T1"]["play"] is None and missing_of(rep)["/teams/T1/play"] == "no_play_position"
    assert rep["teams"]["T2"]["play"] is not None
    assert missing_of(rep)["/players/P2/play/movement"] == "no_play_position"
    mt, _, marks, _ = scene(0)
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    players["P2"][:] = np.nan
    rep = match_report(sm_of(mt.t, players), play=PlayPoints("marks", marks))
    assert missing_of(rep)["/teams/T1/play"] == "player_absent"
    assert rep["reliability"]["match"]["players"]["P2"] == {
        "no_position_s": pytest.approx(len(mt.t) / 25.0), "no_position_pct": pytest.approx(100.0), "low": True}
    assert rep["reliability"]["match"]["mixed_pct"] is None
    assert missing_of(rep)["/reliability/match/mixed_pct"] == "no_four_players"
    assert missing_of(rep)["/reliability/play/mixed_pct"] == "no_four_players"


@pytest.mark.parametrize(("down", "version"), [(to_v12, "1.2"), (to_v11, "1.1"), (to_v10, "1.0")])
def test_older_schemas_still_validate_and_do_not_take_the_new_fields(down, version):
    old = down(copy.deepcopy(marked(0)))
    assert old["schema_version"] == version
    validate_report(old)
    for key in ("names", "reliability"):
        bad = copy.deepcopy(old)
        bad[key] = marked(0)[key]
        with pytest.raises(ValueError, match=f"/{key}"):
            validate_report(bad)
    bad = copy.deepcopy(old)
    bad["missing"] = [{"path": "/x", "reason": "no_names"}]
    with pytest.raises(ValueError, match="/missing/0/reason"):
        validate_report(bad)


def test_names_go_into_the_report_and_change_nothing_else():
    mt, sm, marks, _ = scene(0)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM, play=PlayPoints("marks", marks),
                       names=dict(reversed(NAMES.items())))
    assert rep["names"] == NAMES and list(rep["names"]) == list(PIDS)
    assert "/names" not in missing_of(rep)
    plain = copy.deepcopy(marked(0))
    plain["names"] = NAMES
    plain["missing"] = [e for e in plain["missing"] if e["path"] != "/names"]
    assert rep == plain


BAD_NAMES = [
    ({"P1": "Ana", "P2": "Bea", "P3": "Carla"}, "P4 sin correspondencia"),
    ({**NAMES, "P5": "Eva"}, "desconocido"),
    ({**NAMES, "P2": "Ana"}, "repetido"),
    ({**NAMES, "P3": ""}, "vacío"),
    ({**NAMES, "P3": " Carla"}, "espacios"),
    ({**NAMES, "P4": "Da|ni"}, "caracteres de control"),
    ({**NAMES, "P4": "Da\nni"}, "caracteres de control"),
    ({**NAMES, "P4": "Da\udcffni"}, "sustituto"),  # UTF-8 no lo puede escribir
    ({**NAMES, "P4": "Dani\ud800"}, "sustituto"),
    ({**NAMES, "P3": "\ufeffCarla"}, "espacios"),  # la página lo recorta como un espacio
    ({**NAMES, "P3": "Carla\ufeff"}, "espacios"),
]


@pytest.mark.parametrize(("names", "why"), BAD_NAMES)
def test_bad_names_are_rejected_by_the_report_and_by_validate(names, why):
    with pytest.raises(ValueError, match=why):
        check_player_names(names)
    with pytest.raises(ValueError, match=why):
        match_report(scene(0)[1], names=names)
    edited = copy.deepcopy(marked(0))
    edited["names"] = names
    edited["missing"] = [e for e in edited["missing"] if e["path"] != "/names"]
    with pytest.raises(ValueError, match="/names"):
        validate_report(edited)
