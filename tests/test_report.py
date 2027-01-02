"""T-015: informe JSON por partido y resumen Markdown, contra los módulos de T-011-T-014, T-021 y T-026.

Cadena del rally copiada de `tests/test_movement.py` (25 fps, 2 px de ruido en los tobillos, `track_players` con
control de identidad, `smooth_tracks` por defecto). Partidos = `rally_scenarios.build_match(m)` con la pista de la
verdad como `SmoothedTrack` a mano (un tramo por racha finita) y los eventos de la verdad.
`rt(x)` = ida y vuelta por JSON: «igual tras serializar» es `==` exacto, sin redondeo.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from rally_scenarios import SIDES_SIM
from report_scenarios import _match_sm_build, _rally_sm, match_sm, rally_sm, with_players

from padel.analytics.heatmap import player_occupancy
from padel.analytics.movement import player_movement
from padel.analytics.pairs import PairStats, partner_stats
from padel.analytics.points import PointRules, detect_points, points_to_dict
from padel.analytics.positioning import MIN_DWELL_S, pair_positioning
from padel.analytics.rallies import RallyRules, rallies_to_dict, segment_rallies
from padel.analytics.report import (
    REASONS,
    SCHEMA,
    SCHEMA_VERSION,
    check_schema,
    match_report,
    report_json,
    validate_report,
)
from padel.analytics.report_md import report_markdown
from padel.analytics.report_view import BALL_NONE
from padel.analytics.shots import shot_stats
from padel.analytics.winners import attribute_points
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS, TEAMS

SEEDS = range(5)
MATCHES = range(5)
ZONES = ("net", "transition", "defense")
DOC = Path(__file__).resolve().parent.parent / "docs" / "architecture" / "match_report.md"


def rt(x):
    return json.loads(json.dumps(x, allow_nan=False))


# --------------------------------------------------------------------------------------------------------------
# Ayudantes de comprobación
# --------------------------------------------------------------------------------------------------------------


def check_modules(rep, sm, movement_kw=None, min_dwell=MIN_DWELL_S, players=PLAYER_IDS, teams=tuple(TEAMS)):
    """Jugadores y parejas del informe == salidas de los módulos con los mismos parámetros."""
    kw = movement_kw or {}
    mv = player_movement(sm, **kw)
    oc = player_occupancy(sm)
    pa = partner_stats(sm)
    po = pair_positioning(sm, min_dwell)
    ocd, pad, pod = oc.to_dict(), pa.to_dict(), po.to_dict()
    for pid in players:
        p = rep["players"][pid]
        assert p["movement"] == rt(dataclasses.asdict(mv.players[pid])), pid
        assert p["occupancy"] == rt(ocd["players"][pid]), pid
        o = ocd["players"][pid]
        exp = {z: 100.0 * (o["zones_s"]["near"][z] + o["zones_s"]["far"][z]) / o["occupied_s"] for z in ZONES}
        for z in ZONES:
            assert abs(p["zone_pct"][z] - exp[z]) <= 1e-9
        assert abs(sum(p["zone_pct"].values()) - 100.0) <= 1e-9
    for tid in teams:
        t = rep["teams"][tid]
        assert t["partners"] == rt(pad["teams"][tid]), tid
        assert t["positioning"] == rt(pod["teams"][tid]), tid
    prm = rep["meta"]["params"]
    assert prm["movement"] == {"window_s": mv.window_s, "speed_order": mv.speed_order, "gate_speed": mv.gate_speed}
    assert prm["occupancy"] == {"cell_m": oc.cell_m, "nx": oc.nx, "ny": oc.ny}
    assert prm["partners"] == {"area_bias": pa.area_bias}
    assert prm["positioning"] == {"min_dwell_s": po.min_dwell_s}


def check_ball(rep, mt, sm, shot_kw=None, rules=None):
    shr = shot_stats(mt.events, sm, **(shot_kw or {}))
    d = rt(shr.to_dict())
    assert rep["ball"]["shots"] == {k: d[k] for k in ("n_hits", "n_unassigned", "shots")}
    for pid in PLAYER_IDS:
        assert rep["players"][pid]["shots"] == d["players"][pid], pid
    assert rep["meta"]["params"]["shots"] == {
        k: d[k] for k in ("speed_kind", "radius_m", "min_dt_s", "lateral_split_x")
    }
    r = rules or RallyRules()
    rd = rt(rallies_to_dict(segment_rallies(mt.events, sm.times, mt.seen, r), r))
    assert rep["ball"]["rallies"] == {"rallies": rd["rallies"]}
    assert rep["meta"]["params"]["rallies"] == {"rules": rd["rules"]}


def null_pointers(node, ptr="") -> set[str]:
    """Punteros a `null` fuera de los registros de golpe (oráculo independiente del validador)."""
    if ptr.startswith(("/ball/shots/shots/", "/points/points/")):
        return set()
    if node is None:
        return {ptr}
    out: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            out |= null_pointers(v, f"{ptr}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out |= null_pointers(v, f"{ptr}/{i}")
    return out


def missing_map(rep) -> dict[str, str]:
    return {e["path"]: e["reason"] for e in rep["missing"]}


def check_missing_consistent(rep):
    nulls = null_pointers({k: v for k, v in rep.items() if k != "missing"})
    assert nulls == set(missing_map(rep)), nulls ^ set(missing_map(rep))
    assert [e["path"] for e in rep["missing"]] == sorted(missing_map(rep))


# --------------------------------------------------------------------------------------------------------------
# SC1 (a) jugadores y parejas
# --------------------------------------------------------------------------------------------------------------

SC1 = [(0.0, 0)] + [(2.0, s) for s in SEEDS]


@pytest.mark.parametrize(("noise", "seed"), SC1)
def test_sc1_players_and_teams_equal_modules(noise, seed):
    sm = rally_sm(noise, seed)
    rep = match_report(sm)
    check_modules(rep, sm)
    assert abs(rep["meta"]["duration_s"] - rep["teams"]["T1"]["positioning"]["total_s"]) <= 1e-9
    assert rep["missing"] == [] or all(e["reason"] != "player_absent" for e in rep["missing"])
    check_missing_consistent(rep)


def test_sc1_custom_params():
    sm = rally_sm(2.0, 0)
    rep = match_report(sm, movement_kw={"window_s": 1.0, "gate_speed": 0.5}, min_dwell_s=1.0)
    check_modules(rep, sm, {"window_s": 1.0, "gate_speed": 0.5}, 1.0)
    prm = rep["meta"]["params"]
    assert prm["movement"]["window_s"] == 1.0 and prm["movement"]["gate_speed"] == 0.5
    assert prm["positioning"]["min_dwell_s"] == 1.0
    # los parámetros cambian cifras: no se están ignorando
    assert rep["players"]["P1"]["movement"] != match_report(sm)["players"]["P1"]["movement"]


def test_sc1_meta_from_times():
    sm = rally_sm(0.0, 0)
    m = match_report(sm)["meta"]
    assert m["n_frames"] == len(sm.times) and m["frame_first"] == int(sm.frames[0])
    assert m["frame_last"] == int(sm.frames[-1])
    assert m["fps"] == pytest.approx(25.0, abs=1e-9) and m["period_s"] == pytest.approx(0.04, abs=1e-12)
    assert m["duration_s"] == pytest.approx(len(sm.times) / 25.0, abs=1e-9)


# --------------------------------------------------------------------------------------------------------------
# SC2 (a) golpes y rallies
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", MATCHES)
def test_sc2_shots_and_rallies_equal_modules(m):
    mt, sm = match_sm(m)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen)
    check_ball(rep, mt, sm)
    check_modules(rep, sm)
    assert len(rep["ball"]["rallies"]["rallies"]) == 10
    assert all(rep["players"][p]["shots"]["n_shots"] >= 1 for p in PLAYER_IDS)
    check_missing_consistent(rep)


def test_sc2_custom_params():
    mt, sm = match_sm(0)
    kw = {"radius_m": 1.5, "min_dt_s": 0.2}
    rules = RallyRules(no_hit_s=2.0, max_no_hit_s=4.0)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen, shot_kw=kw, rally_rules=rules)
    check_ball(rep, mt, sm, kw, rules)
    prm = rep["meta"]["params"]
    assert prm["shots"]["radius_m"] == 1.5 and prm["shots"]["min_dt_s"] == 0.2
    assert prm["rallies"]["rules"]["no_hit_s"] == 2.0 and prm["rallies"]["rules"]["max_no_hit_s"] == 4.0
    default = match_report(sm, events=mt.events, ball_seen=mt.seen)
    assert default["meta"]["params"]["rallies"] != prm["rallies"]


# --------------------------------------------------------------------------------------------------------------
# T-267 (c): puntos, winners y errores (SC3 y SC7 del diseño de T-267)
# --------------------------------------------------------------------------------------------------------------


def we_module(mt, sm, rules=None):
    segs = segment_rallies(mt.events, sm.times, mt.seen)
    pts = detect_points(segs, mt.events, sm.times, mt.seen, SIDES_SIM, rules)
    return attribute_points(pts, shot_stats(mt.events, sm))


@pytest.mark.parametrize("m", MATCHES)
def test_t267_sc3_points_and_winners_errors_equal_module(m):
    mt, sm = match_sm(m)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
    we = we_module(mt, sm)
    assert rep["points"] == rt(we.to_dict())
    assert rep["meta"]["params"]["points"] == {"rules": rt(points_to_dict([], PointRules())["rules"])}
    assert rep["meta"]["params"]["points"]["rules"] == rt(dataclasses.asdict(PointRules()))
    for pid in PLAYER_IDS:
        assert rep["players"][pid]["winners_errors"] == we.players[pid]
    for tid, members in TEAMS.items():
        t = rep["teams"][tid]["winners_errors"]
        assert t == we.teams[tid]
        assert t == {k: sum(rep["players"][p]["winners_errors"][k] for p in members) for k in ("winners", "errors")}
    p = rep["points"]
    assert p["n_points"] == p["n_attributed"] + sum(p["unattributed"].values()) == len(p["points"])
    assert not any(e["path"].startswith(("/points", "/players/P1/winners", "/meta/params/points"))
                   for e in rep["missing"])
    check_missing_consistent(rep)
    validate_report(rep)


def test_t267_sc3_match_0_totals_equal_the_truth_counts():
    mt, sm = match_sm(0)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
    truth = {pid: {"winners": 0, "errors": 0} for pid in PLAYER_IDS}
    for tr in mt.truth:
        pid = mt.events[tr.last_hit].player
        truth[pid]["winners" if tr.cause == "double_bounce" else "errors"] += 1
    assert sum(v["winners"] + v["errors"] for v in truth.values()) == 10
    for pid in PLAYER_IDS:
        assert rep["players"][pid]["winners_errors"] == truth[pid], pid
    for tid, members in TEAMS.items():
        assert rep["teams"][tid]["winners_errors"] == {
            k: sum(truth[p][k] for p in members) for k in ("winners", "errors")}


def test_t267_point_rules_are_declared_and_used():
    mt, sm = match_sm(0)
    pr = PointRules(max_relabels=0)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM, point_rules=pr)
    assert rep["meta"]["params"]["points"]["rules"]["max_relabels"] == 0
    assert rep["points"] == rt(we_module(mt, sm, pr).to_dict())


def test_t267_sc5_missing_data():
    mt, sm = match_sm(0)
    # sin `sides`
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen)
    mm = missing_map(rep)
    for path in ("/points", "/meta/params/points", *[f"/players/{p}/winners_errors" for p in PLAYER_IDS],
                 *[f"/teams/{t}/winners_errors" for t in TEAMS]):
        assert mm[path] == "no_sides", path
    assert rep["points"] is None and rep["meta"]["params"]["points"] is None
    check_missing_consistent(rep)
    # P2 ausente, con `sides`
    sm2 = with_players(sm, blank=("P2",))
    rep = match_report(sm2, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
    mm = missing_map(rep)
    assert mm["/players/P2/winners_errors"] == "player_absent" and mm["/teams/T1/winners_errors"] == "player_absent"
    assert rep["points"] is not None and "/points" not in mm and "/meta/params/points" not in mm
    we = attribute_points(
        detect_points(segment_rallies(mt.events, sm2.times, mt.seen), mt.events, sm2.times, mt.seen, SIDES_SIM),
        shot_stats(mt.events, sm2))
    for pid in ("P1", "P3", "P4"):
        assert rep["players"][pid]["winners_errors"] == we.players[pid]
    assert rep["teams"]["T2"]["winners_errors"] == we.teams["T2"]
    check_missing_consistent(rep)
    # sin presencia de pelota y sin eventos (prioridad sobre no_sides)
    rep = match_report(sm, events=mt.events, sides=SIDES_SIM)
    assert missing_map(rep)["/points"] == "no_ball_presence"
    assert missing_map(rep)["/players/P1/winners_errors"] == "no_ball_presence"
    check_missing_consistent(rep)
    rep = match_report(sm, sides=SIDES_SIM)
    mm = missing_map(rep)
    assert mm["/points"] == mm["/meta/params/points"] == "no_ball_events"
    assert mm["/teams/T2/winners_errors"] == "no_ball_events"
    check_missing_consistent(rep)
    # `events=[]` con presencia y `sides`: 0 puntos y ceros, no `null`
    rep = match_report(sm, events=[], ball_seen=mt.seen, sides=SIDES_SIM)
    assert rep["points"]["n_points"] == 0 and rep["points"]["points"] == []
    assert all(rep["players"][p]["winners_errors"] == {"winners": 0, "errors": 0} for p in PLAYER_IDS)
    assert rep["teams"]["T1"]["winners_errors"] == {"winners": 0, "errors": 0}
    assert not any("winners" in e["path"] or e["path"].startswith("/points") for e in rep["missing"])
    check_missing_consistent(rep)


def test_t267_sc7_report_json_deterministic():
    mt, sm = match_sm(0)
    a = report_json(match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM))
    b = report_json(match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM))
    assert a == b and not re.search(r"NaN|Infinity", a)
    json.dumps(json.loads(a), allow_nan=False)


def test_t267_invalid_sides_is_domain_error():
    mt, sm = match_sm(0)
    with pytest.raises(ValueError, match="pareja inválida"):
        match_report(sm, events=mt.events, ball_seen=mt.seen, sides=[(0.0, "T9")])


def test_t267_validator_per_version():
    mt, sm = match_sm(0)
    rep = match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
    bad = copy.deepcopy(rep)
    del bad["points"]
    with pytest.raises(ValueError, match=r"^/points:"):
        validate_report(bad)
    old = copy.deepcopy(rep)
    old["schema_version"] = "1.0"
    with pytest.raises(ValueError, match=r"^/points:"):  # 1.0 no admite `points`
        validate_report(old)
    bad = copy.deepcopy(rep)
    bad["points"]["points"][0]["kind"] = "forzado"
    with pytest.raises(ValueError, match=r"^/points/points/0/kind:"):
        validate_report(bad)
    bad = copy.deepcopy(rep)
    bad["points"]["points"][0]["player"] = None
    validate_report(bad)  # los null de /points/points/ son libres: su semántica es la de T-022/T-267


# --------------------------------------------------------------------------------------------------------------
# SC5 (d) datos que faltan (los informes los reutilizan SC3 y SC4)
# --------------------------------------------------------------------------------------------------------------


@cache
def sc5(case: str):
    """(informe, SmoothedTrack con el que lo ven los módulos, Match o None)."""
    if case in ("i", "ii", "vi"):
        base = rally_sm(2.0, 0)
        sm = {
            "i": with_players(base, blank=("P2",)),
            "ii": with_players(base, drop=("P2",)),
            "vi": with_players(base, blank=PLAYER_IDS),
        }[case]
        return match_report(sm), sm, None
    mt, base = match_sm(0)
    if case == "iii":
        sm = with_players(base, blank=("P2",))
        return match_report(sm, events=mt.events, ball_seen=mt.seen), sm, mt
    if case == "iv":
        return match_report(base, events=mt.events), base, mt
    assert case == "v"
    return match_report(base, events=[], ball_seen=mt.seen), base, mt


SC5_CASES = ("i", "ii", "iii", "iv", "v", "vi")


@pytest.mark.parametrize("case", SC5_CASES)
def test_sc5_missing_data(case):
    rep, sm, mt = sc5(case)
    check_missing_consistent(rep)
    mm = missing_map(rep)
    absent = list(PLAYER_IDS) if case == "vi" else ["P2"] if case != "iv" and case != "v" else []
    for pid in PLAYER_IDS:
        p = rep["players"][pid]
        if pid in absent:
            assert p["presence"]["n_frames"] == 0
            for sec in ("movement", "occupancy", "zone_pct", "shots"):
                assert p[sec] is None and mm[f"/players/{pid}/{sec}"] == "player_absent", (pid, sec)
        else:
            assert p["presence"]["n_frames"] > 0
            assert p["movement"] is not None and p["occupancy"] is not None
    for tid, members in TEAMS.items():
        if any(m in absent for m in members):
            for sec in ("partners", "positioning"):
                assert rep["teams"][tid][sec] is None and mm[f"/teams/{tid}/{sec}"] == "player_absent"
    present = [p for p in PLAYER_IDS if p not in absent]
    if present:
        mv = player_movement(sm)
        for pid in present:
            assert rep["players"][pid]["movement"] == rt(dataclasses.asdict(mv.players[pid]))
    if "T2" not in [t for t, ms in TEAMS.items() if any(m in absent for m in ms)]:
        po = rt(pair_positioning(sm).to_dict())
        pa = rt(partner_stats(sm).to_dict())
        assert rep["teams"]["T2"]["positioning"] == po["teams"]["T2"]
        assert rep["teams"]["T2"]["partners"] == pa["teams"]["T2"]
    if case in ("i", "ii", "vi"):
        for path in ("/ball/shots", "/ball/rallies", "/meta/params/shots", "/meta/params/rallies"):
            assert mm[path] == "no_ball_events"
        for pid in present:
            assert mm[f"/players/{pid}/shots"] == "no_ball_events"
    if case == "iii":
        d = rt(shot_stats(mt.events, sm).to_dict())
        assert rep["ball"]["shots"] == {k: d[k] for k in ("n_hits", "n_unassigned", "shots")}
        assert d["n_unassigned"] > 0
        assert rep["ball"]["rallies"] is not None
    if case == "iv":
        assert rep["ball"]["shots"] is not None
        assert mm["/ball/rallies"] == "no_ball_presence" and mm["/meta/params/rallies"] == "no_ball_presence"
        assert rep["ball"]["rallies"] is None and rep["meta"]["params"]["rallies"] is None
    if case == "v":
        assert rep["ball"]["shots"]["n_hits"] == 0 and rep["ball"]["rallies"]["rallies"] == []
        assert not any(p.startswith(("/ball", "/meta/params/shots", "/meta/params/rallies")) for p in mm)
        assert all(rep["players"][p]["shots"]["n_shots"] == 0 for p in PLAYER_IDS)


# --------------------------------------------------------------------------------------------------------------
# SC3 (b) estructura, determinismo y validador
# --------------------------------------------------------------------------------------------------------------

_JSON_TYPES = (dict, list, str, int, float, bool, type(None))


def assert_pure(x, ptr=""):
    assert type(x) in _JSON_TYPES, (ptr, type(x))
    if isinstance(x, dict):
        for k, v in x.items():
            assert type(k) is str
            assert_pure(v, f"{ptr}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            assert_pure(v, f"{ptr}/{i}")


@cache
def sc3_reports():
    sm = rally_sm(2.0, 0)
    mt, msm = match_sm(0)
    return {
        "sc1": match_report(sm),
        "sc2": match_report(msm, events=mt.events, ball_seen=mt.seen),
        **{f"sc5{c}": sc5(c)[0] for c in SC5_CASES},
    }


@pytest.mark.parametrize("name", ["sc1", "sc2", *[f"sc5{c}" for c in SC5_CASES]])
def test_sc3_structure(name):
    rep = sc3_reports()[name]
    validate_report(rep)
    assert rt(rep) == rep
    validate_report(rt(rep))
    json.dumps(rep, allow_nan=False)
    assert rep["schema_version"] == "1.4" == SCHEMA_VERSION
    assert tuple(rep["players"]) == PLAYER_IDS and tuple(rep["teams"]) == tuple(TEAMS)
    assert_pure(rep)
    text = report_json(rep)
    assert text.endswith("\n") and json.loads(text) == rep
    assert not re.search(r"NaN|Infinity", text)


def test_sc3_deterministic_from_scratch():
    a = report_json(match_report(_rally_sm(2.0, 0)))
    b = report_json(match_report(_rally_sm(2.0, 0)))
    assert a == b
    mt1, sm1 = _match_sm_build(0)
    mt2, sm2 = _match_sm_build(0)
    x = report_json(match_report(sm1, events=mt1.events, ball_seen=mt1.seen))
    y = report_json(match_report(sm2, events=mt2.events, ball_seen=mt2.seen))
    assert x == y
    assert x == report_json(sc3_reports()["sc2"])


def test_sc3_no_clock_or_paths():
    text = report_json(sc3_reports()["sc2"])
    assert not re.search(r"\d{4}-\d{2}-\d{2}|/Users/|/home/|\.jsonl|\.py\b", text)


def test_schema_uses_only_supported_keywords_and_documents_everything():
    check_schema(SCHEMA)
    bad = copy.deepcopy(SCHEMA)
    bad["properties"]["meta"]["pattern"] = "x"
    with pytest.raises(ValueError, match="pattern"):
        check_schema(bad)
    bad = copy.deepcopy(SCHEMA)
    bad["properties"]["meta"]["properties"]["fps"]["description"] = ""
    with pytest.raises(ValueError, match="description"):
        check_schema(bad)
    bad = copy.deepcopy(SCHEMA)
    bad["properties"]["meta"]["additionalProperties"] = True
    with pytest.raises(ValueError, match="additionalProperties"):
        check_schema(bad)


def _set(rep, path, value):
    node = rep
    parts = path.strip("/").split("/")
    for p in parts[:-1]:
        node = node[int(p)] if isinstance(node, list) else node[p]
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def _mut_delete(rep):
    del rep["meta"]["fps"]


def _mut_extra(rep):
    rep["meta"]["extra"] = 1


@pytest.mark.parametrize(
    ("mutate", "pointer"),
    [
        (_mut_delete, "/meta/fps"),
        (_mut_extra, "/meta/extra"),
        (lambda r: _set(r, "/meta/fps", 25), "/meta/fps"),  # int donde va float
        (lambda r: _set(r, "/meta/n_frames", True), "/meta/n_frames"),  # bool donde va int
        (lambda r: _set(r, "/meta/n_frames", 150.0), "/meta/n_frames"),  # float donde va int
        (lambda r: _set(r, "/meta/fps", float("nan")), "/meta/fps"),
        (lambda r: _set(r, "/players/P1/movement/distance_m", float("inf")), "/players/P1/movement/distance_m"),
        (lambda r: _set(r, "/players/P1/occupancy/grid_s/3/4", float("nan")), "/players/P1/occupancy/grid_s/3/4"),
        (lambda r: _set(r, "/players/P1/movement/distance_m", None), "/players/P1/movement/distance_m"),
        (lambda r: _set(r, "/meta/params/movement/window_s", None), "/meta/params/movement/window_s"),
        (lambda r: _set(r, "/players/P1/movement/mean_speed", None), "/players/P1/movement/mean_speed"),  # sin missing
        (lambda r: _set(r, "/schema_version", "2.0"), "/schema_version"),
        (lambda r: _set(r, "/kind", "otro"), "/kind"),
        (lambda r: _set(r, "/players/P1/team", "T9"), "/players/P1/team"),
    ],
)
def test_sc3_validator_rejects_mutations(mutate, pointer):
    rep = copy.deepcopy(sc3_reports()["sc1"])
    mutate(rep)
    with pytest.raises(ValueError, match=rf"^{re.escape(pointer)}:"):
        validate_report(rep)


def test_sc3_validator_missing_rules():
    base = sc3_reports()["sc5i"]
    assert len(base["missing"]) >= 2
    rep = copy.deepcopy(base)
    rep["missing"][0]["reason"] = "inventado"
    with pytest.raises(ValueError, match=r"^/missing/0/reason:"):
        validate_report(rep)
    rep = copy.deepcopy(base)
    rep["missing"].reverse()
    with pytest.raises(ValueError, match=r"^/missing/1:"):
        validate_report(rep)
    rep = copy.deepcopy(base)
    rep["missing"].insert(1, dict(rep["missing"][0]))
    with pytest.raises(ValueError, match=r"^/missing/1:"):
        validate_report(rep)
    rep = copy.deepcopy(base)
    gone = rep["missing"].pop(0)
    with pytest.raises(ValueError, match=rf"^{re.escape(gone['path'])}: null sin entrada"):
        validate_report(rep)
    rep = copy.deepcopy(base)
    rep["missing"][0]["path"] = "/meta/fps"
    rep["missing"].sort(key=lambda e: e["path"])
    with pytest.raises(ValueError):
        validate_report(rep)
    # un `null` dentro de un registro de golpe no necesita entrada (excepción declarada)
    rep = copy.deepcopy(sc3_reports()["sc2"])
    rep["ball"]["shots"]["shots"][0]["speed_ms"] = None
    validate_report(rep)


def test_sc3_validator_missing_entry_pointing_to_non_null():
    rep = copy.deepcopy(sc3_reports()["sc1"])
    known = missing_map(rep)
    paths = sorted({*known, "/meta/fps"})
    rep["missing"] = [{"path": p, "reason": known.get(p, "no_time")} for p in paths]
    with pytest.raises(ValueError, match=rf"^/missing/{paths.index('/meta/fps')}/path:"):
        validate_report(rep)


def test_sc3_docs_name_version_and_reasons():
    text = DOC.read_text(encoding="utf-8")
    assert "SCHEMA_VERSION" in text and SCHEMA_VERSION in text
    for code in REASONS:
        assert f"`{code}`" in text, code


# --------------------------------------------------------------------------------------------------------------
# SC4 (c) Markdown
# --------------------------------------------------------------------------------------------------------------

D = {"dist": 1, "speed": 2, "pct": 1, "sep": 2, "area": 1, "kmh": 1}  # oráculo de decimales (tabla de §6)
PLAYER_HDR = ["Jugador", "Pareja", "Distancia (m)", "Vel. media en el suelo (m/s)", "Vel. máx. en el suelo (m/s)",
              "Red (%)", "Transición (%)", "Fondo (%)"]
TEAM_HDR = ["Pareja", "Jugadores", "Separación media (m)", "Cobertura aprox. (m²)", "Ataque (%)", "Mixto (%)",
            "Defensa (%)", "Transiciones"]
SHOT_HDR = ["Jugador", "Golpes", "Con velocidad", "Vel. horizontal media estimada, media (km/h)",
            "Vel. horizontal media estimada, máx. (km/h)"]


def fmt(v, d=None):
    if v is None:
        return "—"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{d}f}".replace(".", ",")


def sections(md: str) -> dict[str, list[str]]:
    out, cur = {}, None
    for line in md.split("\n"):
        if line.startswith(("## ", "### ")):
            cur = line.split(" ", 1)[1]
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


def table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    first = []  # sólo la primera tabla de la sección (bloque contiguo de líneas `|`)
    for ln in lines:
        if ln.startswith("|"):
            first.append(ln)
        elif first:
            break
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in first]
    for r in rows:  # T-308: la marca va junto a la etiqueta; la comprueban sus tests
        r[:] = [c.removesuffix(" (Poco fiable)") for c in r]
    assert set(rows[1]) == {"---"}
    return rows[0], rows[2:]


def close(cell: str, value, d: int):
    if value is None:
        assert cell == "—"
    else:
        assert abs(float(cell.replace(",", ".")) - value) <= 0.5 * 10 ** (-d) + 1e-12


def check_md(rep):
    md = report_markdown(rep)
    assert md == report_markdown(rep) and md.endswith("\n")
    assert md.startswith("# Informe del partido\n")
    sec = sections(md)
    assert "Esquema 1.4 · " in md
    m = rep["meta"]
    assert f"{m['n_frames']} fotogramas · {fmt(m['duration_s'], 2)} s · {fmt(m['fps'], 2)} fps" in md
    hdr, rows = table(sec["Jugadores, partido entero"])
    assert hdr == PLAYER_HDR and [r[0] for r in rows] == list(PLAYER_IDS)
    assert any("en el suelo" in h for h in hdr)
    for r in rows:
        p = rep["players"][r[0]]
        mv, zp = p["movement"], p["zone_pct"]
        g = lambda d, k: None if d is None else d[k]
        vals = [(g(mv, "distance_m"), D["dist"]), (g(mv, "mean_speed"), D["speed"]), (g(mv, "max_speed"), D["speed"]),
                (g(zp, "net"), D["pct"]), (g(zp, "transition"), D["pct"]), (g(zp, "defense"), D["pct"])]
        assert r[1] == p["team"]
        for cell, (v, d) in zip(r[2:], vals, strict=True):
            assert cell == fmt(v, d)
            close(cell, v, d)
    ptxt = "\n".join(sec["Jugadores, partido entero"])
    assert "en el suelo" in ptxt and "puerta de parada" in ptxt
    assert "en el suelo" in "\n".join(sec["Jugadores"])
    hdr, rows = table(sec["Parejas, partido entero"])
    assert hdr == TEAM_HDR and [r[0] for r in rows] == list(TEAMS)
    for r in rows:
        t = rep["teams"][r[0]]
        pa, po = t["partners"], t["positioning"]
        assert r[1] == ", ".join(t["players"])
        vals = [
            (None if pa is None else pa["separation"]["mean_m"], D["sep"]),
            (None if pa is None else pa["area_m2"], D["area"]),
            *[(None if po is None else po["pct"][s], D["pct"]) for s in ("attack", "mixed", "defense")],
        ]
        for cell, (v, d) in zip(r[2:7], vals, strict=True):
            assert cell == fmt(v, d)
            close(cell, v, d)
        assert r[7] == ("—" if po is None else str(len(po["transitions"])))
    ptxt = "\n".join(sec["Parejas, partido entero"])
    assert "aproximada" in ptxt and "sobrestima" in ptxt
    assert "aproximada" in "\n".join(sec["Parejas"])
    ball = rep["ball"]
    if ball["shots"] is None:
        assert BALL_NONE in md
        assert "Rallies" not in sec and "| Golpes |" not in md
        assert not any(ln.startswith("| Jugador | Golpes") for ln in md.split("\n"))
        return md
    hdr, rows = table(sec["Golpes"])
    assert hdr == SHOT_HDR and [r[0] for r in rows] == list(PLAYER_IDS)
    assert all("horizontal media estimada" in h for h in hdr[3:])
    for r in rows:
        s = rep["players"][r[0]]["shots"]
        assert r[1] == ("Sin dato" if s is None else str(s["n_shots"]))
        assert r[2] == ("Sin dato" if s is None else str(s["n_with_speed"]))
        for cell, k in zip(r[3:], ("mean_speed_kmh", "max_speed_kmh"), strict=True):
            v = None if s is None else s[k]
            assert cell == ("Sin dato" if v is None else fmt(v, D["kmh"]))  # vista principal
            if v is not None:
                close(cell, v, D["kmh"])
    assert f"Golpes sin asignar: {ball['shots']['n_unassigned']} de {ball['shots']['n_hits']}." in md
    if ball["rallies"] is None:
        assert "No disponibles" in "\n".join(sec["Rallies"]) and "| Rallies |" not in md
    else:
        hdr, rows = table(sec["Rallies"])
        assert hdr == ["Rallies"] and rows == [[str(len(ball["rallies"]["rallies"]))]]
    return md


@pytest.mark.parametrize("name", ["sc1", "sc2", *[f"sc5{c}" for c in SC5_CASES]])
def test_sc4_markdown_matches_json(name):
    md = check_md(sc3_reports()[name])
    if name in ("sc5i", "sc5ii", "sc5vi"):
        assert BALL_NONE in md.split("\n")
    if name == "sc5i":
        row = next(ln for ln in md.split("\n") if ln.startswith("| P2 (Poco fiable) | T1 |"))
        assert row == "| P2 (Poco fiable) | T1 | — | — | — | — | — | — |"
    if name == "sc5vi":
        rows = [ln for ln in md.split("\n") if re.match(r"\| (P[1-4]|T[12])( \(Poco fiable\))? \|", ln)]
        assert rows and all("—" in ln or "Sin dato" in ln or "No fiable" in ln for ln in rows)
    if name == "sc5iv":
        assert "No disponibles: no se sabe en qué momentos se ve la pelota." in md


# --------------------------------------------------------------------------------------------------------------
# SC6 dominio
# --------------------------------------------------------------------------------------------------------------


def test_sc6_domain_errors():
    mt, sm = match_sm(0)
    one = SmoothedTrack(times=np.array([0.0]), frames=np.array([0]), positions={}, interpolated={}, segments={},
                        noise_px={})
    with pytest.raises(ValueError, match="2 fotogramas"):
        match_report(one)
    bad = with_players(sm)
    bad.positions["P5"] = bad.positions["P1"].copy()
    with pytest.raises(ValueError, match="P5"):
        match_report(bad)
    with pytest.raises(ValueError, match="requiere events"):
        match_report(sm, ball_seen=mt.seen)
    with pytest.raises(ValueError, match="ball_seen"):
        match_report(sm, events=mt.events, ball_seen=mt.seen[:-1])
    with pytest.raises(ValueError, match="ball_seen"):
        match_report(sm, events=mt.events, ball_seen=mt.seen.astype(float))
    with pytest.raises(ValueError, match="ball_seen"):
        match_report(sm, events=mt.events, ball_seen=mt.seen.reshape(-1, 1))
    with pytest.raises(ValueError, match="ordenados"):
        match_report(sm, events=list(reversed(mt.events)))


def test_sc6_nan_inside_segment_propagates():
    sm = with_players(rally_sm(0.0, 0))
    k0, k1 = sm.segments["P1"][0]
    sm.positions["P1"][(k0 + k1) // 2] = np.nan
    with pytest.raises(ValueError, match="no finit"):
        match_report(sm)


def test_sc6_none_without_reason_is_error(monkeypatch):
    sm = rally_sm(0.0, 0)
    orig = PairStats.to_dict

    def broken(self):
        d = orig(self)
        d["area_m2"] = None
        return d

    monkeypatch.setattr(PairStats, "to_dict", broken)
    with pytest.raises(ValueError, match="null sin motivo"):
        match_report(sm)


def test_sc6_nan_from_a_module_is_error(monkeypatch):
    sm = rally_sm(0.0, 0)
    orig = PairStats.to_dict

    def broken(self):
        d = orig(self)
        d["area_m2"] = float("nan")
        return d

    monkeypatch.setattr(PairStats, "to_dict", broken)
    with pytest.raises(ValueError, match="no finito"):
        match_report(sm)
