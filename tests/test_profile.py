"""Perfil acumulado por jugador (T-265): SC1-SC6 sobre tres partidos del simulador (`padel.sim`)."""

from __future__ import annotations

import json
import math
from functools import cache

import pytest
from rally_scenarios import N_RALLIES
from report_scenarios import match_sm, to_v11, with_players

from padel.analytics.profile import (
    METRICS,
    MatchInput,
    load_manifest,
    player_profiles,
    profile_json,
)
from padel.analytics.profile_md import DECIMALS, profile_markdown
from padel.analytics.report import match_report, report_json
from padel.cli import main
from padel.types import PLAYER_IDS

NAMES = {"P1": "Ana", "P2": "Bea", "P3": "Carla", "P4": "Dani"}


@cache
def report_bytes(m: int, variant: str = "full") -> bytes:
    mt, sm = match_sm(m)
    if variant == "full":
        rep = match_report(sm, events=mt.events, ball_seen=mt.seen)
    elif variant == "blank_p2":
        rep = match_report(with_players(sm, blank=("P2",)), events=mt.events, ball_seen=mt.seen)
    elif variant == "no_seen":
        rep = match_report(sm, events=mt.events)
    elif variant == "no_events":
        rep = match_report(sm)
    else:
        raise KeyError(variant)
    return report_json(rep).encode()


def doc(m: int, variant: str = "full") -> dict:
    return json.loads(report_bytes(m, variant))


def hits(m: int, pid: str) -> int:
    mt, _ = match_sm(m)
    return sum(1 for e in mt.events if e.kind == "hit" and e.player == pid)


def inputs(mapping=None, variants=("full", "full", "full")) -> list[MatchInput]:
    mapping = mapping or [NAMES] * 3
    return [MatchInput(f"m{i}", report_bytes(i, v), mapping[i]) for i, v in enumerate(variants)]


ROTATED = [
    NAMES,
    {"P1": "Eva", "P2": "Dani", "P3": "Ana", "P4": "Carla"},
    {"P1": "Dani", "P2": "Ana", "P3": "Bea", "P4": "Eva"},
]


# SC1 (a): totales y medias exactos con verdad conocida
def test_sc1_totals_and_means_exact():
    prof = player_profiles(inputs())
    assert set(prof["players"]) == set(NAMES.values())
    for pid, name in NAMES.items():
        p = prof["players"][name]
        assert p["n_matches"] == 3
        shots = sum(hits(m, pid) for m in range(3))
        assert shots > 0
        assert p["metrics"]["n_shots"]["total"] == shots
        assert p["metrics"]["n_shots"]["mean_per_match"] == shots / 3
        assert p["metrics"]["points_played"]["total"] == 3 * N_RALLIES
        assert p["metrics"]["points_played"]["mean_per_match"] == N_RALLIES
        for key, path in (("distance_m", ("movement", "distance_m")), ("time_s", ("movement", "time_s")),
                          ("mean_speed", ("movement", "mean_speed")), ("max_speed", ("movement", "max_speed")),
                          ("zone_pct_net", ("zone_pct", "net")), ("zone_pct_defense", ("zone_pct", "defense")),
                          ("zone_pct_transition", ("zone_pct", "transition"))):
            vals = [doc(m)["players"][pid][path[0]][path[1]] for m in range(3)]
            mt = p["metrics"][key]
            assert mt["n_matches_with"] == 3
            assert [b["value"] for b in mt["by_match"]] == vals
            assert all(b["reason"] is None for b in mt["by_match"])
            assert mt["mean_per_match"] == math.fsum(vals) / 3
            if key in ("distance_m", "time_s"):
                assert mt["total"] == math.fsum(vals)
            else:
                assert "total" not in mt


def test_sc1b_binary_exact_values():
    out = []
    for i, v in enumerate((100.5, 201.25, 300.125)):
        d = doc(0)
        d["players"]["P1"]["movement"]["distance_m"] = v
        out.append(MatchInput(f"m{i}", json.dumps(d).encode(), NAMES))
    m = player_profiles(out)["players"]["Ana"]["metrics"]["distance_m"]
    assert m["total"] == 601.875
    assert m["mean_per_match"] == 200.625


# SC2 (b): cambio de P-id y de pareja
def test_sc2_rotating_ids_and_partners():
    prof = player_profiles(inputs(ROTATED))
    ana = prof["players"]["Ana"]
    assert ana["n_matches"] == 3
    assert ana["matches"] == [
        {"match": "m0", "pid": "P1", "team": "T1", "partner": "Bea"},
        {"match": "m1", "pid": "P3", "team": "T2", "partner": "Carla"},
        {"match": "m2", "pid": "P2", "team": "T1", "partner": "Dani"},
    ]
    assert ana["metrics"]["n_shots"]["total"] == hits(0, "P1") + hits(1, "P3") + hits(2, "P2")
    dist = [doc(0)["players"]["P1"]["movement"]["distance_m"], doc(1)["players"]["P3"]["movement"]["distance_m"],
            doc(2)["players"]["P2"]["movement"]["distance_m"]]
    assert ana["metrics"]["distance_m"]["total"] == math.fsum(dist)
    for name, n in (("Bea", 2), ("Eva", 2)):
        assert prof["players"][name]["n_matches"] == n
    assert [b["match"] for b in prof["players"]["Bea"]["metrics"]["distance_m"]["by_match"]] == ["m0", "m2"]
    assert [b["match"] for b in prof["players"]["Eva"]["metrics"]["n_shots"]["by_match"]] == ["m1", "m2"]
    assert {x["partner"] for x in prof["players"]["Dani"]["matches"]} == {"Carla", "Eva", "Ana"}
    assert [x["pid"] for x in prof["players"]["Dani"]["matches"]] == ["P4", "P2", "P1"]


# SC3 (c): null no cuenta en la media y se informa cuántos partidos tienen dato
def test_sc3_nulls_not_counted():
    prof = player_profiles(inputs(variants=("full", "blank_p2", "no_seen")))
    bea = prof["players"]["Bea"]["metrics"]["distance_m"]
    assert bea["by_match"][1] == {"match": "m1", "value": None, "reason": "player_absent"}
    assert bea["n_matches_with"] == 2
    v0, v2 = doc(0)["players"]["P2"]["movement"]["distance_m"], doc(2, "no_seen")["players"]["P2"]["movement"]["distance_m"]
    assert bea["mean_per_match"] == math.fsum([v0, v2]) / 2
    assert bea["total"] == math.fsum([v0, v2])
    for name in NAMES.values():
        pts = prof["players"][name]["metrics"]["points_played"]
        assert pts["by_match"][2] == {"match": "m2", "value": None, "reason": "no_ball_presence"}
        assert pts["n_matches_with"] == 2
        assert pts["total"] == 2 * N_RALLIES
    shots = prof["players"]["Bea"]["metrics"]["n_shots"]
    assert shots["by_match"][1]["reason"] == "player_absent"
    assert shots["n_matches_with"] == 2


def test_sc3_no_data_at_all_is_null_never_zero():
    prof = player_profiles(inputs(variants=("no_events",) * 3))
    for name in NAMES.values():
        s = prof["players"][name]["metrics"]["n_shots"]
        assert s["total"] is None and s["mean_per_match"] is None and s["n_matches_with"] == 0
        assert [b["value"] for b in s["by_match"]] == [None] * 3
        assert all(b["reason"] == "no_ball_events" for b in s["by_match"])
        pts = prof["players"][name]["metrics"]["points_played"]
        assert pts["total"] is None and pts["n_matches_with"] == 0
        assert all(b["reason"] == "no_ball_events" for b in pts["by_match"])


# SC4 (d): entradas erróneas -> ValueError claro
def _expect(match_inputs, *fragments):
    with pytest.raises(ValueError) as ei:
        player_profiles(match_inputs)
    for f in fragments:
        assert f in str(ei.value), str(ei.value)


def test_sc4_missing_id():
    mp = [NAMES, NAMES, {k: v for k, v in NAMES.items() if k != "P4"}]
    _expect(inputs(mp), "m2", "P4")


def test_sc4_extra_id():
    _expect(inputs([NAMES, {**NAMES, "P5": "Eva"}, NAMES]), "m1", "P5")


def test_sc4_repeated_name():
    _expect(inputs([NAMES, NAMES, {**NAMES, "P4": "Ana"}]), "m2", "Ana")


@pytest.mark.parametrize("bad", ["", " Ana", "Ana ", None, 3, "Ana|B", "Ana\n## Falsa", "A\tna", "A\rna"])
def test_sc4_bad_names(bad):
    _expect(inputs([{**NAMES, "P1": bad}, NAMES, NAMES]), "m0", "P1")


@pytest.mark.parametrize("bad", ["m|0", "m\n# x", "m\t0"])
def test_sc4_bad_labels(bad):
    ms = inputs()
    ms[0] = type(ms[0])(**{**ms[0].__dict__, "label": bad})
    _expect(ms, "etiqueta")


def test_md_singular_one_match():
    prof = player_profiles(inputs()[:1])
    assert "1 partido: m0" in profile_markdown(prof)


def test_sc4_empty_list():
    _expect([], "partidos")


def test_sc4_repeated_label():
    ms = inputs()
    _expect([ms[0], MatchInput("m0", ms[1].report_bytes, NAMES)], "m0")


def test_sc4_empty_label():
    _expect([MatchInput("", report_bytes(0), NAMES)], "etiqueta")


def test_sc4_same_report_twice():
    _expect([MatchInput("a", report_bytes(0), NAMES), MatchInput("b", report_bytes(0), NAMES)], "'a'", "'b'")


def test_sc4_wrong_schema_version():
    d = doc(0)
    d["schema_version"] = "2.0"
    _expect([MatchInput("m0", json.dumps(d).encode(), NAMES)], "m0", "2.0")


def as_report_1_0(d: dict) -> dict:
    """El informe de hoy sin lo que añadió 1.1 (T-267): `points`, `winners_errors`, `meta.params.points`, `no_sides`."""
    d = to_v11(json.loads(json.dumps(d)))  # fuera lo de 1.2 (T-305)
    d["schema_version"] = "1.0"
    del d["points"], d["meta"]["params"]["points"]
    for sec in ("players", "teams"):
        for v in d[sec].values():
            del v["winners_errors"]
    d["missing"] = [e for e in d["missing"] if e["reason"] != "no_sides"]
    return d


def test_sc5_t267_report_1_0_still_enters_the_profile():
    old = as_report_1_0(doc(0))
    assert old["schema_version"] == "1.0" and "points" not in old
    ms = [MatchInput("m0", json.dumps(old).encode(), NAMES)]
    new = [MatchInput("m0", report_bytes(0), NAMES)]
    a, b = player_profiles(ms), player_profiles(new)
    assert a["matches"][0]["report_schema_version"] == "1.0" and b["matches"][0]["report_schema_version"] == "1.3"
    assert {k: v for k, v in a.items() if k != "matches"} == {k: v for k, v in b.items() if k != "matches"}


def test_sc5_t267_report_1_1_without_points_is_invalid():
    d = as_report_1_0(doc(0))
    d["schema_version"] = "1.1"
    _expect([MatchInput("m0", json.dumps(d).encode(), NAMES)], "m0", "/points")


def test_sc4_broken_json():
    _expect([MatchInput("m0", b'{"kind": ', NAMES)], "m0")


def test_sc4_nan_token():
    text = report_bytes(0).decode().replace('"distance_m": ', '"distance_m": NaN, "x": ', 1).encode()
    _expect([MatchInput("m0", text, NAMES)], "m0", "NaN")


def test_sc4_not_a_report():
    _expect([MatchInput("m0", b'{"a": 1}', NAMES)], "m0")


def test_profile_json_deterministic_and_no_paths():
    prof = player_profiles(inputs(variants=("full", "blank_p2", "no_seen")))
    a = profile_json(prof)
    assert a == profile_json(player_profiles(inputs(variants=("full", "blank_p2", "no_seen"))))
    perm = [dict(reversed(list(x.items()))) for x in ([NAMES] * 3)]
    assert profile_json(player_profiles(inputs(perm, ("full", "blank_p2", "no_seen")))) == a
    assert a.endswith("}\n") and "NaN" not in a
    assert set(PLAYER_IDS) <= set(json.loads(a)["matches"][0]["players"])


# SC5: Markdown = JSON del perfil formateado con DECIMALS
def _tables(md: str, name: str) -> tuple[list[list[str]], list[list[str]]]:
    section = md.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0]
    summary, evolution = section.split("### Evolución partido a partido")
    def rows(text):
        return [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("|")][2:]
    return rows(summary), rows(evolution)


def _cell(v, key):
    if v is None:
        return "—"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{DECIMALS[key if key in DECIMALS else 'mean_integer']}f}".replace(".", ",")


def test_sc5_markdown_cells_match_json():
    prof = player_profiles(inputs(variants=("full", "blank_p2", "no_seen")))
    md = profile_markdown(prof)
    assert md == profile_markdown(prof)
    assert "# Perfil de jugadores" in md and "3 partidos: m0, m1, m2" in md
    assert "en el suelo" in md and "Puntos jugados (rallies segmentados)" in md
    assert "no ponderadas por tiempo" in md
    for name, p in prof["players"].items():
        summary, evolution = _tables(md, name)
        assert f"Partidos: {p['n_matches']}" in md
        assert len(summary) == len(METRICS) and len(evolution) == p["n_matches"]
        for row, (key, spec) in zip(summary, prof["metrics"].items(), strict=True):
            m = p["metrics"][key]
            total = "no aplica" if spec["aggregate"] == "mean" else _cell(m["total"], key)
            assert row[1:] == [total, _cell(m["mean_per_match"], key), f"{m['n_matches_with']} de {p['n_matches']}"]
        for i, row in enumerate(evolution):
            ent = p["matches"][i]
            assert row[:4] == [ent["match"], ent["pid"], ent["team"], ent["partner"]]
            for cell, key in zip(row[4:], prof["metrics"], strict=True):
                v = p["metrics"][key]["by_match"][i]["value"]
                assert cell == _cell(v, key)
                assert (cell == "—") == (v is None)
    bea = _tables(md, "Bea")[1]
    assert bea[1][4] == "—"  # distancia de Bea ausente en m1


def _write_manifest(tmp_path, mapping):
    (tmp_path / "reports").mkdir()
    entries = []
    for i in range(3):
        (tmp_path / "reports" / f"m{i}.json").write_bytes(report_bytes(i))
        entries.append({"label": f"m{i}", "report": f"reports/m{i}.json", "players": mapping[i]})
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"matches": entries}), encoding="utf-8")
    return man


# SC6: CLI
def test_sc6_cli_writes_json_and_md(tmp_path, capsys):
    man = _write_manifest(tmp_path, ROTATED)
    out_j, out_m = tmp_path / "perfil.json", tmp_path / "perfil.md"
    assert main(["profile", str(man), "--json", str(out_j), "--md", str(out_m)]) == 0
    prof = player_profiles(inputs(ROTATED))
    assert out_j.read_text(encoding="utf-8") == profile_json(prof)
    assert out_m.read_text(encoding="utf-8") == profile_markdown(prof)
    assert str(tmp_path) not in out_j.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))


def test_sc6_cli_error_leaves_no_files(tmp_path, capsys):
    bad = [NAMES, NAMES, {k: v for k, v in NAMES.items() if k != "P4"}]
    man = _write_manifest(tmp_path, bad)
    out_j, out_m = tmp_path / "perfil.json", tmp_path / "perfil.md"
    assert main(["profile", str(man), "--json", str(out_j), "--md", str(out_m)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and "P4" in err and "m2" in err
    assert not out_j.exists() and not out_m.exists() and not list(tmp_path.glob("*.tmp"))


def test_sc6_cli_same_path_rejected(tmp_path, capsys):
    man = _write_manifest(tmp_path, ROTATED)
    out = tmp_path / "x"
    assert main(["profile", str(man), "--json", str(out), "--md", str(out)]) == 2
    assert "distintas" in capsys.readouterr().err
    assert not out.exists() and not list(tmp_path.glob("*.tmp"))


def test_sc6_cli_second_replace_failure_removes_json(tmp_path, capsys):
    man = _write_manifest(tmp_path, ROTATED)
    out_j = tmp_path / "perfil.json"
    out_m = tmp_path / "dir_md"
    out_m.mkdir()  # os.replace(fichero, directorio) falla
    assert main(["profile", str(man), "--json", str(out_j), "--md", str(out_m)]) == 2
    assert "error:" in capsys.readouterr().err
    assert not out_j.exists() and not list(tmp_path.glob("*.tmp"))


def test_sc6_cli_missing_report_file(tmp_path, capsys):
    man = _write_manifest(tmp_path, [NAMES] * 3)
    (tmp_path / "reports" / "m1.json").unlink()
    out_j = tmp_path / "perfil.json"
    assert main(["profile", str(man), "--json", str(out_j), "--md", str(tmp_path / "p.md")]) == 2
    assert "error:" in capsys.readouterr().err and not out_j.exists()


@pytest.mark.parametrize("content", [
    {"matches": [], "extra": 1},
    {"matches": [{"label": "m0", "report": "x.json"}]},
    {"matches": [{"label": "m0", "report": "x.json", "players": NAMES, "extra": 1}]},
    {"other": []},
])
def test_manifest_unknown_or_missing_keys(tmp_path, content):
    man = tmp_path / "m.json"
    man.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="manifiesto"):
        load_manifest(man)


def test_sc5_single_player_and_unknown():
    prof = player_profiles(inputs())
    md = profile_markdown(prof, player="Bea")
    assert "## Bea" in md and "## Ana" not in md and "## Carla" not in md and "# Perfil de jugadores" in md
    with pytest.raises(ValueError, match="Zoe"):
        profile_markdown(prof, player="Zoe")
