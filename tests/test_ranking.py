"""Clasificación semanal (T-281): SC1-SC8 de docs/designs/T-281.md sobre partidos del simulador (`padel.sim`).

La verdad se calcula aquí con `Fraction` a partir de los JSON y de la tabla de semanas escrita a mano. Todos los
nombres son inventados."""

from __future__ import annotations

import json
from fractions import Fraction
from functools import cache

import pytest
from rally_scenarios import SIDES_SIM
from report_scenarios import match_sm, to_v10, with_players

from padel.analytics.profile import MatchInput
from padel.analytics.ranking import RankedMatch, ranking_json, weekly_ranking
from padel.analytics.ranking_md import ranking_markdown
from padel.analytics.report import match_report, report_json
from padel.cli import main
from padel.types import PLAYER_IDS

TABLES = ("distance_total", "distance_rate", "winners_total", "winners_rate")

# Base S: (etiqueta, inicio, nombres P1-P4, semana escrita a mano)
S = (
    ("m0", "2026-06-01T19:00+02:00", ("Ana", "Bea", "Carla", "Dani"), "2026-W23"),
    ("m1", "2026-06-03T19:00+02:00", ("Eva", "Dani", "Ana", "Fran"), "2026-W23"),
    ("m2", "2026-06-07T23:59+02:00", ("Bea", "Gema", "Hugo", "Ana"), "2026-W23"),
    ("m3", "2026-06-08T00:00+02:00", ("Hugo", "Carla", "Dani", "Eva"), "2026-W24"),
    ("m4", "2026-06-10T18:00Z", ("Fran", "Eva", "Gema", "Carla"), "2026-W24"),
)
NAMES = dict(zip(PLAYER_IDS, ("Ana", "Bea", "Carla", "Dani"), strict=True))


@cache
def report_bytes(m: int, variant: str = "full") -> bytes:
    mt, sm = match_sm(m)
    events = mt.events
    if variant == "blank_p2":
        sm = with_players(sm, blank=("P2",))
    elif variant == "no_events":
        events = None
    elif variant == "zero_points":
        events = []
    elif variant != "full":
        raise KeyError(variant)
    return report_json(match_report(sm, events=events, ball_seen=None if events is None else mt.seen,
                                    sides=SIDES_SIM)).encode()


def doc(m: int = 0, variant: str = "full") -> dict:
    return json.loads(report_bytes(m, variant))


def ranked(label: str, start, data: bytes, names=NAMES) -> RankedMatch:
    return RankedMatch(MatchInput(label, data, names), start)


def copy_bytes(k: int, d: dict | None = None) -> bytes:
    """El mismo contenido con otra sangría: otro SHA-256 sin volver a construir un informe."""
    return json.dumps(doc() if d is None else d, indent=k).encode()


def base_s() -> list[RankedMatch]:
    return [ranked(label, start, report_bytes(i), dict(zip(PLAYER_IDS, names, strict=True)))
            for i, (label, start, names, _) in enumerate(S)]


@cache
def ranking_s() -> dict:
    return weekly_ranking(base_s())


def week(ranking: dict, name: str) -> dict:
    return next(w for w in ranking["weeks"] if w["week"] == name)


def row(table: dict, player: str) -> dict:
    return next(r for r in table["rows"] if r["player"] == player)


def who(entries) -> list[str]:
    return [e["player"] for e in entries]


# --------------------------------------------------------------------------------------------------------------
# SC1 (a): las ocho tablas frente a una verdad independiente
# --------------------------------------------------------------------------------------------------------------


def _datum(report: dict, pid: str, table: str):
    """(numerador, denominador) del partido como fracciones, o None si no hay dato."""
    p = report["players"][pid]
    if table.startswith("distance"):
        mv = p["movement"]
        if mv is None:
            return None
        num, den = Fraction(mv["distance_m"]), Fraction(mv["time_s"])
    else:
        we = p["winners_errors"]
        if we is None:
            return None
        num, den = Fraction(we["winners"]), Fraction(report["points"]["n_points"])
    if table.endswith("total"):
        return num, Fraction(1)
    return (num, den) if den > 0 else None


def _truth(week_name: str, table: str):
    played: dict[str, list] = {}
    for i, (_, _, names, w) in enumerate(S):
        if w == week_name:
            for pid, name in zip(PLAYER_IDS, names, strict=True):
                played.setdefault(name, []).append(_datum(doc(i), pid, table))
    values, below, no_data = {}, {}, {}
    scale = {"distance_total": 1, "distance_rate": 3600, "winners_total": 1, "winners_rate": 100}[table]
    for name, data in played.items():
        got = [d for d in data if d is not None]
        if not got:
            no_data[name] = len(data)
        elif table.endswith("rate") and len(got) < 2:
            below[name] = (len(data), len(got))
        else:
            num = sum(n for n, _ in got)
            den = sum(d for _, d in got) if table.endswith("rate") else 1
            values[name] = (scale * num / den, len(data), len(got))
    order = sorted(values, key=lambda n: (-values[n][0], n))
    rows = [(1 + sum(values[o][0] > values[n][0] for o in values), n, *values[n]) for n in order]
    return rows, below, no_data


def test_sc1_the_eight_tables_match_independent_truth():
    rk = ranking_s()
    assert [w["week"] for w in rk["weeks"]] == ["2026-W23", "2026-W24"]
    checked = 0
    for week_name in ("2026-W23", "2026-W24"):
        for table in TABLES:
            rows, below, no_data = _truth(week_name, table)
            got = week(rk, week_name)["tables"][table]
            assert [(r["rank"], r["player"], r["n_matches"], r["n_matches_with"]) for r in got["rows"]] == [
                (rank, name, n, k) for rank, name, _, n, k in rows]
            for r, (_, _, value, _, _) in zip(got["rows"], rows, strict=True):
                if table == "winners_total":
                    assert type(r["value"]) is int and r["value"] == value
                else:
                    assert r["value"] == pytest.approx(float(value), rel=1e-9, abs=0)
            assert got["below_min"] == [{"player": n, "n_matches": below[n][0], "n_matches_with": below[n][1]}
                                        for n in sorted(below)]
            assert got["no_data"] == [{"player": n, "n_matches": no_data[n]} for n in sorted(no_data)]
            checked += 1
    assert checked == 8
    assert rk["players"] == [{"player": n, "n_matches": sum(n in s[2] for s in S)}
                             for n in sorted({n for s in S for n in s[2]})]
    assert len(rk["players"]) == 8
    assert rk["kind"] == "padel.weekly_ranking" and rk["schema_version"] == "1.0"
    assert rk["params"] == {"timezone": "Europe/Madrid", "min_matches": 2}
    assert set(rk["tables"]) == set(TABLES)
    assert [t for t in TABLES if rk["tables"][t]["uses_min_matches"]] == ["distance_rate", "winners_rate"]


# --------------------------------------------------------------------------------------------------------------
# SC2 (b): semana
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("start, tz, name, first, last", [
    ("2026-06-07T23:59+02:00", None, "2026-W23", "2026-06-01", "2026-06-07"),
    ("2026-06-08T00:00+02:00", None, "2026-W24", "2026-06-08", "2026-06-14"),
    ("2026-06-07T22:30Z", None, "2026-W24", "2026-06-08", "2026-06-14"),
    ("2026-06-07T22:30Z", "UTC", "2026-W23", "2026-06-01", "2026-06-07"),
    ("2026-03-29T21:30Z", None, "2026-W13", "2026-03-23", "2026-03-29"),
    ("2026-03-29T22:30Z", None, "2026-W14", "2026-03-30", "2026-04-05"),
    ("2026-10-25T22:30Z", None, "2026-W43", "2026-10-19", "2026-10-25"),
    ("2026-10-25T23:30Z", None, "2026-W44", "2026-10-26", "2026-11-01"),
    ("2026-12-31T20:00+01:00", None, "2026-W53", "2026-12-28", "2027-01-03"),
    ("2027-01-03T20:00+01:00", None, "2026-W53", "2026-12-28", "2027-01-03"),
    ("2027-01-04T00:00+01:00", None, "2027-W01", "2027-01-04", "2027-01-10"),
])  # fmt: skip
def test_sc2_week_of_the_start(start, tz, name, first, last):
    kwargs = {} if tz is None else {"tz": tz}
    rk = weekly_ranking([ranked("m0", start, report_bytes(0))], **kwargs)
    assert [(w["week"], w["first_day"], w["last_day"]) for w in rk["weeks"]] == [(name, first, last)]


def test_sc2_match_that_ends_next_week_counts_in_the_first():
    d = doc()
    d["meta"]["duration_s"] = 5400.0
    rk = weekly_ranking([ranked("m0", "2026-06-07T23:30+02:00", copy_bytes(1, d))])
    assert [w["week"] for w in rk["weeks"]] == ["2026-W23"]


def test_sc2_weeks_in_order_and_matches_by_instant():
    ms = [ranked("z", "2027-01-04T10:00+01:00", copy_bytes(1)),
          ranked("b", "2026-06-02T10:00+02:00", copy_bytes(2)),
          ranked("a", "2026-06-02T08:00Z", copy_bytes(3)),
          ranked("c", "2026-06-02T09:00+02:00", copy_bytes(4))]
    rk = weekly_ranking(ms)
    assert [w["week"] for w in rk["weeks"]] == ["2026-W23", "2027-W01"]
    first = rk["weeks"][0]["matches"]
    assert [m["label"] for m in first] == ["c", "a", "b"]
    assert [m["start"] for m in first] == ["2026-06-02T09:00:00+02:00", "2026-06-02T10:00:00+02:00",
                                           "2026-06-02T10:00:00+02:00"]
    assert first[0]["players"] == NAMES and first[0]["report_schema_version"] == "1.4"
    assert len(first[0]["report_sha256"]) == 64


def test_sc2_matches_by_instant_in_the_repeated_hour():
    # 2026-10-25 en Madrid: `a` es 02:30+02:00 y `b`, 40 minutos después, 02:10+01:00
    ms = [ranked("b", "2026-10-25T01:10Z", copy_bytes(1)), ranked("a", "2026-10-25T00:30Z", copy_bytes(2))]
    matches = weekly_ranking(ms)["weeks"][0]["matches"]
    assert [(m["label"], m["start"]) for m in matches] == [("a", "2026-10-25T02:30:00+02:00"),
                                                          ("b", "2026-10-25T02:10:00+01:00")]


# --------------------------------------------------------------------------------------------------------------
# SC3 y SC4 (c)
# --------------------------------------------------------------------------------------------------------------


def test_sc3_tie_at_the_top_skips_a_rank():
    rows = week(ranking_s(), "2026-W24")["tables"]["winners_total"]["rows"]
    podium = [(r["rank"], r["player"], r["value"]) for r in rows[:3]]
    assert podium == [(1, "Carla", 3), (1, "Eva", 3), (3, "Gema", 2)]


def test_sc4_total_leader_is_not_the_rate_leader():
    tables = week(ranking_s(), "2026-W23")["tables"]
    assert tables["distance_total"]["rows"][0]["player"] == "Ana"
    assert tables["distance_rate"]["rows"][0]["player"] == "Bea"
    below = tables["distance_rate"]["below_min"]
    assert who(below) == ["Carla", "Eva", "Fran", "Gema", "Hugo"]
    assert all(set(e) == {"player", "n_matches", "n_matches_with"} for e in below)


def test_min_matches_is_configurable():
    ms = [ranked("m0", "2026-06-01T10:00Z", report_bytes(0))]
    rk = weekly_ranking(ms, min_matches=1)
    assert rk["params"]["min_matches"] == 1
    table = rk["weeks"][0]["tables"]["distance_rate"]
    assert len(table["rows"]) == 4 and table["below_min"] == []
    table = weekly_ranking(ms)["weeks"][0]["tables"]["distance_rate"]
    assert table["rows"] == [] and len(table["below_min"]) == 4


# --------------------------------------------------------------------------------------------------------------
# SC5 y SC6 (c): null
# --------------------------------------------------------------------------------------------------------------


def _ana_week(third: bytes | None) -> dict:
    ms = [ranked("a", "2026-06-01T10:00Z", report_bytes(0)), ranked("b", "2026-06-02T10:00Z", report_bytes(1))]
    if third is not None:
        ms.append(ranked("c", "2026-06-03T10:00Z", third))
    return weekly_ranking(ms)["weeks"][0]["tables"]


@pytest.mark.parametrize("third", ["no_events", "v10"])
def test_sc5_match_without_winners_does_not_change_the_rate(third):
    data = report_bytes(2, "no_events") if third == "no_events" else report_json(to_v10(doc(2))).encode()
    two, three = _ana_week(None), _ana_week(data)
    a, b = row(two["winners_rate"], "Ana"), row(three["winners_rate"], "Ana")
    assert a["value"].hex() == b["value"].hex()
    assert (a["n_matches"], b["n_matches"]) == (2, 3)
    assert (a["n_matches_with"], b["n_matches_with"]) == (2, 2)
    assert row(three["winners_total"], "Ana")["value"] == row(two["winners_total"], "Ana")["value"]
    dist = row(three["distance_total"], "Ana")
    assert dist["n_matches_with"] == 3 and dist["value"] > row(two["distance_total"], "Ana")["value"]


def test_sc6_absent_player_is_no_data_never_zero():
    # P2 (Bea) no se ve en el único partido que juega
    tables = weekly_ranking([ranked("m0", "2026-06-01T10:00Z", report_bytes(0, "blank_p2"))])["weeks"][0]["tables"]
    for name in TABLES:
        assert {"player": "Bea", "n_matches": 1} in tables[name]["no_data"]
        assert "Bea" not in who(tables[name]["rows"]) + who(tables[name]["below_min"])


def test_sc6_zero_points_counts_in_the_total_and_not_in_the_rate():
    ms = [ranked("m0", "2026-06-01T10:00Z", report_bytes(0, "zero_points"))]
    tables = weekly_ranking(ms, min_matches=1)["weeks"][0]["tables"]
    assert [(r["player"], r["value"], r["n_matches_with"]) for r in tables["winners_total"]["rows"]] == [
        (n, 0, 1) for n in ("Ana", "Bea", "Carla", "Dani")]
    assert tables["winners_rate"]["rows"] == [] and tables["winners_rate"]["below_min"] == []
    assert who(tables["winners_rate"]["no_data"]) == ["Ana", "Bea", "Carla", "Dani"]
    ms.append(ranked("m1", "2026-06-02T10:00Z", report_bytes(0)))
    tables = weekly_ranking(ms, min_matches=1)["weeks"][0]["tables"]
    for name in NAMES.values():
        total, rate = row(tables["winners_total"], name), row(tables["winners_rate"], name)
        assert total["n_matches_with"] == 2 and rate["n_matches_with"] == 1 and rate["n_matches"] == 2


# --------------------------------------------------------------------------------------------------------------
# Casos límite
# --------------------------------------------------------------------------------------------------------------


def test_equal_values_with_different_denominators_tie():
    ms = []
    for i, (winners, n_points) in enumerate(((1, 30), (2, 60))):
        d = doc()
        d["points"]["n_points"] = n_points
        d["players"]["P1"]["winners_errors"]["winners"] = winners
        names = {pid: f"{n}{i}" for pid, n in NAMES.items()}
        ms.append(ranked(f"m{i}", f"2026-06-0{i + 1}T10:00Z", copy_bytes(i + 1, d), names))
    rows = weekly_ranking(ms, min_matches=1)["weeks"][0]["tables"]["winners_rate"]["rows"]
    a = {r["player"]: r for r in rows}
    assert a["Ana0"]["value"] == a["Ana1"]["value"] and a["Ana0"]["rank"] == a["Ana1"]["rank"]


def test_values_that_only_look_equal_get_different_ranks():
    d = doc()
    d["players"]["P1"]["movement"]["distance_m"] = 100.01
    d["players"]["P2"]["movement"]["distance_m"] = 100.04
    d["players"]["P3"]["movement"]["distance_m"] = 1.0
    d["players"]["P4"]["movement"]["distance_m"] = 1.0
    rows = weekly_ranking([ranked("m0", "2026-06-01T10:00Z", copy_bytes(1, d))])["weeks"][0]["tables"][
        "distance_total"]["rows"]
    assert [(r["rank"], r["player"]) for r in rows] == [(1, "Bea"), (2, "Ana"), (3, "Carla"), (3, "Dani")]


def test_ranking_json_is_canonical():
    rk = weekly_ranking([ranked("m0", "2026-06-01T10:00Z", report_bytes(0))])
    text = ranking_json(rk)
    assert text.endswith("}\n") and "NaN" not in text
    assert json.loads(text) == rk


@pytest.mark.parametrize("kwargs, fragment", [
    ({"min_matches": 0}, "min_matches"),
    ({"min_matches": True}, "min_matches"),
    ({"min_matches": 1.5}, "min_matches"),
    ({"tz": "Nope/Zone"}, "zona horaria desconocida"),
    ({"tz": "Europe/madrid"}, "zona horaria desconocida"),
    ({"tz": ""}, "zona horaria desconocida"),
    ({"tz": None}, "zona horaria desconocida"),
])  # fmt: skip
def test_bad_params(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        weekly_ranking([ranked("m0", "2026-06-01T10:00Z", report_bytes(0))], **kwargs)


def test_no_time_zone_database(monkeypatch):
    monkeypatch.setattr("zoneinfo.available_timezones", set)
    with pytest.raises(ValueError, match="base de zonas horarias"):
        weekly_ranking([ranked("m0", "2026-06-01T10:00Z", report_bytes(0))])


@pytest.mark.parametrize("start", ["9999-12-31T23:00-14:00", "9999-12-31T10:00Z"])
def test_start_out_of_range_names_the_match(start):
    with pytest.raises(ValueError, match="partido 'm0'.*ilegible"):
        weekly_ranking([ranked("m0", start, report_bytes(0))])


# --------------------------------------------------------------------------------------------------------------
# SC7 (d): errores por la CLI sin escribir nada
# --------------------------------------------------------------------------------------------------------------


def _entry(label="m0", start="2026-06-01T10:00Z", report="m0.json", players=NAMES) -> dict:
    return {"label": label, "start": start, "report": report, "players": players}


def _manifest(folder, entries, datas=None) -> str:
    for name, data in (datas or {"m0.json": copy_bytes(1)}).items():
        (folder / name).write_bytes(data)
    path = folder / "manifest.json"
    path.write_text(json.dumps({"matches": entries}), encoding="utf-8")
    return str(path)


def _snapshot(folder) -> dict:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def _no_start() -> dict:
    return {k: v for k, v in _entry().items() if k != "start"}


@pytest.mark.parametrize("entries, extra, fragments", [
    ([_no_start()], [], ["m0", "falta la hora de inicio"]),
    ([_entry(start=None)], [], ["m0", "falta la hora de inicio"]),
    ([_entry(start="")], [], ["m0", "ilegible"]),
    ([_entry(start="2026-13-01T10:00Z")], [], ["m0", "ilegible"]),
    ([_entry(start="2026-06-01")], [], ["m0", "ilegible"]),
    ([_entry(start="2026-06-01T10:00")], [], ["m0", "sin desfase UTC"]),
    ([_entry(start="2026-06-01T10:00+25:00")], [], ["m0", "ilegible"]),
    ([_entry(start="0001-01-01T00:00+14:00")], [], ["m0", "ilegible"]),
    ([_entry(start="2026-06-01T10:00+02:60")], [], ["m0", "ilegible"]),
    ([_entry(start="2026-06-01T10:00+00:99")], [], ["m0", "ilegible"]),
    ([_entry()], ["--tz", "Nope/Zone"], ["zona horaria desconocida", "Nope/Zone"]),
    ([_entry()], ["--tz", "Europe/madrid"], ["zona horaria desconocida", "Europe/madrid"]),
    ([_entry()], ["--tz", ""], ["zona horaria desconocida"]),
    ([_entry("a"), _entry("b")], [], ["'a'", "'b'", "SHA-256 repetido"]),
    ([_entry(players={k: v for k, v in NAMES.items() if k != "P4"})], [], ["m0", "P4"]),
    ([{**_entry(), "extra": 1}], [], ["m0", "claves"]),
    ([_entry()], ["--min-matches", "0"], ["min_matches"]),
    ([_entry(report="falta.json")], [], ["falta.json"]),
    ([], [], ["no hay partidos"]),
], ids=["no-start", "null", "empty", "month-13", "date-only", "no-offset", "offset-25", "year-1", "offset-min-60",
        "offset-min-99", "tz-unknown", "tz-case", "tz-empty", "same-report", "no-p4", "extra-key", "min-0",
        "no-report-file", "no-matches"])  # fmt: skip
def test_sc7_cli_error_writes_nothing(tmp_path, capsys, entries, extra, fragments):
    man = _manifest(tmp_path, entries)
    out_j, out_m = tmp_path / "r.json", tmp_path / "r.md"
    args = ["ranking", man, "--json", str(out_j), "--md", str(out_m), *extra]
    for previous in (False, True):
        if previous:
            out_j.write_bytes(b"json anterior")
            out_m.write_bytes(b"md anterior")
        before = _snapshot(tmp_path)
        assert main(args) == 2
        err = capsys.readouterr().err
        assert err.startswith("error:"), err
        for f in fragments:
            assert f in err, err
        assert _snapshot(tmp_path) == before


def test_sc7_cli_same_output_path(tmp_path, capsys):
    man = _manifest(tmp_path, [_entry()])
    out = tmp_path / "x"
    assert main(["ranking", man, "--json", str(out), "--md", str(out)]) == 2
    assert "distintas" in capsys.readouterr().err
    assert not out.exists()


# --------------------------------------------------------------------------------------------------------------
# SC8 (e): Markdown = JSON, orden del manifiesto y textos
# --------------------------------------------------------------------------------------------------------------

_TITLES = {
    "distance_total": "### Metros: total",
    "distance_rate": "### Metros por hora con posición",
    "winners_total": "### Winners: total",
    "winners_rate": "### Winners por cada 100 puntos detectados",
}


# Decimales del diseño, escritos aquí: importarlos del código probado dejaría pasar cualquier cambio
_DECIMALS = {"distance_total": 1, "distance_rate": 1, "winners_rate": 1}


def _cell(v, table: str) -> str:
    if table == "winners_total":
        assert type(v) is int
        return str(v)
    return f"{v:.{_DECIMALS[table]}f}".replace(".", ",")


def _block(md: str, week_name: str, table: str) -> str:
    section = md.split(f"\n## Semana {week_name} ", 1)[1].split("\n## ", 1)[0]
    return section.split(f"{_TITLES[table]}\n", 1)[1].split("\n### ", 1)[0]


def _check_markdown(rk: dict, md: str) -> int:
    """Cada tabla del Markdown es la del JSON redondeada; devuelve las filas comprobadas."""
    checked = 0
    assert f"zona horaria {rk['params']['timezone']}" in md
    assert f"mínimo para los ritmos: {rk['params']['min_matches']} " in md
    for p in rk["players"]:
        assert f"- {p['player']}: {p['n_matches']} partido" in md
    for wk in rk["weeks"]:
        assert f"## Semana {wk['week']} (del {wk['first_day']} al {wk['last_day']})" in md
        for m in wk["matches"]:
            assert f"- {m['label']}, inicio {m['start']}: " in md
        for name, table in wk["tables"].items():
            block = _block(md, wk["week"], name)
            cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in block.splitlines() if ln.startswith("|")]
            assert cells[2:] == [[str(r["rank"]), r["player"], _cell(r["value"], name), str(r["n_matches"]),
                                  str(r["n_matches_with"])] for r in table["rows"]]
            assert bool(cells) == bool(table["rows"])
            assert ("Sin dato: " + ", ".join(who(table["no_data"])) in block) == bool(table["no_data"])
            below = ", ".join(f"{e['player']} ({e['n_matches_with']} con dato de {e['n_matches']} jugados)"
                              for e in table["below_min"])
            assert ("Por debajo del mínimo: " + below in block) == bool(table["below_min"])
            checked += len(table["rows"])
    return checked


def _run(folder, entries, datas, capsys, extra=()) -> tuple[str, str, str]:
    folder.mkdir()
    man = _manifest(folder, entries, datas)
    out_j, out_m = folder / "r.json", folder / "r.md"
    assert main(["ranking", man, "--json", str(out_j), "--md", str(out_m), *extra]) == 0
    assert not list(folder.glob("*.tmp"))
    return out_j.read_text(encoding="utf-8"), out_m.read_text(encoding="utf-8"), capsys.readouterr().out


def _forbidden(*texts: str) -> None:
    for text in texts:
        for word in ("golpe más fuerte", "velocidad", "speed", "km/h", "m/s"):
            assert word not in text.lower(), word


def test_sc8_cli_markdown_matches_json_and_order_is_irrelevant(tmp_path, capsys):
    entries = [_entry(label, start, f"{label}.json", dict(zip(PLAYER_IDS, names, strict=True)))
               for label, start, names, _ in S]
    datas = {f"m{i}.json": report_bytes(i) for i in range(5)}
    out_j, out_m, stdout = _run(tmp_path / "a", entries, datas, capsys)
    rk = ranking_s()
    assert out_j == ranking_json(rk) and out_m == ranking_markdown(rk)
    assert _check_markdown(rk, out_m) > 30
    for i, order in enumerate((entries[::-1], entries[2:] + entries[:2], [entries[k] for k in (3, 0, 4, 2, 1)])):
        j, m, _ = _run(tmp_path / f"o{i}", order, datas, capsys)
        assert (j, m) == (out_j, out_m)
    assert len(rk["players"]) == 8
    assert "matches=5 weeks=2 players=8" in stdout
    assert "partido entero, con las pausas" in out_m and "avisos de fiabilidad" in out_m
    assert str(tmp_path) not in out_j + out_m
    _forbidden(out_j, out_m, stdout)


def test_sc8_cli_with_nulls(tmp_path, capsys):
    entries = [_entry("a", "2026-06-01T10:00Z", "a.json"), _entry("b", "2026-06-02T10:00Z", "b.json"),
               _entry("c", "2026-06-03T10:00Z", "c.json"), _entry("d", "2026-06-08T10:00Z", "d.json")]
    datas = {"a.json": report_bytes(0, "blank_p2"), "b.json": report_bytes(1, "zero_points"),
             "c.json": report_bytes(2, "no_events"), "d.json": report_bytes(3, "no_events")}
    out_j, out_m, stdout = _run(tmp_path / "a", entries, datas, capsys)
    j, m, _ = _run(tmp_path / "b", entries[::-1], datas, capsys)
    assert (j, m) == (out_j, out_m)
    rk = json.loads(out_j)
    _check_markdown(rk, out_m)
    empty = week(rk, "2026-W24")["tables"]["winners_total"]
    assert empty["rows"] == [] and len(empty["no_data"]) == 4
    assert "Sin filas" in _block(out_m, "2026-W24", "winners_total")
    _forbidden(out_j, out_m, stdout)


def test_markdown_escapes_names_and_shows_apparent_ties():
    d = doc()
    for pid, v in zip(PLAYER_IDS, (100.01, 100.04, 1.0, 1.0), strict=True):
        d["players"][pid]["movement"]["distance_m"] = v
    names = {**NAMES, "P1": "A_n*a<", "P2": "Bea"}
    rk = weekly_ranking([ranked("m_0", "2026-06-01T10:00Z", copy_bytes(1, d), names)])
    md = ranking_markdown(rk)
    assert "A\\_n\\*a\\<" in md and "m\\_0" in md and "A_n*a<" not in md
    block = _block(md, "2026-W23", "distance_total")
    assert "| 1 | Bea | 100,0 | 1 | 1 |" in block and "| 2 | A\\_n\\*a\\< | 100,0 | 1 | 1 |" in block
