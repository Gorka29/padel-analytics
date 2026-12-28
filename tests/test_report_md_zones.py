"""T-284: tabla de tiempos por mitad y zona en el resumen Markdown (`report_markdown`, sección «Jugadores»).

Oráculo: `zones_s` del JSON de los informes de `report_scenarios` y de `sc3_reports`, formateado aquí con `f"{v:.1f}"`
(independiente de `report_md`). Los tests no llaman a `_zones_table` ni a `_with_zones`.
"""

from __future__ import annotations

import copy
import json
from itertools import product

import pytest
from report_scenarios import REPORT_NAMES, WE_REPORT_NAMES, report_text
from test_report import sc3_reports

from padel import court
from padel.analytics import heatmap
from padel.analytics.report_md import (
    DECIMALS,
    ZONES_CAPTION,
    ZONES_HEADER,
    ZONES_KEYS,
    report_markdown,
)

HEADER_LINE = "| " + " | ".join(ZONES_HEADER) + " |"


def fmt1(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


def zones_block(md: str) -> tuple[int, list[str]]:
    """Índice de la cabecera de la tabla de zonas y sus 6 líneas (cabecera, separador, 4 jugadores)."""
    lines = md.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln == HEADER_LINE]
    assert len(idx) == 1
    return idx[0], lines[idx[0]:idx[0] + 6]


def rows_of(block: list[str]) -> list[list[str]]:
    return [[c.strip().removesuffix(" (Poco fiable)") for c in ln.strip("|").split("|")] for ln in block[2:]]


# --------------------------------------------------------------------------------------------------------------
# SC2: la tabla copia `zones_s` con 1 decimal
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["W0", "R1", "W10"])
def test_sc2_zone_times_equal_json(name):
    rep = json.loads(report_text(name))
    _, block = zones_block(report_markdown(rep))
    assert block[1] == "|" + "---|" * 7
    assert rows_of(block) == [
        [pid] + [fmt1(p["occupancy"]["zones_s"][s][z]) for s, z in ZONES_KEYS] for pid, p in rep["players"].items()
    ]
    assert [r[0] for r in rows_of(block)] == ["P1", "P2", "P3", "P4"]


def test_sc2_w0_has_24_cells_and_real_values():
    rep = json.loads(report_text("W0"))
    _, block = zones_block(report_markdown(rep))
    cells = [c for r in rows_of(block) for c in r[1:]]
    assert len(cells) == 24
    # no es un vacuo: el partido sintético mide tiempo en alguna zona
    assert any(c != "0,0" for c in cells)


@pytest.mark.parametrize("name", ["R3", "W0P2"])
def test_sc2_absent_player_dashes(name):
    rep = json.loads(report_text(name))
    assert rep["players"]["P2"]["occupancy"] is None
    _, block = zones_block(report_markdown(rep))
    rows = {r[0]: r[1:] for r in rows_of(block)}
    assert rows["P2"] == ["—"] * 6
    for pid in ("P1", "P3", "P4"):
        zs = rep["players"][pid]["occupancy"]["zones_s"]
        assert rows[pid] == [fmt1(zs[s][z]) for s, z in ZONES_KEYS]


# --------------------------------------------------------------------------------------------------------------
# SC2b: el bloque está en su sitio y sólo él copia `zones_s` (T-308: dentro de «Detalles técnicos»)
# --------------------------------------------------------------------------------------------------------------


def _all_reports() -> dict[str, dict]:
    out = {n: json.loads(report_text(n)) for n in (*REPORT_NAMES, *WE_REPORT_NAMES)}
    out |= {f"t015-{k}": v for k, v in sc3_reports().items()}
    return out


@pytest.mark.parametrize("name", [*REPORT_NAMES, *WE_REPORT_NAMES, "t015-sc1", "t015-sc2", "t015-sc5i",
                                  "t015-sc5ii", "t015-sc5iii", "t015-sc5iv", "t015-sc5v", "t015-sc5vi"])
def test_sc2b_the_block_is_in_its_place_and_nothing_else_copies_zones_s(name):
    r = _all_reports()[name]
    md = report_markdown(r)
    i, _ = zones_block(md)
    assert md.count(HEADER_LINE) == 1
    lines = md.split("\n")
    assert lines[i - 4] == "### Tiempo por mitad y zona" and lines[i - 3] == ""
    assert lines[i - 2] == ZONES_CAPTION and lines[i - 1] == ""
    assert lines[i + 6] == "" and lines[i + 7] == "### Tiempo de juego"
    assert lines.index("## Detalles técnicos") < i
    other = copy.deepcopy(r)
    for p in other["players"].values():
        for side in (p["occupancy"] or {}).get("zones_s", {}).values():
            for zone in side:
                side[zone] += 1000.0
    changed = [k for k, (a, b) in enumerate(zip(lines, report_markdown(other).split("\n"), strict=True)) if a != b]
    assert set(changed) <= set(range(i + 2, i + 6))


def test_sc2b_the_19_reports_are_all_covered():
    assert len(_all_reports()) == 19


# --------------------------------------------------------------------------------------------------------------
# SC8: constantes
# --------------------------------------------------------------------------------------------------------------


def test_sc8_constants():
    assert ZONES_KEYS == tuple(product(heatmap.SIDES, court.ZONES))
    assert DECIMALS["zones_s"] == 1
    assert len(ZONES_HEADER) == 1 + len(ZONES_KEYS)
