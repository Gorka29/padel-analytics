"""Clasificación semanal de jugadores a partir de informes de partido (T-281).

Agregación pura, sólo biblioteca estándar, con las reglas de entrada del perfil (`profile.check_matches`): sólo lee el
JSON del informe validado, nunca los módulos de estadística. La hora de inicio la da el usuario con desfase UTC (nunca
la fecha del fichero ni el reloj) y la semana es la ISO de ese inicio en la zona IANA declarada en la salida.

Un partido sin dato (`null`, sección que no existe en su versión o, en un ritmo, denominador 0) no suma ni al
numerador ni al denominador. Los puestos comparan el valor que se escribe en el JSON, sin redondear. Salida sin rutas,
host ni hora de ejecución; el orden de la entrada no cambia ningún byte. Formato: docs/architecture/weekly_ranking.md.
"""

from __future__ import annotations

import json
import math
import re
import zoneinfo
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from padel.analytics.profile import MatchInput, check_matches
from padel.types import PLAYER_IDS

RANKING_KIND = "padel.weekly_ranking"
RANKING_SCHEMA_VERSION = "1.0"
DEFAULT_TZ = "Europe/Madrid"
DEFAULT_MIN_MATCHES = 2

TABLES: dict[str, dict] = {
    "distance_total": {
        "unit": "m",
        "description": "Metros recorridos en la semana (partido entero, pausas incluidas).",
        "uses_min_matches": False,
    },
    "distance_rate": {
        "unit": "metros por hora con posición",
        "description": "Metros recorridos entre las horas con posición del jugador.",
        "uses_min_matches": True,
    },
    "winners_total": {
        "unit": "winners",
        "description": "Winners de la semana.",
        "uses_min_matches": False,
    },
    "winners_rate": {
        "unit": "por cada 100 puntos detectados",
        "description": "Winners por cada 100 puntos detectados en sus partidos.",
        "uses_min_matches": True,
    },
}

_START = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2})?"
_OFFSET = r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"  # `fromisoformat` admite minutos como `+02:60`


@dataclass(frozen=True)
class RankedMatch:
    """Un partido del perfil con su hora de inicio (`AAAA-MM-DDTHH:MM[:SS]` seguido de `Z` o `±HH:MM`)."""

    match: MatchInput
    start: str


def _zone(tz: str) -> zoneinfo.ZoneInfo:
    # Sólo nombres de la lista: `ZoneInfo` acepta «Europe/madrid» en macOS y no en Linux
    known = zoneinfo.available_timezones()
    if not known:
        raise ValueError("esta máquina no tiene base de zonas horarias: no se puede calcular la semana")
    if not isinstance(tz, str) or tz not in known:
        raise ValueError(f"zona horaria desconocida {tz!r} (nombre IANA exacto, p. ej. {DEFAULT_TZ})")
    return zoneinfo.ZoneInfo(tz)


def _start(value: object, zone: zoneinfo.ZoneInfo, label: str) -> tuple[datetime, date, date]:
    """`(inicio en la zona, lunes, domingo)` de su semana ISO; `ValueError` con la etiqueta del partido."""
    where = f"partido {label!r}"
    if value is None:
        raise ValueError(f"{where}: falta la hora de inicio (`start`)")
    bad = f"{where}: hora de inicio ilegible {value!r} (AAAA-MM-DDTHH:MM[:SS] seguido de Z o ±HH:MM)"
    if not isinstance(value, str):
        raise ValueError(bad)  # noqa: TRY004
    if re.fullmatch(_START, value):
        raise ValueError(f"{where}: hora de inicio sin desfase UTC {value!r} (añade Z o ±HH:MM)")
    if not re.fullmatch(_START + _OFFSET, value):
        raise ValueError(bad)
    try:  # OverflowError: año 1 o 9999 al cambiar de zona o al buscar el domingo
        local = datetime.fromisoformat(value).astimezone(zone)
        year, week, _ = local.isocalendar()
        first = date.fromisocalendar(year, week, 1)
        return local, first, first + timedelta(days=6)
    except (ValueError, OverflowError) as e:
        raise ValueError(f"{bad}: {e}") from e


def _datum(report: dict, pid: str, table: str) -> tuple[float, float] | None:
    """`(numerador, denominador)` del partido para esa tabla, o `None` si no tiene dato."""
    player = report["players"][pid]
    if table.startswith("distance"):
        movement = player["movement"]
        if movement is None:
            return None
        if table == "distance_total":
            return movement["distance_m"], 1
        return (movement["distance_m"], movement["time_s"]) if movement["time_s"] > 0 else None
    if report["schema_version"] == "1.0":  # sin `winners_errors` ni `points`
        return None
    winners = player["winners_errors"]
    if winners is None:
        return None
    if table == "winners_total":
        return winners["winners"], 1
    points = report["points"]
    if points is None or not points["n_points"]:
        return None
    return winners["winners"], points["n_points"]


def _value(table: str, data: list[tuple[float, float]]):
    nums = [n for n, _ in data]
    if table == "distance_total":
        return math.fsum(nums)
    if table == "distance_rate":
        return 3600 * math.fsum(nums) / math.fsum(d for _, d in data)
    if table == "winners_total":
        return sum(nums)
    return 100 * sum(nums) / sum(d for _, d in data)  # enteros y una sola división: 1/30 y 2/60 empatan


def _table(table: str, played: dict[str, list[tuple[dict, str]]], min_matches: int) -> dict:
    values: list[tuple[str, float, int, int]] = []
    below: list[dict] = []
    no_data: list[dict] = []
    for name in sorted(played):
        matches = played[name]
        data = [d for d in (_datum(report, pid, table) for report, pid in matches) if d is not None]
        if not data:
            no_data.append({"player": name, "n_matches": len(matches)})
        elif TABLES[table]["uses_min_matches"] and len(data) < min_matches:
            below.append({"player": name, "n_matches": len(matches), "n_matches_with": len(data)})
        else:
            values.append((name, _value(table, data), len(matches), len(data)))
    values.sort(key=lambda v: (-v[1], v[0]))
    rows: list[dict] = []
    for i, (name, value, n, n_with) in enumerate(values):
        rank = rows[-1]["rank"] if rows and rows[-1]["value"] == value else i + 1
        rows.append({"rank": rank, "player": name, "value": value, "n_matches": n, "n_matches_with": n_with})
    return {"rows": rows, "below_min": below, "no_data": no_data}


def weekly_ranking(
    matches: Sequence[RankedMatch], *, tz: str = DEFAULT_TZ, min_matches: int = DEFAULT_MIN_MATCHES
) -> dict:
    """Clasificación por semanas; `ValueError` (con la causa y la etiqueta del partido) ante una entrada mala."""
    if isinstance(min_matches, bool) or not isinstance(min_matches, int) or min_matches < 1:
        raise ValueError(f"min_matches debe ser un entero >= 1 ({min_matches!r})")
    zone = _zone(tz)
    parsed = check_matches([m.match for m in matches])
    dated = [(*_start(m.start, zone, m.match.label), p) for m, p in zip(matches, parsed, strict=True)]
    # A UTC: entre datetimes de la misma zona, Python compara la hora de reloj y en la hora repetida no es el instante
    dated.sort(key=lambda d: (d[0].astimezone(UTC), d[3][0].label))

    weeks: dict[date, dict] = {}
    totals: dict[str, int] = {}
    for local, first, last, (m, report, names, sha) in dated:
        year, number, _ = first.isocalendar()
        week = weeks.setdefault(
            first, {"week": f"{year}-W{number:02d}", "first_day": first.isoformat(), "last_day": last.isoformat(),
                    "matches": [], "_played": {}})
        week["matches"].append({"label": m.label, "start": local.isoformat(), "report_sha256": sha,
                                "report_schema_version": report["schema_version"], "players": names})
        for pid in PLAYER_IDS:
            week["_played"].setdefault(names[pid], []).append((report, pid))
            totals[names[pid]] = totals.get(names[pid], 0) + 1

    out_weeks = []
    for first in sorted(weeks):
        week = weeks[first]
        played = week.pop("_played")
        week["tables"] = {t: _table(t, played, min_matches) for t in TABLES}
        out_weeks.append(week)
    return {
        "schema_version": RANKING_SCHEMA_VERSION,
        "kind": RANKING_KIND,
        "params": {"timezone": tz, "min_matches": min_matches},
        "tables": {name: dict(spec) for name, spec in TABLES.items()},
        "players": [{"player": name, "n_matches": totals[name]} for name in sorted(totals)],
        "weeks": out_weeks,
    }


def ranking_json(ranking: dict) -> str:
    """JSON canónico: claves ordenadas, sin NaN, UTF-8 sin escapar, `\\n` final."""
    return json.dumps(ranking, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


_ENTRY_KEYS = {"label", "report", "players"}


def load_ranking_manifest(path: str | Path) -> list[RankedMatch]:
    """Lee `{"matches": [{"label", "start", "report", "players"}]}`; rutas relativas al manifiesto, sólo para leer.

    La ausencia de `start` no se rechaza aquí sino en `weekly_ranking`, que la nombra con la etiqueta. `ValueError`
    ante claves de más o de menos; `OSError` si no se puede leer."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"manifiesto ilegible: {e}") from e
    if not isinstance(data, dict) or set(data) != {"matches"}:
        raise ValueError("manifiesto: se esperaba un objeto con la clave ['matches']")
    if not isinstance(data["matches"], list):
        raise ValueError("manifiesto: 'matches' debe ser una lista")  # noqa: TRY004
    out: list[RankedMatch] = []
    for i, e in enumerate(data["matches"]):
        where = f"manifiesto: partido {i}"
        if isinstance(e, dict) and isinstance(e.get("label"), str):
            where += f" ({e['label']!r})"
        if not isinstance(e, dict) or set(e) - {"start"} != _ENTRY_KEYS:
            raise ValueError(f"{where}: se esperaban exactamente las claves {sorted(_ENTRY_KEYS | {'start'})}")
        if not isinstance(e["label"], str) or not isinstance(e["report"], str):
            raise ValueError(f"{where}: 'label' y 'report' deben ser texto")  # noqa: TRY004
        match = MatchInput(e["label"], (p.parent / e["report"]).read_bytes(), e["players"])
        out.append(RankedMatch(match, e.get("start")))
    return out
