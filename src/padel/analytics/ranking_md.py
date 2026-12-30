"""Markdown de la clasificación semanal (T-281).

`ranking_markdown` **sólo lee el dict de la clasificación** (nunca los informes): cada cifra es la del JSON, los
enteros tal cual y los decimales redondeados a `DECIMALS`, con coma decimal. Formato:
docs/architecture/weekly_ranking.md.
"""

from __future__ import annotations

from padel.analytics.ranking import RANKING_KIND
from padel.analytics.report_md import escape_name
from padel.types import PLAYER_IDS

# Decimales de cada cifra (el oráculo de los tests); `winners_total` es entero
DECIMALS: dict[str, int] = {"distance_total": 1, "distance_rate": 1, "winners_rate": 1}

# (título de la sección, rótulo de la columna de la cifra)
LABELS: dict[str, tuple[str, str]] = {
    "distance_total": ("Metros: total", "Metros"),
    "distance_rate": ("Metros por hora con posición", "Metros por hora con posición"),
    "winners_total": ("Winners: total", "Winners"),
    "winners_rate": ("Winners por cada 100 puntos detectados", "Winners por 100 puntos"),
}

NOTES = (
    ("Los metros son estimados y del partido entero, con las pausas incluidas: la página del informe puede enseñar "
     "sólo los de juego."),
    "Los winners y los puntos se detectan automáticamente.",
    "El puesto se decide sin redondear: dos cifras que se ven iguales pueden tener puestos distintos.",
    "No usa los avisos de fiabilidad de los informes.",
    "Dos grafías de un nombre son dos personas.",
)
NO_ROWS = "Sin filas: nadie tiene datos suficientes para esta tabla."


def _fmt(v, table: str) -> str:
    if isinstance(v, int):
        return str(v)
    return f"{v:.{DECIMALS[table]}f}".replace(".", ",")


def _count(n: int) -> str:
    return f"{n} {'partido' if n == 1 else 'partidos'}"


def _table(name: str, table: dict) -> list[str]:
    title, column = LABELS[name]
    lines = ["", f"### {title}", ""]
    if table["rows"]:
        header = ("Puesto", "Jugador", column, "Partidos jugados", "Partidos con dato")
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for r in table["rows"]:
            cells = (str(r["rank"]), escape_name(r["player"]), _fmt(r["value"], name), str(r["n_matches"]),
                     str(r["n_matches_with"]))
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append(NO_ROWS)
    if table["no_data"]:
        lines += ["", "Sin dato: " + ", ".join(escape_name(e["player"]) for e in table["no_data"])]
    if table["below_min"]:
        lines += ["", "Por debajo del mínimo: " + ", ".join(
            f"{escape_name(e['player'])} ({e['n_matches_with']} con dato de {e['n_matches']} jugados)"
            for e in table["below_min"])]
    return lines


def ranking_markdown(ranking: dict) -> str:
    """Markdown de la clasificación; `ValueError` si el dict no es una clasificación semanal."""
    if ranking.get("kind") != RANKING_KIND:
        raise ValueError(f"no es una clasificación semanal (kind {ranking.get('kind')!r})")
    params = ranking["params"]
    header = (f"Esquema {ranking['schema_version']} · zona horaria {escape_name(params['timezone'])} · "
              f"mínimo para los ritmos: {_count(params['min_matches'])} con dato")
    lines = [
        "# Clasificación semanal",
        "",
        header,
        "",
        *(f"- {note}" for note in NOTES),
        "",
        "## Nombres",
        "",
        *(f"- {escape_name(p['player'])}: {_count(p['n_matches'])}" for p in ranking["players"]),
    ]
    for week in ranking["weeks"]:
        lines += ["", f"## Semana {week['week']} (del {week['first_day']} al {week['last_day']})", ""]
        for m in week["matches"]:
            names = ", ".join(f"{pid} {escape_name(m['players'][pid])}" for pid in PLAYER_IDS)
            lines.append(f"- {escape_name(m['label'])}, inicio {m['start']}: {names}")
        for name in LABELS:
            lines += _table(name, week["tables"][name])
    return "\n".join(lines) + "\n"
