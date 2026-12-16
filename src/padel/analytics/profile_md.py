"""Resumen Markdown del perfil acumulado por jugador (T-265).

`profile_markdown` **sólo lee el dict del perfil** (nunca los informes ni los módulos de estadística): cada número es
el del JSON redondeado a los decimales de `DECIMALS`, con coma decimal y sin separador de miles; `null` -> «—».
Las reglas de presentación son las de `report_md` (docs/architecture/player_profile.md).
"""

from __future__ import annotations

from padel.analytics.profile import PROFILE_KIND

DASH = "—"

# Decimales de cada cifra (el oráculo de los tests); `mean_integer`: media por partido de una métrica entera
DECIMALS: dict[str, int] = {
    "distance_m": 1,
    "time_s": 1,
    "mean_speed": 2,
    "max_speed": 2,
    "zone_pct_net": 1,
    "zone_pct_transition": 1,
    "zone_pct_defense": 1,
    "mean_integer": 1,
}

LABELS: dict[str, str] = {
    "distance_m": "Distancia (m)",
    "time_s": "Tiempo con posición (s)",
    "mean_speed": "Vel. media en el suelo (m/s)",
    "max_speed": "Vel. máx. en el suelo (m/s)",
    "zone_pct_net": "Red (%)",
    "zone_pct_transition": "Transición (%)",
    "zone_pct_defense": "Fondo (%)",
    "n_shots": "Golpes",
    "points_played": "Puntos jugados (rallies segmentados)",
}

NOTE = ("Las medias son por partido (no ponderadas por tiempo) y cuentan sólo los partidos con dato; "
        "«—» indica que el informe del partido no trae la cifra.")
SUMMARY_HEADER = ("Métrica", "Total", "Media por partido", "Partidos con dato")
EVOLUTION_FIXED = ("Partido", "Jugador", "Pareja", "Compañero")


def _fmt(v, key: str) -> str:
    """`None` -> «—»; `int` tal cual; `float` con los decimales de `DECIMALS[key]` y coma decimal."""
    if v is None:
        return DASH
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    return f"{v:.{DECIMALS[key]}f}".replace(".", ",")


def _table(header, rows) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _dec(key: str) -> str:
    """Clave de `DECIMALS` de una cifra: la media de una métrica entera (golpes, puntos) usa `mean_integer`."""
    return key if key in DECIMALS else "mean_integer"


def _player_section(name: str, p: dict, metrics: dict) -> list[str]:
    n = p["n_matches"]
    lines = [f"## {name}", "", f"Partidos: {n}", "", "### Resumen", ""]
    rows = []
    for key, spec in metrics.items():
        m = p["metrics"][key]
        total = "no aplica" if spec["aggregate"] == "mean" else _fmt(m["total"], _dec(key))
        rows.append([LABELS[key], total, _fmt(m["mean_per_match"], _dec(key)), f"{m['n_matches_with']} de {n}"])
    lines += _table(SUMMARY_HEADER, rows)
    lines += ["", "### Evolución partido a partido", ""]
    header = EVOLUTION_FIXED + tuple(LABELS[k] for k in metrics)
    rows = []
    for i, ent in enumerate(p["matches"]):
        cells = [ent["match"], ent["pid"], ent["team"], ent["partner"]]
        for key in metrics:
            b = p["metrics"][key]["by_match"][i]
            if b["match"] != ent["match"]:
                raise ValueError(f"perfil incoherente: {name}/{key} partido {i} no es {ent['match']!r}")
            cells.append(_fmt(b["value"], _dec(key)))
        rows.append(cells)
    lines += _table(header, rows)
    return lines


def profile_markdown(profile: dict, player: str | None = None) -> str:
    """Markdown del perfil; con `player` sólo la cabecera y la sección de ese jugador (`ValueError` si no existe)."""
    if profile.get("kind") != PROFILE_KIND:
        raise ValueError(f"no es un perfil de jugadores (kind {profile.get('kind')!r})")
    players = profile["players"]
    if player is not None and player not in players:
        raise ValueError(f"jugador {player!r} no está en el perfil ({', '.join(sorted(players))})")
    labels = [m["label"] for m in profile["matches"]]
    lines = [
        "# Perfil de jugadores",
        "",
        f"Esquema {profile['schema_version']} · {len(labels)} {'partido' if len(labels) == 1 else 'partidos'}: {', '.join(labels)}",
        "",
        NOTE,
    ]
    for name in sorted(players):
        if player is not None and name != player:
            continue
        lines += ["", *_player_section(name, players[name], profile["metrics"])]
    return "\n".join(lines) + "\n"
