"""Resumen Markdown legible del informe de partido (T-015).

`report_markdown` **sólo lee el dict del informe** (nunca los módulos de estadística), así que JSON y Markdown no
pueden contar historias distintas: cada número de las tablas es el del JSON redondeado a los decimales de
`DECIMALS`. Números con coma decimal y sin separador de miles; `null` del JSON -> «—» (U+2014).

Rótulos obligatorios (docs/INVARIANTS.md, «Informe de partido»): velocidades de jugador «en el suelo», velocidad
de la pelota «horizontal media estimada», cobertura «aproximada» con la nota de sobrestimación.
"""

from __future__ import annotations

from padel.analytics.report import validate_report

DASH = "—"

# Decimales de cada cifra del Markdown (el oráculo de los tests; documentado en docs/architecture/match_report.md)
DECIMALS: dict[str, int] = {
    "distance_m": 1,
    "mean_speed": 2,
    "max_speed": 2,
    "zone_pct": 1,
    "separation_mean_m": 2,
    "area_m2": 1,
    "positioning_pct": 1,
    "speed_kmh": 1,
    "duration_s": 2,
    "fps": 2,
    "gate_speed": 2,
    "min_dwell_s": 2,
    "zones_s": 1,
}

PLAYER_HEADER = (
    "Jugador", "Pareja", "Distancia (m)", "Vel. media en el suelo (m/s)", "Vel. máx. en el suelo (m/s)",
    "Red (%)", "Transición (%)", "Fondo (%)",
)  # fmt: skip
TEAM_HEADER = (
    "Pareja", "Jugadores", "Separación media (m)", "Cobertura aprox. (m²)", "Ataque (%)", "Mixto (%)",
    "Defensa (%)", "Transiciones",
)  # fmt: skip
SHOT_HEADER = (
    "Jugador", "Golpes", "Con velocidad", "Vel. horizontal media estimada, media (km/h)",
    "Vel. horizontal media estimada, máx. (km/h)",
)  # fmt: skip
RALLY_HEADER = ("Rallies",)

# Tiempo por mitad y zona (T-284): copia de `occupancy.zones_s` de cada jugador, sin aritmética. Orden de las columnas
# (un test lo compara con `heatmap.SIDES` x `court.ZONES`: este módulo no importa ninguno de los dos). Las copia el
# bloque `<md-constants>` de web/report_player/player.js (lo fija un test).
ZONES_KEYS = (
    ("near", "net"), ("near", "transition"), ("near", "defense"),
    ("far", "net"), ("far", "transition"), ("far", "defense"),
)  # fmt: skip
ZONES_HEADER = (
    "Jugador", "Mitad cercana: red (s)", "Mitad cercana: transición (s)", "Mitad cercana: fondo (s)",
    "Mitad lejana: red (s)", "Mitad lejana: transición (s)", "Mitad lejana: fondo (s)",
)  # fmt: skip

# Winners y errores (T-276). Las copia el bloque `<md-constants>` de web/report_player/player.js (lo fija un test).
WE_TITLE = "Winners y errores"
WE_HEADER = ("Jugador o pareja", "Winners", "Errores")
UNATTRIBUTED_LABELS: dict[str, str] = {  # mismas claves y orden que `winners.UNATTRIBUTED_REASONS` (lo fija un test)
    "point_unknown": "punto sin causa o ganador conocidos",
    "last_hit_inferred": "último golpe no detectado",
    "hitter_half_mismatch": "último golpe en la mitad contraria",
    "last_hit_ambiguous": "golpes simultáneos",
    "last_hit_unassigned": "último golpe sin jugador",
    "team_mismatch": "pareja del jugador incoherente",
}
WE_NOTE_TAIL = (
    "Winner: el punto acaba en doble bote tras el último golpe del jugador; error: su último golpe acaba en la "
    "red, fuera o en la pared del campo rival sin botar. No se distingue error forzado de no forzado; los puntos "
    "sin atribuir no suman a nadie y cada pareja suma sus dos jugadores."
)
WE_UNAVAILABLE: dict[str, str] = {  # motivo de `missing` para /points -> frase completa
    "no_ball_events": "No disponibles: sin eventos de pelota.",
    "no_ball_presence": "No disponibles: falta la presencia de pelota por fotograma.",
    "no_sides": "No disponibles: no se indicó qué pareja ocupa cada mitad de la pista.",
}
WE_SCHEMA_10 = "No disponibles: el informe es de esquema 1.0, anterior a winners y errores."


def _fmt(v, key: str | None = None) -> str:
    """`None` -> «—»; `int` tal cual; `float` con los decimales de `DECIMALS[key]` y coma decimal."""
    if v is None:
        return DASH
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    return f"{v:.{DECIMALS[key]}f}".replace(".", ",")


def _get(d, *path):
    """Valor anidado; `None` si el nodo intermedio es `None`."""
    for p in path:
        if d is None:
            return None
        d = d[p]
    return d


def _table(header, rows) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _t015_markdown(report: dict) -> str:
    """Markdown de T-015 / T-268 sin la sección de winners y errores (cuerpo de `report_markdown` de antes)."""
    meta = report["meta"]
    prm = meta["params"]
    lines = [
        "# Informe del partido",
        "",
        (f"Esquema {report['schema_version']} · {meta['n_frames']} fotogramas · "
        f"{_fmt(meta['duration_s'], 'duration_s')} s · {_fmt(meta['fps'], 'fps')} fps"),
        "",
        "## Jugadores",
        "",
    ]
    rows = []
    for pid, p in report["players"].items():
        mv = p["movement"]
        zp = p["zone_pct"]
        rows.append([
            pid, p["team"],
            _fmt(_get(mv, "distance_m"), "distance_m"),
            _fmt(_get(mv, "mean_speed"), "mean_speed"),
            _fmt(_get(mv, "max_speed"), "max_speed"),
            _fmt(_get(zp, "net"), "zone_pct"),
            _fmt(_get(zp, "transition"), "zone_pct"),
            _fmt(_get(zp, "defense"), "zone_pct"),
        ])  # fmt: skip
    lines += _table(PLAYER_HEADER, rows)
    lines += [
        "",
        ("Velocidades de jugador: horizontales en el suelo, estimadas del punto de apoyo suavizado; la distancia y la "
        f"máxima no cuentan los desplazamientos más lentos que {_fmt(prm['movement']['gate_speed'], 'gate_speed')} "
        "m/s (puerta de parada). Red / transición / fondo: % del tiempo con posición."),
        "",
        "## Parejas",
        "",
    ]
    rows = []
    for tid, t in report["teams"].items():
        pa, po = t["partners"], t["positioning"]
        rows.append([
            tid, ", ".join(t["players"]),
            _fmt(_get(pa, "separation", "mean_m"), "separation_mean_m"),
            _fmt(_get(pa, "area_m2"), "area_m2"),
            _fmt(_get(po, "pct", "attack"), "positioning_pct"),
            _fmt(_get(po, "pct", "mixed"), "positioning_pct"),
            _fmt(_get(po, "pct", "defense"), "positioning_pct"),
            DASH if po is None else str(len(po["transitions"])),
        ])  # fmt: skip
    lines += _table(TEAM_HEADER, rows)
    note = ""
    if prm["partners"]["area_bias"] == "overestimate":
        note = (
            "Cobertura aproximada: área del casco convexo de las posiciones de los dos compañeros; con ruido de "
            "detección se sobrestima (sesgo de un solo signo). "
        )
    lines += [
        "",
        note + "Ataque / mixto / defensa: % del tiempo con dato de los dos. Una transición exige que el estado "
        f"nuevo dure al menos {_fmt(prm['positioning']['min_dwell_s'], 'min_dwell_s')} s; un estado de duración "
        "parecida puede contar o no según el ruido.",
        "",
        "## Golpes",
        "",
    ]
    ball = report["ball"]
    if ball["shots"] is None:
        lines += ["Sin eventos de pelota: golpes y rallies no disponibles."]
        return "\n".join(lines) + "\n"
    rows = []
    for pid, p in report["players"].items():
        s = p["shots"]
        rows.append([
            pid,
            DASH if s is None else str(s["n_shots"]),
            DASH if s is None else str(s["n_with_speed"]),
            _fmt(_get(s, "mean_speed_kmh"), "speed_kmh"),
            _fmt(_get(s, "max_speed_kmh"), "speed_kmh"),
        ])  # fmt: skip
    lines += _table(SHOT_HEADER, rows)
    lines += [
        "",
        (f"Golpes sin asignar: {ball['shots']['n_unassigned']} de {ball['shots']['n_hits']}. Velocidad de la pelota: "
        "horizontal media estimada entre el golpe y el evento siguiente (bote, pared o golpe); no es velocidad de "
        "salida ni 3D."),
        "",
        "## Rallies",
        "",
    ]
    if ball["rallies"] is None:
        lines += ["No disponibles: falta la presencia de pelota por fotograma."]
    else:
        lines += _table(RALLY_HEADER, [[str(len(ball["rallies"]["rallies"]))]])
    return "\n".join(lines) + "\n"


def _we_section(report: dict) -> str:
    """Sección «Winners y errores» (T-276): copia de las cifras del JSON, sin totales ni restas."""
    head = f"\n## {WE_TITLE}\n\n"
    if report["schema_version"] == "1.0":
        return head + WE_SCHEMA_10 + "\n"
    pts = report["points"]
    if pts is None:
        reason = next(e["reason"] for e in report["missing"] if e["path"] == "/points")
        if reason not in WE_UNAVAILABLE:
            raise ValueError(f"/points: motivo {reason!r} sin frase")
        return head + WE_UNAVAILABLE[reason] + "\n"

    def cells(we) -> list[str]:
        return [DASH, DASH] if we is None else [str(we["winners"]), str(we["errors"])]

    rows = [[pid, *cells(p["winners_errors"])] for pid, p in report["players"].items()]
    rows += [[tid, *cells(t["winners_errors"])] for tid, t in report["teams"].items()]
    reasons = [f"{label} {pts['unattributed'][key]}" for key, label in UNATTRIBUTED_LABELS.items()
               if pts["unattributed"][key] > 0]
    note = (f"Puntos detectados: {pts['n_points']}; atribuidos a un jugador: {pts['n_attributed']}; sin atribuir "
            f"por motivo: {', '.join(reasons) if reasons else 'ninguno'}. {WE_NOTE_TAIL}")
    return head + "\n".join(_table(WE_HEADER, rows)) + "\n\n" + note + "\n"


def _zones_table(report: dict) -> list[str]:
    """Tabla de tiempos por mitad y zona (T-284): una fila por jugador, «—» si no tiene `occupancy`."""
    rows = []
    for pid, p in report["players"].items():
        occ = p["occupancy"]
        rows.append([pid] + [_fmt(_get(occ, "zones_s", s, z), "zones_s") for s, z in ZONES_KEYS])
    return _table(ZONES_HEADER, rows)


def _with_zones(base: str, table: list[str]) -> str:
    """Inserta la tabla (y una línea vacía) justo antes de la línea `## Parejas` de `base`."""
    lines = base.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln == "## Parejas"]
    if len(idx) != 1:
        raise ValueError(f"se esperaba una sola línea '## Parejas' y hay {len(idx)}")
    return "\n".join(lines[:idx[0]] + table + [""] + lines[idx[0]:])


def report_markdown(report: dict) -> str:
    """Markdown del informe (valida antes de generar). Estructura y columnas: docs/architecture/match_report.md."""
    validate_report(report)
    return _with_zones(_t015_markdown(report), _zones_table(report)) + _we_section(report)
