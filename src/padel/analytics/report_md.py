"""Resumen Markdown legible del informe de partido (T-015).

`report_markdown` **sólo lee el dict del informe** (nunca los módulos de estadística), así que JSON y Markdown no
pueden contar historias distintas: cada número de las tablas es el del JSON redondeado a los decimales de
`DECIMALS`. Números con coma decimal y sin separador de miles.

**Orden (T-308, T-310, T-321).** Avisos; `## Resumen` (una o dos frases de `report_view.summary`); `## Jugadores` y
`## Parejas` con las cifras del ámbito; `## Táctica` (desde 1.4, con sus límites leídos del informe); `## Golpes`, `## Rallies` y
`## Winners y errores` (o una sola frase sin pelota); y `## Detalles técnicos`, con las tablas del partido entero, las de
tiempo por zona y los límites de fiabilidad. Ámbito, avisos, etiquetas y marcas los decide `report_view`. En la parte
principal un `null` es «Sin dato» con su motivo; en los detalles, «—». Los nombres se escapan y ninguna línea empieza por
uno.

Rótulos obligatorios (docs/INVARIANTS.md, «Informe de partido»): velocidades de jugador «en el suelo», velocidad
de la pelota «horizontal media estimada», cobertura «aproximada» con la nota de sobrestimación.
"""

from __future__ import annotations

from padel.analytics import report_view as rv
from padel.analytics.report import validate_report

DASH = "—"
_ESCAPED = "\\`*_[]<>&~#"  # signos de Markdown y HTML: con barra delante se leen tal cual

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
    "play_s": 1,
    "reliability_limit": 0,
    "tactics_pct": 1,
    "tactics_sep_m": 2,
    "tactics_limit": 2,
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

# Mapa de juego (T-305): tiempo sólo de los puntos, plegado en una mitad. Las copia el bloque `<md-constants>` de
# web/report_player/player.js (lo fija un test).
ZONES_CAPTION = "Tiempo por mitad y zona del partido entero, con las pausas incluidas."
PLAY_CAPTION = "Tiempo de juego por zona: sólo cuenta lo que pasa dentro de los puntos, con las dos mitades juntas."
PLAY_SOURCE_LABELS: dict[str, str] = {  # mismas claves que `play_map.PLAY_SOURCES` (lo fija un test)
    "rallies": "rallies detectados",
    "serves": "saques detectados",
    "marks": "marcas del usuario",
}
PLAY_AUTO = rv.PLAY_AUTO
PLAY_UNAVAILABLE: dict[str, str] = {  # motivo de `missing` de las rutas de juego -> frase completa
    "player_absent": "No disponible: no se ha localizado al jugador en ningún momento del partido.",
    "no_ball_events": "No disponible: sin eventos de pelota.",
    "no_ball_presence": "No disponible: no se sabe en qué momentos se ve la pelota.",
    "no_sides": "No disponible: no se indicó qué pareja ocupa cada mitad de la pista.",
    "no_points": "No disponible: no hay ningún punto.",
    "no_play_position": "No disponible: el jugador no tiene ninguna posición dentro de los puntos.",
}
PLAY_HEADER = (
    "Jugador", "Juego en red (s)", "Juego en transición (s)", "Juego en fondo (s)", "Dentro de los puntos (s)",
    "Fuera de los puntos (s)",
)  # fmt: skip
PLAY_OLD_SCHEMA = (
    "Mapa de juego no disponible: este informe no trae el tiempo de juego; vuelve a generarlo con padel analyze."
)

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
    "no_ball_presence": "No disponibles: no se sabe en qué momentos se ve la pelota.",
    "no_sides": "No disponibles: no se indicó qué pareja ocupa cada mitad de la pista.",
}
WE_SCHEMA_10 = "No disponibles: el informe es de una versión anterior a los winners y errores."
NO_PRESENCE = "No disponibles: no se sabe en qué momentos se ve la pelota."

# Vista principal (T-308). Las copia el bloque `<md-constants>` de web/report_player/player.js (lo fija un test).
MAIN_PLAYER_HEADER = ("Jugador", *PLAYER_HEADER[2:])
MAIN_TEAM_HEADER = ("Pareja", *TEAM_HEADER[2:])
PLAYERS_NOTE = (
    "Distancia y velocidades en el suelo, estimadas. Red, transición y fondo: % del tiempo localizado en cada zona."
)
TEAMS_NOTE = (
    "Cobertura aproximada: la zona que ha cubierto la pareja; suele salir algo mayor que la real. Ataque, mixto y "
    "defensa: % del tiempo con los dos localizados."
)
SHOTS_NOTE = (
    "Velocidad de la pelota: horizontal media estimada entre el golpe y el evento siguiente (bote, pared o golpe); "
    "no es velocidad de salida ni 3D."
)
BLIND_SPOTS = (
    "No se ven un reparto de tres contra uno, dos compañeros cambiados entre sí ni las dos parejas enteras "
    "cambiadas: en esos casos los nombres saldrían cambiados sin aviso."
)
DETAILS_TITLE = "Detalles técnicos"

# Táctica (T-321): `## Táctica` en la parte principal y `### Táctica, partido entero` en los detalles. Las copia el bloque
# `<md-constants>` de web/report_player/player.js (lo fija un test). «Fondo» es sólo la zona de T-012 (más de 7 m).
TACTICS_TITLE = "Táctica"
TACTICS_PLAYER_HEADER = ("Jugador", "Demasiado cerca de la red (%)", "Zona ideal (%)", "Lejos de la red (%)")
TACTICS_TEAM_HEADER = (
    "Pareja", "Separación a lo ancho, media (m)", "Demasiado juntos (%)", "En cuerda (%)", "Demasiado separados (%)",
    "Se mueven a la vez al mismo lado (%)",
)  # fmt: skip
TACTICS_PLAYERS_NOTE = (
    "% del tiempo localizado según la distancia a la red: demasiado cerca, a menos de {near_m} m; zona ideal, de "
    "{near_m} a {far_m} m; lejos, a más de {far_m} m. Son reglas orientativas de entrenador, no una nota. No son las "
    "zonas red, transición y fondo de «Jugadores», que cambian a 4 y 7 m de la red."
)
TACTICS_TEAMS_NOTE = (
    "La cuerda: los dos compañeros se mueven como si fueran atados. Separación a lo ancho de la pista, con los dos "
    "localizados: demasiado juntos, a menos de {rope_min_m} m; en cuerda, de {rope_min_m} a {rope_max_m} m; demasiado "
    "separados, a más de {rope_max_m} m. La «Separación media» de «Parejas» es en cualquier dirección. Se mueven a la "
    "vez al mismo lado: % estimado del tiempo en que los dos van de lado hacia el mismo sitio a {joint_speed} m/s o "
    "más. Son reglas orientativas de entrenador."
)
TACTICS_WINDOW_NOTE = "Velocidad a lo ancho: recta en una ventana de {vel_window_s} s."
# rutas dentro de `tactics`, en el orden de las columnas, con la clave de `DECIMALS` de cada una
TACTICS_PLAYER_KEYS = ((("pct", "too_close"), "tactics_pct"), (("pct", "ideal"), "tactics_pct"),
                       (("pct", "back"), "tactics_pct"))
TACTICS_TEAM_KEYS = ((("rope", "mean_sep_m"), "tactics_sep_m"), (("rope", "pct", "narrow"), "tactics_pct"),
                     (("rope", "pct", "on_rope"), "tactics_pct"), (("rope", "pct", "wide"), "tactics_pct"),
                     (("joint", "pct"), "tactics_pct"))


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


def escape_name(name: str) -> str:
    """El nombre con barra invertida delante de cada signo de Markdown o HTML: se lee tal cual."""
    return "".join("\\" + c if c in _ESCAPED else c for c in name)


def _tag(view: rv.View, key: str) -> str:
    """Etiqueta de un jugador o una pareja, con su marca."""
    return view.labels[key] + (f" ({rv.UNRELIABLE})" if key in view.marked else "")


class _Missing:
    """Celdas de la vista principal: «Sin dato» y, aparte, una línea por jugador o pareja y motivo."""

    def __init__(self, view: rv.View, phrases: dict[str, str]):
        self.view, self.phrases, self.lines = view, phrases, []

    def note(self, who: str, reason: str) -> str:
        if reason not in self.phrases:
            raise ValueError(f"vista principal: motivo {reason!r} sin frase")
        line = f"{rv.NO_DATA} de {self.view.labels[who]}: {self.phrases[reason]}."
        if line not in self.lines:
            self.lines.append(line)
        return rv.NO_DATA

    def cell(self, report: dict, who: str, path: tuple[str, ...], key: str | None) -> str:
        value, reason = rv.lookup(report, path)
        return self.note(who, reason) if reason is not None else _fmt(value, key)

    def block(self) -> list[str]:
        return [*self.lines, ""] if self.lines else []


def _main_players(report: dict, view: rv.View) -> list[str]:
    missing = _Missing(view, rv.NO_DATA_PHRASES)
    rows = []
    for pid in report["players"]:
        movement, zones = rv.player_paths(view.scope, pid)
        rows.append([_tag(view, pid)]
                    + [missing.cell(report, pid, (*movement, k), k)
                       for k in ("distance_m", "mean_speed", "max_speed")]
                    + [missing.cell(report, pid, (*zones, z), "zone_pct")
                       for z in ("net", "transition", "defense")])  # fmt: skip
    return ["## Jugadores", "", *_table(MAIN_PLAYER_HEADER, rows), "", *missing.block(), PLAYERS_NOTE, ""]


def _main_teams(report: dict, view: rv.View) -> list[str]:
    missing = _Missing(view, rv.TEAM_NO_DATA_PHRASES)
    rows = []
    for tid in report["teams"]:
        if view.mixed:
            rows.append([_tag(view, tid)] + [rv.NOT_RELIABLE] * (len(MAIN_TEAM_HEADER) - 1))
            continue
        partners, positioning = rv.team_paths(view.scope, tid)
        n_transitions, reason = rv.transition_count(report, positioning)
        rows.append([
            _tag(view, tid),
            missing.cell(report, tid, (*partners, "separation", "mean_m"), "separation_mean_m"),
            missing.cell(report, tid, (*partners, "area_m2"), "area_m2"),
            *[missing.cell(report, tid, (*positioning, "pct", s), "positioning_pct")
              for s in ("attack", "mixed", "defense")],
            missing.note(tid, reason) if reason is not None else str(n_transitions),
        ])  # fmt: skip
    out = ["## Parejas", "", *_table(MAIN_TEAM_HEADER, rows), "", *missing.block(), TEAMS_NOTE]
    if view.old or report["names"] is None:
        members = [f"{tid}: {' y '.join(t['players'])}." for tid, t in report["teams"].items()]
        out += ["", " ".join(members)]
    return [*out, ""]


def _tactics_limits(report: dict) -> dict[str, str]:
    """Los límites de la táctica tal como van en las notas, leídos de `meta.params.tactics`."""
    return {k: _fmt(v, "tactics_limit") for k, v in report["meta"]["params"]["tactics"].items()}


def _main_tactics(report: dict, view: rv.View) -> list[str]:
    """`## Táctica` (T-321): dos tablas del ámbito, sus «Sin dato» y sus notas; nada en un informe anterior a 1.4."""
    if not rv.has_tactics(report):
        return []
    limits = _tactics_limits(report)
    players = _Missing(view, rv.NO_DATA_PHRASES)
    rows = [[_tag(view, pid)] + [players.cell(report, pid, (*rv.tactics_path(view.scope, pid), *path), key)
                                 for path, key in TACTICS_PLAYER_KEYS]
            for pid in report["players"]]
    teams = _Missing(view, rv.TEAM_NO_DATA_PHRASES)
    pairs = []
    for tid in report["teams"]:
        if view.mixed:
            pairs.append([_tag(view, tid)] + [rv.NOT_RELIABLE] * len(TACTICS_TEAM_KEYS))
            continue
        pairs.append([_tag(view, tid)] + [teams.cell(report, tid, (*rv.tactics_path(view.scope, tid), *path), key)
                                          for path, key in TACTICS_TEAM_KEYS])
    return [
        f"## {TACTICS_TITLE}", "",
        *_table(TACTICS_PLAYER_HEADER, rows), "", *players.block(), TACTICS_PLAYERS_NOTE.format(**limits), "",
        *_table(TACTICS_TEAM_HEADER, pairs), "", *teams.block(), TACTICS_TEAMS_NOTE.format(**limits), "",
    ]


def _whole_tactics(report: dict, view: rv.View) -> list[str]:
    """`### Táctica, partido entero`: las dos tablas con «—» en los `null`."""
    if not rv.has_tactics(report):
        return []
    rows = [[_tag(view, pid)] + [_fmt(_get(p["tactics"], *path), key) for path, key in TACTICS_PLAYER_KEYS]
            for pid, p in report["players"].items()]
    pairs = [[_tag(view, tid)] + ([rv.NOT_RELIABLE] * len(TACTICS_TEAM_KEYS) if view.mixed else
                                  [_fmt(_get(t["tactics"], *path), key) for path, key in TACTICS_TEAM_KEYS])
             for tid, t in report["teams"].items()]
    return [
        f"### {TACTICS_TITLE}, partido entero", "",
        *_table(TACTICS_PLAYER_HEADER, rows), "",
        *_table(TACTICS_TEAM_HEADER, pairs), "",
        TACTICS_WINDOW_NOTE.format(**_tactics_limits(report)), "",
    ]


def _ball(report: dict, view: rv.View) -> list[str]:
    """`## Golpes`, `## Rallies` y `## Winners y errores`, o la frase de que no hay pelota."""
    ball = report["ball"]
    if ball["shots"] is None:
        return [rv.BALL_NONE, ""]
    missing = _Missing(view, rv.NO_DATA_PHRASES)
    rows = []
    for pid, p in report["players"].items():
        s = p["shots"]
        base = ("players", pid, "shots")
        rows.append([_tag(view, pid)]
                    + [missing.cell(report, pid, (*base, k), "speed_kmh")
                       for k in ("n_shots", "n_with_speed", "mean_speed_kmh", "max_speed_kmh")]
                    if s is not None else [_tag(view, pid)] + [missing.cell(report, pid, base, None)] * 4)
    out = [
        "## Golpes",
        "",
        *([view.ball_note, ""] if view.ball_note else []),
        *_table(SHOT_HEADER, rows),
        "",
        *missing.block(),
        f"Golpes sin asignar: {ball['shots']['n_unassigned']} de {ball['shots']['n_hits']}. {SHOTS_NOTE}",
        "",
        "## Rallies",
        "",
    ]
    if ball["rallies"] is None:
        out.append(NO_PRESENCE)
    else:
        out += _table(RALLY_HEADER, [[str(len(ball["rallies"]["rallies"]))]])
    return out + _we_section(report, view).rstrip("\n").split("\n") + [""]


def _we_section(report: dict, view: rv.View | None = None) -> str:
    """Sección «Winners y errores» (T-276): copia de las cifras del JSON, sin totales ni restas."""
    view = view or rv.view(report, escape_name)
    head = f"\n## {WE_TITLE}\n\n"
    if report["schema_version"] == "1.0":
        return head + WE_SCHEMA_10 + "\n"
    pts = report["points"]
    if pts is None:
        reason = next(e["reason"] for e in report["missing"] if e["path"] == "/points")
        if reason not in WE_UNAVAILABLE:
            raise ValueError(f"/points: motivo {reason!r} sin frase")
        return head + WE_UNAVAILABLE[reason] + "\n"

    missing = {"players": _Missing(view, rv.NO_DATA_PHRASES), "teams": _Missing(view, rv.TEAM_NO_DATA_PHRASES)}

    def cells(group: str, key: str) -> list[str]:
        we = report[group][key]["winners_errors"]
        if we is None:
            _, reason = rv.lookup(report, (group, key, "winners_errors"))
            return [missing[group].note(key, reason)] * 2
        return [str(we["winners"]), str(we["errors"])]

    rows = [[_tag(view, pid), *cells("players", pid)] for pid in report["players"]]
    rows += [[_tag(view, tid), *([rv.NOT_RELIABLE] * 2 if view.mixed else cells("teams", tid))]
             for tid in report["teams"]]
    reasons = [f"{label} {pts['unattributed'][key]}" for key, label in UNATTRIBUTED_LABELS.items()
               if pts["unattributed"][key] > 0]
    note = (f"Puntos detectados: {pts['n_points']}; atribuidos a un jugador: {pts['n_attributed']}; sin atribuir "
            f"por motivo: {', '.join(reasons) if reasons else 'ninguno'}. {WE_NOTE_TAIL}")
    lines = [*([view.winners_note, ""] if view.winners_note else []), *_table(WE_HEADER, rows), "",
             *missing["players"].lines, *missing["teams"].lines]
    if lines[-1]:
        lines.append("")
    return head + "\n".join(lines) + "\n" + note + "\n"


def _whole_players(report: dict, view: rv.View) -> list[str]:
    rows = []
    for pid, p in report["players"].items():
        mv = p["movement"]
        zp = p["zone_pct"]
        rows.append([
            _tag(view, pid), view.labels[p["team"]],
            _fmt(_get(mv, "distance_m"), "distance_m"),
            _fmt(_get(mv, "mean_speed"), "mean_speed"),
            _fmt(_get(mv, "max_speed"), "max_speed"),
            _fmt(_get(zp, "net"), "zone_pct"),
            _fmt(_get(zp, "transition"), "zone_pct"),
            _fmt(_get(zp, "defense"), "zone_pct"),
        ])  # fmt: skip
    gate = _fmt(report["meta"]["params"]["movement"]["gate_speed"], "gate_speed")
    return [
        "### Jugadores, partido entero",
        "",
        *_table(PLAYER_HEADER, rows),
        "",
        ("Velocidades de jugador: horizontales en el suelo, estimadas del punto de apoyo suavizado; la distancia y la "
         f"máxima no cuentan los desplazamientos más lentos que {gate} m/s (puerta de parada). Red / transición / "
         "fondo: % del tiempo con posición."),
        "",
    ]


def _whole_teams(report: dict, view: rv.View) -> list[str]:
    prm = report["meta"]["params"]
    rows = []
    for tid, t in report["teams"].items():
        pa, po = t["partners"], t["positioning"]
        if view.mixed:
            figures = [rv.NOT_RELIABLE] * (len(TEAM_HEADER) - 2)
        else:
            figures = [
                _fmt(_get(pa, "separation", "mean_m"), "separation_mean_m"),
                _fmt(_get(pa, "area_m2"), "area_m2"),
                _fmt(_get(po, "pct", "attack"), "positioning_pct"),
                _fmt(_get(po, "pct", "mixed"), "positioning_pct"),
                _fmt(_get(po, "pct", "defense"), "positioning_pct"),
                DASH if po is None or all(v is None for v in po["pct"].values()) else str(len(po["transitions"])),
            ]
        rows.append([_tag(view, tid), ", ".join(view.labels[p] for p in t["players"]), *figures])
    note = ""
    if prm["partners"]["area_bias"] == "overestimate":
        note = (
            "Cobertura aproximada: área del casco convexo de las posiciones de los dos compañeros; con ruido de "
            "detección se sobrestima (sesgo de un solo signo). "
        )
    return [
        "### Parejas, partido entero",
        "",
        *_table(TEAM_HEADER, rows),
        "",
        note + "Ataque / mixto / defensa: % del tiempo con dato de los dos. Una transición exige que el estado "
        f"nuevo dure al menos {_fmt(prm['positioning']['min_dwell_s'], 'min_dwell_s')} s; un estado de duración "
        "parecida puede contar o no según el ruido.",
        "",
    ]


def _zones_table(report: dict, view: rv.View) -> list[str]:
    """Tabla de tiempos por mitad y zona (T-284): una fila por jugador, «—» si no tiene `occupancy`."""
    rows = []
    for pid, p in report["players"].items():
        occ = p["occupancy"]
        rows.append([_tag(view, pid)] + [_fmt(_get(occ, "zones_s", s, z), "zones_s") for s, z in ZONES_KEYS])
    return _table(ZONES_HEADER, rows)


def _missing_reason(report: dict, path: str) -> str | None:
    return next((e["reason"] for e in report["missing"] if e["path"] == path), None)


def _play_phrase(reason: str) -> str:
    if reason not in PLAY_UNAVAILABLE:
        raise ValueError(f"mapa de juego: motivo {reason!r} sin frase")
    return PLAY_UNAVAILABLE[reason]


def play_note(report: dict) -> str:
    """Párrafo que encabeza el tiempo de juego (T-305): de dónde salen los puntos y cuánto vídeo cubren, o por qué
    no hay; en un informe 1.0 o 1.1, que hay que volver a generarlo."""
    if report["schema_version"] in ("1.0", "1.1"):
        return PLAY_OLD_SCHEMA
    play = report["play"]
    origin = f"Origen de los puntos: {PLAY_SOURCE_LABELS[play['source']]}."
    auto = [] if play["source"] == "marks" else [PLAY_AUTO]
    if play["n_points"] is None:
        return " ".join([_play_phrase(_missing_reason(report, "/play/n_points")), origin, *auto])
    figures = (f"Puntos: {play['n_points']}; segundos de vídeo dentro de los puntos: "
               f"{_fmt(play['inside_s'], 'play_s')}; fuera: {_fmt(play['outside_s'], 'play_s')}.")
    return " ".join([PLAY_CAPTION, origin, figures, *auto])


def _play_block(report: dict, view: rv.View) -> list[str]:
    """Nota de juego, tabla por jugador y una línea por jugador sin mapa (sólo la nota si no hay puntos)."""
    out = [play_note(report)]
    if report["schema_version"] in ("1.0", "1.1") or report["play"]["n_points"] is None:
        return out
    rows, lines = [], []
    for pid, p in report["players"].items():
        play = p["play"]
        zones = _get(play, "map", "zones_s")
        rows.append([_tag(view, pid)]
                    + [_fmt(_get(zones, z), "play_s") for z in ("net", "transition", "defense")]
                    + [_fmt(_get(play, k), "play_s") for k in ("inside_s", "outside_s")])
        if zones is None:
            path = f"/players/{pid}/play" + ("" if play is None else "/map")
            lines.append(f"- {view.labels[pid]}: {_play_phrase(_missing_reason(report, path))}")
    out += ["", *_table(PLAY_HEADER, rows)]
    return out + (["", *lines] if lines else [])


def reliability_note(report: dict) -> str:
    """Los límites de fiabilidad con los que se ha medido (`meta.params.reliability`) y lo que no se ve."""
    prm = report["meta"]["params"]["reliability"]
    run, mixed, lost = (_fmt(prm[k], "reliability_limit") for k in ("mixed_run_s", "mixed_pct", "no_position_pct"))
    return (f"Se avisa si las parejas salen mezcladas más del {mixed} % del tiempo, contando rachas de {run} s o más, "
            f"o si no se sabe dónde está un jugador más del {lost} % del tiempo. {BLIND_SPOTS}")


def _details(report: dict, view: rv.View) -> list[str]:
    meta = report["meta"]
    out = [
        f"## {DETAILS_TITLE}",
        "",
        (f"Esquema {report['schema_version']} · {meta['n_frames']} fotogramas · "
         f"{_fmt(meta['duration_s'], 'duration_s')} s · {_fmt(meta['fps'], 'fps')} fps"),
        "",
        *_whole_players(report, view),
        *_whole_teams(report, view),
        *_whole_tactics(report, view),
        "### Tiempo por mitad y zona",
        "",
        ZONES_CAPTION,
        "",
        *_zones_table(report, view),
        "",
        "### Tiempo de juego",
        "",
        *_play_block(report, view),
    ]
    if not view.old:
        out += ["", "### Fiabilidad", "", reliability_note(report)]
    return out


def report_markdown(report: dict) -> str:
    """Markdown del informe (valida antes de generar). Estructura y columnas: docs/architecture/match_report.md."""
    validate_report(report)
    view = rv.view(report, escape_name)
    lines = ["# Informe del partido", ""]
    for warning in view.warnings:
        lines += [warning, ""]
    lines += [f"## {rv.SUMMARY_TITLE}", ""]
    for sentence in rv.summary(report, view, _fmt):
        lines += [sentence, ""]
    lines += _main_players(report, view) + _main_teams(report, view) + _main_tactics(report, view)
    lines += _ball(report, view) + _details(report, view)
    return "\n".join(lines) + "\n"
