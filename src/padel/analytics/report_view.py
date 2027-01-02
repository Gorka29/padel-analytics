"""T-308: qué se enseña de un informe de partido y con qué aviso (diseño `docs/designs/T-308.md`, D4).

Sólo stdlib y `padel.types`. Decide el **ámbito** (sólo juego o partido entero), los **avisos**, las **etiquetas**
(nombres o identificadores) y las **marcas** de lo que no es fiable; `report_md` y `match_summary` no deciden nada por su
cuenta y la página repite estas reglas (un test compara sus textos y lo que enseña con el Markdown). Lee el dict de un
informe ya validado, de cualquier versión soportada; no calcula ninguna cifra. El resumen de arriba (T-310) sólo compara
las cifras para elegir la frase.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from padel.types import PLAYER_IDS, TEAMS

SCOPE_PLAY = "Cifras de sólo juego: cuenta lo que pasa dentro de los puntos."
PLAY_AUTO = (
    "Los puntos se han detectado automáticamente: faltan puntos y se cuelan pausas, así que los totales pueden "
    "quedarse cortos o pasarse."
)
SCOPE_WHOLE = "Cifras del partido entero: incluyen las pausas entre puntos."
MIXED = (
    "Las dos parejas salen mezcladas durante el {mixed_pct} % del tiempo: los datos de los cuatro jugadores son poco "
    "fiables y no se dan cifras de pareja."
)
LOW = (
    "No se sabe dónde está {nombre} durante el {no_position_pct} % del tiempo: sus datos y los de la pareja {pareja} "
    "son poco fiables."
)
# Con ámbito de juego, lo que no es de sólo juego se dice junto a su cifra (no en los avisos de arriba)
BALL_WHOLE = "Golpes y rallies cuentan todo el vídeo, no sólo los puntos."
WINNERS_NOT_MARKS = (
    "Los puntos detectados, los winners y los errores salen de la detección automática, no de las marcas del usuario: "
    "el número de puntos puede no coincidir."
)
OLD_REPORT = "Este informe es de una versión anterior: no trae {lista}. Vuelve a generarlo."
OLD_LISTS: dict[str, str] = {  # versión del informe -> lo que no trae
    "1.0": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego, los winners y errores ni la táctica",
    "1.1": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego ni la táctica",
    "1.2": "los nombres, las cifras de sólo juego, la fiabilidad ni la táctica",
    "1.3": "la táctica (distancia a la red y separación de la pareja a lo ancho)",
}
# Informes sin nombres, cifras de juego, fiabilidad ni resumen (T-321: un 1.3 avisa por la táctica y conserva todo)
BASIC_VERSIONS = ("1.0", "1.1", "1.2")
BALL_NONE = "Sin datos de la pelota: no hay golpes, rallies ni winners."
UNRELIABLE = "Poco fiable"  # marca de un jugador o una pareja
NOT_RELIABLE = "No fiable"  # sustituye a toda cifra de pareja con las parejas mezcladas
NO_DATA = "Sin dato"  # `null` en la vista principal
PCT_DECIMALS = 1  # de los porcentajes de los avisos

# Resumen de arriba (T-310): una o dos frases. La página repite textos, límites y reglas (un test compara los textos)
SUMMARY_TITLE = "Resumen"
SUMMARY_PLAY = "En los puntos"
SUMMARY_WHOLE = "En todo el partido, pausas incluidas"
DISTANCE_ONE = "{ambito}, quien más distancia ha recorrido es {nombre}: {metros} m."
DISTANCE_SOME = "{ambito}, quienes más distancia han recorrido son {lista}, con una distancia parecida."
DISTANCE_ALL = "{ambito}, los cuatro han recorrido una distancia parecida: {lista}."
DISTANCE_ITEM = "{nombre} ({metros} m)"
ATTACK_ONE = "{ambito}, la pareja que más ha atacado es {pareja}: {pct} % del tiempo."
ATTACK_SIMILAR = (
    "{ambito}, las dos parejas han atacado parecido: {pareja1}, {pct1} % del tiempo, y {pareja2}, {pct2} %."
)
NO_DISTANCE = "No se puede saber quién ha recorrido más distancia: {motivo}."
NO_ATTACK = "No se puede saber qué pareja ha atacado más: {motivo}."
NO_SUMMARY = "No se puede saber quién ha recorrido más distancia ni qué pareja ha atacado más: {motivo}."
WHY_OLD = "este informe es de una versión anterior y no dice si sus datos son fiables"
WHY_MIXED = "las dos parejas salen mezcladas"
WHY_NO_DISTANCE = "falta la distancia de {lista}"
WHY_NO_ATTACK = "falta el dato de ataque de {lista}"
WHY_UNRELIABLE = "los datos de {lista} son poco fiables"
SIMILAR_DISTANCE = 0.05  # fracción del máximo: quien queda a esta distancia o menos sale como parecido
SIMILAR_ATTACK = 5.0  # puntos de porcentaje
ROUNDING = 1e-9  # que un «justo 5» no falle por el redondeo binario

NO_DATA_PHRASES: dict[str, str] = {  # motivo de `missing` -> por qué no hay dato de un jugador
    "player_absent": "no se le ha localizado en ningún momento",
    "no_points": "no hay ningún punto",
    "no_play_position": "no se le ha localizado dentro de los puntos",
    "no_time": "no se le ha localizado el tiempo suficiente",
    "no_moving_samples": "no se le ha visto en movimiento el tiempo suficiente",
    "no_shot_speed": "ningún golpe suyo permite estimar la velocidad",
    "no_ball_events": "no hay datos de la pelota",
}
TEAM_NO_DATA_PHRASES: dict[str, str] = {  # lo mismo para una pareja
    **NO_DATA_PHRASES,
    "player_absent": "a uno de los dos no se le ha localizado en ningún momento",
    "no_play_position": "a uno de los dos no se le ha localizado dentro de los puntos",
    "no_common_frames": "los dos nunca están localizados a la vez",
    "no_pair_data": "los dos nunca están localizados a la vez",
    "no_pair_velocity": "los dos nunca están localizados a la vez el tiempo suficiente",
}


@dataclass(frozen=True)
class View:
    scope: str  # "play" | "whole"
    old: bool  # informe anterior a 1.3 (`BASIC_VERSIONS`)
    warnings: tuple[str, ...]  # en orden: versión, ámbito, parejas mezcladas, jugadores sin posición
    scope_warnings: tuple[str, ...]  # los de ámbito, dentro de `warnings`
    reliability_warnings: tuple[str, ...]  # los de fiabilidad, dentro de `warnings`
    labels: dict[str, str]  # P1-P4 y T1, T2 -> cómo se llaman
    marked: frozenset[str]  # ids con «Poco fiable»
    mixed: bool  # toda cifra de pareja es «No fiable»
    ball_note: str | None  # `BALL_WHOLE`, junto a golpes y rallies, o `None` si no toca
    winners_note: str | None  # `WINNERS_NOT_MARKS`, junto a winners y errores, o `None` si no toca


def fmt_pct(v: float) -> str:
    return f"{v:.{PCT_DECIMALS}f}".replace(".", ",")


def is_old(report: dict) -> bool:
    return report["schema_version"] in BASIC_VERSIONS


def has_tactics(report: dict) -> bool:
    """El informe trae la táctica (1.4 en adelante): no le falta nada que se recupere volviendo a generarlo."""
    return report["schema_version"] not in OLD_LISTS


def scope_of(report: dict) -> str:
    """Juego si el informe es 1.3 o posterior y tiene puntos; si no, partido entero. No se mezclan."""
    if not is_old(report) and report["play"]["n_points"]:
        return "play"
    return "whole"


def labels(report: dict, name: Callable[[str], str] = str) -> dict[str, str]:
    """«Ana» y «Ana y Bea» con nombres; sin ellos (o en un informe anterior), los identificadores."""
    names = None if is_old(report) else report["names"]
    if names is None:
        return {k: k for k in (*PLAYER_IDS, *TEAMS)}
    out = {pid: name(names[pid]) for pid in PLAYER_IDS}
    for tid, members in TEAMS.items():
        out[tid] = " y ".join(out[p] for p in report["teams"][tid]["players"] or members)
    return out


def view(report: dict, name: Callable[[str], str] = str) -> View:
    """`name` transforma cada nombre antes de usarlo en etiquetas y avisos (el Markdown los escapa)."""
    old, scope, label = is_old(report), scope_of(report), labels(report, name)
    version = report["schema_version"]
    head = [OLD_REPORT.format(lista=OLD_LISTS[version])] if version in OLD_LISTS else []
    if scope == "play":
        scope_warnings = [SCOPE_PLAY] + ([] if report["play"]["source"] == "marks" else [PLAY_AUTO])
    else:
        scope_warnings = [SCOPE_WHOLE]
    block = None if old else report["reliability"]["play" if scope == "play" else "match"]
    reliability_warnings: list[str] = []
    marked: set[str] = set()
    mixed = False
    if block is not None:
        mixed = block["mixed"]
        if mixed:
            reliability_warnings.append(MIXED.format(mixed_pct=fmt_pct(block["mixed_pct"])))
            marked |= {*PLAYER_IDS, *TEAMS}
        for tid, members in TEAMS.items():
            for pid in members:
                if block["players"][pid]["low"]:
                    marked |= {pid, tid}
        reliability_warnings += [
            LOW.format(nombre=label[pid], no_position_pct=fmt_pct(block["players"][pid]["no_position_pct"]),
                       pareja=label[tid])
            for tid, members in TEAMS.items() for pid in members if block["players"][pid]["low"]
        ]
    play = scope == "play"
    ball_note = BALL_WHOLE if play and report["ball"]["shots"] is not None else None
    marks_and_points = play and report["play"]["source"] == "marks" and report["points"] is not None
    return View(
        scope=scope,
        old=old,
        warnings=tuple(head + scope_warnings + reliability_warnings),
        scope_warnings=tuple(scope_warnings),
        reliability_warnings=tuple(reliability_warnings),
        labels=label,
        marked=frozenset(marked),
        mixed=mixed,
        ball_note=ball_note,
        winners_note=WINNERS_NOT_MARKS if marks_and_points else None,
    )


def _listed(items: list[str]) -> str:
    """«A», «A y B», «A, B y C»."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " y " + items[-1]


def _compared(report: dict, view: View, paths: dict[str, tuple[str, ...]], why_missing: str):
    """`(valores, None, False)` si se pueden comparar; si no, `(None, motivo, ¿por poco fiables?)`: primero las cifras
    que faltan y después los marcados (nunca los demás)."""
    values = {key: lookup(report, path)[0] for key, path in paths.items()}
    missing = [view.labels[key] for key, value in values.items() if value is None]
    if missing:
        return None, why_missing.format(lista=_listed(missing)), False
    marked = [view.labels[key] for key in values if key in view.marked]
    if marked:
        return None, WHY_UNRELIABLE.format(lista=_listed(marked)), True
    return values, None, False


def summary(report: dict, view: View, fmt: Callable[[object, str], str]) -> tuple[str, ...]:
    """Una o dos frases: quién recorrió más distancia y qué pareja atacó más, con las cifras del ámbito de `view`.

    No calcula ni publica ninguna cifra: compara las del JSON para elegir la frase. `fmt(valor, clave)` es el formato
    del Markdown, para que la cifra salga como en su tarjeta. Si a un comparado le falta la cifra o está marcado, o el
    informe es anterior a 1.3, la frase dice que no se puede saber y por qué. El orden es siempre P1–P4 y T1, T2.
    """
    if view.old:
        return (NO_SUMMARY.format(motivo=WHY_OLD),)
    if view.mixed:
        return (NO_SUMMARY.format(motivo=WHY_MIXED),)
    distance, no_distance, distance_marked = _compared(
        report, view, {pid: (*player_paths(view.scope, pid)[0], "distance_m") for pid in PLAYER_IDS}, WHY_NO_DISTANCE)
    attack, no_attack, attack_marked = _compared(
        report, view, {tid: (*team_paths(view.scope, tid)[1], "pct", "attack") for tid in TEAMS}, WHY_NO_ATTACK)
    if no_distance and no_attack:
        # con los dos por poco fiables basta el de los jugadores: el de su pareja sale de ellos
        reasons = [no_distance] if distance_marked and attack_marked else [no_distance, no_attack]
        return (NO_SUMMARY.format(motivo="; ".join(reasons)),)

    scope = SUMMARY_PLAY if view.scope == "play" else SUMMARY_WHOLE
    if no_distance:
        first = NO_DISTANCE.format(motivo=no_distance)
    else:
        top = max(distance.values())
        near = [pid for pid, v in distance.items() if top - v <= SIMILAR_DISTANCE * top + ROUNDING]
        if len(near) == 1:
            first = DISTANCE_ONE.format(ambito=scope, nombre=view.labels[near[0]],
                                        metros=fmt(distance[near[0]], "distance_m"))
        else:
            items = _listed([DISTANCE_ITEM.format(nombre=view.labels[pid], metros=fmt(distance[pid], "distance_m"))
                             for pid in near])
            template = DISTANCE_ALL if len(near) == len(PLAYER_IDS) else DISTANCE_SOME
            first = template.format(ambito=scope, lista=items)
    if no_attack:
        second = NO_ATTACK.format(motivo=no_attack)
    else:
        a, b = attack
        if abs(attack[a] - attack[b]) <= SIMILAR_ATTACK + ROUNDING:
            second = ATTACK_SIMILAR.format(ambito=scope, pareja1=view.labels[a], pct1=fmt(attack[a], "positioning_pct"),
                                           pareja2=view.labels[b], pct2=fmt(attack[b], "positioning_pct"))
        else:
            best = a if attack[a] > attack[b] else b
            second = ATTACK_ONE.format(ambito=scope, pareja=view.labels[best],
                                       pct=fmt(attack[best], "positioning_pct"))
    return (first, second)


def player_paths(scope: str, pid: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Rutas (`movement`, `zone_pct`) de las cifras del ámbito de un jugador."""
    base = ("players", pid) + (("play",) if scope == "play" else ())
    return (*base, "movement"), (*base, "zone_pct")


def team_paths(scope: str, tid: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Rutas (`partners`, `positioning`) de las cifras del ámbito de una pareja."""
    base = ("teams", tid) + (("play",) if scope == "play" else ())
    return (*base, "partners"), (*base, "positioning")


def tactics_path(scope: str, key: str) -> tuple[str, ...]:
    """Ruta de la táctica del ámbito de un jugador (`P1`…) o de una pareja (`T1`, `T2`)."""
    base = ("players" if key in PLAYER_IDS else "teams", key)
    return (*base, *(("play",) if scope == "play" else ()), "tactics")


def transition_count(report: dict, positioning) -> tuple[int | None, str | None]:
    """`(nº de transiciones, None)`, o `(None, motivo)` si no hay posicionamiento o ningún % de estado tiene dato: una
    pareja que nunca está al completo no tiene «0» transiciones, no tiene dato."""
    transitions, reason = lookup(report, (*positioning, "transitions"))
    if reason is not None:
        return None, reason
    pct = [lookup(report, (*positioning, "pct", s)) for s in ("attack", "mixed", "defense")]
    if all(value is None for value, _ in pct):
        return None, pct[0][1]
    return len(transitions), None


def lookup(report: dict, path) -> tuple[object, str | None]:
    """`(valor, None)`; si el nodo o uno de sus padres es `null`, `(None, motivo)` según `missing`."""
    node = report
    for i, key in enumerate(path):
        node = node[key]
        if node is None:
            pointer = "/" + "/".join(path[: i + 1])
            reason = next((e["reason"] for e in report["missing"] if e["path"] == pointer), None)
            if reason is None:
                raise ValueError(f"{pointer}: null sin motivo en missing")
            return None, reason
    return node, None
