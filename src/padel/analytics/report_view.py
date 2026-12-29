"""T-308: qué se enseña de un informe de partido y con qué aviso (diseño `docs/designs/T-308.md`, D4).

Sólo stdlib y `padel.types`. Decide el **ámbito** (sólo juego o partido entero), los **avisos**, las **etiquetas**
(nombres o identificadores) y las **marcas** de lo que no es fiable; `report_md` y `match_summary` no deciden nada por su
cuenta y la página repite estas reglas (un test compara sus textos y lo que enseña con el Markdown). Lee el dict de un
informe ya validado, de cualquier versión soportada; no calcula ninguna cifra.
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
    "1.0": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego ni los winners y errores",
    "1.1": "los nombres, las cifras de sólo juego, la fiabilidad ni el mapa de juego",
    "1.2": "los nombres, las cifras de sólo juego ni la fiabilidad",
}
BALL_NONE = "Sin datos de la pelota: no hay golpes, rallies ni winners."
UNRELIABLE = "Poco fiable"  # marca de un jugador o una pareja
NOT_RELIABLE = "No fiable"  # sustituye a toda cifra de pareja con las parejas mezcladas
NO_DATA = "Sin dato"  # `null` en la vista principal
PCT_DECIMALS = 1  # de los porcentajes de los avisos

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
}


@dataclass(frozen=True)
class View:
    scope: str  # "play" | "whole"
    old: bool  # informe anterior a 1.3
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
    return report["schema_version"] in OLD_LISTS


def scope_of(report: dict) -> str:
    """Juego si el informe es 1.3 y tiene puntos; si no, partido entero. No se mezclan."""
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
    head = [OLD_REPORT.format(lista=OLD_LISTS[report["schema_version"]])] if old else []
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


def player_paths(scope: str, pid: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Rutas (`movement`, `zone_pct`) de las cifras del ámbito de un jugador."""
    base = ("players", pid) + (("play",) if scope == "play" else ())
    return (*base, "movement"), (*base, "zone_pct")


def team_paths(scope: str, tid: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Rutas (`partners`, `positioning`) de las cifras del ámbito de una pareja."""
    base = ("teams", tid) + (("play",) if scope == "play" else ())
    return (*base, "partners"), (*base, "positioning")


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
