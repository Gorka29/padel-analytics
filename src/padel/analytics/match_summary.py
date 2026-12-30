"""Resumen del partido en texto con plantillas deterministas (T-268).

Presentador del JSON del informe de partido (T-015, con `points`/`winners_errors` de T-267), como `report_md`: CPU
pura, sólo stdlib, sin LLM ni red (ADR-004), sin visión ni física. **Sólo lee el dict del informe validado**; nunca
recalcula nada ni importa módulos de estadística ni `padel.sim`.

Reglas (docs/INVARIANTS.md, «Resumen en texto del partido»; tabla de plantillas en docs/architecture/match_report.md):

- Cada número del texto es (i) una hoja numérica del informe con los decimales de `DECIMALS` (coma decimal, sin
  separador de miles) o (ii) uno de los recuentos de la lista cerrada `DERIVED`. Ninguna otra aritmética.
  `Sentence.values` declara el origen de cada número, en el orden en que aparece.
- Lo ausente se omite: sección `null` o inexistente (informe 1.0) -> sin frase; cifra `null` -> sin cláusula. Nunca
  «—», «None», «nan» ni frases a medias. No se lee `missing`: la presencia se ve en el propio valor.
- Orden de recorrido fijo (`PLAYER_IDS`, `TEAMS`, lista de rallies/puntos), no el de las claves del dict: el texto de
  `json.loads(report_json(r))` es idéntico al de `r`.
- Velocidad: sólo la de la pelota, siempre «velocidad horizontal media estimada» (ADR-002). Las velocidades de
  jugador no salen.
- Las cifras de selección (máximo de winners, distancia, velocidad, rally más largo, pareja con más puntos) comparan
  los valores del JSON sin redondear: dos cifras redondeadas iguales pueden nombrar sólo al mayor.
- **Ámbito, avisos y nombres (T-308)**, decididos por `report_view`: tras la cabecera, una frase de ámbito y, si toca,
  otra de fiabilidad (sus porcentajes son hojas del informe). Distancia, estados y separación son las del ámbito. Una
  frase con cifras de alguien marcado acaba diciendo de quién son poco fiables. Con las parejas mezcladas no sale
  ninguna cifra de pareja: sin `team_*`, y `result` queda en el número de puntos.
- Los ganadores de punto, winners y errores se repiten tal cual los dice el informe: un reflejo del cristal que haya
  invertido un ganador en T-022 se repite igual (el resumen no mide calidad de detección).
"""

from __future__ import annotations

from dataclasses import dataclass

import padel.analytics.report_view as rv
from padel.analytics.report import validate_report
from padel.types import PLAYER_IDS, TEAMS

KEYS: tuple[str, ...] = (
    "header", "scope", "reliability", "result", "players_we", "rallies", "distance", "team_T1", "team_T2", "speed",
)  # fmt: skip

DERIVED: dict[str, str] = {
    "#points_won/T1": "registros de /points/points/* con point.winner == T1",
    "#points_won/T2": "registros de /points/points/* con point.winner == T2",
    "#points_unknown": "registros de /points/points/* con point.winner == unknown",
    "#n_rallies": "len(/ball/rallies/rallies)",
}

DECIMALS: dict[str, int] = {
    "duration_s": 1,
    "rally_start_s": 1,
    "distance_m": 1,
    "positioning_pct": 1,
    "separation_mean_m": 2,
    "speed_kmh": 1,
    "reliability_pct": rv.PCT_DECIMALS,
}

_OTHER = {"T1": "T2", "T2": "T1"}


@dataclass(frozen=True)
class Value:
    """Origen de un número del texto: puntero RFC 6901 a una hoja, o recuento `#…` de `DERIVED`."""

    source: str
    decimals: int | None


@dataclass(frozen=True)
class Sentence:
    key: str
    text: str
    values: tuple[Value, ...]


def fmt(v, decimals: int | None) -> str:
    """`int` (o `decimals is None`) -> `str(v)`; `float` -> `decimals` decimales con coma, sin separador de miles."""
    if decimals is None or (isinstance(v, int) and not isinstance(v, bool)):
        return str(v)
    return f"{v:.{decimals}f}".replace(".", ",")


# ---------------------------------------------------------------------------------------------------------------
# Acceso al informe
# ---------------------------------------------------------------------------------------------------------------


def _get(d, *path):
    """Valor anidado; `None` si falta una clave o un nodo intermedio es `None`."""
    for p in path:
        if isinstance(d, dict):
            d = d.get(p)
        elif isinstance(d, list) and isinstance(p, int) and 0 <= p < len(d):
            d = d[p]
        else:
            return None
    return d


def _ptr(*path) -> str:
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in path)


Part = tuple[str, tuple[Value, ...]]


def _leaf(report, path: tuple, decimals: int | None) -> Part | None:
    """Texto y origen de una hoja numérica; `None` si es `null` o no existe."""
    v = _get(report, *path)
    if v is None:
        return None
    return fmt(v, decimals), (Value(_ptr(*path), decimals),)


def _count(code: str, n: int) -> Part:
    return str(n), (Value(code, None),)


def _points(report) -> list[dict]:
    return _get(report, "points", "points") or []


def _won(report, team: str) -> int:
    return sum(1 for p in _points(report) if p["point"]["winner"] == team)


def _unknown(report) -> int:
    return sum(1 for p in _points(report) if p["point"]["winner"] == "unknown")


def _plain(text: str) -> Part:
    return text, ()


def _cat(*parts: Part) -> Part:
    return "".join(p[0] for p in parts), tuple(v for p in parts for v in p[1])


def _list(items: list[str]) -> str:
    """«A», «A y B», «A, B y C»."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " y " + items[-1]


def _plural(n: int, sing: str, plur: str) -> str:
    return sing if n == 1 else plur


def _names(view: rv.View, ids) -> list[str]:
    return [view.labels[i] for i in ids]


def _marked(view: rv.View, part: Part, ids) -> Part:
    """`part` (una frase con cifras de `ids`) acabada diciendo cuáles de ellos son poco fiables."""
    who = [view.labels[i] for i in (*PLAYER_IDS, *TEAMS) if i in ids and i in view.marked]
    if not who:
        return part
    return _cat(part, _plain(f" Son poco fiables las cifras de {_join(who)}."))


def _join(labels: list[str]) -> str:
    """Como `_list`, pero con «;» entre parejas nombradas, que ya llevan una «y»."""
    return "; ".join(labels) if any(" y " in x for x in labels) else _list(labels)


def _team_title(report, view: rv.View, team: str) -> str:
    """«T1 (P1, P2)» sin nombres; con ellos, «Ana y Bea»."""
    if view.labels[team] != team:
        return view.labels[team]
    return f"{team} ({_list(list(_get(report, 'teams', team, 'players')))})"


def _argmax(vals: dict[str, float]) -> list[str]:
    """Claves con el máximo exacto (sin redondear), en el orden de inserción."""
    top = max(vals.values())
    return [k for k, v in vals.items() if v == top]


# ---------------------------------------------------------------------------------------------------------------
# Plantillas
# ---------------------------------------------------------------------------------------------------------------


def _header(report, view: rv.View) -> Part | None:
    return _cat(_plain("Resumen del partido: "), _leaf(report, ("meta", "duration_s"), DECIMALS["duration_s"]),
                _plain(" s analizados."))  # fmt: skip


def _scope(report, view: rv.View) -> Part | None:
    notes = (view.ball_note, view.winners_note)
    return _plain(" ".join([*view.scope_warnings, *(n for n in notes if n)]))


def _reliability(report, view: rv.View) -> Part | None:
    """Los mismos textos que la página; los porcentajes, hojas del bloque del ámbito que se enseña."""
    if not view.reliability_warnings:
        return None
    base = ("reliability", "play" if view.scope == "play" else "match")
    paths = [(*base, "mixed_pct")] if view.mixed else []
    paths += [(*base, "players", pid, "no_position_pct")
              for pid in PLAYER_IDS if _get(report, *base, "players", pid, "low")]
    values = tuple(Value(_ptr(*p), DECIMALS["reliability_pct"]) for p in paths)
    return " ".join(view.reliability_warnings), values


def _result(report, view: rv.View) -> Part | None:
    pts = report.get("points")
    if pts is None:
        return None
    n = pts["n_points"]
    if n == 0:
        return _plain("No se detectó ningún punto.")
    if view.mixed:
        return _cat(_plain("Puntos jugados: "), _leaf(report, ("points", "n_points"), None), _plain("."))
    w1, w2, unk = _won(report, "T1"), _won(report, "T2"), _unknown(report)
    t1, t2 = _names(view, ("T1", "T2"))
    parts = [
        _plain(f"Resultado por puntos: {t1} "), _count("#points_won/T1", w1),
        _plain(f", {t2} "), _count("#points_won/T2", w2),
        _plain(", de "), _leaf(report, ("points", "n_points"), None),
        _plain(" " + _plural(n, "punto jugado", "puntos jugados")),
    ]  # fmt: skip
    if unk > 0:
        parts += [_plain(" ("), _count("#points_unknown", unk), _plain(" sin ganador conocido)")]
    if w1 == w2:
        parts.append(_plain("; empate."))
    else:
        top = "T1" if w1 > w2 else "T2"
        parts.append(_plain(f"; ganó más puntos {_team_title(report, view, top)}."))
    return _marked(view, _cat(*parts), ("T1", "T2"))


def _top_phrase(report, view, field: str, label_top: str, label_none: str, mentioned: set[str]) -> Part | None:
    vals = {}
    for pid in PLAYER_IDS:
        v = _get(report, "players", pid, "winners_errors", field)
        if v is not None:
            vals[pid] = v
    if not vals:
        return None
    top = _argmax(vals)
    if vals[top[0]] == 0:
        return _plain(label_none)
    num = _leaf(report, ("players", top[0], "winners_errors", field), None)
    suffix = " cada uno" if len(top) > 1 else ""
    mentioned.update(top)
    return _cat(_plain(f"{label_top} {_list(_names(view, top))} ("), num, _plain(suffix + ")."))


def _players_we(report, view: rv.View) -> Part | None:
    pts = report.get("points")
    if pts is None or pts["n_points"] == 0:
        return None
    ids: set[str] = set()
    w = _top_phrase(report, view, "winners", "Más winners:", "Ningún jugador tiene winners atribuidos.", ids)
    e = _top_phrase(report, view, "errors", "Más errores:", "Ningún jugador tiene errores atribuidos.", ids)
    parts = [p for p in (w, e) if p is not None]
    if not parts:
        return None
    out = parts[0]
    for p in parts[1:]:
        out = _cat(out, _plain(" "), p)
    return _marked(view, out, ids)


def _rallies(report, view: rv.View) -> Part | None:
    rl = _get(report, "ball", "rallies", "rallies")
    if rl is None:
        return None
    if not rl:
        return _plain("No se detectó ningún rally.")
    # más largo: máximo n_hits y, a igualdad, el que empieza antes
    i = min(range(len(rl)), key=lambda k: (-rl[k]["n_hits"], rl[k]["start"]))
    hits = rl[i]["n_hits"]
    golpes = _plural(hits, "golpe", "golpes")
    n_hits = _leaf(report, ("ball", "rallies", "rallies", i, "n_hits"), None)
    start = _leaf(report, ("ball", "rallies", "rallies", i, "start"), DECIMALS["rally_start_s"])
    if len(rl) == 1:
        return _cat(_plain("Rallies: "), _count("#n_rallies", 1), _plain(", de "), n_hits,
                    _plain(f" {golpes}, que empezó a los "), start, _plain(" s."))  # fmt: skip
    return _cat(_plain("Rallies: "), _count("#n_rallies", len(rl)), _plain("; el más largo, de "), n_hits,
                _plain(f" {golpes}, empezó a los "), start, _plain(" s."))  # fmt: skip


def _distance(report, view: rv.View) -> Part | None:
    vals, items = {}, []
    for pid in PLAYER_IDS:
        path = (*rv.player_paths(view.scope, pid)[0], "distance_m")
        v = _get(report, *path)
        if v is not None:
            vals[pid] = v
            items.append(_cat(_plain(f"{view.labels[pid]} "), _leaf(report, path, DECIMALS["distance_m"]),
                              _plain(" m")))  # fmt: skip
    if not vals:
        return None
    body = items[0]
    for k, it in enumerate(items[1:], start=1):
        body = _cat(body, _plain(" y " if k == len(items) - 1 else ", "), it)
    out = _cat(_plain("Distancia recorrida en el suelo: "), body)
    if len(vals) > 1:
        out = _cat(out, _plain(f"; la mayor, {_list(_names(view, _argmax(vals)))}"))
    return _marked(view, _cat(out, _plain(".")), set(vals))


def _team(report, view: rv.View, team: str) -> Part | None:
    if view.mixed:
        return None
    rival = _OTHER[team]
    ids = {team}
    clauses: list[Part] = []
    pts = report.get("points")
    if pts is not None and pts["n_points"] > 0:
        won = _won(report, team)
        c = _cat(_plain("ganó "), _count(f"#points_won/{team}", won),
                 _plain(" " + _plural(won, "punto", "puntos")))  # fmt: skip
        mine = _get(report, "teams", team, "winners_errors")
        theirs = _get(report, "teams", rival, "winners_errors")
        if mine is not None and theirs is not None:
            attributed = mine["winners"] + theirs["errors"]
            if won < attributed:
                raise ValueError(
                    f"informe incoherente: {team} ganó {won} puntos pero winners propios + errores de {rival} "
                    f"suman {attributed}"
                )
            ids.add(rival)
            c = _cat(c, _plain(" (winners propios: "), _leaf(report, ("teams", team, "winners_errors", "winners"), None),
                     _plain(f"; errores de {view.labels[rival]}: "),
                     _leaf(report, ("teams", rival, "winners_errors", "errors"), None))  # fmt: skip
            if won > attributed:
                c = _cat(c, _plain("; el resto, sin atribuir a un jugador"))
            c = _cat(c, _plain(")"))
        clauses.append(c)
    partners, positioning = rv.team_paths(view.scope, team)
    pct = [_leaf(report, (*positioning, "pct", k), DECIMALS["positioning_pct"])
           for k in ("attack", "mixed", "defense")]  # fmt: skip
    if all(p is not None for p in pct):
        clauses.append(_cat(_plain("en ataque el "), pct[0], _plain(" % del tiempo con dato de los dos, mixta el "),
                            pct[1], _plain(" % y en defensa el "), pct[2], _plain(" %")))  # fmt: skip
    sep = _leaf(report, (*partners, "separation", "mean_m"), DECIMALS["separation_mean_m"])
    if sep is not None:
        clauses.append(_cat(_plain("separación media entre compañeros de "), sep, _plain(" m")))
    if not clauses:
        return None
    out = _plain(f"{_team_title(report, view, team)}: ")
    for k, c in enumerate(clauses):
        out = _cat(out, _plain("; ") if k else _plain(""), c)
    return _marked(view, _cat(out, _plain(".")), ids)


def _speed(report, view: rv.View) -> Part | None:
    vals = {}
    for pid in PLAYER_IDS:
        v = _get(report, "players", pid, "shots", "max_speed_kmh")
        if v is not None:
            vals[pid] = v
    if not vals:
        return None
    top = _argmax(vals)
    num = _leaf(report, ("players", top[0], "shots", "max_speed_kmh"), DECIMALS["speed_kmh"])
    who = _list(_names(view, top))
    return _marked(view, _cat(
        _plain("Golpe con la velocidad horizontal media estimada más alta: "), num,
        _plain(f" km/h, de {who} (media entre el golpe y el evento siguiente; no es velocidad de salida)."),
    ), set(top))  # fmt: skip


_BUILDERS = {
    "header": _header,
    "scope": _scope,
    "reliability": _reliability,
    "result": _result,
    "players_we": _players_we,
    "rallies": _rallies,
    "distance": _distance,
    "team_T1": lambda r, v: _team(r, v, "T1"),
    "team_T2": lambda r, v: _team(r, v, "T2"),
    "speed": _speed,
}


def summary_sentences(report: dict) -> tuple[Sentence, ...]:
    """Frases del resumen en el orden de `KEYS` (sólo las que salen). `ValueError` si el informe no vale."""
    validate_report(report)
    view = rv.view(report)
    out = []
    for key in KEYS:
        part = _BUILDERS[key](report, view)
        if part is not None:
            out.append(Sentence(key, part[0], part[1]))
    return tuple(out)


def summary_text(report: dict) -> str:
    """Una frase por línea, acabado en salto de línea. Determinista."""
    return "".join(s.text + "\n" for s in summary_sentences(report))
