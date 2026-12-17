"""Marcador propuesto y revisión humana (T-023, ADR-009).

Consume el JSON de T-022 (`points_to_dict`) y, opcionalmente, los `side_changes` del tracker y un fichero de
correcciones de una persona. Produce el marcador punto a punto, la lista de puntos «a revisar» y las incoherencias de
cambios de lado. CPU pura, sólo biblioteca estándar, sin RNG ni reloj: mismas entradas, mismos bytes. No importa
`padel.sim` ni lee `sim_truth`.

Reglamento usado (formato fijo salvo las dos opciones de `MatchFormat`):

- Juego: gana quien llega a 4 puntos con diferencia ≥ 2; con punto de oro, a 40-40 el siguiente punto gana (no hay
  ventaja). Set: 6 juegos con diferencia ≥ 2 (o 7-5); a 6-6, tie-break a 7 con diferencia de 2 (el set queda 7-6).
  Mejor de 3 sets; el tercero es normal o un super tie-break a 10 con diferencia de 2 (se guarda como 1-0).
- Cambios de lado (FIP): tras el juego que deja impar el total de juegos del set (el tie-break cuenta como el juego
  13) y, dentro de un tie-break o super tie-break, cada vez que la suma de puntos es múltiplo de 6, salvo si ese
  punto cierra el tie-break (entonces vale la regla del set). Nunca tras el último punto del partido.

Revisión humana: un punto con ganador «unknown» o cuya regla de T-022 está en `LOW_CONFIDENCE_RULES` queda «a
revisar». Un `unknown` sin corregir **no suma**. Las correcciones (pareja ganadora o `void`) se aplican y el marcador
se recalcula entero. La lista de baja confianza es de diseño (reglas cuyo ganador sale de un supuesto físico o de un
golpe inferido); no se ajusta a ningún escenario.

Límites: el marcador nunca se corrige solo. Los cambios de lado dependen sólo del número de juegos y de los puntos
del tie-break, así que un juego con el ganador cambiado que no mueve ningún descanso con cambio no es observable por
los lados.
"""

# ruff: noqa: TRY004  (el diseño fija `ValueError` para toda entrada inválida, también de tipo)
from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from padel.analytics.points import _EVIDENCE as _POINT_RULES
from padel.tracking.players import SideChange

GAMES_PER_SET = 6
TIEBREAK_TO = 7
SUPER_TIEBREAK_TO = 10
SETS_TO_WIN = 2
SCHEMA_VERSION = "1.0"
LOW_CONFIDENCE_RULES = frozenset({"first_bounce_lost", "first_bounce_lost_wall", "second_bounce_lost",
                                  "net_after_wall"})
REVIEW_REASONS = ("unknown_winner", "low_confidence_rule")
INCOHERENCE_KINDS = ("missing_side_change", "unexpected_side_change", "points_after_end")

_FINAL_SETS = ("normal", "super_tiebreak")
_PAIRS = ("T1", "T2")
_NAMES = ("0", "15", "30", "40")
_CORR_WINNERS = ("T1", "T2", "void")


@dataclass(frozen=True)
class MatchFormat:
    golden_point: bool = True
    final_set: str = "normal"  # "normal" | "super_tiebreak"


@dataclass
class Play:
    """Resultado de `play`. `states[i]` es None si el punto no suma o llega tras el final."""

    states: list[dict | None]
    after_end: list[bool]
    games: list[dict]
    sets: list[dict]
    finished: bool
    winner: str | None
    sets_won: list[int]
    break_after: list[int] = field(default_factory=list)  # ids de punto tras los que toca cambiar de lado
    current: dict | None = None


def _check_format(fmt: MatchFormat) -> None:
    if not isinstance(fmt, MatchFormat):
        raise ValueError(f"fmt debe ser MatchFormat: {fmt!r}")
    if not isinstance(fmt.golden_point, bool):
        raise ValueError(f"golden_point debe ser bool: {fmt.golden_point!r}")
    if fmt.final_set not in _FINAL_SETS:
        raise ValueError(f"final_set desconocido: {fmt.final_set!r}")


def _display(mode: str, gp: Sequence[int], golden: bool) -> str:
    if mode != "game":
        return f"{gp[0]}-{gp[1]}"
    a, b = gp
    if not golden and a >= 3 and b >= 3:
        return "40-40" if a == b else ("AD-40" if a > b else "40-AD")
    return f"{_NAMES[a]}-{_NAMES[b]}"


def play(winners: Sequence[str | None], fmt: MatchFormat) -> Play:
    """Aplica los ganadores (`"T1"`, `"T2"` o None = no suma) al formato. Ver el docstring del módulo."""
    _check_format(fmt)
    sets_won = [0, 0]
    closed_sets: list[dict] = []
    games: list[dict] = []
    set_games = [0, 0]
    gp = [0, 0]
    finished = False
    match_winner: str | None = None
    first_pt: int | None = None
    states: list[dict | None] = []
    after_end: list[bool] = []
    breaks: list[int] = []

    def next_mode() -> str:
        return "super_tiebreak" if fmt.final_set == "super_tiebreak" and sets_won == [1, 1] else "game"

    mode = next_mode()
    for i, w in enumerate(winners):
        if w not in ("T1", "T2", None):
            raise ValueError(f"ganador inválido en el punto {i}: {w!r}")
        if finished:
            after_end.append(True)
            states.append(None)
            continue
        after_end.append(False)
        if w is None:
            states.append(None)
            continue
        k = 0 if w == "T1" else 1
        if first_pt is None:
            first_pt = i
        set_no = len(closed_sets) + 1
        game_no = sum(set_games) + 1 if mode != "super_tiebreak" else 1
        game_index = len(games)
        gp[k] += 1
        a, b = gp[k], gp[1 - k]
        if mode == "game":
            closed = a >= 4 if fmt.golden_point else (a >= 4 and a - b >= 2)
        else:
            target = TIEBREAK_TO if mode == "tiebreak" else SUPER_TIEBREAK_TO
            closed = a >= target and a - b >= 2
        change = False
        if not closed:
            if mode != "game" and sum(gp) % 6 == 0:
                change = True
        else:
            n_before = sum(set_games)
            tb_pts = list(gp) if mode != "game" else None
            set_games[k] += 1
            games.append({"index": game_index, "set": set_no, "number": game_no, "winner": w,
                          "first_point": first_pt, "last_point": i, "mode": mode, "games_after": list(set_games)})
            first_pt = None
            gp = [0, 0]
            ga, gb = set_games[k], set_games[1 - k]
            set_closed = mode != "game" or (ga >= GAMES_PER_SET and ga - gb >= 2)
            if set_closed:
                closed_sets.append({"games": list(set_games), "tiebreak_points": tb_pts, "winner": w})
                sets_won[k] += 1
                set_games = [0, 0]
                if sets_won[k] >= SETS_TO_WIN:
                    finished = True
                    match_winner = w
                mode = next_mode()
            elif set_games == [GAMES_PER_SET, GAMES_PER_SET]:
                mode = "tiebreak"
            if not finished and (n_before + 1) % 2 == 1:
                change = True
        if change:
            breaks.append(i)
        states.append({
            "set": set_no, "game": game_no, "game_index": game_index, "change_ends_after": change,
            "score": {"sets": [list(s["games"]) for s in closed_sets], "games": list(set_games),
                      "points": list(gp), "display": _display(mode, gp, fmt.golden_point), "mode": mode},
        })
    current = next((s["score"] for s in reversed(states) if s is not None), None)
    return Play(states=states, after_end=after_end, games=games, sets=closed_sets, finished=finished,
                winner=match_winner, sets_won=list(sets_won), break_after=breaks, current=current)


# --------------------------------------------------------------------------- correcciones


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_corrections(obj: Mapping, points_doc: Mapping) -> dict[int, str]:
    """Valida el JSON de correcciones contra `points_doc`; `ValueError` ante cualquier fallo (nada a medias)."""
    if not isinstance(obj, Mapping):
        raise ValueError("las correcciones deben ser un objeto JSON")
    extra = set(obj) - {"schema_version", "corrections"}
    if extra or "schema_version" not in obj or "corrections" not in obj:
        raise ValueError(f"claves inválidas en las correcciones: {sorted(map(str, extra))}")
    ver = obj["schema_version"]
    if not isinstance(ver, str) or not ver.startswith("1."):
        raise ValueError(f"schema_version no soportada: {ver!r}")
    items = obj["corrections"]
    if not isinstance(items, list):
        raise ValueError("`corrections` debe ser una lista")
    pts = _check_points(points_doc)
    out: dict[int, str] = {}
    for c in items:
        if not isinstance(c, Mapping) or set(c) != {"point", "start", "winner"}:
            raise ValueError(f"corrección inválida (claves point, start, winner): {c!r}")
        pid, start, win = c["point"], c["start"], c["winner"]
        if not isinstance(pid, int) or isinstance(pid, bool) or not 0 <= pid < len(pts):
            raise ValueError(f"point fuera de rango: {pid!r}")
        if pid in out:
            raise ValueError(f"point repetido: {pid}")
        if not _finite(start) or abs(float(start) - float(pts[pid]["start"])) > 1e-6:
            raise ValueError(f"start de la corrección {pid} no coincide con el del punto")
        if win not in _CORR_WINNERS:
            raise ValueError(f"winner inválido en la corrección {pid}: {win!r}")
        out[pid] = win
    return out


def _no_const(name: str) -> Any:
    raise ValueError(f"constante JSON no permitida: {name}")


def load_corrections(path: str | Path, points_doc: Mapping) -> dict[int, str]:
    """Lee el fichero de correcciones de una persona y lo valida con `parse_corrections`."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_no_const)
    return parse_corrections(obj, points_doc)


# --------------------------------------------------------------------------- marcador


def _check_points(points_doc: Mapping) -> list[Mapping]:
    if not isinstance(points_doc, Mapping) or not isinstance(points_doc.get("points"), list):
        raise ValueError("points_doc debe tener una lista `points`")
    pts = points_doc["points"]
    rules = points_doc.get("rules", {})
    if not isinstance(rules, Mapping):
        raise ValueError("`rules` debe ser un objeto")
    try:
        json.dumps(rules, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ValueError(f"`rules` no es JSON finito: {e}") from e
    prev = -math.inf
    for i, p in enumerate(pts):
        if not isinstance(p, Mapping):
            raise ValueError(f"punto {i} inválido")
        if not _finite(p.get("start")) or not _finite(p.get("end")):
            raise ValueError(f"punto {i}: start/end deben ser finitos")
        if p["end"] < p["start"]:
            raise ValueError(f"punto {i}: end anterior a start")
        if p["start"] < prev:
            raise ValueError(f"punto {i}: start decreciente")
        prev = p["start"]
        if p.get("winner") not in ("T1", "T2", "unknown"):
            raise ValueError(f"punto {i}: winner inválido {p.get('winner')!r}")
        if not isinstance(p.get("rule"), str) or p["rule"] not in _POINT_RULES:
            raise ValueError(f"punto {i}: regla desconocida {p.get('rule')!r}")
        for key in ("cause", "evidence"):
            if not isinstance(p.get(key), str):
                raise ValueError(f"punto {i}: {key} debe ser texto")
    return pts


def _side_list(side_changes: Sequence[SideChange | Mapping]) -> list[tuple[float, str]]:
    out = []
    for sc in side_changes:
        if isinstance(sc, Mapping):
            t, team = sc.get("t"), sc.get("team")
        else:
            t, team = getattr(sc, "t", None), getattr(sc, "team", None)
        if team not in _PAIRS or not _finite(t):
            raise ValueError(f"cambio de lado inválido: {sc!r}")
        out.append((float(t), str(team)))
    return out


def score_match(points_doc: Mapping, fmt: MatchFormat | None = None, corrections: Mapping[int, str] | None = None,
                side_changes: Sequence[SideChange | Mapping] | None = None) -> dict:
    """Marcador propuesto, puntos a revisar e incoherencias de lados (esquema en el diseño T-023)."""
    fmt = fmt or MatchFormat()
    _check_format(fmt)
    pts = _check_points(points_doc)
    corr: dict[int, str] = {}
    for k, v in (corrections or {}).items():
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < len(pts) or v not in _CORR_WINNERS:
            raise ValueError(f"corrección inválida: {k!r} -> {v!r}")
        corr[k] = v
    sides = None if side_changes is None else _side_list(side_changes)

    final: list[str | None] = []
    for i, p in enumerate(pts):
        w = corr.get(i, p["winner"])
        final.append(w if w in _PAIRS else None)
    pl = play(final, fmt)

    rows: list[dict] = []
    for i, p in enumerate(pts):
        review = []
        if p["winner"] == "unknown":
            review.append("unknown_winner")
        if p["rule"] in LOW_CONFIDENCE_RULES:
            review.append("low_confidence_rule")
        if pl.after_end[i] and final[i] is not None:
            status = "after_end"
        elif final[i] is None:
            status = "void" if corr.get(i) == "void" else "skipped_unknown"
        else:
            status = "applied"
        st = pl.states[i]
        rows.append({
            "id": i, "start": float(p["start"]), "end": float(p["end"]), "cause": str(p["cause"]),
            "rule": str(p["rule"]), "evidence": str(p["evidence"]), "proposed": str(p["winner"]),
            "correction": corr.get(i), "winner": final[i], "status": status, "review": review,
            "set": st["set"] if st else None, "game": st["game"] if st else None,
            "game_index": st["game_index"] if st else None, "score": st["score"] if st else None,
            "change_ends_after": bool(st and st["change_ends_after"]),
        })

    incoh: list[dict] = []
    first_after_end = next((r for r in rows if r["status"] == "after_end"), None)
    last_game = pl.games[-1] if pl.games else None

    def game_of(pid: int | None) -> tuple[int, int, int]:
        if pid is None:
            return 1, 1, 0
        r = rows[pid]
        return r["set"], r["game"], r["game_index"]

    if first_after_end is not None:
        s, g, gi = ((last_game["set"], last_game["number"], last_game["index"]) if last_game else (1, 1, 0))
        incoh.append({"kind": "points_after_end", "team": None, "after_point": first_after_end["id"],
                      "t": first_after_end["start"], "set": s, "game": g, "game_index": gi})

    if sides is not None:
        applied = [r for r in rows if r["status"] == "applied"]
        starts = [r["start"] for r in applied]
        observed: dict[str, dict[int | None, list[float]]] = {"T1": {}, "T2": {}}
        for t, team in sorted(sides):
            j = bisect_right(starts, t) - 1
            pid = applied[j]["id"] if j >= 0 else None
            observed[team].setdefault(pid, []).append(t)
        expected = Counter(pl.break_after)
        for team in _PAIRS:
            for pid in pl.break_after:
                if pid not in observed[team]:
                    s, g, gi = game_of(pid)
                    incoh.append({"kind": "missing_side_change", "team": team, "after_point": pid, "t": None,
                                  "set": s, "game": g, "game_index": gi})
            for pid, ts in observed[team].items():
                for t in ts[expected.get(pid, 0):]:
                    s, g, gi = game_of(pid)
                    incoh.append({"kind": "unexpected_side_change", "team": team, "after_point": pid, "t": t,
                                  "set": s, "game": g, "game_index": gi})
    incoh.sort(key=lambda d: (d["game_index"], -1 if d["after_point"] is None else d["after_point"],
                              d["kind"], d["team"] or ""))

    return {
        "schema_version": SCHEMA_VERSION,
        "format": {"golden_point": fmt.golden_point, "final_set": fmt.final_set, "games_per_set": GAMES_PER_SET,
                   "tiebreak_to": TIEBREAK_TO, "super_tiebreak_to": SUPER_TIEBREAK_TO,
                   "sets_to_win": SETS_TO_WIN},
        "low_confidence_rules": sorted(LOW_CONFIDENCE_RULES),
        "points_rules": json.loads(json.dumps(points_doc.get("rules", {}), allow_nan=False)),
        "points": rows, "games": pl.games, "sets": pl.sets,
        "final": {"finished": pl.finished, "winner": pl.winner, "sets_won": pl.sets_won, "current": pl.current},
        "review": [r["id"] for r in rows if r["review"]],
        "expected_side_changes": list(pl.break_after),
        "side_check": "evaluated" if sides is not None else "not_evaluated",
        "incoherences": incoh,
    }


# --------------------------------------------------------------------------- informe


def _fmt_sets(doc: Mapping) -> str:
    parts = []
    for s in doc["sets"]:
        txt = f"{s['games'][0]}-{s['games'][1]}"
        if s["tiebreak_points"] is not None and sum(s["games"]) == 1:
            txt = f"super tie-break {s['tiebreak_points'][0]}-{s['tiebreak_points'][1]}"
        elif s["tiebreak_points"] is not None:
            txt += f" ({min(s['tiebreak_points'])})"
        parts.append(txt)
    return " ".join(parts) if parts else "—"


def review_markdown(score_doc: Mapping) -> str:
    """Informe Markdown de revisión; sólo lee el dict de `score_match`."""
    f = score_doc["format"]
    fin = score_doc["final"]
    lines = ["# Marcador propuesto y puntos a revisar", ""]
    lines.append(f"- Formato: {'punto de oro' if f['golden_point'] else 'ventaja'}; tercer set "
                 f"{'normal' if f['final_set'] == 'normal' else 'super tie-break a ' + str(f['super_tiebreak_to'])}.")
    lines.append(f"- Sets: {_fmt_sets(score_doc)}; sets ganados T1-T2: {fin['sets_won'][0]}-{fin['sets_won'][1]}.")
    if fin["finished"]:
        lines.append(f"- Partido terminado, gana {fin['winner']}.")
    else:
        cur = fin["current"]
        lines.append("- Partido sin terminar" + (f"; en curso: juegos {cur['games'][0]}-{cur['games'][1]}, "
                                                  f"puntos {cur['display']}." if cur else "."))
    lines += ["", "## Puntos a revisar", ""]
    rows = [p for p in score_doc["points"] if p["review"]]
    if not rows:
        lines.append("Sin puntos a revisar.")
    else:
        lines += ["| Punto | Instante (s) | Causa | Regla | Evidencia | Propuesto | Motivos | Corrección |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in rows:
            lines.append(f"| {p['id']} | {p['start']:.2f}–{p['end']:.2f} | {p['cause']} | {p['rule']} | "
                         f"{p['evidence']} | {p['proposed']} | {', '.join(p['review'])} | "
                         f"{p['correction'] or '—'} |")
    lines += ["", "## Incoherencias", ""]
    if score_doc["side_check"] == "not_evaluated":
        lines.append("Cambios de lado no evaluados.")
        lines.append("")
    inc = score_doc["incoherences"]
    if not inc:
        if score_doc["side_check"] != "not_evaluated":
            lines.append("Sin incoherencias.")
        else:
            lines.append("Sin incoherencias de otro tipo.")
    else:
        lines += ["| Tipo | Pareja | Tras el punto | Set | Juego |", "|---|---|---|---|---|"]
        for d in inc:
            lines.append(f"| {d['kind']} | {d['team'] or '—'} | "
                         f"{'inicio' if d['after_point'] is None else d['after_point']} | {d['set']} | "
                         f"{d['game']} |")
    return "\n".join(lines) + "\n"
