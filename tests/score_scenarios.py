"""Escenario (b) de T-023: los puntos de T-022 de los partidos 0–9 encadenados como un solo partido.

Reutiliza `rally_scenarios` sin tocarlo. La verdad (`RallyTruth.winner`) sólo se usa aquí y en el script
`scripts/experiments/score_eval.py`; `padel.analytics.score` no la ve.

- `chained_points(matches, rep)`: puntos de T-022 (con `degrade(match, rep)` y `SIDES_SIM`) de los 10 partidos con los
  tiempos desplazados por la duración acumulada de los anteriores (`t[-1] + 1/fps`), más la verdad desplazada.
- `pair_with_truth(points, truth)`: un punto va al rally verdadero con el que más solapa su `[start, closed_at]` con
  `[t0, t_end]`; si varios van al mismo rally es suyo el de mayor solape y los demás son duplicados; sin solape, espurio.
- `truth_corrections` / `oracle_corrections`: correcciones sólo de los marcados / de todos los puntos.
- Métricas: marcados, ganador correcto, juegos correctos (por índice) e identidad del oráculo.
"""

from __future__ import annotations

import dataclasses

from rally_scenarios import SIDES_SIM, build_match, degrade

from padel.analytics.points import PointRules, detect_points, points_to_dict
from padel.analytics.rallies import segment_rallies
from padel.analytics.score import MatchFormat, play

N_MATCHES = 10
REPS = range(5)


def build_matches() -> list:
    return [build_match(m) for m in range(N_MATCHES)]


def chained_points(matches: list, rep: int) -> tuple[list, list]:
    """(puntos de T-022, rallies verdaderos), con los tiempos de todo el partido encadenado."""
    pts: list = []
    truth: list = []
    offset = 0.0
    for mt in matches:
        evs, _ = degrade(mt, rep)
        segs = segment_rallies(evs, mt.t, mt.seen)
        for p in detect_points(segs, evs, mt.t, mt.seen, SIDES_SIM):
            pts.append(dataclasses.replace(p, start=p.start + offset, end=p.end + offset,
                                           closed_at=p.closed_at + offset))
        for r in mt.truth:
            truth.append(dataclasses.replace(r, t0=r.t0 + offset, t_end=r.t_end + offset))
        offset += float(mt.t[-1]) + 1.0 / mt.fps
    return pts, truth


def points_doc(pts: list) -> dict:
    return points_to_dict(pts, PointRules())


def _overlap(p, r) -> float:
    return min(p.closed_at, r.t_end) - max(p.start, r.t0)


def pair_with_truth(pts: list, truth: list) -> list[tuple[str, int | None]]:
    """Por punto: ("matched", rally) | ("dup", rally) | ("spur", None)."""
    best: list[tuple[int, float] | None] = []
    for p in pts:
        cand = [(j, _overlap(p, r)) for j, r in enumerate(truth)]
        cand = [c for c in cand if c[1] > 0]
        best.append(max(cand, key=lambda c: (c[1], -c[0])) if cand else None)
    owner: dict[int, int] = {}
    for i, b in enumerate(best):
        if b is None:
            continue
        j, ov = b
        if j not in owner or ov > best[owner[j]][1]:
            owner[j] = i
    out: list[tuple[str, int | None]] = []
    for i, b in enumerate(best):
        if b is None:
            out.append(("spur", None))
        else:
            out.append(("matched" if owner[b[0]] == i else "dup", b[0]))
    return out


def truth_corrections(doc: dict, pairing: list, truth: list, only_flagged: bool = True) -> dict[int, str]:
    """Marcados (o todos) → ganador verdadero si están emparejados; `void` si duplicado o espurio."""
    out: dict[int, str] = {}
    for p in doc["points"]:
        if only_flagged and not p["review"]:
            continue
        kind, j = pairing[p["id"]]
        out[p["id"]] = truth[j].winner if kind == "matched" else "void"
    return out


def oracle_corrections(doc: dict, pairing: list, truth: list) -> dict[int, str]:
    return truth_corrections(doc, pairing, truth, only_flagged=False)


def true_play(truth: list, fmt: MatchFormat):
    return play([r.winner for r in truth], fmt)


def flagged_fraction(doc: dict) -> float:
    return len(doc["review"]) / len(doc["points"])


def winner_correct(scored: dict, pairing: list, truth: list) -> tuple[int, int]:
    """(rallies verdaderos cuyo punto emparejado acaba con el ganador verdadero, rallies)."""
    ok = 0
    for p in scored["points"]:
        kind, j = pairing[p["id"]]
        if kind == "matched" and p["winner"] == truth[j].winner:
            ok += 1
    return ok, len(truth)


def games_correct(scored: dict, truth: list, fmt: MatchFormat) -> tuple[int, int]:
    """(juegos `k` cerrados verdaderos con el mismo ganador en el propuesto, juegos cerrados verdaderos)."""
    tg = true_play(truth, fmt).games
    pg = scored["games"]
    ok = sum(1 for k, g in enumerate(tg) if k < len(pg) and pg[k]["winner"] == g["winner"])
    return ok, len(tg)


def oracle_identical(scored: dict, pairing: list, truth: list, fmt: MatchFormat) -> bool:
    """`sets`, `final` y `games` (ganador y rally verdadero de `first_point`/`last_point`) = los del verdadero."""
    tp = true_play(truth, fmt)
    if scored["sets"] != tp.sets:
        return False
    f = scored["final"]
    if (f["finished"], f["winner"], f["sets_won"], f["current"]) != (tp.finished, tp.winner, tp.sets_won, tp.current):
        return False
    if len(scored["games"]) != len(tp.games):
        return False
    for g, t in zip(scored["games"], tp.games, strict=True):
        if g["winner"] != t["winner"] or g["games_after"] != t["games_after"]:
            return False
        if (pairing[g["first_point"]][1], pairing[g["last_point"]][1]) != (t["first_point"], t["last_point"]):
            return False
    return True


def table(rows: dict[str, list[tuple[int, int]]]) -> str:
    """Texto k/n por `rep` para los mensajes de `assert`."""
    return "; ".join(f"{k}: " + " ".join(f"{a}/{b}" for a, b in v) for k, v in rows.items())
