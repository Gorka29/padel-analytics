"""Auxiliares de T-277 (colocación de golpes): oráculo independiente y evaluación sobre eventos degradados.

El oráculo NO importa `padel.analytics.placement`: aplica la definición del diseño (tabla de eventos) a la verdad
de `padel.sim` con el jugador verdadero y su posición verdadera en el fotograma del golpe.
"""

from __future__ import annotations

from rally_scenarios import MAX_SHIFT, degrade

from padel.court import side_of, zone_of

LATERAL_SPLIT = 5.0
TRUTH_KINDS = ("hit", "bounce", "wall")


def _lateral(x: float) -> str:
    return "left" if x < LATERAL_SPLIT else "right"


def truth_placements(evs, players_xy, fps):
    """`evs`: lista `(t, kind, xy, player)` de `hit`/`bounce`/`wall`. Devuelve `{índice en evs del golpe:
    (player, cell, direction, reason)}` aplicando la definición golpe a golpe. `cell` = `(zone, lateral)`."""
    out = {}
    for i, (t, kind, _xy, pl) in enumerate(evs):
        if kind != "hit":
            continue
        px, py = players_xy[pl][round(t * fps)]
        h = side_of(py)
        res = (pl, None, None, "no_bounce")
        for _t2, k2, xy2, _p2 in evs[i + 1:]:
            if k2 == "hit":
                res = (pl, None, None, "volley")
            elif k2 == "wall":
                res = (pl, None, None, "direct_wall")
            elif k2 == "bounce":
                bx, by = xy2
                if side_of(by) == h:
                    res = (pl, None, None, "net")
                else:
                    direction = "parallel" if _lateral(bx) == _lateral(px) else "cross"
                    res = (pl, (zone_of(by), _lateral(bx)), direction, None)
            else:
                continue
            break
        out[i] = res
    return out


def rally_truth(r):
    """Colocaciones verdaderas de un `Rally` de `padel.sim`: lista por golpe, en orden."""
    evs = [(e.t, e.kind, (float(e.xyz[0]), float(e.xyz[1])), e.player) for e in r.events if e.kind in TRUTH_KINDS]
    res = truth_placements(evs, r.players_xy, r.fps)
    return [res[i] for i in sorted(res)]


def match_truth(mt):
    """Colocaciones verdaderas de un `Match` de `build_match`: `{índice en mt.events del golpe: (...)}`."""
    evs = [(e.t, e.kind, e.court_xy, e.player) for e in mt.events]
    return truth_placements(evs, mt.players_xy, mt.fps)


def degrade_indexed(mt, rep):
    """`degrade(mt, rep)` y `src[k]` = índice en `mt.events` del evento degradado `k` (None = golpe falso)."""
    events, kept = degrade(mt, rep)
    # Clave (kind, court_xy) exacta: `degrade` copia `court_xy`. Hay claves repetidas en `mt.events` (la pelota
    # que muere en la red repite el mismo bote); ahí se toma, entre los candidatos conservados y sin usar, el de
    # `t` más cercano, y se exige que quepa en el desplazamiento máximo.
    index: dict = {}
    for j, e in enumerate(mt.events):
        if kept[j]:
            index.setdefault((e.kind, (float(e.court_xy[0]), float(e.court_xy[1]))), []).append(j)
    src: list[int | None] = []
    for e in events:
        key = (e.kind, (float(e.court_xy[0]), float(e.court_xy[1])))
        cands = index.get(key)
        if not cands:
            src.append(None)
            continue
        j = min(cands, key=lambda c: abs(mt.events[c].t - e.t))
        cands.remove(j)
        assert abs(e.t - mt.events[j].t) <= MAX_SHIFT / mt.fps + 1e-9, (e.t, mt.events[j].t)
        src.append(j)
    matched = [j for j in src if j is not None]
    assert len(matched) == len(set(matched)) == int(kept.sum())
    assert src.count(None) == 1
    return events, src


def place_eval_c(mt, report, events, src):
    """(emitidas, emitidas correctas, conservados con colocación verdadera, de ésos con colocación emitida).
    `report` = `PlacementReport` de `events`. Correcta = jugador y celda iguales a la verdad del golpe de origen."""
    truth = match_truth(mt)
    hit_idx = [k for k, e in enumerate(events) if e.kind == "hit"]
    assert len(hit_idx) == len(report.records)
    emitted = correct = cons = covered = 0
    for k, rec in zip(hit_idx, report.records, strict=True):
        tr = truth.get(src[k]) if src[k] is not None else None
        has_truth = tr is not None and tr[1] is not None
        if has_truth:
            cons += 1
        if rec.cell is None:
            continue
        emitted += 1
        if has_truth:
            covered += 1
            if rec.player == tr[0] and tuple(rec.cell) == tr[1]:
                correct += 1
    return emitted, correct, cons, covered
