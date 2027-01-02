"""T-312, T-315 y T-318: medidas de `review_sides` (el lado de cada jugador para no confundir a los compañeros).

    .venv/bin/python scripts/experiments/sides_eval.py dev                    # semillas 0–19 (tablas del diario)
    .venv/bin/python scripts/experiments/sides_eval.py dev --scenario a b     # sólo esos escenarios
    .venv/bin/python scripts/experiments/sides_eval.py dev --scenario a --seeds 0-4 --fps 15   # SC14 con tracker
    .venv/bin/python scripts/experiments/sides_eval.py dev --scenario mid_real_loss5 long_real_loss5   # T-318 (e)
    .venv/bin/python scripts/experiments/sides_eval.py seen dev               # T-318: d1_loss5 en 9600–9679
    .venv/bin/python scripts/experiments/sides_eval.py seen reserve --out DIR # semillas 9200–9219: SÓLO QA, una vez
    .venv/bin/python scripts/experiments/sides_eval.py cpu                    # coste (SC12): sola en la máquina

`seen trial` (9800–9839) ya no se lanza: sus semillas se gastaron el 2027-01-02 y `run` las rechaza.

En el ensayo y la reserva, y sólo en `d1_loss5` con la regla anterior medida, el tope de parejas rotas es «no más que
con la regla anterior, en la misma medida», y en la reserva además no más de `RESERVE_BROKEN` = 3 (excepción de T-318
aprobada por el usuario el 2027-01-02). En todo lo demás, el tope de `SC15_BROKEN`.

El ensayo y la reserva son a prueba de cortes: cada partido se guarda en `DIR` al acabar, junto con la orden, el commit
y el SHA-256 de `sides.py` y de este script. No se imprime ninguna medida hasta que están todos (mientras, sólo cuántos
van). Relanzar la misma orden con el mismo `DIR` hace sólo los que faltan; con otra regla, otro script u otra orden es
un error. Si el script falla, no se abren los ficheros guardados.

`run` rechaza, antes de lanzar nada, cualquier semilla que no admita su orden y, la admita o no, las de `NEVER`: las
gastadas (600–619, 8200–8219, cuya orden `reserve` de T-315 ya no mide, y 9500–9539 y 9800–9839, los dos ensayos de
T-318) y las 9300–9459, que no ejecuta nadie.

El máximo de calor del 15 % se publica y no decide en los escenarios de T-318 (pendiente en T-314). En su lugar, nadie
puede quedar con más calor que con la regla anterior, comparado sin redondear.

Desde T-318 cada trabajo aplica dos reglas a la misma salida del tracker: la de este árbol y la anterior, leída con
`git show BASE_SHA:src/padel/tracking/sides.py` (nunca imitada).

Un trabajo = escenario × semilla × ruido: genera el partido y pasa el tracker de `main` (`team_fix=True`; el tracker no
cambia en T-312 ni en T-315) una sola vez, y con esa salida hace todas las comparaciones. Los escenarios forzados de
T-315 (`start_*`, `lim_*`) fuerzan el caso en T1 y en T2 sobre esa misma salida (`side_start_scenarios.force`); en
ellos «main» es la entrada forzada de la función. Los trabajos se reparten entre procesos, con un hilo de numpy por
proceso; el resultado no depende de cuántos sean.

En todas las ejecuciones se comprueba que una pareja callada por un comienzo dudoso (`unclear_start`) lleva sólo esa
anotación y sale idéntica a como entró; si no, es un error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import statistics
import subprocess
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from clothing_scenarios import CALIB, CAM, describe_frames, shared_latents, tracked
from player_scenarios import gate_side_change, mix_frames, mix_scores, origin_frames, rivals_lost
from side_scenarios import MASTER_FPS, burst_losses, rival_frames, side_match
from side_start_scenarios import FORCED, LONG_KINDS, force, long_match

from padel.analytics.heatmap import frame_weights
from padel.analytics.play_map import play_frames
from padel.tracking import sides
from padel.tracking.clothing import review_clothing
from padel.tracking.players import PlayerTrack, PlayerTracker
from padel.tracking.sides import CONSTANTS, review_sides
from padel.tracking.smoothing import smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

MAIN_SHA = "89e6d53"  # `main` al partir (T-315)
NOISES = (0.0, 2.0)
DEV_SEEDS = range(20)
RESERVE_SEEDS = range(8200, 8220)  # SÓLO QA
SPENT_SEEDS = range(600, 620)  # la reserva de T-312: nadie la vuelve a ejecutar
# nadie las ejecuta, las admita o no la orden: gastadas (T-312, T-315, los dos ensayos de T-318) y las de lo aplazado
NEVER = (SPENT_SEEDS, range(8200, 8220), range(9300, 9460), range(9500, 9540), range(9800, 9840))
MAX_HEAT = 15.0  # % de calor del compañero: desde T-318 se publica frente a él y no decide
# T-318, «nadie queda peor que con la regla anterior»: escenario -> jugadores que se comparan
NOBODY_WORSE = {"a": slice(None), "a_loss2": slice(None), "a_loss5": slice(None), "e_fast": slice(2, None),
                "e_slow": slice(2, None)}
REAL_CHANGE_S = 6.0  # s: un cambio de estado es el cruce real si está a esto o menos
SIDE_CHANGE_MIN_S = 5.0  # el `side_change_min_s` por defecto del tracker
SC15 = ("a_loss2", "c_loss2", "d1_loss2", "a_loss5", "c_loss5", "d1_loss5")  # `_lossN`: N % de detecciones perdidas
SC16 = ("a_loss5s3", "c_loss5s3", "d1_loss5s3")  # `sM`: además, un M % de fotogramas sueltos
START = ("start_seen", "start_doubt", "start_play")  # SC3 y SC6 de T-315
# SC1–SC8, SC15 y SC16 de T-312, y SC3 de T-315
CRITERION = ("a", "b", "c", "c_doubt", "d1", "d2", "e_fast", "e_slow", *SC15, *SC16, *START)
# T-318 (e): nombre -> (partidos encadenados, semillas, (más de, como mucho) en minutos o (al menos, None))
LONG_LOSS = {"mid_real_loss5": (("b", "d1"), range(20), (20.0, 30.0)),
             "long_real_loss5": (("b",) * 7 + ("d1",), range(5), (90.0, None))}
LONG_LOSS_FRACTION = 0.05
DOUBT_AFTER_S, DOUBT_HIDDEN_S = 10.0, 1.5  # la duda añadida: tras el cambio real, y cuánto dura
# SC10, SC11 y SC13 de T-312 (`_loss` sin número: 10 %); SC9–SC11 de T-315; (e) de T-318
EXTRA = ("t306", "clothing", "a_loss", "c_loss", "d1_loss", "mix",
         *(name for name in FORCED if name.startswith("lim_")), "long", *LONG_LOSS)
# T-318: la regla anterior, y las semillas de `seen` por orden: (escenarios, mitades)
BASE_SHA = "0ce6a0956adca69925d1a8e54ba85495d24a095a"  # `main` al partir (T-318)
SIDES_PATH = "src/padel/tracking/sides.py"
SEEN = {"dev": (("d1_loss5",), (range(9600, 9680),)),
        "trial": (("d1_loss5", "a", "a_loss2", "a_loss5"), (range(9800, 9820), range(9820, 9840))),
        "reserve": ((*CRITERION, "d1_loss"), (range(9200, 9220),))}
# las del ensayo (su segunda mitad y la primera) y la reserva, donde `d1_loss5` se compara con la regla anterior
RELATIVE_SEEDS = (*SEEN["trial"][1], *SEEN["reserve"][1])
RESERVE_BROKEN = 3  # parejas rotas, como mucho: sólo `d1_loss5` en la reserva (decisión del usuario del 2027-01-02)
QUIET = {"unknown": "no se sabe", "unclear_start": "comienzo dudoso"}
_BASE: types.ModuleType | None = None  # la regla anterior; la carga `run` en cada proceso
LONG_NOISE = 2.0
LIMITS = {"lim_hidden_as_study": 30, "lim_short": 3}  # tope de casos que empeoran (SC9 de T-315, a 2 px)
WORSE_PP = 5.0  # *empeora*: más de estos puntos sobre lo que ese jugador tenía en `main`
# % perdido -> parejas de (c) o (d1) que pueden acabar mal, por escenario y ruido. Excepción (T-318, aprobada por el
# usuario el 2027-01-02): `d1_loss5` en `RELATIVE_SEEDS` y con la regla anterior medida, no más que ella; en la
# reserva, además, no más de `RESERVE_BROKEN`
SC15_BROKEN = {2: 1, 5: 2}
T306 = ("a1", "a2", "b")
CLOTHING = ((None, "d2"), ("p1p2", "d2"), (None, "a"))  # (ropa compartida, escenario)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _same(a, b) -> bool:
    return (all(np.array_equal(a.positions[p], b.positions[p], equal_nan=True)
                and np.array_equal(a.bboxes[p], b.bboxes[p], equal_nan=True) for p in PLAYER_IDS)
            and a.side_changes == b.side_changes)


def _wrong(origin, team: str) -> int:
    """Fotogramas en los que algún nombre de `team` está en otra persona."""
    return int(sum(((origin[p] >= 0) & (origin[p] != PLAYER_IDS.index(p))).sum() for p in TEAMS[team]))


def split_name(name: str) -> tuple[str, int | None]:
    """`(tipo del generador, % de detecciones perdidas en rachas o `None`)` de un escenario."""
    kind, lossy, percent = name.partition("_loss")
    return kind, int(percent.partition("s")[0] or 10) if lossy else None


def single_percent(name: str) -> int | None:
    """% de fotogramas sueltos que un escenario pierde además de las rachas (SC16), o `None`."""
    percent = name.partition("_loss")[2].partition("s")[2]
    return int(percent) if percent else None


def drop_single(observed: dict, seed: int, fraction: float) -> dict:
    """Copia de `observed` sin un `fraction` de los fotogramas de cada persona, sueltos y al azar (SC16)."""
    out = {p: v.copy() for p, v in observed.items()}
    for i, pid in enumerate(PLAYER_IDS):
        out[pid][np.random.default_rng((seed, 312, 9, i)).random(len(out[pid])) < fraction] = np.nan
    return out


def _heat_seconds(track, origin, points) -> tuple[list[float], list[float]]:
    """Calor del compañero (0–1) y segundos del mapa de juego de cada nombre. Es `side_scenarios.partner_heat` (el
    generador está congelado) devolviendo además el denominador: con 0 s el calor vale 0,0 sin haber medido nada."""
    sm = smooth_tracks(track, CALIB)
    play = play_frames(sm.times, points)
    heat, seconds = [], []
    for i, pid in enumerate(PLAYER_IDS):
        w = frame_weights(sm.times, sm.segments.get(pid, []))
        ok = play & np.isfinite(sm.positions[pid][:, 0])
        total = float(w[ok].sum())
        heat.append(float(w[ok & (origin[pid] == (i ^ 1))].sum()) / total if total else 0.0)
        seconds.append(total)
    return heat, seconds


def _summary(track, base, frames, points, decisions, measured: dict | None = None) -> dict:
    """Medidas de `track`; si es idéntico a `base`, ya medido en `measured`, no se vuelve a suavizar."""
    kinds = {t: [d.kind for d in decisions if d.team == t] for t in TEAMS}
    same = _same(track, base)
    if same and measured is not None:
        return {**measured, "kinds": kinds, "same": True}
    origin = origin_frames(track, frames)
    heat, seconds = _heat_seconds(track, origin, points)
    return {"heat": [round(100 * v, 2) for v in heat], "heat_raw": [100 * v for v in heat],
            "seconds": [round(v, 1) for v in seconds],
            "wrong": {t: _wrong(origin, t) for t in TEAMS}, "kinds": kinds, "same": same,
            "rivals": rival_frames(origin)}


def check_silent(track, out, decisions) -> int:
    """(f) de T-315: cada pareja callada por un comienzo dudoso lleva exactamente esa anotación (más las `manual`),
    ninguna corrección y sale idéntica a como entró; si no, `RuntimeError`. Devuelve cuántas se callan."""
    silent = 0
    for team, pids in TEAMS.items():
        kinds = [d.kind for d in decisions if d.team == team]
        if "unclear_start" not in kinds:
            continue
        same = all(np.array_equal(out.positions[p], track.positions[p], equal_nan=True)
                   and np.array_equal(out.bboxes[p], track.bboxes[p], equal_nan=True) for p in pids)
        if [k for k in kinds if k != "manual"] != ["unclear_start"] or not same:
            raise RuntimeError(f"{team} callada por comienzo dudoso mal: decisiones {kinds}, salida idéntica {same}")
        silent += 1
    return silent


def check_swaps(track, out, decisions) -> None:
    """Alcance 2 de T-318: un nombre sólo cambia dentro de una decisión `assumed`, que empieza en una duda de su
    pareja y acaba en otra o en el final; si no, `RuntimeError`."""
    frames = np.asarray(track.frames)
    times = np.asarray(track.times, float)
    for team, pids in TEAMS.items():
        changed = np.zeros(len(frames), bool)
        for p in pids:
            for new, old in ((out.positions[p], track.positions[p]), (out.bboxes[p], track.bboxes[p])):
                changed |= ~((new == old) | (np.isnan(new) & np.isnan(old))).all(axis=1)
        assumed = [d for d in decisions if d.team == team and d.kind == "assumed"]
        doubts = {int(frames[k]) for k in sides._doubts(times, *(track.positions[p] for p in pids))} if assumed else set()
        inside = np.zeros(len(frames), bool)
        for d in assumed:
            if d.cut_frame not in doubts or (d.end_frame is not None and d.end_frame not in doubts):
                raise RuntimeError(f"{team}: corrección [{d.cut_frame}, {d.end_frame}) que no va de duda a duda")
            inside |= (frames >= d.cut_frame) & (np.ones(len(frames), bool) if d.end_frame is None
                                                 else frames < d.end_frame)
        if (changed & ~inside).any():
            raise RuntimeError(f"{team}: nombres cambiados fuera de una duda ({int((changed & ~inside).sum())} "
                               "fotogramas)")


def _review(track, **kw):
    out, decisions = review_sides(track, SIDE_CHANGE_MIN_S, **kw)
    check_silent(track, out, decisions)
    if _BASE is not None:
        check_swaps(track, out, decisions)
    return out, decisions


# ---------------------------------------------------------------------------------- las dos reglas (T-318)


def base_source(sha: str = BASE_SHA) -> str:
    """El `sides.py` de `sha`, tal cual está en git; `RuntimeError` si no se puede leer."""
    got = subprocess.run(["git", "-C", str(ROOT), "show", f"{sha}:{SIDES_PATH}"], capture_output=True, text=True,
                         encoding="utf-8", check=False)
    if got.returncode != 0 or not got.stdout:
        raise RuntimeError(f"no se puede leer la regla anterior ({sha}:{SIDES_PATH}): {got.stderr.strip()[:300]}")
    return got.stdout


def load_base(source: str) -> None:
    """Carga `source` como módulo aparte (`sides_base`): es la regla anterior de este proceso."""
    global _BASE
    module = types.ModuleType("sides_base")
    sys.modules["sides_base"] = module  # `dataclass` lo busca al crear `SideDecision`
    # código de este repositorio en un commit fijo, no una entrada externa
    exec(compile(source, f"{BASE_SHA}:{SIDES_PATH}", "exec"), module.__dict__)  # noqa: S102
    _BASE = module


def _told(decisions, team: str) -> list[tuple]:
    return [astuple(d) for d in decisions if d.team == team]


def identical(a, a_decisions, b, b_decisions) -> bool:
    """¿Las mismas decisiones y la misma salida, fotograma a fotograma?"""
    return _same(a, b) and [astuple(d) for d in a_decisions] == [astuple(d) for d in b_decisions]


def change_log(track, **kw) -> list[dict]:
    """Todos los cambios de estado de la revisión de `track` con la regla de este árbol, se descarten o no de su duda:
    pareja, instante (`at`), instante de la duda y coste en s de evidencia (`None` sin duda), segundos netos del tramo
    anterior, condición del cruce visto que falla (`fault`, `None` si se vio entero) y si `_keep_seen` lo quitó de su
    duda (`kept`). Una pareja sin lados claros sale antes de atribuir nada y no tiene cambios. Repite la revisión
    espiando `_review_team` y `_attribute`; el coste, el tramo y el cruce los calculan las funciones de la regla."""
    review_team, attribute = sides._review_team, sides._attribute
    calls: list[dict] = []

    def spy_team(team, times, frames, pa, pb, manual):
        calls.append({"team": team, "times": times, "pa": pa, "pb": pb, "manual": manual})
        return review_team(team, times, frames, pa, pb, manual)

    def spy_attribute(changes, runs, doubts, favor, times, n):
        due = attribute(changes, runs, doubts, favor, times, n)
        calls[-1].update(changes=changes, runs=runs, favor=favor, due=list(due))
        return due

    sides._review_team, sides._attribute = spy_team, spy_attribute
    try:
        review_sides(track, SIDE_CHANGE_MIN_S, **kw)
    finally:
        sides._review_team, sides._attribute = review_team, attribute
    rows = []
    for call in calls:
        if "changes" not in call:
            continue
        times, pa, pb = call["times"], call["pa"], call["pb"]
        changes, runs, favor, due = (call[k] for k in ("changes", "runs", "favor", "due"))
        turn = np.ones(len(times))
        for k in sorted({int(np.searchsorted(times, t)) for t in call["manual"]}):
            turn[k:] *= -1.0
        lateral = sides._lateral(pa, pb) * turn
        short = sides.is_short_video(times)
        left = sides._keep_seen(due, changes, runs, favor, times, pa, pb, turn) if short else due
        for i, (k, d) in enumerate(zip(changes, due, strict=True)):
            sign = 1.0 if runs[i] == 0 else -1.0
            cost, previous = sides._change_figures(i, changes, runs, favor, d)
            rows.append({"team": call["team"], "at": float(times[k]),
                         "doubt": None if d is None else float(times[d]), "cost": cost, "previous": previous,
                         "fault": sides._crossing_fault(times, pa, pb, sign * lateral, turn, k),
                         "kept": d is not None and left[i] is None})
    return rows


def _diffs(track, frames, old, old_decisions, out, decisions, **kw) -> list[dict]:
    """Las parejas en las que las dos reglas no deciden o no devuelven lo mismo."""
    teams = [team for team, pids in TEAMS.items()
             if _told(old_decisions, team) != _told(decisions, team)
             or any(not np.array_equal(old.positions[p], out.positions[p], equal_nan=True) for p in pids)]
    if not teams:
        return []
    rows = change_log(track, **kw)
    origins = [origin_frames(t, frames) for t in (track, old, out)]
    return [{"team": team, "old": [d.kind for d in old_decisions if d.team == team],
             "new": [d.kind for d in decisions if d.team == team],
             "changes": [row for row in rows if row["team"] == team],
             "wrong": tuple(_wrong(origin, team) for origin in origins)} for team in teams]


def _both(track, frames, out, decisions, **kw) -> tuple[PlayerTrack, list, list[dict]]:
    """Regla anterior sobre la misma entrada: `(salida, decisiones, parejas que difieren de las nuevas)`."""
    old, old_decisions = _BASE.review_sides(track, SIDE_CHANGE_MIN_S, **kw)
    return old, old_decisions, _diffs(track, frames, old, old_decisions, out, decisions, **kw)


def would_differ(track, old_decisions) -> list[str]:
    """Parejas en las que la regla nueva SIN la frontera de duración decidiría distinto que la anterior."""
    limit = getattr(sides, "SHORT_MAX_S", None)
    sides.SHORT_MAX_S = float("inf")
    try:
        decisions = review_sides(track, SIDE_CHANGE_MIN_S)[1]
    finally:
        if limit is None:
            del sides.SHORT_MAX_S
        else:
            sides.SHORT_MAX_S = limit
    return [team for team in TEAMS if _told(decisions, team) != _told(old_decisions, team)]


def check_duration(name: str, times: np.ndarray) -> float:
    """Minutos del vídeo (la misma duración del informe: el último menos el primero, más un periodo); error si no es
    la que pide el grupo de `name`."""
    minutes = float(times[-1] - times[0] + np.median(np.diff(times))) / 60
    low, high = LONG_LOSS[name][2]
    ok = minutes >= low - 1e-9 if high is None else low + 1e-9 < minutes <= high + 1e-9
    if not ok:
        wants = f"al menos {low:g}" if high is None else f"más de {low:g} y como mucho {high:g}"
        raise RuntimeError(f"{name}: el vídeo dura {minutes:.3f} min y tiene que durar {wants}")
    return minutes


def add_doubt(track: PlayerTrack, changes: dict[str, list[float]]) -> PlayerTrack:
    """Copia de la salida del tracker con los dos de cada pareja ocultos `DOUBT_HIDDEN_S` desde `DOUBT_AFTER_S`
    después de su cambio real."""
    t = np.asarray(track.times, float)
    positions = {p: track.positions[p].copy() for p in PLAYER_IDS}
    bboxes = {p: track.bboxes[p].copy() for p in PLAYER_IDS}
    for team, pids in TEAMS.items():
        (change,) = changes[team]
        start = change + DOUBT_AFTER_S
        hidden = (t >= start) & (t < start + DOUBT_HIDDEN_S)
        for p in pids:
            positions[p][hidden] = np.nan
            bboxes[p][hidden] = np.nan
    return PlayerTrack(times=track.times, frames=track.frames, positions=positions,
                       side_changes=list(track.side_changes), bboxes=bboxes)


def long_loss_job(job) -> dict:
    """(e) de T-318: un vídeo de más de 20 minutos con pérdidas, tal cual y con una duda añadida tras cada cambio."""
    name, seed, noise = job
    kinds = LONG_LOSS[name][0]
    m = long_match(seed, kinds)
    minutes = check_duration(name, m.t)
    observed = burst_losses(m.observed, m.t, seed, LONG_LOSS_FRACTION)
    _, track, _ = tracked(m.t, observed, seed, noise)
    passes = []
    for added in (False, True):
        given = add_doubt(track, m.changes) if added else track
        out, decisions = _review(given)
        old, old_decisions = _BASE.review_sides(given, SIDE_CHANGE_MIN_S)
        passes.append({"added": added, "identical": identical(old, old_decisions, out, decisions),
                       "would": would_differ(given, old_decisions), "changes": change_log(given)})
    return {"job": job, "minutes": minutes, "passes": passes}


def forced_job(job) -> dict:
    name, seed, noise = job
    m = side_match(seed, FORCED[name][1])
    frames, track, fixes = tracked(m.t, m.observed, seed, noise)
    origin = origin_frames(track, frames)
    cases, diffs = [], []
    for team in TEAMS:
        forced, _ = force(name, seed, team, track, origin)
        out, decisions = _review(forced)
        main = _summary(forced, forced, frames, m.points, [])
        case = {"team": team, "main": main, "new": _summary(out, forced, frames, m.points, decisions, main)}
        if _BASE is not None:
            old, old_decisions, found = _both(forced, frames, out, decisions)
            case["old"] = _summary(old, forced, frames, m.points, old_decisions, main)
            case["changes"] = [row for row in change_log(forced) if row["team"] == team]
            diffs += found
        cases.append(case)
    res = {"job": job, "fixes": len(fixes), "cases": cases}
    return res if _BASE is None else {**res, "diffs": diffs}


def long_job(job) -> dict:
    _, kinds, seed, noise = job
    m = long_match(seed, kinds)
    frames, track, _ = tracked(m.t, m.observed, seed, noise)
    out, decisions = _review(track)
    main = _summary(track, track, frames, m.points, [])
    res = {"job": job, "minutes": float(m.t[-1]) / 60, "before": main,
           "after": _summary(out, track, frames, m.points, decisions, main)}
    if _BASE is not None:
        res["diffs"] = _both(track, frames, out, decisions)[2]
        res["changes"] = change_log(track)
    return res


def match_job(job) -> dict:
    name, seed, noise, *fps = job
    kind, loss = split_name(name)
    m = side_match(seed, kind, *fps)
    observed = m.observed if loss is None else burst_losses(m.observed, m.t, seed, loss / 100)
    single = single_percent(name)
    if single is not None:
        observed = drop_single(observed, seed, single / 100)
    frames, track, fixes = tracked(m.t, observed, seed, noise)
    out, decisions = _review(track)
    main = _summary(track, track, frames, m.points, [])
    res = {"job": job, "fixes": len(fixes), "main": main,
           "new": _summary(out, track, frames, m.points, decisions, main)}
    if _BASE is not None:
        old, old_decisions, res["diffs"] = _both(track, frames, out, decisions)
        res["old"] = _summary(old, track, frames, m.points, old_decisions, main)
        res["changes"] = change_log(track)
        if kind == "d1":
            res["real"] = m.changes
    if kind == "d2":
        out, decisions = _review(track, manual=m.manual)
        res["manual"] = _summary(out, track, frames, m.points, decisions, main)
        if _BASE is not None:
            res["diffs"] += _both(track, frames, out, decisions, manual=m.manual)[2]
            res["changes_manual"] = change_log(track, manual=m.manual)
    return res


def t306_job(job) -> dict:
    _, variant, seed, noise = job
    t, _, observed, meta = rivals_lost(seed) if variant == "b" else gate_side_change(seed, variant)
    frames, track, _ = tracked(t, observed, seed, noise)
    out, decisions = _review(track)
    good = [mix_scores(t, origin_frames(tr, frames), meta["t_last"] + 1.0)["wrong"] == 0 for tr in (track, out)]
    res = {"job": job, "broken": good[0] and not good[1], "good": good[0],
           "fixes": sum(d.kind == "assumed" for d in decisions),
           "silent": sum(d.kind == "unclear_start" for d in decisions)}
    if _BASE is not None:
        old, _, res["diffs"] = _both(track, frames, out, decisions)
        old_good = mix_scores(t, origin_frames(old, frames), meta["t_last"] + 1.0)["wrong"] == 0
        res["broken_old"] = good[0] and not old_good
        res["changes"] = change_log(track)
    return res


def clothing_job(job) -> dict:
    _, (shared, kind), seed, noise = job
    m = side_match(seed, kind)
    frames = mix_frames(CAM, m.t, m.observed, seed, noise)
    tracker = PlayerTracker(CALIB, team_fix=True)
    for fd in frames:
        tracker.update(fd)
    latents = None if shared is None else shared_latents(shared)
    described = describe_frames(frames, m.truth, seed, "ruidosos", latents=latents)
    dressed, clothing = review_clothing(tracker.result(), described, SIDE_CHANGE_MIN_S)
    out, decisions = _review(dressed, clothing=clothing)
    res = {"job": job, "touched": _touched(dressed, out, clothing), "kinds": [d.kind for d in decisions],
           "secured": sum(any(d.mates.values()) for d in clothing)}
    if _BASE is not None:
        res["diffs"] = _both(dressed, frames, out, decisions, clothing=clothing)[2]
        res["changes"] = change_log(dressed, clothing=clothing)
    return res


def _touched(dressed, out, clothing) -> int:
    """Fotogramas (por nombre) que `out` cambia dentro de lo que la ropa asegura a su pareja."""
    number = np.asarray(dressed.frames)
    touched = 0
    for team, pids in TEAMS.items():
        secured = [d for d in clothing if d.mates[team]]
        if secured and any(d.ref_after_gap for d in clothing):
            secured.append(clothing[0])
        inside = np.zeros(len(number), bool)
        for d in secured:
            inside |= (number >= d.cut_frame) & (number <= d.end_frame)
        for p in pids:
            a, b = out.positions[p][inside], dressed.positions[p][inside]
            touched += int((~((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)).sum())
    return touched


def run_job(job) -> dict:
    if job[0] in FORCED:
        return forced_job(job)
    if job[0] in LONG_LOSS:
        return long_loss_job(job)
    return {"t306": t306_job, "clothing": clothing_job, "long": long_job}.get(job[0], match_job)(job)


def seed_of(job) -> int:
    return job[2] if job[0] in ("long", "t306", "clothing") else job[1]


def jobs_for(scenarios, seeds, fps: float = MASTER_FPS) -> list[tuple]:
    if set(seeds) & set(SPENT_SEEDS):
        raise ValueError("las semillas 600–619 están gastadas: nadie las vuelve a ejecutar")
    out: list[tuple] = []
    for name in scenarios:
        if name == "long":
            out += [(name, kinds, s, LONG_NOISE) for kinds in LONG_KINDS for s in seeds]
        elif name in LONG_LOSS:
            out += [(name, s, LONG_NOISE) for s in seeds if s in LONG_LOSS[name][1]]
        elif name == "t306":
            out += [(name, v, s, n) for v in T306 for n in NOISES for s in seeds]
        elif name == "clothing":
            out += [(name, c, s, n) for c in CLOTHING for n in NOISES for s in seeds]
        else:
            rate = () if fps == MASTER_FPS else (fps,)
            out += [(name, s, n, *rate) for n in NOISES for s in seeds]
    return out


def run(jobs, workers: int, allowed: range = DEV_SEEDS, out: Path | None = None) -> list[dict]:
    """Mide `jobs` en `workers` procesos, cada uno con la regla anterior cargada. Antes de lanzar nada comprueba que
    todas las semillas están en `allowed`, las que admite la orden. Con `out`, cada proceso guarda su partido al
    acabarlo, se dice por `stderr` cuántos van y no se devuelve nada: se leen con `load`."""
    refused = sorted(s for s in {seed_of(job) for job in jobs} if s not in allowed or any(s in r for r in NEVER))
    if refused:
        raise ValueError(f"semillas que esta orden no admite (sólo {allowed[0]}–{allowed[-1]}, y ninguna gastada ni "
                         f"aplazada): {refused[:10]}")
    source = base_source()
    for var in THREAD_VARS:  # los procesos hijos lo heredan antes de cargar numpy
        os.environ[var] = "1"
    workers = max(1, min(workers, os.cpu_count() or 1))
    with ProcessPoolExecutor(workers, initializer=load_base, initargs=(source,)) as ex:
        if out is None:
            return list(ex.map(run_job, jobs))
        for i, _ in enumerate(ex.map(partial(saved_job, out=out), jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} de esta tanda", file=sys.stderr, flush=True)
    return []


# ---------------------------------------------------------------------------------- a prueba de cortes (ensayo y reserva)


def job_path(out: Path, job) -> Path:
    return Path(out) / f"{'_'.join(map(str, job))}.pkl"


def _write(path: Path, data: bytes) -> None:
    """Escribe en un temporal y lo renombra: `path` existe entero o no existe."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save(out: Path, job, result: dict) -> None:
    _write(job_path(out, job), pickle.dumps(result))


def load(out: Path, job) -> dict:
    # sólo los ficheros que ha escrito `save` en el directorio de esta orden, no una entrada externa
    return pickle.loads(job_path(out, job).read_bytes())


def saved_job(job, out: Path) -> None:
    save(out, job, run_job(job))


def stamp(which: str) -> dict[str, str]:
    """Lo que identifica una ejecución guardada: la orden, el commit y el SHA-256 de `sides.py` y de este script."""
    got = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                         encoding="utf-8", check=True)
    return {"orden": f"seen {which}", "commit": got.stdout.strip(),
            "sides_sha256": hashlib.sha256(Path(sides.__file__).read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def check_out(out: Path, which: str) -> None:
    """Deja anotado en `out/orden.json` con qué se mide; si ya había algo medido con otra orden, otra regla u otro
    script, o sin anotar, `RuntimeError`. El commit se anota y no se compara: el diario puede avanzar."""
    out.mkdir(parents=True, exist_ok=True)
    path, now = out / "orden.json", stamp(which)
    if not path.exists():
        if any(out.glob("*.pkl")):
            raise RuntimeError(f"{out}: hay partidos guardados sin orden.json; no se sabe con qué se midieron")
        _write(path, json.dumps(now, indent=2).encode())
        return
    before = json.loads(path.read_text(encoding="utf-8"))
    changed = [key for key in ("orden", "sides_sha256", "script_sha256") if before.get(key) != now[key]]
    if changed:
        raise RuntimeError(f"{out}: se midió con otro valor de {', '.join(changed)}; no se puede continuar ahí")


def run_saved(which: str, out: Path, workers: int) -> list[str]:
    """`seen trial` y `seen reserve`: mide sólo lo que falta en `out` y, con todos los partidos, devuelve el informe
    de cada mitad."""
    scenarios, halves = SEEN[which]
    jobs = [jobs_for(scenarios, half) for half in halves]
    check_out(out, which)
    total = sum(map(len, jobs))
    have = sum(job_path(out, job).exists() for part in jobs for job in part)
    print(f"seen {which}: {have}/{total} partidos guardados en {out}", file=sys.stderr, flush=True)
    for half, part in zip(halves, jobs, strict=True):
        missing = [job for job in part if not job_path(out, job).exists()]
        if missing:
            run(missing, workers, allowed=half, out=out)
    lines = []
    for half, part in zip(halves, jobs, strict=True):
        lines.append(f"== seen {which}, semillas {half[0]}–{half[-1]}")
        lines += report(scenarios, [load(out, job) for job in part])
    return lines


# ---------------------------------------------------------------------------------- tablas


def _ok(value: bool) -> str:
    return "cumple" if value else "NO CUMPLE"


def _corrections(r: dict, team: str | None = None, key: str = "new") -> int:
    teams = TEAMS if team is None else (team,)
    return sum(r[key]["kinds"][t].count("assumed") for t in teams)


def _quiet(r: dict) -> bool:
    return _corrections(r) == 0 and r["new"]["same"]


def _verdict(cases: int, ok: bool) -> str:
    return "sin casos" if cases == 0 else _ok(ok)


def _five(summary: dict, names: slice = slice(None)) -> bool:
    """¿Calor ≤ 5 % en esos nombres, y medido? Un nombre sin datos en el mapa de juego no cuenta."""
    return max(summary["heat"][names]) <= 5 and min(summary["seconds"][names]) > 0


def _old_five(r: list[dict], names: slice = slice(None)) -> int | None:
    """Semillas con esos nombres en ≤ 5 % con la regla anterior, o `None` si no se ha medido."""
    return sum(_five(x["old"], names) for x in r) if all("old" in x for x in r) else None


def _max_line(head: str, r: list[dict], names: slice = slice(None)) -> str:
    """T-318: el máximo de calor con cada regla. Pasar de `MAX_HEAT` queda pendiente y no decide."""
    new, old = (max(max(x[key]["heat"][names]) for x in r) for key in ("new", "old"))
    over = f" (pasa del {MAX_HEAT:g} %)"
    line = (f"{head} máximo {new:.2f} %{over if new > MAX_HEAT else ''}; con la regla anterior {old:.2f} %"
            f"{over if old > MAX_HEAT else ''}")
    return line + ("; INCUMPLIDO y pendiente (T-314); no decide T-318" if new > MAX_HEAT else "")


def _pairs(r: list[dict], key: str = "new") -> tuple[int, int]:
    """Parejas con los nombres bien en `main` de principio a fin y, de ellas, las que acaban con nombres mal con la
    regla `key`."""
    right = [(x, t) for x in r for t in TEAMS if x["main"]["wrong"][t] == 0]
    return len(right), sum(x[key]["wrong"][t] > 0 for x, t in right)


def _broken_limit(name: str, loss: int, r: list[dict]) -> tuple[str, bool, str]:
    """Parejas rotas de un escenario con pérdidas de (c) o (d1): `(cifras, ¿cumple?, nota)`. El tope es `SC15_BROKEN`,
    salvo `d1_loss5` en el ensayo y la reserva con la regla anterior medida: ahí, no más que ella, y en la reserva
    además no más de `RESERVE_BROKEN`."""
    broken = _pairs(r)[1]
    relative = (name == "d1_loss5" and all("old" in x for x in r)
                and all(any(seed_of(x["job"]) in seeds for seeds in RELATIVE_SEEDS) for x in r))
    if not relative:
        return str(broken), broken <= SC15_BROKEN[loss], ""
    old = _pairs(r, "old")[1]
    note = f"; más de {SC15_BROKEN[loss]}: límite conocido, casos en «cambios de {name}»"
    figures, ok = f"{broken} (anterior {old})", broken <= old
    if any(seed_of(x["job"]) in SEEN["reserve"][1][0] for x in r):
        figures, ok = f"{broken} (anterior {old}; tope {RESERVE_BROKEN})", ok and broken <= RESERVE_BROKEN
    return figures, ok, note if broken > SC15_BROKEN[loss] else ""


def report_scenario(name: str, noise: float, r: list[dict], fps: float = MASTER_FPS) -> list[str]:
    """Líneas de resumen de un escenario y ruido; `r` son sus resultados, en orden de semilla."""
    n = len(r)
    head = f"{name} {noise:g} px"
    kind, loss = split_name(name)
    if fps != MASTER_FPS:
        five = sum(_five(x["new"]) for x in r)
        worst = max(max(x["new"]["heat"]) for x in r)
        verdict = f" {_ok(five == n)}" if name == "a" else ""
        return [f"{head} SC14 a {fps:g} fps: los cuatro <= 5 %: {five}/{n}, máximo {worst:.2f} %{verdict}"]
    if loss in SC15_BROKEN:
        sc = "SC15" if single_percent(name) is None else "SC16"
        if kind == "a":
            five = sum(_five(x["new"]) for x in r)
            worst = max(max(x["new"]["heat"]) for x in r)
            line = f"{head} {sc}: los cuatro <= 5 %: {five}/{n}, máximo {worst:.2f} %"
            if sc == "SC16":  # sin umbral
                return [f"{line}; correcciones {sum(map(_corrections, r))}"]
            old = _old_five(r)
            if old is None:  # sin la regla anterior, los umbrales de T-312
                return [f"{line} {_ok(five >= 0.9 * n and worst <= MAX_HEAT)}"]
            count = (f"{head} {sc}: los cuatro <= 5 %: {five}/{n} (anterior {old}/{n}) "
                     f"{_ok(five >= 0.9 * n and five >= old)}")
            return [count, _max_line(f"{head} {sc}:", r)]
        right = _pairs(r)[0]
        figures, ok, note = _broken_limit(name, loss, r)
        return [(f"{head} {sc}: parejas bien en main {right}/{2 * n}; de ellas con nombres mal {figures} "
                 f"{_verdict(right, ok)}; correcciones {sum(map(_corrections, r))}{note}")]
    if kind == "a" or name == "mix":
        sc = ("SC13", "SC13", "SC13") if name != "a" else ("SC1", "SC2", "SC3")
        main20 = sum(max(x["main"]["heat"]) >= 20 for x in r)
        five = sum(_five(x["new"]) for x in r)
        worst = max(max(x["new"]["heat"]) for x in r)
        right = [x for x in r if not any(x["main"]["wrong"].values())]
        lines = [(f"{head} {sc[0]}: main con alguien >= 20 %: {main20}/{n}, fotogramas con rivales mezclados "
                  f"{sum(x['main']['rivals'] for x in r)}; correcciones de team_fix {sum(x['fixes'] for x in r)}"),
                 (f"{head} {sc[1]}: los cuatro <= 5 %: {five}/{n}, máximo {worst:.2f} %; correcciones "
                  f"{sum(map(_corrections, r))}"),
                 (f"{head} {sc[2]}: semillas en que main acierta siempre {len(right)}, de ellas sin tocar "
                  f"{sum(map(_quiet, right))}")]
        if name == "a":
            old = _old_five(r)
            lines[0] += " " + _ok(main20 >= n / 2 and not any(x["main"]["rivals"] for x in r))
            lines[2] += " " + _verdict(len(right), all(map(_quiet, right)))
            if old is None:
                lines[1] += " " + _ok(five >= 0.9 * n and worst <= MAX_HEAT)
            else:
                lines[1] = (f"{head} {sc[1]}: los cuatro <= 5 %: {five}/{n} (anterior {old}/{n}); correcciones "
                            f"{sum(map(_corrections, r))} {_ok(five >= 0.9 * n and five >= old)}")
                lines.append(_max_line(f"{head} {sc[1]}:", r))
        return lines
    if name in ("b", "c"):
        quiet = sum(map(_quiet, r))
        return [f"{head} SC{3 if name == 'b' else 4}: sin correcciones y salida idéntica {quiet}/{n} {_ok(quiet == n)}"]
    if name == "c_doubt":
        right = [x for x in r if not any(x["main"]["wrong"].values())]
        quiet = sum(_corrections(x) == 0 for x in right)
        return [(f"{head} SC5: main conserva los nombres en {len(right)}/{n}; sin correcciones {quiet}/{len(right)} "
                 f"{_verdict(len(right), quiet >= 0.95 * len(right))}")]
    if kind == "c":
        right, broken = _pairs(r)
        return [(f"{head} SC13: parejas bien en main {right}/{2 * n}; de ellas con nombres mal {broken}; correcciones "
                 f"{sum(map(_corrections, r))}; calor máximo {max(max(x['new']['heat']) for x in r):.2f} %")]
    if kind == "d1":
        fine = sum(not any(x["new"]["wrong"].values()) for x in r)
        quiet = sum(_corrections(x) == 0 for x in r)
        real = sum(all("real" in x["new"]["kinds"][t] for t in TEAMS) for x in r)
        line = (f"{head} {'SC6' if loss is None else 'SC13'}: nombres correctos {fine}/{n}, sin correcciones "
                f"{quiet}/{n}, `real` en las dos parejas {real}/{n}; calor máximo "
                f"{max(max(x['new']['heat']) for x in r):.2f} %")
        if loss is None:
            return [f"{line} {_ok(fine == quiet == real == n)}"]
        right, broken = _pairs(r)
        return [f"{line}; parejas bien en main {right}/{2 * n}, de ellas con nombres mal {broken}"]
    if name == "d2":
        pairs = [(x, t) for x in r for t in TEAMS if x["main"]["wrong"][t] == 0]
        noted = [(x, t) for x, t in pairs if "assumed" in x["new"]["kinds"][t]]
        silent = sum(x["new"]["wrong"][t] > 0 and "assumed" not in x["new"]["kinds"][t] for x, t in pairs)
        heats = [max(x["new"]["heat"][PLAYER_IDS.index(p)] for p in TEAMS[t]) for x, t in noted]
        five = sum(_five(x["manual"]) for x in r)
        spread = f"; calor {min(heats):.1f}–{max(heats):.1f} %, mediana {statistics.median(heats):.1f} %" if heats else ""
        return [(f"{head} SC7 (d2): parejas con main acertando {len(pairs)}/{2 * n}; corrección falsa anotada "
                 f"{len(noted)}; nombres mal en silencio {silent} {_verdict(len(pairs), silent == 0)}{spread}"),
                (f"{head} SC7 (d3): a mano, los cuatro <= 5 %: {five}/{n}, máximo "
                 f"{max(max(x['manual']['heat']) for x in r):.2f} % {_ok(five >= 0.9 * n)}")]
    unsided = sum("unknown" in x["new"]["kinds"]["T1"] and _corrections(x, "T1") == 0 for x in r)
    other = [max(x["new"]["heat"][2:]) for x in r]
    five = sum(_five(x["new"], slice(2, None)) for x in r)
    sc8 = f"{head} SC8: T1 «no se sabe» sin correcciones {unsided}/{n} {_ok(unsided == n)}; T2 <= 5 %: {five}/{n}"
    if _old_five(r) is None:
        return [f"{sc8}, máximo {max(other):.2f} % {_ok(five >= 0.9 * n and max(other) <= MAX_HEAT)}"]
    return [f"{sc8} {_ok(five >= 0.9 * n)}", _max_line(f"{head} SC8, T2:", r, slice(2, None))]


def report_forced(name: str, noise: float, r: list[dict]) -> str:
    """Línea de un escenario forzado de T-315 y ruido: un caso por semilla y pareja; el calor, el de los dos jugadores
    de la pareja forzada. Empeora si cualquiera de los cuatro nombres sube más de `WORSE_PP` puntos."""
    cases = [case for x in r for case in x["cases"]]
    n = len(cases)
    rises = [max(b - a for a, b in zip(c["main"]["heat"], c["new"]["heat"], strict=True)) for c in cases]
    worse = sum(v > WORSE_PP for v in rises)
    mine = [slice(0, 2) if c["team"] == "T1" else slice(2, 4) for c in cases]
    five = sum(_five(c["new"], s) for c, s in zip(cases, mine, strict=True))
    silent = sum("unclear_start" in c["new"]["kinds"][c["team"]] for c in cases)
    unknown = sum("unknown" in c["new"]["kinds"][c["team"]] for c in cases)
    new, main = ([v for c, s in zip(cases, mine, strict=True) for v in c[key]["heat"][s]] for key in ("new", "main"))
    sc = "SC3" if name in START else "SC9" if name in LIMITS else "SC11"
    verdict = ""
    if name in START:
        verdict = f" {_ok(worse == 0)}"
    elif name in LIMITS and noise == 2.0:
        verdict = f" {_ok(worse <= LIMITS[name])} (tope {LIMITS[name]})"
    return (f"{name} {noise:g} px {sc}: empeoran {worse}/{n}{verdict}; la pareja queda <= 5 % en {five}/{n}; calladas "
            f"por comienzo dudoso {silent}/{n}, «no se sabe» {unknown}/{n}; calor medio {statistics.mean(new):.1f} % "
            f"(main {statistics.mean(main):.1f} %), máximo {max(new):.1f} % (main {max(main):.1f} %); peor subida "
            f"{max(rises):+.1f} puntos")


def report_long(results: list[dict]) -> list[str]:
    """SC10 de T-315, sin umbral: en cuántas parejas la función calla para todo el partido, y por qué motivo."""
    lines = []
    for kinds in LONG_KINDS:
        r = [x for x in results if x["job"][1] == kinds]
        if not r:
            continue
        n = 2 * len(r)
        silent, unknown = (sum(k in x["after"]["kinds"][t] for x in r for t in TEAMS)
                           for k in ("unclear_start", "unknown"))
        lines.append(f"long {kinds} {LONG_NOISE:g} px SC10: {min(x['minutes'] for x in r):.0f}–"
                     f"{max(x['minutes'] for x in r):.0f} min; parejas calladas todo el partido: por comienzo dudoso "
                     f"{silent}/{n}, «no se sabe» {unknown}/{n}; correcciones "
                     f"{sum(_corrections(x, key='after') for x in r)}; calor máximo "
                     f"{max(max(x['after']['heat']) for x in r):.1f} % (main "
                     f"{max(max(x['before']['heat']) for x in r):.1f} %)")
    return lines


def _pairs_of(r: list[dict]) -> list[tuple[int, str, dict]]:
    """`(semilla, pareja, {main, old, new})` de los resultados de un escenario corto o forzado."""
    out = []
    for x in r:
        for team, source in ([(t, x) for t in TEAMS] if "cases" not in x else [(c["team"], c) for c in x["cases"]]):
            out.append((seed_of(x["job"]), team, source))
    return out


def _mine(team: str) -> slice:
    return slice(0, 2) if team == "T1" else slice(2, 4)


def report_compare(name: str, noise: float, r: list[dict]) -> list[str]:
    """T-318: la regla nueva frente a la anterior en un escenario y ruido."""
    pairs = _pairs_of(r)
    right = [(seed, team, x) for seed, team, x in pairs if x["main"]["wrong"][team] == 0]
    blocks = sorted({seed // 20 for seed, _, _ in pairs})
    broken = {}
    for key in ("old", "new"):
        found = [seed // 20 for seed, team, x in right if x[key]["wrong"][team] > 0]
        broken[key] = (len(found), ", ".join(str(found.count(b)) for b in blocks))
    lost = [f"s{seed} {team}" for seed, team, x in pairs
            if max(x["main"]["heat"][_mine(team)]) > 5 and _five(x["old"], _mine(team))
            and not _five(x["new"], _mine(team))]
    quiet = {k: sum(k in x["new"]["kinds"][team] and not set(QUIET) & set(x["old"]["kinds"][team])
                    for _, team, x in pairs) for k in QUIET}
    five = {key: sum(_five(x[key]) for x in r) for key in ("old", "new")} if "cases" not in r[0] else None
    diffs = [(x["job"], d) for x in r for d in x.get("diffs", [])]
    line = (f"cmp {name} {noise:g} px: parejas bien en main {len(right)}/{len(pairs)}; rotas anterior "
            f"{broken['old'][0]} (por bloque {broken['old'][1]}), nueva {broken['new'][0]} (por bloque "
            f"{broken['new'][1]}); dejan de arreglarse {len(lost)}{': ' + ', '.join(lost) if lost else ''}; "
            f"calladas nuevas {sum(quiet.values())} ("
            + ", ".join(f"{QUIET[k]} {v}" for k, v in quiet.items()) + f"); decisiones distintas {len(diffs)}")
    if five is not None:
        line += (f"; los cuatro <= 5 %: anterior {five['old']}/{len(r)}, nueva {five['new']}/{len(r)}; main con "
                 f"alguien >= 20 %: {sum(max(x['main']['heat']) >= 20 for x in r)}/{len(r)}")
    fewer = [f"s{seed} {team}" for seed, team, x in pairs  # SC6: no es un silencio, pero no queda escondido
             if x["new"]["kinds"][team].count("assumed") < x["old"]["kinds"][team].count("assumed")]
    apart = (f"cmp {name} {noise:g} px: parejas con menos `assumed` que con la regla anterior (sin umbral) "
             f"{len(fewer)}{': ' + ', '.join(fewer) if fewer else ''}")
    extra = []
    if name in NOBODY_WORSE:
        worse = [f"s{seed_of(x['job'])} {PLAYER_IDS[i]} ({x['old']['heat_raw'][i]!r} -> {x['new']['heat_raw'][i]!r})"
                 for x in r for i in range(len(PLAYER_IDS))[NOBODY_WORSE[name]]
                 if x["new"]["heat_raw"][i] > x["old"]["heat_raw"][i]]
        extra.append(f"cmp {name} {noise:g} px: nadie peor que con la regla anterior (calor sin redondear): jugadores "
                     f"con más calor {len(worse)} {_ok(not worse)}{': ' + ', '.join(worse) if worse else ''}")
    if name.startswith("d1") and any("real" in x for x in r):
        real = [row for x in r if "real" in x for row in x["changes"]
                if any(abs(row["at"] - c) <= REAL_CHANGE_S for c in x["real"].get(row["team"], []))]
        extra.append(f"cmp {name} {noise:g} px: cruces reales reconocidos "
                     f"{sum(row['fault'] is None for row in real)}/{len(real)}")
    for seed, team, x in pairs:
        broke = x["main"]["wrong"][team] == 0 and x["new"]["wrong"][team] > 0
        rose = x["new"]["wrong"][team] > x["old"]["wrong"][team] or any(
            b > a for a, b in zip(x["old"]["heat_raw"][_mine(team)], x["new"]["heat_raw"][_mine(team)], strict=True))
        if broke or rose:
            rows = "; ".join(_row_text(row) for row in x.get("changes", []) if row["team"] == team)
            extra.append(f"  cambios de {name} s{seed} {noise:g}px {team} ({'rota' if broke else 'peor'}): "
                         f"{rows or 'sin cambios de estado'}")
    return [line, apart, *extra, *(_diff_line(name, job, d) for job, d in diffs)]


def _row_text(row: dict) -> str:
    """Una fila de `change_log`."""
    doubt = ("sin duda" if row["doubt"] is None
             else f"duda {row['doubt']:.1f} s, coste {row['cost']:.1f} s")
    seen = "visto" if row["fault"] is None else f"no visto ({row['fault']})"
    kept = "" if row["doubt"] is None else ", conservado como visto" if row["kept"] else ", va a la duda"
    return f"cambio {row['at']:.1f} s, {doubt}, tramo anterior {row['previous']:.1f} s, cruce {seen}{kept}"


def _diff_line(name: str, job, d: dict) -> str:
    changes = "; ".join(map(_row_text, d["changes"])) or "sin cambios de estado"
    main, old, new = d["wrong"]
    noise = job[3] if job[0] in ("long", "t306", "clothing") else job[2]
    before, after = (",".join(d[k]) or "-" for k in ("old", "new"))
    return (f"  distinta {name} s{seed_of(job)} {noise:g}px {d['team']}: {before} -> {after}; {changes}; "
            f"fotogramas mal main/anterior/nueva {main}/{old}/{new}; corrección anterior buena: "
            f"{'sí' if old < main else 'no'}")


def report_long_loss(name: str, r: list[dict]) -> list[str]:
    """(e) de T-318: vídeos con decisiones y salida idénticas a las de la regla anterior, y parejas en las que la
    regla nueva sin la frontera habría decidido distinto."""
    lines = []
    head = f"{name} {LONG_NOISE:g} px, {min(x['minutes'] for x in r):.0f}–{max(x['minutes'] for x in r):.0f} min"
    for added, label in ((False, "tal cual"), (True, "con la duda añadida")):
        passes = [p for x in r for p in x["passes"] if p["added"] == added]
        same = sum(p["identical"] for p in passes)
        lines.append(f"{head}; {label}: idénticos {same}/{len(passes)} {_ok(same == len(passes))}; sin la frontera "
                     f"habría decidido distinto en {sum(len(p['would']) for p in passes)}/{2 * len(passes)} parejas")
    return lines


def report(scenarios, results: list[dict]) -> list[str]:
    lines = [f"main = {MAIN_SHA}; regla anterior = {BASE_SHA[:12]}; constantes {CONSTANTS}"]
    for name in scenarios:
        mine = [x for x in results if x["job"][0] == name]
        if name in LONG_LOSS:
            lines += report_long_loss(name, mine) if mine else []
            continue
        if name in ("t306", "clothing", "long"):  # sus comparaciones: lo que difiere, uno a uno
            diffs = [(x["job"], d) for x in mine for d in x.get("diffs", [])]
            if any("diffs" in x for x in mine):
                lines.append(f"cmp {name}: decisiones distintas {len(diffs)}")
                lines += [_diff_line(name, job, d) for job, d in diffs]
            if name == "t306" and any("broken_old" in x for x in mine):
                lines.append(f"cmp t306: rotas por la opción, anterior {sum(x['broken_old'] for x in mine)}, nueva "
                             f"{sum(x['broken'] for x in mine)}")
        if name == "t306":
            for v in T306:
                for noise in NOISES:
                    r = [x for x in mine if x["job"][1] == v and x["job"][3] == noise]
                    broken = sum(x["broken"] for x in r)
                    lines.append(f"t306 {v} {noise:g} px SC10: main acaba bien {sum(x['good'] for x in r)}/{len(r)}; "
                                 f"rotas por la opción {broken} {_ok(broken == 0)}; correcciones "
                                 f"{sum(x['fixes'] for x in r)}; parejas calladas por comienzo dudoso "
                                 f"{sum(x.get('silent', 0) for x in r)}/{2 * len(r)}")
            continue
        if name == "clothing":
            for c in CLOTHING:
                for noise in NOISES:
                    r = [x for x in mine if x["job"][1] == c and x["job"][3] == noise]
                    kinds = [k for x in r for k in x["kinds"]]
                    touched = sum(x["touched"] for x in r)
                    lines.append(f"ropa {c[1]} (comparten {c[0]}) {noise:g} px SC11: decisiones de ropa que aseguran "
                                 f"compañeros {sum(x['secured'] for x in r)}; blocked {kinds.count('blocked')}, "
                                 f"assumed {kinds.count('assumed')}; fotogramas cambiados dentro de lo asegurado "
                                 f"{touched} {_ok(False) if touched else _verdict(kinds.count('blocked'), True)}")
                    lines.append(f"ropa {c[1]} ({c[0]}) a {noise:g} px: parejas calladas por comienzo dudoso "
                                 f"{kinds.count('unclear_start')}/{2 * len(r)}")
            continue
        if name == "long":
            lines += report_long(mine)
            continue
        for noise in NOISES:
            r = [x for x in mine if x["job"][2] == noise]
            if not r:
                continue
            if name in FORCED:
                lines.append(report_forced(name, noise, r))
            else:
                lines += report_scenario(name, noise, r, *r[0]["job"][3:])
                silent = sum("unclear_start" in x["new"]["kinds"][t] for x in r for t in TEAMS)
                lines.append(f"{name} {noise:g} px: parejas calladas por comienzo dudoso {silent}/{2 * len(r)}")
                why = [k for x in r for t in TEAMS for k in x["new"]["kinds"][t] if k == "unknown"]
                lines.append(f"{name} {noise:g} px: parejas calladas por «no se sabe» {len(why)}/{2 * len(r)}")
            if any("diffs" in x for x in r):
                lines += report_compare(name, noise, r)
    lines.append("por semilla: calor del compañero (%) de P1–P4, main -> con la opción [a mano]; decisiones")
    for x in results:
        for case in x.get("cases", []):
            name, seed, noise = x["job"]
            team = case["team"]
            lines.append(f"  {name} s{seed} {noise:g}px {team}: {_heat(case['main'])} -> {_heat(case['new'])}; "
                         f"{','.join(case['new']['kinds'][team]) or '-'}")
        if "main" not in x:
            continue
        name, seed, noise = x["job"][:3]
        row = f"  {name} s{seed} {noise:g}px: {_heat(x['main'])} -> {_heat(x['new'])}"
        if "manual" in x:
            row += f" [{_heat(x['manual'])}]"
        kinds = " ".join(f"{t}:{','.join(k) or '-'}" for t, k in x["new"]["kinds"].items())
        lines.append(f"{row}; {kinds}")
    measured = [x[key]["seconds"] for x in results for key in ("main", "new", "manual") if key in x]
    if measured:
        low = min(map(min, measured))
        empty = sum(v <= 0 for row in measured for v in row)
        lines.append(f"mapa de juego: el nombre con menos datos tiene {low:.1f} s; nombres sin datos: {empty}")
    return lines


def _heat(summary: dict) -> str:
    return "/".join(f"{v:.1f}" for v in summary["heat"])


# ---------------------------------------------------------------------------------- coste (SC12)


def cmd_cpu(reps: int = 5) -> None:
    m = side_match(0, "a")
    frames = mix_frames(CAM, m.t, m.observed, 0, 2.0)

    def chain(with_sides: bool):
        tracker = PlayerTracker(CALIB, team_fix=True)
        for fd in frames:
            tracker.update(fd)
        track, decisions = tracker.result(), []
        if with_sides:
            track, decisions = review_sides(track, SIDE_CHANGE_MIN_S)
        return track, decisions, smooth_tracks(track, CALIB)

    chain(True)  # calentamiento
    runs: dict[bool, list[float]] = {False: [], True: []}
    outputs = []
    for _ in range(reps):  # intercaladas
        for with_sides in (False, True):
            t0 = time.process_time()
            out = chain(with_sides)
            runs[with_sides].append(time.process_time() - t0)
            if with_sides:
                outputs.append(out)
    base, new = (statistics.median(runs[k]) for k in (False, True))
    track, decisions, sm = outputs[0]
    same = all(d == decisions and _same(a, track)
               and all(np.array_equal(s.positions[p], sm.positions[p], equal_nan=True) for p in PLAYER_IDS)
               for a, d, s in outputs[1:])
    alone = []
    plain = chain(False)[0]
    for _ in range(reps):
        t0 = time.process_time()
        review_sides(plain, SIDE_CHANGE_MIN_S)
        alone.append(time.process_time() - t0)
    print(f"partido (a) semilla 0, 2 px, {len(frames)} fotogramas, mediana de {reps} (process_time)")
    print(f"sin review_sides {base:.3f} s; con review_sides {new:.3f} s; razón {new / base:.3f} "
          f"{_ok(new / base <= 1.2)}; review_sides sola {statistics.median(alone):.3f} s")
    print(f"salida idéntica en las {reps} ejecuciones: {_ok(same)}")


# ----------------------------------------------------------------------------------


def parse_seeds(text: str) -> range:
    a, _, b = text.partition("-")
    seeds = range(int(a), int(b or a) + 1)
    if not seeds or seeds[0] not in DEV_SEEDS or seeds[-1] not in DEV_SEEDS:
        raise argparse.ArgumentTypeError("`dev` sólo admite semillas 0–19 (las 8200–8219 son de QA)")
    return seeds


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev = sub.add_parser("dev")
    dev.add_argument("--scenario", nargs="+", choices=CRITERION + EXTRA, default=list(CRITERION))
    dev.add_argument("--seeds", type=parse_seeds, default=DEV_SEEDS)
    dev.add_argument("--fps", type=float, default=MASTER_FPS, help="fotogramas por segundo (SC14)")
    reserve = sub.add_parser("reserve")
    seen = sub.add_parser("seen")
    seen.add_argument("which", choices=tuple(SEEN))
    seen.add_argument("--out", type=Path, help="directorio de los partidos guardados (obligatorio en trial y reserve)")
    for p in (dev, reserve, seen):
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    sub.add_parser("cpu")
    a = ap.parse_args(argv)
    if a.cmd == "cpu":
        cmd_cpu()
        return
    t0 = time.time()
    if a.cmd == "seen" and (a.out is None) != (a.which == "dev"):
        ap.error("--out es obligatorio en `seen trial` y `seen reserve`, y sólo vale en ellos")
    if a.cmd == "seen" and a.which != "dev":  # cada mitad del ensayo por separado, y las dos se publican juntas
        print("\n".join(run_saved(a.which, a.out, a.workers)), flush=True)
    elif a.cmd == "seen":
        scenarios, (half,) = SEEN[a.which]
        results = run(jobs_for(scenarios, half), a.workers, allowed=half)
        print(f"== seen {a.which}, semillas {half[0]}–{half[-1]}")
        print("\n".join(report(scenarios, results)), flush=True)
    else:
        scenarios, seeds = (a.scenario, a.seeds) if a.cmd == "dev" else (list(CRITERION), RESERVE_SEEDS)
        fps = a.fps if a.cmd == "dev" else MASTER_FPS
        if fps != MASTER_FPS and {"t306", "clothing", "long", *FORCED, *LONG_LOSS} & set(scenarios):
            ap.error("--fps no se aplica a t306, clothing, long, a los escenarios forzados ni a los largos")
        results = run(jobs_for(scenarios, seeds, fps), a.workers)
        print("\n".join(report(scenarios, results)))
    print(f"tiempo {time.time() - t0:.0f} s con {a.workers} procesos", file=sys.stderr)


if __name__ == "__main__":
    main()
