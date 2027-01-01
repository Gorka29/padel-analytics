"""T-312 y T-315: medidas de `review_sides` (el lado de cada jugador para no confundir a los compañeros).

    .venv/bin/python scripts/experiments/sides_eval.py dev                    # semillas 0–19 (tablas del diario)
    .venv/bin/python scripts/experiments/sides_eval.py dev --scenario a b     # sólo esos escenarios
    .venv/bin/python scripts/experiments/sides_eval.py dev --scenario a --seeds 0-4 --fps 15   # SC14 con tracker
    .venv/bin/python scripts/experiments/sides_eval.py reserve                # semillas 8200–8219: SÓLO QA, una vez
    .venv/bin/python scripts/experiments/sides_eval.py cpu                    # coste (SC12): sola en la máquina

Las semillas 600–619 (reserva gastada de T-312) se rechazan siempre.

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
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from padel.tracking.clothing import review_clothing
from padel.tracking.players import PlayerTracker
from padel.tracking.sides import CONSTANTS, review_sides
from padel.tracking.smoothing import smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

MAIN_SHA = "89e6d53"  # `main` al partir (T-315)
NOISES = (0.0, 2.0)
DEV_SEEDS = range(20)
RESERVE_SEEDS = range(8200, 8220)  # SÓLO QA
SPENT_SEEDS = range(600, 620)  # la reserva de T-312: nadie la vuelve a ejecutar
SIDE_CHANGE_MIN_S = 5.0  # el `side_change_min_s` por defecto del tracker
SC15 = ("a_loss2", "c_loss2", "d1_loss2", "a_loss5", "c_loss5", "d1_loss5")  # `_lossN`: N % de detecciones perdidas
SC16 = ("a_loss5s3", "c_loss5s3", "d1_loss5s3")  # `sM`: además, un M % de fotogramas sueltos
START = ("start_seen", "start_doubt", "start_play")  # SC3 y SC6 de T-315
# SC1–SC8, SC15 y SC16 de T-312, y SC3 de T-315
CRITERION = ("a", "b", "c", "c_doubt", "d1", "d2", "e_fast", "e_slow", *SC15, *SC16, *START)
# SC10, SC11 y SC13 de T-312 (`_loss` sin número: 10 %); SC9–SC11 de T-315
EXTRA = ("t306", "clothing", "a_loss", "c_loss", "d1_loss", "mix",
         *(name for name in FORCED if name.startswith("lim_")), "long")
LONG_NOISE = 2.0
LIMITS = {"lim_hidden_as_study": 30, "lim_short": 3}  # tope de casos que empeoran (SC9 de T-315, a 2 px)
WORSE_PP = 5.0  # *empeora*: más de estos puntos sobre lo que ese jugador tenía en `main`
SC15_BROKEN = {2: 1, 5: 2}  # % perdido -> parejas de (c) o (d1) que pueden acabar mal, por escenario y ruido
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
    return {"heat": [round(100 * v, 2) for v in heat], "seconds": [round(v, 1) for v in seconds],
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


def _review(track, **kw):
    out, decisions = review_sides(track, SIDE_CHANGE_MIN_S, **kw)
    check_silent(track, out, decisions)
    return out, decisions


def forced_job(job) -> dict:
    name, seed, noise = job
    m = side_match(seed, FORCED[name][1])
    frames, track, fixes = tracked(m.t, m.observed, seed, noise)
    origin = origin_frames(track, frames)
    cases = []
    for team in TEAMS:
        forced, _ = force(name, seed, team, track, origin)
        out, decisions = _review(forced)
        main = _summary(forced, forced, frames, m.points, [])
        cases.append({"team": team, "main": main,
                      "new": _summary(out, forced, frames, m.points, decisions, main)})
    return {"job": job, "fixes": len(fixes), "cases": cases}


def long_job(job) -> dict:
    _, kinds, seed, noise = job
    m = long_match(seed, kinds)
    frames, track, _ = tracked(m.t, m.observed, seed, noise)
    out, decisions = _review(track)
    main = _summary(track, track, frames, m.points, [])
    return {"job": job, "minutes": float(m.t[-1]) / 60, "before": main,
            "after": _summary(out, track, frames, m.points, decisions, main)}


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
    if kind == "d2":
        out, decisions = _review(track, manual=m.manual)
        res["manual"] = _summary(out, track, frames, m.points, decisions, main)
    return res


def t306_job(job) -> dict:
    _, variant, seed, noise = job
    t, _, observed, meta = rivals_lost(seed) if variant == "b" else gate_side_change(seed, variant)
    frames, track, _ = tracked(t, observed, seed, noise)
    out, decisions = _review(track)
    good = [mix_scores(t, origin_frames(tr, frames), meta["t_last"] + 1.0)["wrong"] == 0 for tr in (track, out)]
    return {"job": job, "broken": good[0] and not good[1], "good": good[0],
            "fixes": sum(d.kind == "assumed" for d in decisions),
            "silent": sum(d.kind == "unclear_start" for d in decisions)}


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
    return {"job": job, "touched": _touched(dressed, out, clothing), "kinds": [d.kind for d in decisions],
            "secured": sum(any(d.mates.values()) for d in clothing)}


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
    return {"t306": t306_job, "clothing": clothing_job, "long": long_job}.get(job[0], match_job)(job)


def jobs_for(scenarios, seeds, fps: float = MASTER_FPS) -> list[tuple]:
    if set(seeds) & set(SPENT_SEEDS):
        raise ValueError("las semillas 600–619 están gastadas: nadie las vuelve a ejecutar")
    out: list[tuple] = []
    for name in scenarios:
        if name == "long":
            out += [(name, kinds, s, LONG_NOISE) for kinds in LONG_KINDS for s in seeds]
        elif name == "t306":
            out += [(name, v, s, n) for v in T306 for n in NOISES for s in seeds]
        elif name == "clothing":
            out += [(name, c, s, n) for c in CLOTHING for n in NOISES for s in seeds]
        else:
            rate = () if fps == MASTER_FPS else (fps,)
            out += [(name, s, n, *rate) for n in NOISES for s in seeds]
    return out


def run(jobs, workers: int) -> list[dict]:
    for var in THREAD_VARS:  # los procesos hijos lo heredan antes de cargar numpy
        os.environ[var] = "1"
    workers = max(1, min(workers, os.cpu_count() or 1))
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(run_job, jobs))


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


def _pairs(r: list[dict]) -> tuple[int, int]:
    """Parejas con los nombres bien en `main` de principio a fin y, de ellas, las que acaban con nombres mal."""
    right = [(x, t) for x in r for t in TEAMS if x["main"]["wrong"][t] == 0]
    return len(right), sum(x["new"]["wrong"][t] > 0 for x, t in right)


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
            return [f"{line} {_ok(five >= 0.9 * n and worst <= 15)}"]
        right, broken = _pairs(r)
        return [(f"{head} {sc}: parejas bien en main {right}/{2 * n}; de ellas con nombres mal {broken} "
                 f"{_verdict(right, broken <= SC15_BROKEN[loss])}; correcciones {sum(map(_corrections, r))}")]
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
            lines[0] += " " + _ok(main20 >= n / 2 and not any(x["main"]["rivals"] for x in r))
            lines[1] += " " + _ok(five >= 0.9 * n and worst <= 15)
            lines[2] += " " + _verdict(len(right), all(map(_quiet, right)))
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
    return [(f"{head} SC8: T1 «no se sabe» sin correcciones {unsided}/{n} {_ok(unsided == n)}; T2 <= 5 %: {five}/{n}, "
             f"máximo {max(other):.2f} % {_ok(five >= 0.9 * n and max(other) <= 15)}")]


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


def report(scenarios, results: list[dict]) -> list[str]:
    lines = [f"main = {MAIN_SHA}; constantes {CONSTANTS}"]
    for name in scenarios:
        mine = [x for x in results if x["job"][0] == name]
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
                continue
            lines += report_scenario(name, noise, r, *r[0]["job"][3:])
            silent = sum("unclear_start" in x["new"]["kinds"][t] for x in r for t in TEAMS)
            lines.append(f"{name} {noise:g} px: parejas calladas por comienzo dudoso {silent}/{2 * len(r)}")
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
    for p in (dev, reserve):
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    sub.add_parser("cpu")
    a = ap.parse_args(argv)
    if a.cmd == "cpu":
        cmd_cpu()
        return
    scenarios, seeds = (a.scenario, a.seeds) if a.cmd == "dev" else (list(CRITERION), RESERVE_SEEDS)
    fps = a.fps if a.cmd == "dev" else MASTER_FPS
    if fps != MASTER_FPS and {"t306", "clothing", "long", *FORCED} & set(scenarios):
        ap.error("--fps no se aplica a t306, clothing, long ni a los escenarios forzados")
    t0 = time.time()
    results = run(jobs_for(scenarios, seeds, fps), a.workers)
    print("\n".join(report(scenarios, results)))
    print(f"tiempo {time.time() - t0:.0f} s con {a.workers} procesos", file=sys.stderr)


if __name__ == "__main__":
    main()
