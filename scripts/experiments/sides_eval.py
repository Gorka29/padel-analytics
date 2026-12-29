"""T-312: medidas de `review_sides` (el lado de cada jugador para no confundir a los compañeros).

    .venv/bin/python scripts/experiments/sides_eval.py dev                    # semillas 0–19 (tablas del diario)
    .venv/bin/python scripts/experiments/sides_eval.py dev --scenario a b     # sólo esos escenarios
    .venv/bin/python scripts/experiments/sides_eval.py reserve                # semillas 600–619: SÓLO QA, una vez
    .venv/bin/python scripts/experiments/sides_eval.py cpu                    # coste (SC12): sola en la máquina

Un trabajo = escenario × semilla × ruido: genera el partido y pasa el tracker de `main` (`team_fix=True`; el tracker no
cambia en T-312) una sola vez, y con esa salida hace todas las comparaciones. Los trabajos se reparten entre procesos,
con un hilo de numpy por proceso; el resultado no depende de cuántos sean.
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
from side_scenarios import burst_losses, partner_heat, rival_frames, side_match

from padel.tracking.clothing import review_clothing
from padel.tracking.players import PlayerTracker
from padel.tracking.sides import CONSTANTS, review_sides
from padel.tracking.smoothing import smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

MAIN_SHA = "c9e1570"  # `main` al partir
NOISES = (0.0, 2.0)
DEV_SEEDS = range(20)
RESERVE_SEEDS = range(600, 620)  # SÓLO QA
SIDE_CHANGE_MIN_S = 5.0  # el `side_change_min_s` por defecto del tracker
CRITERION = ("a", "b", "c", "c_doubt", "d1", "d2", "e_fast", "e_slow")  # SC1–SC8
EXTRA = ("t306", "clothing", "a_loss", "d1_loss", "mix")  # SC10, SC11 y SC13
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


def _summary(track, base, frames, points, decisions, measured: dict | None = None) -> dict:
    """Medidas de `track`; si es idéntico a `base`, ya medido en `measured`, no se vuelve a suavizar."""
    kinds = {t: [d.kind for d in decisions if d.team == t] for t in TEAMS}
    same = _same(track, base)
    if same and measured is not None:
        return {**measured, "kinds": kinds, "same": True}
    origin = origin_frames(track, frames)
    heat = partner_heat(track, origin, points, CALIB)
    return {"heat": [round(100 * heat[p], 2) for p in PLAYER_IDS], "wrong": {t: _wrong(origin, t) for t in TEAMS},
            "kinds": kinds, "same": same, "rivals": rival_frames(origin)}


def match_job(job) -> dict:
    name, seed, noise = job
    kind = name.removesuffix("_loss")
    m = side_match(seed, kind)
    observed = burst_losses(m.observed, m.t, seed) if name.endswith("_loss") else m.observed
    frames, track, fixes = tracked(m.t, observed, seed, noise)
    out, decisions = review_sides(track, SIDE_CHANGE_MIN_S)
    main = _summary(track, track, frames, m.points, [])
    res = {"job": job, "fixes": len(fixes), "main": main,
           "new": _summary(out, track, frames, m.points, decisions, main)}
    if kind == "d2":
        out, decisions = review_sides(track, SIDE_CHANGE_MIN_S, manual=m.manual)
        res["manual"] = _summary(out, track, frames, m.points, decisions, main)
    return res


def t306_job(job) -> dict:
    _, variant, seed, noise = job
    t, _, observed, meta = rivals_lost(seed) if variant == "b" else gate_side_change(seed, variant)
    frames, track, _ = tracked(t, observed, seed, noise)
    out, decisions = review_sides(track, SIDE_CHANGE_MIN_S)
    good = [mix_scores(t, origin_frames(tr, frames), meta["t_last"] + 1.0)["wrong"] == 0 for tr in (track, out)]
    return {"job": job, "broken": good[0] and not good[1], "good": good[0],
            "fixes": sum(d.kind == "assumed" for d in decisions)}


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
    out, decisions = review_sides(dressed, SIDE_CHANGE_MIN_S, clothing=clothing)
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
    return {"job": job, "touched": touched, "kinds": [d.kind for d in decisions],
            "secured": sum(any(d.mates.values()) for d in clothing)}


def run_job(job) -> dict:
    return {"t306": t306_job, "clothing": clothing_job}.get(job[0], match_job)(job)


def jobs_for(scenarios, seeds) -> list[tuple]:
    out: list[tuple] = []
    for name in scenarios:
        if name == "t306":
            out += [(name, v, s, n) for v in T306 for n in NOISES for s in seeds]
        elif name == "clothing":
            out += [(name, c, s, n) for c in CLOTHING for n in NOISES for s in seeds]
        else:
            out += [(name, s, n) for n in NOISES for s in seeds]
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


def report_scenario(name: str, noise: float, r: list[dict]) -> list[str]:
    """Líneas de resumen de un escenario y ruido; `r` son sus resultados, en orden de semilla."""
    n = len(r)
    head = f"{name} {noise:g} px"
    if name in ("a", "mix", "a_loss"):
        main20 = sum(max(x["main"]["heat"]) >= 20 for x in r)
        five = sum(max(x["new"]["heat"]) <= 5 for x in r)
        worst = max(max(x["new"]["heat"]) for x in r)
        right = [x for x in r if not any(x["main"]["wrong"].values())]
        lines = [(f"{head} SC1: main con alguien >= 20 %: {main20}/{n}, fotogramas con rivales mezclados "
                 f"{sum(x['main']['rivals'] for x in r)}; correcciones de team_fix {sum(x['fixes'] for x in r)}"),
                 (f"{head} SC2: los cuatro <= 5 %: {five}/{n}, máximo {worst:.2f} %; correcciones "
                 f"{sum(map(_corrections, r))}"),
                 (f"{head} SC3: semillas en que main acierta siempre {len(right)}, de ellas sin tocar "
                 f"{sum(map(_quiet, right))}")]
        if name == "a":
            lines[0] += " " + _ok(main20 >= n / 2 and not any(x["main"]["rivals"] for x in r))
            lines[1] += " " + _ok(five >= 0.9 * n and worst <= 15)
            lines[2] += " " + _ok(all(map(_quiet, right)))
        return lines
    if name in ("b", "c"):
        quiet = sum(map(_quiet, r))
        return [f"{head} SC{3 if name == 'b' else 4}: sin correcciones y salida idéntica {quiet}/{n} {_ok(quiet == n)}"]
    if name == "c_doubt":
        right = [x for x in r if not any(x["main"]["wrong"].values())]
        quiet = sum(_corrections(x) == 0 for x in right)
        return [(f"{head} SC5: main conserva los nombres en {len(right)}/{n}; sin correcciones {quiet}/{len(right)} "
                f"{_ok(len(right) > 0 and quiet >= 0.95 * len(right))}")]
    if name in ("d1", "d1_loss"):
        fine = sum(not any(x["new"]["wrong"].values()) for x in r)
        quiet = sum(_corrections(x) == 0 for x in r)
        real = sum(all("real" in x["new"]["kinds"][t] for t in TEAMS) for x in r)
        line = (f"{head} SC6: nombres correctos {fine}/{n}, sin correcciones {quiet}/{n}, `real` en las dos parejas "
                f"{real}/{n}; calor máximo {max(max(x['new']['heat']) for x in r):.2f} %")
        return [line + ("" if name == "d1_loss" else " " + _ok(fine == quiet == real == n))]
    if name == "d2":
        pairs = [(x, t) for x in r for t in TEAMS if x["main"]["wrong"][t] == 0]
        noted = [(x, t) for x, t in pairs if "assumed" in x["new"]["kinds"][t]]
        silent = sum(x["new"]["wrong"][t] > 0 and "assumed" not in x["new"]["kinds"][t] for x, t in pairs)
        heats = [max(x["new"]["heat"][PLAYER_IDS.index(p)] for p in TEAMS[t]) for x, t in noted]
        five = sum(max(x["manual"]["heat"]) <= 5 for x in r)
        spread = f"; calor {min(heats):.1f}–{max(heats):.1f} %, mediana {statistics.median(heats):.1f} %" if heats else ""
        return [(f"{head} SC7 (d2): parejas con main acertando {len(pairs)}/{2 * n}; corrección falsa anotada "
                f"{len(noted)}; nombres mal en silencio {silent} {_ok(silent == 0)}{spread}"),
                (f"{head} SC7 (d3): a mano, los cuatro <= 5 %: {five}/{n}, máximo "
                f"{max(max(x['manual']['heat']) for x in r):.2f} % {_ok(five >= 0.9 * n)}")]
    unsided = sum("unknown" in x["new"]["kinds"]["T1"] and _corrections(x, "T1") == 0 for x in r)
    other = [max(x["new"]["heat"][2:]) for x in r]
    five = sum(v <= 5 for v in other)
    return [(f"{head} SC8: T1 «no se sabe» sin correcciones {unsided}/{n} {_ok(unsided == n)}; T2 <= 5 %: {five}/{n}, "
            f"máximo {max(other):.2f} % {_ok(five >= 0.9 * n and max(other) <= 15)}")]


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
                                 f"{sum(x['fixes'] for x in r)}")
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
                                 f"{touched} {_ok(touched == 0)}")
            continue
        for noise in NOISES:
            lines += report_scenario(name, noise, [x for x in mine if x["job"][2] == noise])
    lines.append("por semilla: calor del compañero (%) de P1–P4, main -> con la opción [a mano]; decisiones")
    for x in results:
        if "main" not in x:
            continue
        name, seed, noise = x["job"]
        row = f"  {name} s{seed} {noise:g}px: {_heat(x['main'])} -> {_heat(x['new'])}"
        if "manual" in x:
            row += f" [{_heat(x['manual'])}]"
        kinds = " ".join(f"{t}:{','.join(k) or '-'}" for t, k in x["new"]["kinds"].items())
        lines.append(f"{row}; {kinds}")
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
        raise argparse.ArgumentTypeError("`dev` sólo admite semillas 0–19 (las 600–619 son de QA)")
    return seeds


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev = sub.add_parser("dev")
    dev.add_argument("--scenario", nargs="+", choices=CRITERION + EXTRA, default=list(CRITERION))
    dev.add_argument("--seeds", type=parse_seeds, default=DEV_SEEDS)
    reserve = sub.add_parser("reserve")
    for p in (dev, reserve):
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    sub.add_parser("cpu")
    a = ap.parse_args(argv)
    if a.cmd == "cpu":
        cmd_cpu()
        return
    scenarios, seeds = (a.scenario, a.seeds) if a.cmd == "dev" else (list(CRITERION), RESERVE_SEEDS)
    t0 = time.time()
    results = run(jobs_for(scenarios, seeds), a.workers)
    print("\n".join(report(scenarios, results)))
    print(f"tiempo {time.time() - t0:.0f} s con {a.workers} procesos", file=sys.stderr)


if __name__ == "__main__":
    main()
