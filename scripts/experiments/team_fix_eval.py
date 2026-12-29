"""T-306: medidas de `team_fix` (deshacer la mezcla de parejas).

    .venv/bin/python scripts/experiments/team_fix_eval.py dev        # semillas 0–19 (tablas del diario)
    .venv/bin/python scripts/experiments/team_fix_eval.py reserve    # semillas 20–39: SÓLO QA, una vez
    .venv/bin/python scripts/experiments/team_fix_eval.py cpu        # coste frente al tracker de `main` (sola)
    .venv/bin/python scripts/experiments/team_fix_eval.py real --detections RUTA --calib RUTA

`real` (criterio (g)) lee las detecciones como `padel analyze`, pasa el tracker apagado y encendido y sólo imprime
agregados: segundos con los compañeros juntos, mezclados y 3-1, y roturas. No escribe nada ni imprime rutas,
nombres ni minutos.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import subprocess
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from player_scenarios import (
    LEGIT_KINDS,
    ends_mixed,
    gate_side_change,
    legit_visit,
    mix_frames,
    mix_scores,
    origin_frames,
    origin_report,
    rally,
    rivals_lost,
)

from padel.court import NET_Y, CourtCalibration
from padel.sim import Camera
from padel.tracking.players import PlayerTracker
from padel.types import PLAYER_IDS

CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))
MAIN_SHA = "477862e"  # `main` al partir
NOISES = (0.0, 2.0)
MIN_RUN_S = 15.0  # (g): sólo cuentan los tramos de al menos esto del mismo estado
STATES = ("juntos", "mezclados", "3-1", "otro")


def scenario(name: str, seed: int, fps: float):
    if name == "b":
        return rivals_lost(seed, fps=fps)
    return gate_side_change(seed, name, fps=fps)


def evaluate(job) -> dict:
    """Un escenario, semilla, ruido y fps con `team_fix=True`."""
    name, seed, noise, fps = job
    t, truth, observed, meta = scenario(name, seed, fps)
    frames = mix_frames(CAM, t, observed, seed, noise)
    tracker = PlayerTracker(CALIB, team_fix=True)
    for fd in frames:
        tracker.update(fd)
    track = tracker.result()
    o = origin_frames(track, frames)
    s = mix_scores(t, o, meta["t_last"] + 1.0)
    end = [o[p][-1] for p in PLAYER_IDS]
    false_sure = 0
    for fix in tracker.team_fixes:
        k = fix.frame
        false_sure += fix.sure and any(o[p][k] >= 0 and o[p][k] // 2 != PLAYER_IDS.index(p) // 2 for p in fix.pids)
    ok = {"a1": s["other_team"] == 0, "a2": s["apart"] == 0, "b": s["wrong"] == 0}[name]
    # en el tramo puntuado: `strict` y `origin` de `origin_report` (identidad·fotograma; `origin` no cuenta a < 0,5 m)
    k0 = int(np.searchsorted(t, meta["t_last"] + 1.0 - 1e-9))
    rep = origin_report(types.SimpleNamespace(bboxes={p: v[k0:] for p, v in track.bboxes.items()}), frames[k0:],
                        {p: v[k0:] for p, v in truth.items()})
    return {"strict": rep["strict"], "origin": rep["origin"], "job": job, "ok": ok, "mixed": ends_mixed(t, o), "pair": s["other_team"] == 0, "four": s["wrong"] == 0,
            "fixes": len(tracker.team_fixes), "sure": sum(f.sure for f in tracker.team_fixes),
            "false_sure": int(false_sure), "missing": s["missing"],
            "frames": s["frames"], "end": end, "side_changes": [(c.team, c.new_side) for c in track.side_changes]}


def legit(job) -> dict:
    kind, seed, noise = job
    t, _, observed, _ = legit_visit(seed, kind)
    frames = mix_frames(CAM, t, observed, seed, noise)
    on, off = PlayerTracker(CALIB, team_fix=True), PlayerTracker(CALIB)
    for fd in frames:
        on.update(fd)
        off.update(fd)
    a, b = on.result(), off.result()
    same = all(np.array_equal(a.positions[p], b.positions[p], equal_nan=True)
               and np.array_equal(a.bboxes[p], b.bboxes[p], equal_nan=True) for p in PLAYER_IDS)
    return {"job": job, "fixes": len(on.team_fixes), "same": same and a.side_changes == b.side_changes}


def cmd_scenarios(seeds: range, fps_seeds: range | None, with_legit: bool) -> None:
    jobs = [(n, s, noise, 30.0) for n in ("a1", "a2", "b") for noise in NOISES for s in seeds]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(evaluate, jobs))
        fps_res = [] if fps_seeds is None else list(ex.map(
            evaluate, [(n, s, noise, fps) for n in ("a1", "b") for noise in NOISES for fps in (15.0, 25.0)
                       for s in fps_seeds]))
        legit_res = [] if not with_legit else list(ex.map(
            legit, [(k, s, noise) for k in LEGIT_KINDS for noise in NOISES for s in seeds]))
    for n in ("a1", "a2", "b"):
        for noise in NOISES:
            r = [x for x in res if x["job"][0] == n and x["job"][2] == noise]
            fails = [x["job"][1] for x in r if not x["ok"]]
            print(f"{n} {noise:g} px: cumplen {sum(x['ok'] for x in r)}/{len(r)} (fallan {fails}) | acaban mezcladas "
                  f"{sum(x['mixed'] for x in r)} | pareja correcta {sum(x['pair'] for x in r)} | los cuatro "
                  f"{sum(x['four'] for x in r)} | correcciones {sum(x['fixes'] for x in r)} (sure "
                  f"{sum(x['sure'] for x in r)}, falsas {sum(x['false_sure'] for x in r)}) | sin detección "
                  f"{sum(x['missing'] for x in r)} de "
                  f"{4 * sum(x['frames'] for x in r)}")
            if n == "b":
                print(f"  b {noise:g} px, identidad·fotograma en el tramo: strict {sum(x['strict'] for x in r)}, "
                      f"origin {sum(x['origin'] for x in r)}")
    print("por semilla (1 = cumple):")
    for n in ("a1", "a2", "b"):
        for noise in NOISES:
            r = [x for x in res if x["job"][0] == n and x["job"][2] == noise]
            print(f"  {n} {noise:g} px: " + "".join(str(int(x["ok"])) for x in r))
    for fps in (15.0, 25.0):
        for n in ("a1", "b"):
            for noise in NOISES:
                r = [x for x in fps_res if x["job"][0] == n and x["job"][2] == noise and x["job"][3] == fps]
                if r:
                    print(f"{n} {fps:g} fps {noise:g} px: cumplen {sum(x['ok'] for x in r)}/{len(r)}")
    for kind in LEGIT_KINDS if with_legit else ():
        for noise in NOISES:
            r = [x for x in legit_res if x["job"][0] == kind and x["job"][2] == noise]
            print(f"{kind} {noise:g} px: correcciones {sum(x['fixes'] for x in r)}, salida idéntica "
                  f"{sum(x['same'] for x in r)}/{len(r)}")


def _main_tracker():
    """`track_players` de `main` al partir, leído de git."""
    src = subprocess.run(["git", "show", f"{MAIN_SHA}:src/padel/tracking/players.py"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    mod = types.ModuleType("players_main")
    sys.modules[mod.__name__] = mod  # lo exigen las dataclasses
    exec(compile(src, "players_main", "exec"), mod.__dict__)  # noqa: S102 - código propio del repo
    return mod.track_players


def cmd_cpu(reps: int = 5) -> None:
    from player_scenarios import add_ankle_noise, detections

    truth = rally(60.0)
    t = np.arange(len(next(iter(truth.values())))) / 30.0
    frames = add_ankle_noise(detections(CAM, t, truth, tag_origin=True), 1.0, 0)
    main = _main_tracker()
    from padel.tracking.players import track_players

    runs: dict[str, list[float]] = {"main": [], "apagada": [], "encendida": []}
    calls = {"main": lambda: main(CALIB, frames), "apagada": lambda: track_players(CALIB, frames),
             "encendida": lambda: track_players(CALIB, frames, team_fix=True)}
    for call in calls.values():
        call()  # calentamiento
    for _ in range(reps):  # intercaladas
        for name, call in calls.items():
            t0 = time.process_time()
            call()
            runs[name].append(time.process_time() - t0)
    med = {k: statistics.median(v) for k, v in runs.items()}
    print(f"rally de 60 s ({len(t)} fotogramas), mediana de {reps} (process_time): "
          + ", ".join(f"{k} {v:.3f} s" for k, v in med.items()))
    print(f"encendida / main = {med['encendida'] / med['main']:.3f}")


# ---------------------------------------------------------------------------------- partido real (criterio (g))


def team_states(times: np.ndarray, positions: dict[str, np.ndarray]) -> np.ndarray:
    """Estado por fotograma con la mitad de la última posición vista de cada identidad: índice de `STATES`, o −1
    mientras alguna no se ha visto."""
    n = len(times)
    half = np.full((4, n), -1, np.int8)  # 0 cercana, 1 lejana
    for i, pid in enumerate(PLAYER_IDS):
        y = np.asarray(positions[pid], float)[:, 1]
        seen = np.isfinite(y)
        last = np.maximum.accumulate(np.where(seen, np.arange(n), -1))
        has = last >= 0
        half[i, has] = (y[last[has]] >= NET_Y).astype(np.int8)
    out = np.full(n, -1, np.int8)
    ok = (half >= 0).all(axis=0)
    far = half.sum(axis=0)
    together = (half[0] == half[1]) & (half[2] == half[3]) & (half[0] != half[2])
    mixed = (half[0] != half[1]) & (half[2] != half[3])
    out[ok] = STATES.index("otro")
    out[ok & ((far == 1) | (far == 3))] = STATES.index("3-1")
    out[ok & together] = STATES.index("juntos")
    out[ok & mixed] = STATES.index("mezclados")
    return out


def classify(times: np.ndarray, positions: dict[str, np.ndarray], min_run_s: float = MIN_RUN_S) -> dict:
    """Segundos de cada estado contando sólo tramos de ≥ `min_run_s` del mismo estado, segundos clasificables y
    roturas (un tramo «juntos» cuyo siguiente tramo que cuenta es «mezclados»)."""
    t = np.asarray(times, float)
    state = team_states(t, positions)
    out = {s: 0.0 for s in STATES}
    counted: list[int] = []
    if len(t):
        period = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        cuts = np.flatnonzero(np.diff(state)) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)]):
            dur = float(t[b - 1] - t[a]) + period
            if state[a] >= 0 and dur >= min_run_s - 1e-9:
                out[STATES[state[a]]] += dur
                counted.append(int(state[a]))
    breaks = sum(a == STATES.index("juntos") and b == STATES.index("mezclados")
                 for a, b in itertools.pairwise(counted))
    return {"segundos": out, "clasificables": sum(out.values()), "roturas": breaks}


def fix_lines(fixes) -> list[str]:
    """Resumen de las correcciones de `real`: las que sólo se suponen (`sure=False`) van aparte."""
    sure = sum(f.sure for f in fixes)
    return [f"correcciones {len(fixes)}: sure=True {sure}, sure=False {len(fixes) - sure}",
            "«juntos» no prueba qué pareja es cuál; con sure=False puede ser la contraria"]


def cmd_real(detections: Path, calib_path: Path) -> None:
    from padel.analyze import default_params, params_from_json
    from padel.detections_io import read_detection_columns
    from padel.tracking.lens_input import prepare

    cols = read_detection_columns(detections, allow_truncated=False, embeddings=False)
    calib = CourtCalibration.load(calib_path)
    prep = prepare(cols.to_frames(), calib, cols.header.image_size)
    frames = list(prep.frames)
    params = params_from_json(default_params())["tracker"]
    for label, on in (("apagada", False), ("encendida", True)):
        tracker = PlayerTracker(prep.calib, **{**params, "team_fix": on})
        for fd in frames:
            tracker.update(fd)
        track = tracker.result()
        r = classify(track.times, track.positions)
        print(f"{label}: " + ", ".join(f"{k} {v:.0f} s" for k, v in r["segundos"].items())
              + f", clasificables {r['clasificables']:.0f} s, roturas {r['roturas']}")
        if on:
            print("\n".join(fix_lines(tracker.team_fixes)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dev", "reserve", "cpu"):
        sub.add_parser(name)
    real = sub.add_parser("real")
    real.add_argument("--detections", type=Path, required=True)
    real.add_argument("--calib", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "dev":
        cmd_scenarios(range(20), range(5), with_legit=True)
    elif a.cmd == "reserve":
        cmd_scenarios(range(20, 40), None, with_legit=False)
    elif a.cmd == "cpu":
        cmd_cpu()
    else:
        cmd_real(a.detections, a.calib)


if __name__ == "__main__":
    main()
