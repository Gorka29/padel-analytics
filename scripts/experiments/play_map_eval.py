"""Comprobaciones del mapa de juego (T-305, diseño `docs/designs/T-305.md`).

    python scripts/experiments/play_map_eval.py dump --out DIR [--src DIR]   # SC9: informes de los partidos 0–4 y los 20
                                                                            # de `match_views` (T-321, SC17)
    python scripts/experiments/play_map_eval.py compare ANTES DESPUES        # SC9: nada de lo de antes cambia
    python scripts/experiments/play_map_eval.py eval [--jobs N]              # SC3, SC3b, SC5, SC5b y SC5c

`dump` usa el paquete `padel` de `--src` (por defecto el `src/` de este repo), así que la referencia se genera con una
copia del código de `origin/main` en la misma máquina.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
DUMP_MATCHES = range(5)
EVAL_MATCHES = range(10)
EVAL_REPS = range(5)
TOL = 1e-6


def _paths(src: Path) -> None:
    sys.path[:0] = [str(src), str(TESTS)]


def dump(out: Path, src: Path) -> int:
    _paths(src)
    from clear_report_scenarios import MATCHES, match_views
    from rally_scenarios import SIDES_SIM, build_match
    from report_scenarios import smoothed_of

    import padel
    from padel.analytics.report import match_report, report_json
    from padel.analytics.report_md import report_markdown

    print(f"padel desde {Path(padel.__file__).parent}")
    out.mkdir(parents=True, exist_ok=True)
    for m in DUMP_MATCHES:
        mt = build_match(m)
        rep = match_report(smoothed_of(mt), events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
        (out / f"m{m}.report.json").write_text(report_json(rep), encoding="utf-8")
        (out / f"m{m}.report.md").write_text(report_markdown(rep), encoding="utf-8")
        print(f"partido {m}: esquema {rep['schema_version']}")
    for m in MATCHES:
        for scope, raw in match_views(m).items():
            name = f"v{m}.{scope.replace(' ', '-')}"
            (out / f"{name}.report.json").write_text(raw, encoding="utf-8")
            (out / f"{name}.report.md").write_text(report_markdown(json.loads(raw)), encoding="utf-8")
        print(f"vistas del partido {m}: escritas")
    return 0


def _names() -> list[str]:
    """Los 25 informes de `dump`: los 5 de T-305 y los 20 de `match_views`."""
    return [f"m{m}" for m in DUMP_MATCHES] + [f"v{m}.{scope}" for m in EVAL_MATCHES for scope in ("marks", "sin-puntos")]


def _minor(version: str) -> int:
    return int(version.split(".")[1])


def _added_in(path: str) -> int:
    """Versión menor del esquema que añade `path` (0: ya estaba o es anterior a 1.2)."""
    parts = path.split("/")[1:]
    if parts[0] in ("players", "teams") and "tactics" in parts[2:4] or parts[:3] == ["meta", "params", "tactics"]:
        return 4  # T-321
    if parts[0] in ("names", "reliability") or parts[:3] == ["meta", "params", "reliability"]:
        return 3  # T-308
    if parts[0] == "teams" and parts[2:3] == ["play"]:
        return 3
    player = parts[0] == "players" and parts[2:3] == ["play"]
    if player and parts[3:4] in (["movement"], ["zone_pct"]):
        return 3
    if parts[0] == "play" or parts[:3] == ["meta", "params", "play"] or player:
        return 2  # T-305
    return 0


def _strip(rep: dict, since: int) -> str:
    """El informe sin las rutas posteriores a la versión menor `since`, sus entradas de `missing` ni la versión, como
    texto canónico."""

    def walk(node, path: str):
        if not isinstance(node, dict):
            return node
        return {k: walk(v, f"{path}/{k}") for k, v in node.items() if _added_in(f"{path}/{k}") <= since}

    rep.pop("schema_version")
    missing = [e for e in rep.pop("missing") if _added_in(e["path"]) <= since]
    return json.dumps(dict(walk(rep, ""), missing=missing), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _lost_lines(before: str, after: str) -> list[str]:
    """Líneas de `before` que no aparecen en `after`, en orden (la que lleva la versión no cuenta)."""
    rest = iter(after.split("\n"))
    return [ln for ln in before.split("\n") if not ln.startswith("Esquema ") and ln not in rest]


def compare(before: Path, after: Path) -> int:
    same = 0
    names = _names()
    for name in names:
        a = json.loads((before / f"{name}.report.json").read_text(encoding="utf-8"))
        b = json.loads((after / f"{name}.report.json").read_text(encoding="utf-8"))
        versions = (a["schema_version"], b["schema_version"])
        since = _minor(versions[0])
        json_ok = _strip(a, since) == _strip(b, since)
        lost, md = [], "no se compara (T-308 cambia la estructura del Markdown)"
        if not since < 3 <= _minor(versions[1]):
            lost = _lost_lines((before / f"{name}.report.md").read_text(encoding="utf-8"),
                               (after / f"{name}.report.md").read_text(encoding="utf-8"))
            md = f"líneas perdidas: {len(lost)}"
        same += json_ok and not lost
        print(f"{name}: esquema {versions[0]} -> {versions[1]}; JSON {'idéntico' if json_ok else 'DISTINTO'}; "
              f"Markdown: {md}")
    print(f"{same}/{len(names)} idénticos")
    return 0 if same == len(names) else 1


def _case(case: tuple[int, int]) -> list[dict]:
    """Un partido y una realización: por cada fuente automática, el mapa del informe frente a la verdad (SC5, SC5b) y los
    fotogramas de juego verdadero y emitido (SC5c)."""
    m, rep_n = case
    from play_scenarios import (
        AUTO_SOURCES,
        FPS,
        auto_points,
        deviation,
        in_play,
        truth_marks,
        truth_play,
    )
    from rally_scenarios import SIDES_SIM
    from report_scenarios import smoothed_of

    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report

    rows = []
    for source in AUTO_SOURCES:
        mt, events, points = auto_points(m, rep_n, source)
        intervals = tuple((p.start, p.end) for p in points)
        extra = {} if source == "rallies" else {"points": points, "play": PlayPoints("serves", intervals)}
        rep = match_report(smoothed_of(mt), events=events, ball_seen=mt.seen, sides=SIDES_SIM, **extra)
        got = dict(rep["play"], players={pid: p["play"] for pid, p in rep["players"].items()})
        true = in_play(mt.t, truth_marks(mt))
        emitted = in_play(mt.t, intervals)
        rows.append({
            "source": source,
            "declared": rep["play"]["source"],
            "deviation": deviation(got, truth_play(mt.t, mt.players_xy, intervals)),
            "true_s": sum(true) / FPS,
            "emitted_s": sum(emitted) / FPS,
            "both_s": sum(a and b for a, b in zip(true, emitted, strict=True)) / FPS,
        })
    return rows


def _marks_case(m: int) -> tuple[float, float]:
    """SC3 y SC3b del partido `m`: desviación con las marcas de la verdad y sin quitar las pausas."""
    from play_scenarios import deviation, truth_marks, truth_play
    from report_scenarios import smoothed_of
    from serve_detect_scenarios import match

    from padel.analytics.play_map import play_occupancy

    mt = match(m)
    sm = smoothed_of(mt)
    truth = truth_play(mt.t, mt.players_xy, truth_marks(mt))
    with_marks = play_occupancy(sm, truth_marks(mt)).to_dict()
    whole = play_occupancy(sm, [(float(mt.t[0]), float(mt.t[-1]))]).to_dict()
    cell = max(float(np.abs(np.array(p["map"]["grid_s"])[iy, ix] - truth["players"][pid]["cells"].get((ix, iy), 0.0)))
               for pid, p in whole["players"].items() for iy in range(20) for ix in range(20))
    return deviation(with_marks, truth), deviation(whole, truth), cell


def evaluate(jobs: int) -> int:
    started = time.perf_counter()
    cases = [(m, r) for m in EVAL_MATCHES for r in EVAL_REPS]
    src = str(ROOT / "src")
    with ProcessPoolExecutor(jobs, initializer=_paths, initargs=(Path(src),)) as pool:
        marks = list(pool.map(_marks_case, EVAL_MATCHES))
        rows = [row for out in pool.map(_case, cases) for row in out]
    print(f"SC3: desviación máxima con las marcas de la verdad {max(a for a, _, _ in marks):.3g} s")
    without = [b for _, b, _ in marks]
    cells = [c for _, _, c in marks]
    print(f"SC3b: sin quitar pausas, peor desviación por partido entre {min(without):.1f} y {max(without):.1f} s "
          f"(peor celda: entre {min(cells):.1f} y {max(cells):.1f} s); "
          f"falla en {sum(b > TOL for b in without)}/{len(without)}")
    exact = sum(r["deviation"] <= TOL for r in rows)
    print(f"SC5: mapa = verdad de los puntos emitidos en {exact}/{len(rows)}; "
          f"desviación máxima {max(r['deviation'] for r in rows):.3g} s")
    declared = sum(r["declared"] == r["source"] for r in rows)
    print(f"SC5b: play.source correcto en {declared}/{len(rows)}")
    for source in ("rallies", "serves"):
        sel = [r for r in rows if r["source"] == source]
        true_s, emitted_s, both_s = (sum(r[k] for r in sel) for k in ("true_s", "emitted_s", "both_s"))
        print(f"SC5c {source}: juego verdadero contado {100 * both_s / true_s:.1f} % ({both_s:.1f} de {true_s:.1f} s); "
              f"de lo contado es pausa {100 * (emitted_s - both_s) / emitted_s:.1f} % "
              f"({emitted_s - both_s:.1f} de {emitted_s:.1f} s)")
    print(f"{len(rows)} casos en {time.perf_counter() - started:.0f} s con {jobs} procesos")
    return 0 if exact == declared == len(rows) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--src", type=Path, default=ROOT / "src")
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    e = sub.add_parser("eval")
    e.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    a = p.parse_args(argv)
    if a.cmd == "dump":
        return dump(a.out, a.src.resolve())
    if a.cmd == "eval":
        return evaluate(a.jobs)
    return compare(a.before, a.after)


if __name__ == "__main__":
    sys.exit(main())
