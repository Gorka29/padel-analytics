"""B-02 PT100: causas de los FP a nivel cero y variación con la semilla de `simdet` (T-245). Sólo CPU y E/S.

Todo se mide con el código de T-240 (commit `329271e`), copiado a un directorio aparte; el módulo de hoy
`padel/bench/b02_fp.py` se carga por ruta sobre él. Subcomandos:

    tree     copia los `.py` necesarios del commit a `--tree` (con `git show`, fichero a fichero)
    fp       desglose por causa de los FP `[tramos]` a nivel cero (una celda por clip)
    seeds    IDF1 y FP `[tramos]` en `medio` y `fuerte` con las 5 semillas (una celda por clip, nivel y semilla)
    report   une las celdas en `--out/t245.json` e imprime las tablas

Códigos: 0 bien; 2 entrada incoherente, árbol sucio o `padel` importado de fuera del árbol; 3 un control no coincide con
el JSON de T-240; 4 falta el commit, una referencia o una celda; 5 sin `trackers`: sus filas quedan «no medido».
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "329271e09e484d9fed81f5f6907ca6e1d7341c0a"  # `git.sha` de los 14 JSON de T-240
TREE_DIRS = ("src/padel/", "src/padel/bench/", "src/padel/tracking/")
TREE_SCRIPTS = ("scripts/research/pt100_b02.py", "scripts/research/trackers_bytetrack.py")
MARKER = "t245-tree.json"
MODULE = ROOT / "src" / "padel" / "bench" / "b02_fp.py"
CLIPS = ("FinalF_1", "FinalM_1")
LEVELS = ("medio", "fuerte")
OURS, BYTETRACK = "padel-tracker", "trackers-ByteTrack"
TRACKERS = (OURS, BYTETRACK)
B_Y = 20.0
SCHEMA = "padel-b02-fp/v1"
EXIT_OK, EXIT_BAD, EXIT_CONTROL, EXIT_DATA, EXIT_NOTRACKERS = 0, 2, 3, 4, 5


class Fail(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _git(repo: Path, *args: str) -> bytes:
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], check=False, capture_output=True)
    if r.returncode != 0:
        raise Fail(EXIT_DATA, f"git {args[0]}: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


# ------------------------------------------------------------------------------------------------ árbol de T-240


def cmd_tree(repo: Path, commit: str, out: Path) -> int:
    sha = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).is_file():
            raise Fail(EXIT_BAD, f"{out} no está vacío y no es un árbol de T-245: no se borra")
        shutil.rmtree(out)
    paths = list(TREE_SCRIPTS)
    for d in TREE_DIRS:
        listing = _git(repo, "show", f"{sha}:{d}").decode().splitlines()[2:]  # «tree <rev>:<dir>» y una línea vacía
        paths += [d + n for n in listing if n.endswith(".py")]
    for p in paths:
        dst = out / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_git(repo, "show", f"{sha}:{p}"))
    (out / MARKER).write_text(json.dumps({"commit": sha}) + "\n")
    print(f"{out}: {len(paths)} ficheros de {sha}")
    return EXIT_OK


def import_tree(tree: Path):
    """`padel` del árbol, el primero en `sys.path`; aborta (código 2) si sale de otro sitio."""
    tree = tree.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(tree / "src"))
    try:
        import padel
    except ImportError as e:
        print(f"no se puede importar `padel` del árbol {tree}: {e}", file=sys.stderr)
        raise SystemExit(EXIT_BAD) from e
    got = getattr(padel, "__file__", None)
    if got is None or not Path(got).resolve().is_relative_to(tree):
        print(f"`padel` se importa de {got}, no del árbol {tree}", file=sys.stderr)
        raise SystemExit(EXIT_BAD)
    return padel


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(paths: list[tuple[str, Path]]) -> str:
    h = hashlib.sha256()
    for name, p in paths:
        data = p.read_bytes()
        h.update(f"{name}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ procedencia y celdas


def _venv_run(py: Path, *args: str) -> subprocess.CompletedProcess:
    """El venv de `trackers` es de otro carril: sin `.pyc`, para no escribir en él."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([str(py), "-B", *args], check=False, capture_output=True, text=True, env=env)


def bytetrack_info(venv: Path) -> dict | None:
    py = venv / "bin" / "python"
    if not py.is_file():
        return None
    version = _venv_run(py, "-c", "from importlib import metadata; print(metadata.version('trackers'))")
    freeze = _venv_run(py, "-m", "pip", "freeze")
    return {"version": version.stdout.strip() if version.returncode == 0 else None,
            "pip_freeze_sha256": hashlib.sha256(freeze.stdout.encode()).hexdigest()}


def provenance(a) -> dict:
    import numpy
    import scipy

    marker = a.tree / MARKER
    if not marker.is_file():
        raise Fail(EXIT_DATA, f"falta {marker}: ejecuta `tree`")
    files = sorted((p.relative_to(a.tree).as_posix(), p) for p in a.tree.rglob("*.py"))
    return {"commit": json.loads(marker.read_text())["commit"], "tree_sha256": _sha(files),
            "code_sha256": _sha([("b02_fp.py", MODULE), ("pt100_b02_fp.py", Path(__file__).resolve())]),
            "git_dirty": bool(_git(a.repo, "status", "--porcelain").strip()),
            "numpy": numpy.__version__, "scipy": scipy.__version__, "bytetrack": bytetrack_info(a.venv)}


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _done(path: Path, prov: dict) -> dict | None:
    """La celda ya hecha, sólo si su procedencia coincide entera; si es de otra, error (no se pisa)."""
    if not path.is_file():
        return None
    cell = json.loads(path.read_text())
    if cell["provenance"] != prov:
        diff = sorted(k for k in prov if cell["provenance"].get(k) != prov[k])
        raise Fail(EXIT_BAD, f"{path}: hecha con otra procedencia ({', '.join(diff)}); usa otro --out")
    return cell


def fp_cell(out: Path, clip: str) -> Path:
    return out / "cells" / f"{clip}-fp.json"


def seed_cell(out: Path, clip: str, level: str, seed: int) -> Path:
    return out / "cells" / f"{clip}-{level}-s{seed}.json"


def reference(results: Path, clip: str, level: str, tracker: str) -> dict:
    """Métricas `[tramos]` del JSON de T-240 de esa fila (`b_y` = 20)."""
    pattern = f"*_B-02-PT100-{clip.replace('_', '-')}-{level}_{tracker}_mac.json"  # el fichero lleva `FinalF-1`
    got = sorted(results.glob(pattern))
    if len(got) != 1:
        raise Fail(EXIT_DATA, f"{results}: {len(got)} resultados para {pattern} (hace falta uno)")
    m = json.loads(got[0].read_text())["metrics"]
    return {"fp": m["track_FP[tramos]"]["value"], "idf1": m["track_IDF1[tramos]"]["value"],
            "ci95": m["track_IDF1[tramos]"]["ci95"]}


# ------------------------------------------------------------------------------------------------ medida


class Clip:
    """Un clip cargado con el código del árbol (≈ 10 s con PT100): etiquetas, identidad derivada y detecciones."""

    def __init__(self, a, b02s, name: str):
        from padel.bench import gt_identity as gi

        self.a, self.name = a, name
        self.clip = b02s.load(a.data, name)
        est = b02s.estimated_b_y(a.datasets_json)
        self.ident = gi.link(self.clip, "image", (B_Y, est.get(name, B_Y)))

    def detections(self, level: str, seed: int, bytetrack: bool) -> tuple[list, list | None, str | None]:
        """(detecciones de entrada, las mismas con `track_id` de ByteTrack o None, motivo si no se midió). Los dos
        trackers leen el mismo fichero, que se borra al acabar (≈ 30 MB)."""
        from padel.bench import simdet
        from padel.detections_io import read_detections, write_detections

        header, frames = simdet.simulate(self.clip, self.ident, level, seed)
        with tempfile.TemporaryDirectory(prefix="t245-", dir=self.a.data) as tmp:
            src, dst = Path(tmp) / "det.jsonl.gz", Path(tmp) / "bytetrack.jsonl.gz"
            write_detections(src, header, frames)
            frames = read_detections(src)[1]
            if not bytetrack:
                return frames, None, f"no medido: falta el venv de trackers ({self.a.venv.name})"
            script = self.a.tree / "scripts" / "research" / "trackers_bytetrack.py"
            r = _venv_run(self.a.venv / "bin" / "python", str(script), "--in", str(src), "--out", str(dst))
            if r.returncode != 0:
                lines = r.stderr.strip().splitlines()
                why = f"no medido: trackers_bytetrack.py devolvió {r.returncode}: {lines[-1] if lines else ''}"
                print(why, file=sys.stderr)
                return frames, None, why
            return frames, read_detections(dst)[1], None

    def predictions(self, frames: list, external: list | None):
        from padel.bench import b02

        yield OURS, b02.track_ours(self.clip, frames, B_Y)
        if external is not None:
            yield BYTETRACK, b02.track_external(self.clip, external, B_Y)

    def measure(self, pred) -> tuple[dict, object]:
        """IDF1 y FP `[tramos]` como en el JSON, y la secuencia."""
        from padel.bench import b02, tracking

        seq = b02.build_sequence(self.clip, self.ident, pred, B_Y)
        tf = tracking.from_points(b02.by_segment(seq, list(self.ident.breaks)), b02.MATCH_M)
        return {"idf1": tracking.identity(tf)["IDF1"], "fp": int(tracking.clear(tf)["CLR_FP"])}, seq


def cmd_fp(a, b02s, fpm, prov: dict) -> int:
    code = EXIT_OK
    for name in a.clips:
        path = fp_cell(a.out, name)
        cell = _done(path, prov)
        if cell is not None:
            print(f"{path.name}: ya hecha")
        else:
            t0 = time.monotonic()
            clip = Clip(a, b02s, name)
            frames, external, why = clip.detections("cero", fpm.SEEDS[0], prov["bytetrack"] is not None)
            rows = {}
            for tracker, pred in clip.predictions(frames, external):
                m, seq = clip.measure(pred)
                res = fpm.classify_fp(clip.clip, clip.ident, frames, seq, B_Y)
                want = reference(a.results, name, "cero", tracker)["fp"]
                if not res["total"] == m["fp"] == want == sum(res["exclusive"].values()):
                    raise Fail(EXIT_CONTROL, f"{name} {tracker}: {res['total']} FP por fotograma, CLR_FP {m['fp']} y "
                                             f"{want} en el JSON; no se escribe nada")
                rows[tracker] = {"fp": m["fp"], **{k: res[k] for k in ("exclusive", "conditions", "support_gap_m")}}
            if external is None:
                rows[BYTETRACK] = {"not_measured": why}
            ankles = [fpm.visible_ankles(d) for fd in frames for d in fd.players]
            cell = {"provenance": prov, "clip": name, "trackers": rows,
                    "ankles": {str(n): ankles.count(n) for n in (0, 1, 2)}}
            _write(path, cell)
            print(f"{path.name}: " + ", ".join(f"{t} {r.get('fp', 'no medido')} FP" for t, r in rows.items())
                  + f" ({time.monotonic() - t0:.1f} s)", flush=True)
        if any("not_measured" in r for r in cell["trackers"].values()):
            code = EXIT_NOTRACKERS
    return code


def cmd_seeds(a, b02s, fpm, prov: dict) -> int:
    codes = {EXIT_OK}
    for name in a.clips:
        clip = None
        for level in LEVELS:
            for seed in fpm.SEEDS:
                path = seed_cell(a.out, name, level, seed)
                cell = _done(path, prov)
                if cell is not None:
                    took = "ya hecha"
                else:
                    t0 = time.monotonic()
                    clip = clip or Clip(a, b02s, name)
                    frames, external, why = clip.detections(level, seed, prov["bytetrack"] is not None)
                    rows = {t: clip.measure(p)[0] for t, p in clip.predictions(frames, external)}
                    if external is None:
                        rows[BYTETRACK] = {"not_measured": why}
                    cell = {"provenance": prov, "clip": name, "level": level, "seed": seed, "trackers": rows}
                    _write(path, cell)
                    took = f"{time.monotonic() - t0:.1f} s"
                codes |= _control_seed(a, fpm, cell)
                print(f"{path.name}: " + ", ".join(
                    f"{t} IDF1 {r['idf1']:.5f} FP {r['fp']}" if "idf1" in r else f"{t} no medido"
                    for t, r in cell["trackers"].items()) + f" ({took})", flush=True)
    return EXIT_CONTROL if EXIT_CONTROL in codes else max(codes)


def _control_seed(a, fpm, cell: dict) -> set[int]:
    """Semilla 0 (la 132, la de T-240): IDF1 y FP `[tramos]` iguales (`==`) a los del JSON."""
    out = {EXIT_OK}
    for tracker, row in cell["trackers"].items():
        if "not_measured" in row:
            out.add(EXIT_NOTRACKERS)
        elif cell["seed"] == fpm.SEEDS[0]:
            want = reference(a.results, cell["clip"], cell["level"], tracker)
            if (row["idf1"], row["fp"]) != (want["idf1"], want["fp"]):
                print(f"control de la semilla 0: {cell['clip']} {cell['level']} {tracker}: IDF1 {row['idf1']!r} y FP "
                      f"{row['fp']}, el JSON dice {want['idf1']!r} y {want['fp']}", file=sys.stderr)
                out.add(EXIT_CONTROL)
    return out


# ------------------------------------------------------------------------------------------------ informe


def cmd_report(a, fpm) -> int:
    target = a.out / "t245.json"
    target.unlink(missing_ok=True)

    def read(path: Path) -> dict:
        if not path.is_file():
            raise Fail(EXIT_DATA, f"falta la celda {path}")
        return json.loads(path.read_text())

    fps = {c: read(fp_cell(a.out, c)) for c in a.clips}
    seeds = {(c, lv, s): read(seed_cell(a.out, c, lv, s)) for c in a.clips for lv in LEVELS for s in fpm.SEEDS}
    cells = [*fps.values(), *seeds.values()]
    prov = cells[0]["provenance"]
    if any(c["provenance"] != prov for c in cells):
        raise Fail(EXIT_BAD, "hay celdas de procedencias distintas (commit, árbol, código, versiones o git.dirty)")
    if prov["git_dirty"] is not False:
        raise Fail(EXIT_BAD, "git.dirty no es falso: las celdas se midieron con el árbol sucio")
    codes = {EXIT_OK}
    for name, cell in fps.items():
        for tracker, row in cell["trackers"].items():
            if "not_measured" not in row and row["fp"] != reference(a.results, name, "cero", tracker)["fp"]:
                print(f"control: {name} cero {tracker}: {row['fp']} FP no son los del JSON", file=sys.stderr)
                codes.add(EXIT_CONTROL)
    for cell in seeds.values():
        codes |= _control_seed(a, fpm, cell)
    if EXIT_CONTROL in codes:
        return EXIT_CONTROL

    rows, orders = [], {}
    for name in a.clips:
        for level in LEVELS:
            got = {s: seeds[name, level, s]["trackers"] for s in fpm.SEEDS}
            for tracker in TRACKERS:
                row = {"clip": name, "level": level, "tracker": tracker}
                why = next((t[tracker]["not_measured"] for t in got.values() if "not_measured" in t[tracker]), None)
                if why is not None:
                    rows.append({**row, "not_measured": why})
                    continue
                idf1 = [got[s][tracker]["idf1"] for s in fpm.SEEDS]
                ci = reference(a.results, name, level, tracker)["ci95"]
                rows.append({**row, "idf1": idf1, "fp": [got[s][tracker]["fp"] for s in fpm.SEEDS],
                             "ci95_seed0": ci, **fpm.seed_summary(idf1, ci)})
            if all("idf1" in t[k] for t in got.values() for k in TRACKERS):
                orders[name, level] = {s: (got[s][OURS]["idf1"], got[s][BYTETRACK]["idf1"]) for s in fpm.SEEDS}
    complete = len(orders) == len(a.clips) * len(LEVELS)
    out = {"schema": SCHEMA, "provenance": prov, "causes": list(fpm.CAUSES), "seeds": list(fpm.SEEDS),
           "fp": {c: {k: cell[k] for k in ("trackers", "ankles")} for c, cell in fps.items()},
           "seed_rows": rows,
           "order_changes": fpm.order_changes(orders) if complete else {"not_measured": "faltan filas de ByteTrack"}}
    _write(target, out)
    print(tables(out))
    print(target)
    missing = not complete or any("not_measured" in r for c in fps.values() for r in c["trackers"].values())
    return EXIT_NOTRACKERS if missing else EXIT_OK


def tables(out: dict) -> str:
    causes, lines = out["causes"], []
    for key, title in (("exclusive", "FP por causa (exclusiva)"), ("conditions", "FP que cumplen cada condición")):
        lines += ["", f"**{title}, nivel cero, `[tramos]`**", "",
                  "| Clip | Tracker | FP | " + " | ".join(f"`{c}`" for c in causes) + " | Apoyo−GT med. / máx. (m) |",
                  "|---|---|---|" + "---|" * (len(causes) + 1)]
        for clip, cell in out["fp"].items():
            for tracker, row in cell["trackers"].items():
                if "not_measured" in row:
                    lines.append(f"| {clip} | {tracker} | " + " | ".join(["no medido"] * (len(causes) + 2)) + " |")
                    continue
                g = row["support_gap_m"]
                gap = "n/d" if g["median"] is None else f"{g['median']:.3f} / {g['max']:.3f}"
                lines.append(f"| {clip} | {tracker} | {row['fp']} | " + " | ".join(str(row[key][c]) for c in causes)
                             + f" | {gap} |")
    lines += ["", "**Tobillos visibles en todas las poses (nivel cero)**", "", "| Clip | 0 | 1 | 2 |", "|---|---|---|---|"]
    lines += [f"| {c} | {v['ankles']['0']} | {v['ankles']['1']} | {v['ankles']['2']} |" for c, v in out["fp"].items()]
    lines += ["", "**IDF1 `[tramos]` sobre las 5 semillas**", "",
              "| Clip | Nivel | Tracker | Media | Mín. | Máx. | IC95 (semilla 0) | Semillas fuera del IC95 |",
              "|---|---|---|---|---|---|---|---|"]
    for r in out["seed_rows"]:
        head = f"| {r['clip']} | {r['level']} | {r['tracker']} | "
        if "not_measured" in r:
            lines.append(head + " | ".join(["no medido"] * 5) + " |")
            continue
        lo, hi = r["ci95_seed0"]
        lines.append(head + f"{r['mean']:.5f} | {r['min']:.5f} | {r['max']:.5f} | [{lo:.5f}; {hi:.5f}] | "
                     f"{r['n_outside_ci95']} |")
    lines += ["", "**Celdas donde cambia el orden con la semilla**: "
              +(json.dumps(out["order_changes"]) if out["order_changes"] else "ninguna")]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--tree", type=Path, default=ROOT / ".harness" / "tmp" / "t245-tree")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "pt100")
    ap.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    ap.add_argument("--results", type=Path, default=ROOT / "benchmarks" / "results")
    ap.add_argument("--venv", type=Path, default=ROOT / "datasets" / "venvs" / "trackers-2.7.1")
    ap.add_argument("--out", type=Path, default=ROOT / ".harness" / "tmp" / "t245-r1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tree").add_argument("--commit", default=COMMIT)
    for name in ("fp", "seeds", "report"):
        sub.add_parser(name).add_argument("--clips", default=",".join(CLIPS))
    a = ap.parse_args(argv)
    a.tree = a.tree.resolve()
    try:
        if a.cmd == "tree":
            return cmd_tree(a.repo, a.commit, a.tree)
        a.clips = tuple(x for x in a.clips.split(",") if x)
        if not a.clips or not set(a.clips) <= set(CLIPS):
            raise Fail(EXIT_BAD, f"clips: {CLIPS}")
        import_tree(a.tree)
        fpm = _load("b02_fp_t245", MODULE)
        if a.cmd == "report":
            return cmd_report(a, fpm)
        b02s = _load("pt100_b02_t240", a.tree / "scripts" / "research" / "pt100_b02.py")
        return {"fp": cmd_fp, "seeds": cmd_seeds}[a.cmd](a, b02s, fpm, provenance(a))
    except Fail as e:
        print(e, file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
