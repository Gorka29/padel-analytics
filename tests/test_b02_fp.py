"""T-245: desglose de los FP a nivel cero de B-02 (SC1 a SC9 de `docs/designs/T-245.md`). Sólo CPU, sin PT100."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pt100_synth import memory_clip, write_clip

from padel.bench import b02, b02_fp, pt100, simdet, tracking
from padel.bench import gt_identity as gi
from padel.detections_io import read_detections, write_detections
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

# --------------------------------------------------------------------------------------------------- SC1


def test_sc1_fp_events_cuenta_como_clear():
    rng = np.random.default_rng(245)
    for _ in range(60):
        frames = []
        for _ in range(20):
            g, p = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            frames.append((rng.permutation(6)[:g], rng.uniform(0, 1.2, (g, 2)),
                           rng.permutation(6)[:p], rng.uniform(0, 1.2, (p, 2))))
        tf = tracking.from_points(frames, 0.5)
        assert len(b02_fp.fp_events(tf)) == int(tracking.clear(tf)["CLR_FP"])


def test_sc1_la_continuidad_decide_cual_es_el_fp():
    gt = (np.array([1]), np.zeros((1, 2)))
    frames = [(*gt, np.array([10]), np.zeros((1, 2))),
              (*gt, np.array([10, 11]), np.array([[0.3, 0.0], [0.0, 0.0]]))]
    assert b02_fp.fp_events(tracking.from_points(frames, 0.5)) == [(1, 1)]  # 11 está más cerca, pero sigue 10


# --------------------------------------------------------------------------------------------------- SC2 a SC5

POS = [(2.5, 5.0), (7.5, 5.0), (2.5, 15.0), (7.5, 15.0)]
N = 400
EXTRA = (5.0, 10.0)  # ningún jugador cerca


def _ankles(player, visible: int):
    kps = player.kps.copy()
    kps[15:17, 2] = 0.0
    kps[15:15 + visible, 2] = 2.0
    return dataclasses.replace(player, kps=kps)


class Case:
    """Clip estático: la detección `i` es el jugador `i` y su `location_m` es exactamente su punto de apoyo (así la
    predicción de partida, sobre cada detección, no da ningún FP). Cada método fabrica el FP de un fotograma."""

    def __init__(self, b_y: float = 20.0, breaks=()):
        self.b_y = b_y
        clip, ident = memory_clip(POS, N, b_y=b_y)
        self.clip, self.ident = clip, ident
        ident.breaks = list(breaks)
        self.calib, self.cam = b02._calibration(clip, b_y)
        self.players = [dataclasses.replace(p, loc=pt100.to_pt(self.apoyo(p), b_y)) for p in clip.players_in(0)]
        clip.frames = {f: list(self.players) for f in range(N)}
        self.extra: dict[int, list[np.ndarray]] = {}

    def apoyo(self, player) -> np.ndarray:
        kps = [(float(u), float(v), 0.9 if vis > 0 else 0.0) for u, v, vis in player.kps]
        det = PlayerDetection(tuple(float(x) for x in player.bbox), 0.9, kps)
        return ground_position(det, self.calib, self.cam)

    def mod(self, f: int, i: int, *, ankles: int = 2, moved: float = 0.0, unlabeled: bool = False) -> None:
        """Jugador `i` del fotograma `f`: `ankles` tobillos visibles y GT a `moved` m en x de su punto de apoyo."""
        p = _ankles(self.clip.frames[f][i], ankles)
        a = self.apoyo(p)
        p = dataclasses.replace(p, loc=pt100.to_pt(a + np.array([moved, 0.0]), self.b_y))
        if unlabeled:
            p = dataclasses.replace(p, ann_id=100 + i)
            self.ident.labels[f] = {**self.ident.labels[f], p.ann_id: -1}
        self.clip.frames[f] = [p if k == i else q for k, q in enumerate(self.clip.frames[f])]

    def add(self, f: int, xy) -> None:
        self.extra.setdefault(f, []).append(np.asarray(xy, float))

    def drop(self, f: int) -> None:
        self.clip.frames[f] = self.clip.frames[f][:3]

    def run(self):
        """(resultado de `classify_fp`, `CLR_FP` de `clear` sobre la misma secuencia)."""
        _, frames = simdet.simulate(self.clip, self.ident, "cero")
        ids, xy = {}, {}
        for fd in frames:
            pts = [ground_position(d, self.calib, self.cam) for d in fd.players] + self.extra.get(fd.frame, [])
            ids[fd.frame] = np.arange(len(pts))
            xy[fd.frame] = np.array(pts, float).reshape(-1, 2)
        seq = b02.build_sequence(self.clip, self.ident, b02.Pred(ids, xy, {}), self.b_y)
        tf = tracking.from_points(b02.by_segment(seq, self.ident.breaks), 0.5)
        out = b02_fp.classify_fp(self.clip, self.ident, frames, seq, self.b_y)
        return out, int(tracking.clear(tf)["CLR_FP"])


def _one_of_each(b_y: float = 20.0) -> Case:
    c = Case(b_y, breaks=[340])
    c.drop(40)
    c.add(40, EXTRA)
    c.add(80, EXTRA)  # sin_deteccion
    c.mod(120, 0, moved=1.5, unlabeled=True)
    c.mod(160, 1, ankles=1, moved=1.5)
    c.mod(200, 2, ankles=0, moved=1.5)
    c.mod(240, 3, moved=1.5)
    c.add(280, c.apoyo(c.players[0]))  # duplicada sobre la detección 0: la GT ya está emparejada
    c.add(345, EXTRA)
    return c


EXPECTED = {40: "gt_no4", 80: "sin_deteccion", 120: "origen_ignorado", 160: "apoyo_1_tobillo",
            200: "apoyo_0_tobillos", 240: "apoyo_2_tobillos", 280: "otro", 345: "salto_15f"}


def test_sc2_un_fp_de_cada_causa():
    out, clr = _one_of_each().run()
    assert {r["frame"]: r["cause"] for r in out["records"]} == EXPECTED
    assert out["exclusive"] == dict.fromkeys(b02_fp.CAUSES, 1)
    assert sum(out["exclusive"].values()) == clr == out["total"] == 8


def test_sc3_precedencia_y_tabla_no_exclusiva():
    c = Case(breaks=[100, 300])
    c.drop(100)
    c.add(100, EXTRA)  # ≠ 4 y salto
    c.mod(110, 1, ankles=1, moved=1.5)  # salto y un tobillo
    c.mod(200, 0, ankles=1, moved=1.5, unlabeled=True)  # sin etiqueta y un tobillo
    for f in (284, 285, 315, 316):
        c.add(f, EXTRA)
    out, _ = c.run()
    got = {r["frame"]: r["cause"] for r in out["records"]}
    assert got == {100: "gt_no4", 110: "salto_15f", 200: "origen_ignorado", 284: "sin_deteccion",
                   285: "salto_15f", 315: "salto_15f", 316: "sin_deteccion"}
    cond = out["conditions"]
    assert (cond["gt_no4"], cond["salto_15f"], cond["origen_ignorado"], cond["apoyo_1_tobillo"]) == (1, 4, 1, 2)
    assert out["support_gap_m"]["max"] == pytest.approx(1.5)


def test_sc4_detecciones_que_no_casan_con_la_gt():
    c = Case()
    _, frames = simdet.simulate(c.clip, c.ident, "cero")
    frames[7].players.pop()
    seq = b02.build_sequence(c.clip, c.ident, b02.Pred({}, {}, {}), 20.0)
    with pytest.raises(ValueError, match="fotograma 7"):
        b02_fp.classify_fp(c.clip, c.ident, frames, seq, 20.0)


def test_sc5_b_y_no_cambia_fp_ni_causas():
    a, b = (_one_of_each(b_y).run() for b_y in (20.0, 19.0))
    assert a[1] == b[1]
    assert [(r["frame"], r["cause"]) for r in a[0]["records"]] == [(r["frame"], r["cause"]) for r in b[0]["records"]]
    assert a[0]["conditions"] == b[0]["conditions"]


# --------------------------------------------------------------------------------------------------- SC6


def test_sc6_resumen_por_semillas_y_cambios_de_orden():
    assert b02_fp.SEEDS[0] == simdet.SEED and len(set(b02_fp.SEEDS)) == 5
    s = b02_fp.seed_summary([0.90, 0.92, 0.88, 0.95, 0.90], [0.89, 0.93])
    assert (s["mean"], s["min"], s["max"]) == (pytest.approx(0.91), 0.88, 0.95)
    assert s["n_outside_ci95"] == 2
    s3, s4 = b02_fp.SEEDS[3], b02_fp.SEEDS[4]
    estable = {s: (0.9, 0.8) for s in b02_fp.SEEDS}
    cambia = {**estable, s3: (0.7, 0.8)}
    empate = {**estable, s4: (0.8, 0.8)}
    got = b02_fp.order_changes({("F", "medio"): estable, ("F", "fuerte"): cambia, ("M", "medio"): empate})
    assert got == [{"cell": ["F", "fuerte"], "seeds": [s3], "ties": []},
                   {"cell": ["M", "medio"], "seeds": [s4], "ties": [s4]}]


# --------------------------------------------------------------------------------------------------- SC7 a SC9

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "pt100_b02_fp.py"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
CLIPS = ("FinalF_1", "FinalM_1")
FAKE_BYTETRACK = '''import argparse, gzip, json
ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="src")
ap.add_argument("--out", dest="dst")
a = ap.parse_args()
with gzip.open(a.src, "rt") as src, gzip.open(a.dst, "wt") as out:
    head = json.loads(src.readline())
    head.setdefault("meta", {})["trackers"] = {"version": "fake"}
    out.write(json.dumps(head) + "\\n")
    for line in src:
        fr = json.loads(line)
        fr["players"] = [{**p, "track_id": i} for i, p in enumerate(fr["players"])]
        out.write(json.dumps(fr) + "\\n")
'''


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=ENV).stdout.strip()


def _repo(path: Path, files: dict[str, str]) -> str:
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text)
    if not (path / ".git").exists():
        _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "c")
    return _git(path, "rev-parse", "HEAD")


def _py(*args, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True, text=True,
                          cwd=cwd, env=ENV)


def test_sc7_arbol_de_un_commit(tmp_path):
    repo, tree = tmp_path / "repo", tmp_path / "tree"
    files = {"src/padel/__init__.py": "VALUE = 1\n", "src/padel/bench/__init__.py": "",
             "src/padel/tracking/__init__.py": "", "src/padel/gpuq/__init__.py": "",
             "scripts/research/pt100_b02.py": "", "scripts/research/trackers_bytetrack.py": ""}
    repo.mkdir()
    first = _repo(repo, files)
    _repo(repo, {"src/padel/__init__.py": "VALUE = 2\n"})

    assert _py(SCRIPT, "--repo", repo, "--tree", tree, "tree", "--commit", first, cwd=tmp_path).returncode == 0
    assert (tree / "src/padel/__init__.py").read_text() == "VALUE = 1\n"
    assert not (tree / "src/padel/gpuq").exists()
    assert json.loads((tree / "t245-tree.json").read_text()) == {"commit": first}
    assert _py(SCRIPT, "--repo", repo, "--tree", tree, "tree", "--commit", "0" * 40, cwd=tmp_path).returncode == 4

    load = ("import importlib.util as u, sys\n"
            f"s = u.spec_from_file_location('s', {str(SCRIPT)!r}); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            f"m.import_tree(m.Path({str(tree)!r}))\n"
            "import padel; print(padel.VALUE, padel.__file__)\n")
    r = _py("-c", load, cwd=tmp_path)
    assert r.stdout.split() == ["1", str(tree.resolve() / "src/padel/__init__.py")], r.stderr
    assert _py("-c", "import padel\n" + load, cwd=tmp_path).returncode == 2  # ya importado de otro sitio


class Bench:
    """Dos clips sintéticos cortos, árbol = copia del `src` actual (con un ByteTrack simulado) y JSON de referencia
    calculados aquí con el mismo código."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.data, self.tree, self.repo = tmp / "data", tmp / "tree", tmp / "repo"
        self.results, self.venv, self.datasets = tmp / "results", tmp / "venv", tmp / "datasets.json"
        for d in (self.data / "labels", self.results, self.venv / "bin", self.repo):
            d.mkdir(parents=True)
        shim = self.venv / "bin" / "python"  # responde al instante a la versión y a `pip freeze` (argumento 2)
        shim.write_text(f'#!/bin/sh\ncase "$2" in -m|-c) echo fake; exit 0;; esac\nexec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
        for d in ("", "bench", "tracking"):
            (self.tree / "src" / "padel" / d).mkdir(parents=True, exist_ok=True)
            for p in (ROOT / "src" / "padel" / d).glob("*.py"):
                shutil.copy(p, self.tree / "src" / "padel" / d / p.name)
        (self.tree / "scripts" / "research").mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "research" / "pt100_b02.py", self.tree / "scripts" / "research")
        (self.tree / "scripts" / "research" / "trackers_bytetrack.py").write_text(FAKE_BYTETRACK)
        self.commit("a" * 40)
        _repo(self.repo, {"f": "x\n"})
        self.datasets.write_text(json.dumps({"datasets": [{"id": "padeltracker100", "audit_t234": {
            "clips": {c: {"b": [0.0, 19.9]} for c in CLIPS}}}]}))
        t = np.arange(45) / 30.0
        for n, clip in enumerate(CLIPS):
            players = {f"P{i}": np.array(xy) + 0.3 * np.stack([np.sin(t + i + n), np.cos(t + i)], axis=1)
                       for i, xy in enumerate(POS)}
            write_clip(self.data / "labels", players, name=clip)
            self._references(clip)

    def commit(self, sha: str) -> None:
        (self.tree / "t245-tree.json").write_text(json.dumps({"commit": sha}))

    def _references(self, name: str) -> None:
        clip = pt100.load_clip(self.data / "labels" / f"{name}_homography.json",
                               self.data / "labels" / f"{name}_pose.json", name)
        ident = gi.link(clip, "image", (20.0, 19.9))
        for level in ("cero", "medio", "fuerte"):
            header, frames = simdet.simulate(clip, ident, level, 132)
            path = self.tmp / "ref.jsonl.gz"
            write_detections(path, header, frames)
            frames = read_detections(path)[1]
            external = [dataclasses.replace(fd, players=[dataclasses.replace(d, track_id=i)
                                                         for i, d in enumerate(fd.players)]) for fd in frames]
            preds = {"padel-tracker": b02.track_ours(clip, frames, 20.0),
                     "trackers-ByteTrack": b02.track_external(clip, external, 20.0)}
            for tracker, pred in preds.items():
                seq = b02.build_sequence(clip, ident, pred, 20.0)
                tf = tracking.from_points(b02.by_segment(seq, list(ident.breaks)), 0.5)
                idf1 = tracking.identity(tf)["IDF1"]
                self.write_reference(name, level, tracker, {
                    "track_FP[tramos]": {"value": int(tracking.clear(tf)["CLR_FP"])},
                    "track_IDF1[tramos]": {"value": idf1, "ci95": [idf1 - 0.01, idf1 + 0.01]}})

    def reference_path(self, clip: str, level: str, tracker: str) -> Path:
        # como los ficheros reales de `benchmarks/results/`: el clip va con guion (`FinalF-1`)
        return self.results / f"2026-12-10_B-02-PT100-{clip.replace('_', '-')}-{level}_{tracker}_mac.json"

    def write_reference(self, clip: str, level: str, tracker: str, metrics: dict) -> None:
        self.reference_path(clip, level, tracker).write_text(json.dumps({"metrics": metrics}))

    def run(self, cmd: str, out: Path, *extra: str, venv: Path | None = None) -> subprocess.CompletedProcess:
        return _py(SCRIPT, "--repo", self.repo, "--tree", self.tree, "--data", self.data, "--datasets-json",
                   self.datasets, "--results", self.results, "--venv", venv or self.venv, "--out", out, cmd, *extra,
                   cwd=self.tmp)

    def all(self, out: Path, *extra: str, venv: Path | None = None) -> list[int]:
        return [self.run(cmd, out, *extra, venv=venv).returncode for cmd in ("fp", "seeds", "report")]


def test_sc8_extremo_a_extremo_determinista_y_reanudable(tmp_path):
    b = Bench(tmp_path)
    one, two = tmp_path / "r1", tmp_path / "r2"
    assert b.all(one) == b.all(two) == [0, 0, 0]
    assert (one / "t245.json").read_bytes() == (two / "t245.json").read_bytes()
    out = json.loads((one / "t245.json").read_text())
    assert len(out["seed_rows"]) == 8 and len(out["seed_rows"][0]["idf1"]) == 5
    assert out["provenance"]["git_dirty"] is False and out["provenance"]["commit"] == "a" * 40
    assert not list(b.data.glob("t245-*"))  # las detecciones de cada celda se borran

    cell = one / "cells" / "FinalF_1-medio-s132.json"
    before = cell.stat().st_mtime_ns
    r = b.run("seeds", one)
    assert r.returncode == 0 and "ya hecha" in r.stdout and cell.stat().st_mtime_ns == before
    b.commit("b" * 40)
    r = b.run("seeds", one)
    assert r.returncode == 2 and "commit" in r.stderr and cell.stat().st_mtime_ns == before


def test_sc9_controles_sin_venv_y_arbol_sucio(tmp_path):
    b = Bench(tmp_path)
    clip = ("--clips", "FinalF_1")
    for level, cmd in (("cero", "fp"), ("medio", "seeds")):
        path = b.reference_path("FinalF_1", level, "padel-tracker")
        good = path.read_text()
        bad = json.loads(good)
        bad["metrics"]["track_FP[tramos]"]["value"] += 1
        path.write_text(json.dumps(bad))
        out = tmp_path / level
        assert b.run(cmd, out, *clip).returncode == 3
        if level == "cero":
            assert not list(out.glob("cells/*"))
        else:
            assert b.run("fp", out, *clip).returncode == 0
            assert b.run("report", out, *clip).returncode == 3 and not (out / "t245.json").exists()
        path.write_text(good)

    # con las celdas ya hechas en `medio/`: sólo el IDF1 de la semilla 0, y sólo el FP de la celda `fp` (cero)
    out = tmp_path / "medio"
    for level, key, delta, cmds in (("medio", "track_IDF1[tramos]", 1e-9, ("seeds", "report")),
                                    ("cero", "track_FP[tramos]", 1, ("report",))):
        assert b.run("report", out, *clip).returncode == 0 and (out / "t245.json").exists()
        path = b.reference_path("FinalF_1", level, "padel-tracker")
        good = path.read_text()
        bad = json.loads(good)
        bad["metrics"][key]["value"] += delta
        path.write_text(json.dumps(bad))
        for cmd in cmds:
            assert b.run(cmd, out, *clip).returncode == 3
        assert not (out / "t245.json").exists()
        path.write_text(good)

    out = tmp_path / "sin-venv"
    assert b.all(out, *clip, venv=tmp_path / "no-venv") == [5, 5, 5]
    rows = json.loads((out / "t245.json").read_text())["seed_rows"]
    assert all("not_measured" in r for r in rows if r["tracker"] == "trackers-ByteTrack")
    assert all(len(r["idf1"]) == 5 for r in rows if r["tracker"] == "padel-tracker")

    (b.repo / "sucio").write_text("x")
    out = tmp_path / "sucio"
    assert b.all(out, *clip) == [0, 0, 2] and not (out / "t245.json").exists()
