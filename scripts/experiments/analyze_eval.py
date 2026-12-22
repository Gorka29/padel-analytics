"""Medidas de `padel analyze` (T-033) por la propia orden (`padel.cli.main`). Fuera del gate.

Uso:
    .venv/bin/python -u scripts/experiments/analyze_eval.py b            # (b) y (d): jugadores, ~15 s
    .venv/bin/python -u scripts/experiments/analyze_eval.py c [m ...]    # (c): partidos 0-4 de `build_match`

`b`: la escena decidida por el PO (fila 5), `rally(seconds=30, fps=25)`, sin opción de duración ni de semillas
(son las del gate de `tests/test_analyze.py`): por jugador, error relativo de distancia y de velocidad media frente
a la polilínea de la verdad y error máximo de zonas (puntos) frente a `player_occupancy` de la verdad, sin ruido y con
ruido de 2 px en los tobillos (semillas 0-4); identidades (`identity_report`, `far_m=1`) y, para (d), la distancia con
`k1 = -0,45` frente a `k1 = 0` y el control con la lente ignorada.

`c`: partidos 0-4 de T-020/T-026 (`build_match`, 25 fps, `drop` 0,1, `noise_px` 1) con jugadores y pelota pasados a
`detections.jsonl`; un proceso por partido (minutos de CPU: `track_ball` ~1,2-1,5 s por golpe, T-028). Por partido:
rallies detectados frente a la verdad, golpes por jugador frente a la verdad y rallies cuyo único punto solapado
tiene la pareja ganadora correcta (`winner_ok` de `evaluate_points`: un punto único que solapa el rally y su ganador).
Sin umbral; sale con código != 0 si alguna sección de golpes, rallies o puntos es `null`. No son cifras de vídeo
real (sin oclusión de la red, reflejos ni efecto).
"""

from __future__ import annotations

import dataclasses
import io
import json
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from player_scenarios import add_ankle_noise, detections, identity_report, rally
from rally_scenarios import build_match

from padel import analyze as analyzem
from padel import cli
from padel.analytics.heatmap import player_occupancy
from padel.court import ZONES, CourtCalibration
from padel.detections_io import DetectionsHeader, read_detection_columns, write_detections
from padel.sim import Camera
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS, BallDetection

FPS = 25.0
SECONDS = 30.0  # decisión del PO (fila 5): una sola escena para (b) y (d)
SEEDS = range(5)
K1 = -0.45


def run_cli(det: Path, calib: Path, out: Path) -> dict:
    o, e = io.StringIO(), io.StringIO()
    with redirect_stdout(o), redirect_stderr(e), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = cli.main(["analyze", str(det), "--calib", str(calib), "--out", str(out)])
    if code != 0:
        raise SystemExit(f"padel analyze falló ({code}): {e.getvalue()}")
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def write_scene(d: Path, frames, cam: Camera, calib: CourtCalibration, name: str) -> tuple[Path, Path]:
    det, cp = d / f"{name}.jsonl", d / f"{name}_calib.json"
    write_detections(det, DetectionsHeader(fps=FPS, image_size=(cam.width, cam.height)), frames)
    calib.save(cp)
    return det, cp


def truth_sm(truth, t) -> SmoothedTrack:
    n = len(t)
    return SmoothedTrack(times=t, frames=np.arange(n), positions=truth,
                         interpolated={p: np.zeros(n, bool) for p in PLAYER_IDS},
                         segments={p: [(0, n - 1)] for p in PLAYER_IDS}, noise_px={p: 0.0 for p in PLAYER_IDS})


def player_metrics(report: dict, truth, t) -> dict[str, tuple[float, float, float]]:
    occ = player_occupancy(truth_sm(truth, t)).to_dict()["players"]
    out = {}
    for pid in PLAYER_IDS:
        length = float(np.linalg.norm(np.diff(truth[pid], axis=0), axis=1).sum())
        mv = report["players"][pid]["movement"]
        o = occ[pid]
        zt = {z: 100 * (o["zones_s"]["near"][z] + o["zones_s"]["far"][z]) / o["occupied_s"] for z in ZONES}
        zp = report["players"][pid]["zone_pct"]
        out[pid] = (100 * (mv["distance_m"] / length - 1),
                    100 * (mv["mean_speed"] / (length / float(t[-1] - t[0])) - 1),
                    max(abs(zp[z] - zt[z]) for z in ZONES))
    return out


def identities(det: Path, calib: Path, truth) -> tuple[int, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = analyzem.run_chain(read_detection_columns(det, embeddings=False), CourtCalibration.load(calib),
                                 analyzem.default_params())
    idr = identity_report(res.track, truth, far_m=1.0)
    return idr["wrong"], idr["switches"]


def mode_b() -> int:
    cam = Camera.default()
    calib0 = CourtCalibration.from_points(cam.reference_image_points(), (cam.width, cam.height))
    truth = dict(zip(PLAYER_IDS, rally(SECONDS, FPS).values(), strict=True))
    t = np.arange(len(truth["P1"])) / FPS
    print(f"escena (b): rally({SECONDS:g}, {FPS:g}) = {len(t)} fotogramas, semillas de ruido {list(SEEDS)}")
    worst = {"dist": 0.0, "speed": 0.0, "zones": 0.0}

    def show(label: str, rep: dict, ids: tuple[int, int]) -> dict:
        m = player_metrics(rep, truth, t)
        print(f"{label}: identidades erróneas={ids[0]} cambios={ids[1]}")
        for pid, (d, v, z) in m.items():
            print(f"  {pid}: distancia {d:+.3f} %  velocidad media {v:+.3f} %  zonas {z:.3f} pt")
        return m

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        t0 = time.time()
        det, cp = write_scene(d, detections(cam, t, truth), cam, calib0, "b0")
        rep0 = run_cli(det, cp, d / "o0")
        print(f"(b) sin ruido ({time.time() - t0:.2f} s de punta a punta)")
        show("sin ruido", rep0, identities(det, cp, truth))
        for seed in SEEDS:
            frames = add_ankle_noise(detections(cam, t, truth), 2.0, seed)
            det, cp = write_scene(d, frames, cam, calib0, f"n{seed}")
            m = show(f"ruido 2 px, semilla {seed}", run_cli(det, cp, d / f"on{seed}"), identities(det, cp, truth))
            for dd, vv, zz in m.values():
                worst["dist"], worst["speed"] = max(worst["dist"], abs(dd)), max(worst["speed"], abs(vv))
                worst["zones"] = max(worst["zones"], zz)
        print(f"peor con ruido: distancia {worst['dist']:.3f} %  velocidad {worst['speed']:.3f} %  "
              f"zonas {worst['zones']:.3f} pt   (umbrales 5 %, 5 %, 5 pt)")
        print(f"(d) k1 = {K1} frente a k1 = 0 (sin ruido)")
        camk = dataclasses.replace(cam, k1=K1)
        calibk = dataclasses.replace(calib0, k1=K1)
        detk, cpk = write_scene(d, detections(camk, t, truth), camk, calibk, "k")
        repk = run_cli(detk, cpk, d / "ok")
        params = json.loads((d / "ok" / "analyze_params.json").read_text(encoding="utf-8"))
        print(f"  k1 en analyze_params = {params['calibration']['k1']}  pérdidas = {params['derived']['lens_losses']}")
        cp0 = d / "calib0.json"
        calib0.save(cp0)
        repc = run_cli(detk, cp0, d / "oc")
        for pid in PLAYER_IDS:
            d0 = rep0["players"][pid]["movement"]["distance_m"]
            dk = repk["players"][pid]["movement"]["distance_m"]
            dc = repc["players"][pid]["movement"]["distance_m"]
            print(f"  {pid}: con lente {100 * (dk / d0 - 1):+.4f} % frente a k1=0 (umbral 2 %)   "
                  f"control (lente ignorada) {100 * (dc / d0 - 1):+.2f} % (debe ser > 2 %)")
    return 0


def one_match(m: int) -> int:
    warnings.simplefilter("ignore")
    mt = build_match(m)
    frames = detections(mt.cam, mt.t, mt.players_xy)
    for k, fd in enumerate(frames):
        if not np.isnan(mt.uv[k]).any():
            fd.ball = BallDetection(float(mt.uv[k, 0]), float(mt.uv[k, 1]), 0.9)
    calib = CourtCalibration.from_points(mt.cam.reference_image_points(), (mt.cam.width, mt.cam.height))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        det, cp = write_scene(d, frames, mt.cam, calib, "m")
        t0 = time.time()
        rep = run_cli(det, cp, d / "out")
        dt = time.time() - t0
    hits = Counter(e.player for e in mt.events if e.kind == "hit")
    shots, rallies, pts = rep["ball"]["shots"], rep["ball"]["rallies"], rep["points"]
    print(f"partido {m}: {len(mt.t)} fotogramas ({len(mt.t) / mt.fps:.0f} s), {dt:.1f} s de `padel analyze`")
    if shots is None or rallies is None or pts is None:
        print(f"  FALLO: secciones null (golpes {shots is None}, rallies {rallies is None}, puntos {pts is None})")
        return 1
    got = {pid: (rep["players"][pid]["shots"] or {}).get("n_shots") for pid in PLAYER_IDS}
    print(f"  rallies detectados {len(rallies['rallies'])} / verdad {len(mt.truth)}")
    print(f"  golpes por jugador (informe) {got} / verdad {dict(sorted(hits.items()))}; "
          f"n_hits={shots['n_hits']} sin asignar={shots['n_unassigned']} / verdad {sum(hits.values())}")
    ok = 0
    for r in mt.truth:
        ps = [a["point"] for a in pts["points"] if a["point"]["start"] <= r.t_end and a["point"]["closed_at"] >= r.t0]
        ok += len(ps) == 1 and ps[0]["winner"] == r.winner
    print(f"  puntos detectados {pts['n_points']}; winner_ok {ok} / {len(mt.truth)} rallies de la verdad")
    return 0


def mode_c(args: list[str]) -> int:
    if args:
        return max(one_match(int(a)) for a in args)
    code = 0
    for m in range(5):  # un proceso por partido
        code = max(code, subprocess.run([sys.executable, "-u", __file__, "c", str(m)], check=False).returncode)
    return code


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("b", "c"):
        print(__doc__)
        return 2
    return mode_b() if sys.argv[1] == "b" else mode_c(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
