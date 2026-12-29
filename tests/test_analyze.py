"""T-033: `padel analyze` de punta a punta contra `padel.sim` (ground truth exacto). Diseño: docs/designs/T-033.md.

Escena (b) = `rally(seconds=30, fps=25)` (750 fotogramas, claves A–D → P1–P4; decisión del PO, fila 5), la misma
para (b) y (d); semillas de ruido 0–4. Los umbrales son los del criterio de aceptación.
"""

from __future__ import annotations

import ast
import dataclasses
import gzip
import hashlib
import inspect
import io
import json
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from play_scenarios import deviation, truth_marks, truth_play
from player_scenarios import add_ankle_noise, detections, identity_report, rally
from rally_scenarios import build_match

from padel import analyze as az
from padel import cli
from padel.analytics.heatmap import player_occupancy
from padel.analytics.profile import MatchInput, player_profiles
from padel.analytics.report import match_report, report_json, validate_report
from padel.analytics.report_md import report_markdown
from padel.court import ZONES, CourtCalibration
from padel.detections_io import DetectionsHeader, read_detection_columns, write_detections
from padel.sim import Camera, simulate_rally
from padel.tracking.ball import track_ball
from padel.tracking.ball_events import EventParams
from padel.tracking.lens_input import prepare
from padel.tracking.players import PlayerTrack, PlayerTracker, SideChange, track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks, smooth_trajectory
from padel.types import PLAYER_IDS, BallDetection, FrameDetections

SRC = Path(az.__file__)
FPS = 25.0
CAM = Camera.default()
SIZE = (CAM.width, CAM.height)
OUT_FILES = ("report.json", "report.md", "analyze_params.json")


# ------------------------------------------------------------------------------------------------ ayudantes

def run_cli(*args) -> tuple[int, str, str]:
    """`padel.cli.main(["analyze", ...])` en el proceso: (código, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(["analyze", *[str(a) for a in args]])
    return code, out.getvalue(), err.getvalue()


def write_scene(d: Path, frames, cam: Camera = CAM, calib: CourtCalibration | None = None, name: str = "scene",
                meta: dict | None = None) -> tuple[Path, Path]:
    det = d / f"{name}.jsonl"
    write_detections(det, DetectionsHeader(fps=FPS, image_size=(cam.width, cam.height), meta=meta or {}), frames)
    cp = d / f"{name}_calib.json"
    (calib or CourtCalibration.from_points(cam.reference_image_points(), (cam.width, cam.height))).save(cp)
    return det, cp


def truth_b(seconds: float = 30.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    truth = dict(zip(PLAYER_IDS, rally(seconds, FPS).values(), strict=True))
    return truth, np.arange(len(truth["P1"])) / FPS


def truth_sm(truth, t) -> SmoothedTrack:
    n = len(t)
    return SmoothedTrack(times=t, frames=np.arange(n), positions=truth,
                         interpolated={p: np.zeros(n, bool) for p in PLAYER_IDS},
                         segments={p: [(0, n - 1)] for p in PLAYER_IDS}, noise_px={p: 0.0 for p in PLAYER_IDS})


def metrics(report: dict, truth, t) -> dict[str, dict[str, float]]:
    """Por jugador: error relativo (%) de distancia y velocidad media y error máximo (puntos) de zonas."""
    occ = player_occupancy(truth_sm(truth, t)).to_dict()["players"]
    out = {}
    for pid in PLAYER_IDS:
        length = float(np.linalg.norm(np.diff(truth[pid], axis=0), axis=1).sum())
        mv = report["players"][pid]["movement"]
        o = occ[pid]
        zt = {z: 100 * (o["zones_s"]["near"][z] + o["zones_s"]["far"][z]) / o["occupied_s"] for z in ZONES}
        zp = report["players"][pid]["zone_pct"]
        out[pid] = {
            "dist": 100 * (mv["distance_m"] / length - 1),
            "speed": 100 * (mv["mean_speed"] / (length / float(t[-1] - t[0])) - 1),
            "zones": max(abs(zp[z] - zt[z]) for z in ZONES),
        }
    return out


def load_report(out: Path) -> dict:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scene_b(tmp_path_factory):
    """Escena (b) sin ruido y `k1 = 0`: se escribe y se analiza una vez por módulo (por proceso de xdist)."""
    d = tmp_path_factory.mktemp("scene_b")
    truth, t = truth_b()
    det, cp = write_scene(d, detections(CAM, t, truth))
    code, _, err = run_cli(det, "--calib", cp, "--out", d / "out")
    assert code == 0, err
    return SimpleNamespace(dir=d, truth=truth, t=t, det=det, calib=cp, out=d / "out", report=load_report(d / "out"))


@pytest.fixture(scope="module")
def scene_c(tmp_path_factory):
    """Escena de SC1/SC3/SC7: un rally de `simulate_rally` con pelota; dos ejecuciones (out1 y out2)."""
    d = tmp_path_factory.mktemp("scene_c")
    r = simulate_rally(8, 25.0, noise_px=1.0, drop=0.1, detections=True)
    det, cp = write_scene(d, r.frames, cam=r.cam, name="rally")
    res = SimpleNamespace(dir=d, rally=r, det=det, calib=cp, out1=d / "out1", out2=d / "out2")
    res.runs = [run_cli(det, "--calib", cp, "--out", o) for o in (res.out1, res.out2)]
    return res


# ------------------------------------------------------------------------------------------------ parámetros

def _introspect():
    def names(fn, skip):
        return {n: p.default for n, p in inspect.signature(fn).parameters.items()
                if n not in skip and n != "self"}
    return {
        "tracker": names(PlayerTracker.__init__, {"calib"}),
        "smoothing": names(smooth_trajectory, {"t", "xy", "calib"}),
        "ball": {k: v for k, v in names(track_ball, set()).items() if k in ("max_gap", "max_jump_px", "workers")},
        "events": {f.name: getattr(EventParams(), f.name) for f in dataclasses.fields(EventParams)},
    }


def _as_json(v):
    return json.loads(json.dumps(v, allow_nan=False))


def test_default_params_es_la_introspeccion_de_cada_modulo():
    p = az.default_params()
    want = _introspect()
    assert set(p) == set(want)
    for sec, vals in want.items():
        assert set(p[sec]) == set(vals), sec
        for k, v in vals.items():
            assert p[sec][k] == (list(v) if isinstance(v, tuple) else v), (sec, k)
    assert set(p["ball"]) == {"max_gap", "max_jump_px", "workers"}
    assert "calib" not in p["tracker"] and "t" not in p["smoothing"]
    doc = json.loads(json.dumps(p, allow_nan=False))  # se puede escribir como JSON estricto y volver
    assert az.params_from_json(doc) == az.params_from_json(p)


def test_params_from_json_devuelve_las_tuplas_de_eventparams():
    p = az.params_from_json(json.loads(json.dumps(az.default_params())))
    base = EventParams()
    tuples = [f.name for f in dataclasses.fields(EventParams) if isinstance(getattr(base, f.name), tuple)]
    assert tuples, "EventParams debería tener campos de tipo tupla"
    for name in tuples:
        assert isinstance(p["events"][name], tuple)
    assert az._event_params(p["events"]) == base


# ------------------------------------------------------------------------------------------------ SC14

def _track(n=10, has_pos=True, changes=()):
    t = np.arange(n) / 25.0
    pos = {pid: np.full((n, 2), np.nan) for pid in PLAYER_IDS}
    if has_pos:
        for arr in pos.values():
            arr[3:] = (5.0, 5.0)  # el tracker se inicializa en el fotograma 3
    return PlayerTrack(times=t, frames=np.arange(n), positions=pos, side_changes=list(changes))


def test_sc14_sides_sin_posiciones_es_none():
    assert az.sides_from_track(_track(has_pos=False)) is None


def test_sc14_sides_sin_cambios_es_t1_en_el_primer_fotograma_con_posicion():
    tr = _track()
    assert az.sides_from_track(tr) == [(float(tr.times[3]), "T1")]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_sc14_un_cambio_de_lado_da_una_sola_entrada_y_en_orden_de_t(order):
    # cada pareja fecha su cambio con el inicio de su espera: el de T2 puede ir antes en t
    t1_far = SideChange(t=0.40, frame=10, team="T1", new_side="far")
    t2_near = SideChange(t=0.32, frame=8, team="T2", new_side="near")
    tr = _track(n=20, changes=[(t1_far, t2_near)[i] for i in order])
    out = az.sides_from_track(tr)
    assert out == [(float(tr.times[3]), "T1"), (0.32, "T2")]
    assert [t for t, _ in out] == sorted(t for t, _ in out)


def test_sc14_un_solo_cambio():
    tr = _track(n=20, changes=[SideChange(t=0.36, frame=9, team="T1", new_side="far")])
    assert az.sides_from_track(tr) == [(float(tr.times[3]), "T1"), (0.36, "T2")]


def test_sc14_dos_cambios_de_lado_seguidos_vuelven_a_t1():
    cs = [SideChange(t=0.40, frame=10, team="T1", new_side="far"),
          SideChange(t=0.40, frame=10, team="T2", new_side="near"),
          SideChange(t=0.70, frame=17, team="T2", new_side="far"),
          SideChange(t=0.70, frame=17, team="T1", new_side="near")]
    tr = _track(n=25, changes=cs)
    assert az.sides_from_track(tr) == [(float(tr.times[3]), "T1"), (0.40, "T2"), (0.70, "T1")]


# ------------------------------------------------------------------------------------------------ imports

FORBIDDEN = ("padel.video", "padel.sim", "padel.detection", "padel.calibration", "padel.clips", "padel.audio",
             "cv2", "torch", "ultralytics")


def test_analyze_no_importa_modulos_pesados_ni_de_otras_etapas():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            mods.add(node.module)
            mods |= {f"{node.module}.{a.name}" for a in node.names}
    bad = {m for m in mods for f in FORBIDDEN if m == f or m.startswith(f + ".")}
    assert not bad, bad


# ------------------------------------------------------------------------------------------------ SC1, SC2, SC3

def test_sc1_dos_ejecuciones_dan_los_mismos_bytes_y_el_informe_valida(scene_c):
    (c1, o1, e1), (c2, _, e2) = scene_c.runs
    assert (c1, c2) == (0, 0), (e1, e2)
    assert o1.startswith(f"frames={len(scene_c.rally.frames)} ball_frames=")
    for name in OUT_FILES:
        assert (scene_c.out1 / name).read_bytes() == (scene_c.out2 / name).read_bytes(), name
    assert not list(scene_c.out1.glob("*.tmp"))
    report = load_report(scene_c.out1)
    validate_report(report)
    assert (scene_c.out1 / "report.md").read_text(encoding="utf-8") == report_markdown(report)
    assert (scene_c.out1 / "report.json").read_text(encoding="utf-8") == report_json(report)


def test_sc2_analyze_params_declara_cada_parametro_de_la_cadena(scene_c):
    text = (scene_c.out1 / "analyze_params.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    assert json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n" == text
    assert doc["kind"] == "padel.analyze_params" and doc["format_version"] == 1
    want = _introspect()
    for sec in ("tracker", "smoothing", "ball", "events"):
        assert set(doc[sec]) == set(want[sec]), sec
        for k, v in want[sec].items():
            assert doc[sec][k] == _as_json(v), (sec, k)
    try:
        version = metadata.version("padel-analytics")
    except metadata.PackageNotFoundError:
        version = None
    assert doc["padel_version"] == version
    calib = CourtCalibration.load(scene_c.calib)
    assert doc["calibration"] == {
        "H_img2court": np.asarray(calib.H_img2court).tolist(), "image_size": list(calib.image_size),
        "k1": calib.k1, "reprojection_error_m": calib.reprojection_error_m,
        "ground_error_1px_m": calib.ground_error_1px_m}
    header = read_detection_columns(scene_c.det).header
    assert doc["inputs"]["detections"] == {
        "name": scene_c.det.name, "sha256": hashlib.sha256(scene_c.det.read_bytes()).hexdigest(),
        "fps": header.fps, "image_size": list(header.image_size), "n_frames": len(scene_c.rally.frames)}
    assert doc["inputs"]["calib"] == {
        "name": scene_c.calib.name, "sha256": hashlib.sha256(scene_c.calib.read_bytes()).hexdigest()}
    assert set(doc["derived"]) == {"sides", "lens_losses", "n_ball_frames"}
    assert doc["derived"]["lens_losses"] == {"balls": 0, "keypoints": 0, "players": 0}
    assert doc["derived"]["n_ball_frames"] == sum(fd.ball is not None for fd in scene_c.rally.frames)
    assert doc["read"] == {"allow_truncated": False, "embeddings": False}
    assert str(scene_c.dir) not in text  # sin rutas


def test_sc3_la_cadena_declarada_desde_python_da_el_mismo_report_json(scene_c):
    doc = json.loads((scene_c.out1 / "analyze_params.json").read_text(encoding="utf-8"))
    cols = read_detection_columns(scene_c.det, allow_truncated=False, embeddings=False)
    calib = CourtCalibration.load(scene_c.calib)
    prep = prepare(cols.to_frames(), calib, cols.header.image_size)
    frames = list(prep.frames)
    track = track_players(prep.calib, frames, **doc["tracker"])
    sm = smooth_tracks(track, prep.calib, **doc["smoothing"])
    uv = np.array([(f.ball.u, f.ball.v) if f.ball else (np.nan, np.nan) for f in frames], float)
    seen = ~np.isnan(uv[:, 0])
    ev = dict(doc["events"])
    base = EventParams()
    for f in dataclasses.fields(EventParams):
        if isinstance(getattr(base, f.name), tuple):
            ev[f.name] = tuple(ev[f.name])
    events = track_ball(track.times, uv, prep.calib, track.bboxes, sm.positions, **doc["ball"],
                        params=EventParams(**ev)).events
    sides = doc["derived"]["sides"]
    sides = None if sides is None else [(t, team) for t, team in sides]
    text = report_json(match_report(sm, events=events, ball_seen=seen, sides=sides))
    assert text == (scene_c.out1 / "report.json").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ SC4, SC5

def test_sc4_jugadores_sin_ruido(scene_b):
    m = metrics(scene_b.report, scene_b.truth, scene_b.t)
    for pid, v in m.items():
        assert abs(v["dist"]) <= 1.0, (pid, v)
        assert abs(v["speed"]) <= 1.0, (pid, v)
        assert v["zones"] <= 2.0, (pid, v)
    cols = read_detection_columns(scene_b.det, embeddings=False)
    res = az.run_chain(cols, CourtCalibration.load(scene_b.calib), az.default_params())
    idr = identity_report(res.track, scene_b.truth, far_m=1.0)
    assert idr["wrong"] == 0 and idr["switches"] == 0, idr


@pytest.mark.parametrize("seed", range(5))
def test_sc5_jugadores_con_ruido_de_2_px(scene_b, tmp_path, seed):
    frames = add_ankle_noise(detections(CAM, scene_b.t, scene_b.truth), 2.0, seed)
    det, cp = write_scene(tmp_path, frames)
    code, _, err = run_cli(det, "--calib", cp, "--out", tmp_path / "out")
    assert code == 0, err
    m = metrics(load_report(tmp_path / "out"), scene_b.truth, scene_b.t)
    for pid, v in m.items():
        assert abs(v["dist"]) <= 5.0, (seed, pid, v)
        assert abs(v["speed"]) <= 5.0, (seed, pid, v)
        assert v["zones"] <= 5.0, (seed, pid, v)


# ------------------------------------------------------------------------------------------------ SC6, SC7, SC15

def test_sc6_sin_ninguna_pelota_las_secciones_son_null_con_su_motivo(scene_b):
    r = scene_b.report
    assert r["ball"]["shots"] is None and r["ball"]["rallies"] is None and r["points"] is None
    params = r["meta"]["params"]
    assert params["shots"] is None and params["rallies"] is None and params["points"] is None
    reasons = {e["path"]: e["reason"] for e in r["missing"]}
    for path in ("/ball/shots", "/ball/rallies", "/points", "/meta/params/shots", "/meta/params/rallies",
                 "/meta/params/points"):
        assert reasons.get(path) == "no_ball_events", (path, reasons)
    p = json.loads((scene_b.out / "analyze_params.json").read_text(encoding="utf-8"))
    assert p["derived"]["n_ball_frames"] == 0


def test_sc7_con_pelota_golpes_rallies_y_puntos_no_son_null(scene_c):
    r = load_report(scene_c.out1)
    assert r["ball"]["shots"] is not None and r["ball"]["rallies"] is not None and r["points"] is not None
    assert r["ball"]["shots"]["n_hits"] >= 1
    assert len(r["ball"]["rallies"]["rallies"]) >= 1
    assert r["points"]["n_points"] >= 1


def test_sc15_solo_pelota_sin_jugadores(tmp_path):
    frames = []
    for k in range(30):
        ball = BallDetection(600.0 + k, 300.0, 0.9) if k in (4, 12, 20) else None
        frames.append(FrameDetections(frame=k, t=k / FPS, players=[], ball=ball))
    det, cp = write_scene(tmp_path, frames)
    code, _, err = run_cli(det, "--calib", cp, "--out", tmp_path / "out")
    assert code == 0, err
    r = load_report(tmp_path / "out")
    reasons = {e["path"]: e["reason"] for e in r["missing"]}
    for pid in PLAYER_IDS:
        assert r["players"][pid]["movement"] is None
        assert reasons[f"/players/{pid}/movement"] == "player_absent"
    for team in ("T1", "T2"):
        assert r["teams"][team]["partners"] is None
        assert reasons[f"/teams/{team}/partners"] == "player_absent"
    assert r["ball"]["shots"]["n_hits"] == 0 and r["ball"]["shots"]["shots"] == []
    assert r["ball"]["rallies"]["rallies"] == []
    assert r["points"] is None and reasons["/points"] == "no_sides"
    p = json.loads((tmp_path / "out" / "analyze_params.json").read_text(encoding="utf-8"))
    assert p["derived"]["sides"] is None and p["derived"]["n_ball_frames"] == 3


# ------------------------------------------------------------------------------------------------ SC9, SC10, SC13

def test_sc9_con_distorsion_usa_el_camino_sin_distorsion(scene_b, tmp_path):
    camk = dataclasses.replace(CAM, k1=-0.45)
    calib0 = CourtCalibration.from_points(CAM.reference_image_points(), SIZE)
    calibk = dataclasses.replace(calib0, k1=-0.45)
    frames = detections(camk, scene_b.t, scene_b.truth)
    det, cpk = write_scene(tmp_path, frames, cam=camk, calib=calibk)
    code, _, err = run_cli(det, "--calib", cpk, "--out", tmp_path / "out_k")
    assert code == 0, err
    params = json.loads((tmp_path / "out_k" / "analyze_params.json").read_text(encoding="utf-8"))
    assert params["calibration"]["k1"] == -0.45
    assert params["derived"]["lens_losses"] == {"balls": 0, "keypoints": 0, "players": 0}
    rk = load_report(tmp_path / "out_k")
    for pid in PLAYER_IDS:
        d0 = scene_b.report["players"][pid]["movement"]["distance_m"]
        dk = rk["players"][pid]["movement"]["distance_m"]
        assert abs(dk / d0 - 1) * 100 <= 2.0, (pid, d0, dk)
    # control: las mismas detecciones con la lente ignorada (calibración k1 = 0) quedan lejos
    cp0 = tmp_path / "calib0.json"
    calib0.save(cp0)
    code, _, err = run_cli(det, "--calib", cp0, "--out", tmp_path / "out_ctrl")
    assert code == 0, err
    rc = load_report(tmp_path / "out_ctrl")
    diffs = [abs(rc["players"][p]["movement"]["distance_m"]
                 / scene_b.report["players"][p]["movement"]["distance_m"] - 1) * 100 for p in PLAYER_IDS]
    assert min(diffs) > 2.0, diffs


def test_sc10_resolucion_distinta_es_error_con_los_dos_ficheros(scene_b, tmp_path):
    cp = tmp_path / "calib_hd.json"
    CourtCalibration.from_points(CAM.reference_image_points(), (1920, 1080)).save(cp)
    out = tmp_path / "no" / "existe"
    code, _, err = run_cli(scene_b.det, "--calib", cp, "--out", out)
    assert code == 2
    assert scene_b.det.name in err and cp.name in err
    assert "1920" in err and "1280" in err
    assert not out.exists() and not out.parent.exists()


def test_sc13_header_meta_no_llega_a_la_salida(scene_b, tmp_path):
    meta = {"sim_truth": {"players": [[1.0, 2.0]]}, "video": "/ruta/abs/partido.mp4"}
    det, cp = write_scene(tmp_path, detections(CAM, scene_b.t, scene_b.truth), meta=meta)
    assert det.read_bytes() != scene_b.det.read_bytes()
    code, _, err = run_cli(det, "--calib", cp, "--out", tmp_path / "out")
    assert code == 0, err
    for name in ("report.json", "report.md"):
        assert (tmp_path / "out" / name).read_bytes() == (scene_b.out / name).read_bytes(), name
    a = json.loads((tmp_path / "out" / "analyze_params.json").read_text(encoding="utf-8"))
    b = json.loads((scene_b.out / "analyze_params.json").read_text(encoding="utf-8"))
    assert a["inputs"]["detections"]["sha256"] != b["inputs"]["detections"]["sha256"]
    for doc in (a, b):
        doc["inputs"]["detections"].pop("sha256")
        doc["inputs"]["detections"].pop("name")
        doc["inputs"]["calib"].pop("name")
    assert a == b
    text = (tmp_path / "out" / "analyze_params.json").read_text(encoding="utf-8")
    assert "sim_truth" not in text and "/ruta/abs" not in text


# ------------------------------------------------------------------------------------------------ SC11

SC11_SCRIPT = """
import json, sys
BAD = ("cv2", "torch", "ultralytics")
seen = []
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BAD:
            seen.append(name)
            raise ImportError(name)
sys.meta_path.insert(0, Block())
import padel.cli as cli
code = cli.main(["analyze", sys.argv[1], "--calib", sys.argv[2], "--out", sys.argv[3]])
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BAD)
print(json.dumps({"code": code, "seen": seen, "loaded": loaded}))
"""


def test_sc11_ejecutar_analyze_no_importa_cv2_ni_torch(scene_b, tmp_path):
    proc = subprocess.run([sys.executable, "-c", SC11_SCRIPT, str(scene_b.det), str(scene_b.calib),
                           str(tmp_path / "out")], check=False, capture_output=True, text=True, cwd=tmp_path,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got == {"code": 0, "seen": [], "loaded": []}
    assert (tmp_path / "out" / "report.json").read_bytes() == (scene_b.out / "report.json").read_bytes()


# ------------------------------------------------------------------------------------------------ SC12

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Escena mínima válida (8 fotogramas) para los casos de error: se rompe una copia por caso."""
    d = tmp_path_factory.mktemp("tiny")
    truth, t = truth_b(0.32)
    det, cp = write_scene(d, detections(CAM, t, truth))
    return SimpleNamespace(dir=d, det=det, calib=cp, lines=det.read_text(encoding="utf-8").splitlines(keepends=True))


def _calib_with(tiny, **edit):
    data = json.loads(tiny.calib.read_text(encoding="utf-8"))
    for k, v in edit.items():
        if v is _DROP:
            data.pop(k, None)
        else:
            data[k] = v
    return json.dumps(data)


_DROP = object()

# nombre -> (qué se rompe, fragmento de la causa)
SC12_CASES = {
    "detecciones_inexistentes": ("det_missing", "No such file"),
    "json_roto_en_la_linea_3": ("det_line3", "línea 3"),
    "ultima_linea_a_medias": ("det_half_last", "línea"),
    "gz_cortado": ("det_gz_cut", "cortado"),
    "cabecera_de_otro_formato": ("det_header", "cabecera"),
    "calibracion_inexistente": ("calib_missing", "No such file"),
    "calibracion_json_roto": ("calib_broken", "calibración"),
    "sin_H_ni_image_points": ("calib_no_h", "image_points"),
    "k1_no_numerico": ("calib_k1", "k1"),
    "sin_image_size": ("calib_no_size", "image_size"),
    "un_solo_fotograma": ("one_frame", "2 fotogramas"),
}


def _break(tiny, d: Path, what: str) -> tuple[Path, Path]:
    det, cp = tiny.det, tiny.calib
    if what == "det_missing":
        det = d / "no_existe.jsonl"
    elif what == "det_line3":
        det = d / "roto.jsonl"
        det.write_text("".join(tiny.lines[:2]) + "{no es json\n" + "".join(tiny.lines[3:]), encoding="utf-8")
    elif what == "det_half_last":
        det = d / "media.jsonl"
        det.write_text("".join(tiny.lines[:-1]) + tiny.lines[-1][:40], encoding="utf-8")
    elif what == "det_gz_cut":
        det = d / "cortado.jsonl.gz"
        det.write_bytes(gzip.compress(tiny.det.read_bytes())[:-12])
    elif what == "det_header":
        det = d / "otro.jsonl"
        det.write_text('{"format": "otra-cosa", "version": 1}\n' + "".join(tiny.lines[1:]), encoding="utf-8")
    elif what == "one_frame":
        det = d / "uno.jsonl"
        det.write_text("".join(tiny.lines[:2]), encoding="utf-8")
    elif what == "calib_missing":
        cp = d / "no_existe_calib.json"
    elif what == "calib_broken":
        cp = d / "calib_rota.json"
        cp.write_text("{esto no es json", encoding="utf-8")
    elif what == "calib_no_h":
        cp = d / "calib_sin_h.json"
        cp.write_text(_calib_with(tiny, H_img2court=_DROP), encoding="utf-8")
    elif what == "calib_k1":
        cp = d / "calib_k1.json"
        cp.write_text(_calib_with(tiny, k1="mucho"), encoding="utf-8")
    elif what == "calib_no_size":
        cp = d / "calib_sin_size.json"
        cp.write_text(_calib_with(tiny, image_size=None), encoding="utf-8")
    return det, cp


@pytest.mark.parametrize("case", sorted(SC12_CASES))
def test_sc12_errores_de_entrada_no_escriben_nada(tiny, tmp_path, case):
    what, fragment = SC12_CASES[case]
    det, cp = _break(tiny, tmp_path, what)
    out = tmp_path / "out"
    code, stdout, err = run_cli(det, "--calib", cp, "--out", out)
    culprit = cp if what.startswith("calib") else det
    assert code == 2, err
    assert stdout == ""
    assert err.startswith("error: ") and str(culprit) in err, err
    assert fragment in err, err
    assert not out.exists()


def test_sc12_out_que_es_un_fichero(tiny, tmp_path):
    out = tmp_path / "out"
    out.write_text("x", encoding="utf-8")
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out)
    assert code == 2 and str(out) in err
    assert out.read_text(encoding="utf-8") == "x"


def test_sc12_un_fallo_al_escribir_es_codigo_1_y_no_deja_nada(tiny, tmp_path, monkeypatch):
    out = tmp_path / "nuevo" / "out"
    real = cli.os.replace
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real(src, dst)

    monkeypatch.setattr(cli.os, "replace", flaky)
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out)
    assert code == 1 and "No space left" in err
    assert not out.exists() and not out.parent.exists()


# --------------------------------------------------------------------------- T-301: opción --points-from (SC11, SC12)

def _with_stale(out: Path) -> dict[str, bytes]:
    """`out` con el `serve_points.json` de una ejecución anterior y ficheros del usuario que no se tocan."""
    out.mkdir()
    for name in ("serve_points.json", "serve_points.json.bak", "notas.txt"):
        (out / name).write_text(f"viejo {name}", encoding="utf-8")
    return _files(out)


def test_t301_sin_la_opcion_se_retira_el_serve_points_obsoleto(tiny, tmp_path):
    out = tmp_path / "out"
    before = _with_stale(out)
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out)
    assert code == 0, err
    after = _files(out)
    assert set(after) == {*OUT_FILES, "serve_points.json.bak", "notas.txt"}
    assert all(after[n] == before[n] for n in ("serve_points.json.bak", "notas.txt"))
    assert "serve_points.json" in err  # se avisa de que se ha retirado
    (out / "serve_points.json").mkdir()  # una carpeta del usuario con ese nombre no es la salida de `analyze`
    assert run_cli(tiny.det, "--calib", tiny.calib, "--out", out)[0] == 0
    assert (out / "serve_points.json").is_dir()


@pytest.mark.parametrize("what", ["replace", "unlink"])
def test_t301_si_falla_la_escritura_el_serve_points_anterior_sigue(tiny, tmp_path, monkeypatch, what):
    out = tmp_path / "out"
    before = _with_stale(out)
    if what == "replace":
        real, calls = cli.os.replace, []

        def flaky(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError(28, "No space left on device")
            return real(src, dst)

        monkeypatch.setattr(cli.os, "replace", flaky)
    else:
        unlink = Path.unlink

        def locked(self, *a, **k):
            if self.name == "serve_points.json":
                raise OSError(28, "No space left on device")
            return unlink(self, *a, **k)

        monkeypatch.setattr(Path, "unlink", locked)
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out)
    assert code == 1 and "No space left" in err
    assert _files(out) == before


@pytest.mark.parametrize(("section", "key", "value"), [
    ("serve_params", "break_min_players", 9), ("serve_params", "break_min_players", 0),
    ("serve_params", "calm_half_s", 0), ("serve_params", "still_s", -1), ("serve_params", "still_s", 0),
    ("serve_params", "smooth_half_s", -1), ("serve_params", "court_margin_m", -100),
    ("serve_params", "return_s", 0), ("serve_params", "form_frac", 1.5), ("serve_params", "far_hit_veto", 0),
    ("serve_params", "bounce_before_s", [1.5, 0.2]), ("serve_params", "bounce_before_s", [-0.2, 1.5]),
    ("serve_params", "server_still_scale", 0.9), ("serve_params", "receiver_still_scale", 0.9),
    ("serve_point_params", "stop_s", -1), ("serve_point_params", "stop_s", 0),
    ("serve_point_params", "stop_speed_ms", -1), ("serve_point_params", "known_frac", 0.4),
])
def test_t301_points_params_fuera_de_rango_no_escribe_nada(tiny, tmp_path, section, key, value):
    cfg = tmp_path / "p.json"
    cfg.write_text(json.dumps({section: {key: value}}), encoding="utf-8")
    out = tmp_path / "out"
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out, "--points-from", "serves",
                           "--points-params", cfg)
    assert code == 2 and f"{section}.{key}" in err and not out.exists()


def test_t301_points_params_admite_los_valores_por_defecto_y_el_perfil_real():
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "serves"
    default = az.PointsParams()
    defaults = json.loads(json.dumps({"serve_params": dataclasses.asdict(default.serves),
                                      "serve_point_params": dataclasses.asdict(default.serve_points)}))
    assert az.points_params_from_json(defaults) == default
    t300 = json.loads((root / "t300.json").read_text(encoding="utf-8"))
    t301 = json.loads((root / "t301.json").read_text(encoding="utf-8"))
    real = az.points_params_from_json({"serve_params": t300["profile"]["serve_params"],
                                       "serve_point_params": t301["profile"]["params"]})
    assert (real.serves.break_delay_s, real.serve_points.stop_s) == (0.8, 2.0)
    for delay in t300["grid"]["break_delay_s"]:  # la rejilla de T-300 tiene un retardo negativo: es válido
        assert az.points_params_from_json({"serve_params": {"break_delay_s": delay}}).serves.break_delay_s == delay


@pytest.mark.parametrize("missing", ["ball", "sides"])
def test_t301_d4_sin_pelota_o_sin_lados_los_puntos_van_en_serve_points(serve_scene, tmp_path, monkeypatch, missing):
    det = serve_scene.det
    if missing == "ball":
        lines = [json.loads(line) for line in det.read_text(encoding="utf-8").splitlines()]
        for row in lines[1:]:
            row["ball"] = None
        det = tmp_path / "match.jsonl"
        det.write_text("".join(json.dumps(row) + "\n" for row in lines), encoding="utf-8")
    else:
        monkeypatch.setattr(az, "sides_from_track", lambda track: None)
    out = tmp_path / "out"
    code, _, err = run_cli(det, "--calib", serve_scene.calib, "--points-from", "serves", "--out", out)
    assert code == 0, err
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    assert report["points"] is None and "/points" in json.dumps(report["missing"])
    extra = json.loads((out / "serve_points.json").read_text(encoding="utf-8"))["serve_points"]
    assert extra["status"] == "ok" and extra["points"]
    assert all(p["point"]["winner"] == "unknown" for p in extra["points"])


@pytest.fixture(scope="module")
def serve_scene(tmp_path_factory):
    """El arranque del partido 0 de T-300 (falta, segundo saque y principio del punto), con jugadores y pelota.

    La pelota sólo llega hasta 18 s: el ajuste de eventos de T-021 sobre el punto entero tarda diez veces más
    y aquí no se mide el final del punto (SC15).
    """
    d = tmp_path_factory.mktemp("serve_scene")
    mt = build_match(0, FPS, preserve=True, n_rallies=2)
    first, n = int(8.0 * FPS), int(24.0 * FPS)
    frames = detections(mt.cam, mt.t[:n], {p: xy[:n] for p, xy in mt.players_xy.items()})
    for fd, seen, uv in zip(frames, mt.seen[:n], mt.uv[:n]):
        fd.ball = BallDetection(float(uv[0]), float(uv[1]), 1.0) if seen and fd.t <= 18.0 else None
    det, cp = write_scene(d, frames[first:], cam=mt.cam, name="match")
    return SimpleNamespace(dir=d, match=mt, det=det, calib=cp)


def _files(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


def test_t301_sc11_por_defecto_son_los_mismos_bytes_y_no_se_llama_a_nada_nuevo(serve_scene, tmp_path, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("la salida por defecto no puede pasar por los saques")

    for name in ("feet_from_frames", "player_tracks", "serves_from_tracks", "points_from_serves"):
        monkeypatch.setattr(az, name, forbidden)
    args = (serve_scene.det, "--calib", serve_scene.calib, "--out")
    assert run_cli(*args, tmp_path / "a")[0] == 0
    assert run_cli(*args, tmp_path / "b", "--points-from", "rallies")[0] == 0
    assert set(_files(tmp_path / "a")) == set(OUT_FILES) and _files(tmp_path / "a") == _files(tmp_path / "b")
    assert "points_from" not in json.loads((tmp_path / "a" / "analyze_params.json").read_text())


def test_t301_sc12_puntos_desde_saques(serve_scene, tmp_path):
    args = (serve_scene.det, "--calib", serve_scene.calib, "--points-from", "serves", "--out")
    for name in ("a", "b"):
        code, _, err = run_cli(*args, tmp_path / name)
        assert code == 0, err
    files = _files(tmp_path / "a")
    assert set(files) == {*OUT_FILES, "serve_points.json"} and files == _files(tmp_path / "b")
    report = json.loads(files["report.json"])
    validate_report(report)
    assert report["schema_version"] == "1.3"
    extra = json.loads(files["serve_points.json"])
    assert extra["serves"]["schema"] == "padel.serves/1"
    assert extra["serve_points"]["schema"] == "padel.serve_points/1"
    points = extra["serve_points"]["points"]
    assert points and [e["point"] for e in report["points"]["points"]] == [p["point"] for p in points]
    assert points[0]["point"]["start"] == pytest.approx(serve_scene.match.serves[0].t, abs=0.5)
    params = json.loads(files["analyze_params.json"])
    assert params["points_from"] == "serves"
    assert params["serves"]["still_s"] == 0.8 and params["serve_points"]["stop_s"] == 3.0


def test_t301_sc12_points_params(serve_scene, tmp_path):
    cfg = tmp_path / "p.json"
    cfg.write_text(json.dumps({"serve_params": {"still_speed_ms": 1.2, "bounce_before_s": [0.2, 1.5],
                                                "server_still_scale": 1.25},
                               "serve_point_params": {"stop_speed_ms": 1.6, "stop_s": 2.0}}), encoding="utf-8")
    code, _, err = run_cli(serve_scene.det, "--calib", serve_scene.calib, "--out", tmp_path / "out",
                           "--points-from", "serves", "--points-params", cfg)
    assert code == 0, err
    params = json.loads((tmp_path / "out" / "analyze_params.json").read_text())
    assert (params["serves"]["still_speed_ms"], params["serve_points"]["stop_speed_ms"],
            params["serve_points"]["stop_s"]) == (1.2, 1.6, 2.0)
    assert (params["serves"]["server_still_scale"], params["serves"]["receiver_still_scale"]) == (1.25, 1.0)


@pytest.mark.parametrize(("body", "needle"), [
    ({"serve_params": {"nope": 1}}, "nope"), ({"otra": {}}, "otra"),
    ({"serve_point_params": {"stop_s": "3"}}, "stop_s"), ({"serve_params": {"far_hit_veto": 1.5}}, "far_hit_veto"),
])
def test_t301_sc12_points_params_mal_escrito_no_escribe_nada(tiny, tmp_path, body, needle):
    cfg = tmp_path / "p.json"
    cfg.write_text(json.dumps(body), encoding="utf-8")
    out = tmp_path / "out"
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out, "--points-from", "serves",
                           "--points-params", cfg)
    assert code == 2 and needle in err and not out.exists()


def test_t301_sc12_points_params_sin_serves_es_error(tiny, tmp_path):
    cfg = tmp_path / "p.json"
    cfg.write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    code, _, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out, "--points-params", cfg)
    assert code == 2 and "--points-from serves" in err and not out.exists()


@pytest.mark.parametrize(("n", "reason"), [(100, "no_players_no_ball"), (10, "too_short")])
def test_t301_sc12_sin_datos_de_saques_es_codigo_2_y_nada_escrito(tmp_path, n, reason):
    frames = [FrameDetections(frame=i, t=i / FPS, players=[], ball=None) for i in range(n)]
    det, cp = write_scene(tmp_path, frames, name="empty")
    out = tmp_path / "out"
    code, _, err = run_cli(det, "--calib", cp, "--out", out, "--points-from", "serves")
    assert code == 2 and reason in err and not out.exists()


# --------------------------------------------------------------------------- T-305: opción --play-marks (SC7, SC7b)

MARKS_HEADER = "n;inicio;fin;ganador;motivo;golpe;nota"


def _cents(x: float) -> int:
    """`x` en centésimas, fuera de los instantes de fotograma (múltiplos de 4 a 25 fps)."""
    c = round(x * 100)
    return c + 1 if c % 4 == 0 else c


def _clock(c: int) -> str:
    return f"{c // 6000}:{c % 6000 // 100:02d},{c % 100:02d}"


def _marks_file(path: Path, spans: list[tuple[int, int]]) -> Path:
    rows = [f"{n};{_clock(a)};{_clock(b)};cercana;;;secreto" for n, (a, b) in enumerate(spans, start=1)]
    path.write_text("\n".join(["# marcas de prueba", MARKS_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def _scene_marks(serve_scene) -> list[tuple[int, int]]:
    """Una marca corta y el primer punto de la verdad, que acaba después del final de la escena (8–24 s)."""
    a, b = truth_marks(serve_scene.match)[0]
    assert 11.0 < a < 24.0 < b  # el punto cae a medias fuera del vídeo
    return [(901, 1051), (_cents(a), _cents(b))]


@pytest.mark.parametrize("points_from", ["rallies", "serves"])
def test_t305_sc7_marcas_por_la_linea_de_ordenes(serve_scene, tmp_path, points_from):
    spans = _scene_marks(serve_scene)
    marks = _marks_file(tmp_path / "mis_marcas_privadas.csv", spans)
    base = (serve_scene.det, "--calib", serve_scene.calib, "--points-from", points_from, "--out")
    for name in ("a", "b"):
        code, _, err = run_cli(*base, tmp_path / name, "--play-marks", marks)
        assert code == 0, err
        assert "marcas de juego" not in err  # todas tienen algún fotograma dentro
    assert run_cli(*base, tmp_path / "sin")[0] == 0
    files, plain = _files(tmp_path / "a"), _files(tmp_path / "sin")
    assert files == _files(tmp_path / "b")
    report, without = json.loads(files["report.json"]), json.loads(plain["report.json"])
    validate_report(report)
    intervals = [(a / 100, b / 100) for a, b in spans]
    cols = read_detection_columns(serve_scene.det, allow_truncated=False, embeddings=False)
    pp = az.PointsParams() if points_from == "serves" else None
    chain = az.run_chain(cols, CourtCalibration.load(serve_scene.calib), az.default_params(), points_from, pp,
                         intervals)
    assert files["report.json"].decode() == report_json(chain.report)

    truth = truth_play(chain.sm.times, chain.sm.positions, intervals)
    got = {"inside_s": report["play"]["inside_s"], "outside_s": report["play"]["outside_s"],
           "players": {p: report["players"][p]["play"] for p in PLAYER_IDS}}
    assert deviation(got, truth) <= 1e-6
    assert report["play"]["source"] == "marks" and report["play"]["n_points"] == len(spans)
    assert any(t["inside"] > 1 and t["outside"] > 1 for t in truth["players"].values())

    assert report["points"] == without["points"] and without["play"]["source"] == points_from
    if points_from == "serves":  # (c): sin marcas, el juego son los puntos de saques emitidos
        emitted = [(p["point"]["start"], p["point"]["end"]) for p in without["points"]["points"]]
        assert emitted and without["play"]["n_points"] == len(emitted)
        got = {"inside_s": without["play"]["inside_s"], "outside_s": without["play"]["outside_s"],
               "players": {p: without["players"][p]["play"] for p in PLAYER_IDS}}
        assert deviation(got, truth_play(chain.sm.times, chain.sm.positions, emitted)) <= 1e-6
    for section in ("players", "teams"):
        for key in report[section]:
            assert report[section][key]["winners_errors"] == without[section][key]["winners_errors"]

    params, base_params = json.loads(files["analyze_params.json"]), json.loads(plain["analyze_params.json"])
    assert params.pop("play") == {"source": "marks", "sha256": hashlib.sha256(marks.read_bytes()).hexdigest()}
    assert params == base_params and "play" not in base_params
    for name, data in files.items():
        text = data.decode()
        assert "mis_marcas_privadas" not in text and str(tmp_path) not in text and "secreto" not in text, name


def test_t305_sc7_avisa_de_las_marcas_enteras_fuera_sin_tiempos(serve_scene, tmp_path):
    marks = _marks_file(tmp_path / "m.csv", [_scene_marks(serve_scene)[0], (9001, 9501), (9601, 9901)])
    code, _, err = run_cli(serve_scene.det, "--calib", serve_scene.calib, "--out", tmp_path / "out", "--play-marks",
                           marks)
    assert code == 0, err
    warning = next(line for line in err.splitlines() if "marcas de juego" in line)
    assert warning == "AVISO: 2 de 3 marcas de juego no tienen ningún fotograma dentro del vídeo"
    assert load_report(tmp_path / "out")["play"]["n_points"] == 1


@pytest.mark.parametrize(
    ("body", "needle"),
    [
        pytest.param("n;inicio;fin;ganador\n", "cabecera", id="cabecera mala"),
        pytest.param(MARKS_HEADER + "\n1;0:01;0:02;arriba;;;\n", "ganador", id="fila mala"),
        pytest.param(MARKS_HEADER + "\n1;0:77;0:80;cercana;;;\n", "inicio", id="tiempo mal escrito"),
        pytest.param(None, "no se puede leer", id="fichero ausente"),
        pytest.param(MARKS_HEADER + "\n", "ninguna", id="sólo cabecera"),
        pytest.param(MARKS_HEADER + "\n1;7:31;7:39;cercana;;;\n", "ninguna", id="todas fuera del vídeo"),
    ],
)
def test_t305_sc7b_marcas_no_validas_no_escriben_nada(tiny, tmp_path, body, needle):
    marks = tmp_path / "m.csv"
    if body is not None:
        marks.write_text(body, encoding="utf-8")
    out = tmp_path / "out"
    code, stdout, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", out, "--play-marks", marks)
    assert code == 2 and needle in err and not out.exists() and stdout == ""
    message = err.replace(str(tmp_path), "")
    for value in ("arriba", "0:77", "0:80", "7:31", "7:39", "451"):
        assert value not in message


# ------------------------------------------------------------------------------------------------ T-308: --names

NAMES = ("Ana", "Bea", "Carla", "Dani")


@pytest.mark.parametrize(("names", "needle"), [
    (("Ana", "Bea", "Carla"), "--names"),
    (("Ana", "Bea", "Carla", "Ana"), "repetido"),
    (("Ana", "", "Carla", "Dani"), "vacío"),
    (("Ana", "Be|a", "Carla", "Dani"), "'|'"),
    (("Ana", "Bea", "Carla", "Da\udcffni"), "sustituto"),  # byte no UTF-8 en la línea de órdenes
])
def test_t308_sc12_names_no_validos_no_escriben_nada(tmp_path, names, needle):
    out = tmp_path / "out"
    # ni el vídeo ni la calibración existen: los nombres se miran antes de leerlos
    args = (tmp_path / "no.jsonl", "--calib", tmp_path / "no.json", "--out", out, "--names", *names)
    if len(names) != 4:
        with pytest.raises(SystemExit) as e, redirect_stderr(io.StringIO()) as err:
            cli.main(["analyze", *map(str, args)])
        assert e.value.code == 2 and needle in err.getvalue()
    else:
        code, stdout, err = run_cli(*args)
        assert code == 2 and stdout == "", err
        assert err.startswith("error: --names: ") and needle in err, err
    assert not out.exists()


@pytest.mark.parametrize(("names", "cause"), [
    (("Ana", "Bea", "Carla", "Ana"), "nombre 'Ana' repetido (P1 y P4)"),
    (("Ana", "", "Carla", "Dani"), "nombre de P2 vacío o no es texto ('')"),
])
def test_t308_sc12_el_error_de_names_lleva_un_solo_prefijo(tmp_path, names, cause):
    code, _, err = run_cli(tmp_path / "no.jsonl", "--calib", tmp_path / "no.json", "--out", tmp_path / "out",
                           "--names", *names)
    assert code == 2 and err == f"error: --names: {cause}\n"


def test_t308_sc12_names_van_al_informe_y_no_a_los_parametros(tiny, tmp_path):
    plain, named = tmp_path / "plain", tmp_path / "named"
    assert run_cli(tiny.det, "--calib", tiny.calib, "--out", plain)[0] == 0
    code, stdout, err = run_cli(tiny.det, "--calib", tiny.calib, "--out", named, "--names", *NAMES)
    assert code == 0, err
    assert load_report(named)["names"] == dict(zip(PLAYER_IDS, NAMES, strict=True))
    assert load_report(plain)["names"] is None
    md = (named / "report.md").read_text(encoding="utf-8")
    assert all(n in md for n in NAMES)
    assert (named / "analyze_params.json").read_bytes() == (plain / "analyze_params.json").read_bytes()
    assert not any(n in stdout + err for n in NAMES)
    who = dict(zip(PLAYER_IDS, NAMES, strict=True))
    prof = player_profiles([MatchInput("m0", (named / "report.json").read_bytes(), who)])
    assert prof["matches"][0]["report_schema_version"] == "1.3"


def test_t308_sc12_la_ayuda_dice_quien_es_cada_nombre():
    out = io.StringIO()
    with pytest.raises(SystemExit), redirect_stdout(out):
        cli.main(["analyze", "--help"])
    help_text = " ".join(out.getvalue().split())
    assert "--names P1 P2 P3 P4" in help_text
    for part in ("primer fotograma con los cuatro localizados", "dos en cada mitad",
                 "P1 y P2 son los de la mitad cercana", "P3 y P4 los de la lejana", "de izquierda a derecha"):
        assert part in help_text, part
