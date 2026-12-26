"""T-303 D6: la medida real de las reglas de quietud, probada sólo con datos sintéticos (raíz de datos ≠ código)."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import points_calib_scene as cs
import points_fixtures as fx
import pytest
from test_points_real import calib_work
from test_serves_real import _P0, _SERVE_T, FPS, _clock, _git, _write_marks
from video_fixtures import require_ffmpeg

from padel.analytics.serves import ServeParams
from padel.analyze import points_params_from_json
from padel.bench import points_real
from padel.bench import serves_real as sr
from padel.bench import serves_still as ss
from padel.bench import serves_study as st
from padel.bench.b03_range import sha256_file
from padel.court import CourtCalibration
from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import simulate_rally
from padel.tracking.ball import BallEvent

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/serves"
CONFIG = json.loads((BENCH / "t303_config.json").read_text(encoding="utf-8"))
_SPEC = importlib.util.spec_from_file_location("serves_still_cli", ROOT / "scripts/experiments/serves_still.py")
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)
_DRIFT_SERVE = 24.0  # este saque del tramo de medir sólo sale con la regla del sacador


def test_la_configuracion_fija_los_valores_el_perfil_y_la_regla_del_diseno():
    assert (CONFIG["server_still_scale"], CONFIG["receiver_still_scale"]) == (1.25, 1.1)
    assert CONFIG["t300"]["sha256"] == "02ace212c82576bc4cf3bfcda49e892b493fff15240f43994579f340a2bdd6e5"
    assert sha256_file(BENCH / CONFIG["t300"]["path"]) == CONFIG["t300"]["sha256"]
    assert CONFIG["rule"] == {"recall_gain": 0.05, "precision_drop": 0.02, "min_marks": 30}
    assert CONFIG["marks"] == "runs/marcas_FinalF_1/revision_usuario/puntos_reales.csv"
    assert (BENCH / CONFIG["reference"]).is_file() and (BENCH / CONFIG["points"]).is_file()


# ------------------------------------------------------------------------------------------------------ escenas
def _feet() -> tuple[np.ndarray, np.ndarray]:
    """Cuatro saques (dos antes del corte); antes del de 24 s el sacador va derivando a 0,48 m/s."""
    t = np.arange(round(42 * FPS)) / FPS
    feet = np.repeat(_P0[None], len(t), axis=0)
    for t_hit in _SERVE_T:
        go = np.clip(t - t_hit - 0.2, 0.0, 1.5) * 3.0 * (t < t_hit + 3.0)
        feet[:, :, 1] += go[:, None] * np.where(_P0[:, 1] < 10, 1.0, -1.0)
    feet[:, 0, 0] += 0.48 * np.clip(t - (_DRIFT_SERVE - 2.8), 0.0, 3.0) * (t < _DRIFT_SERVE + 3.0)
    return t, feet


def _reference(t300: dict, root: Path) -> dict:
    """El «antes» que daría T-302 sobre estos datos: la referencia que `measure-m` tiene que reproducir."""
    data, (marks, _) = sr.load_inputs(root / t300["cache"]), sr._marks(t300, root)
    params = sr.profile_params(t300)
    rows = {}
    for name, (tramo, ball) in st.ROWS.items():
        score = sr._score(t300, marks, sr.emissions_of(sr._detect(data, params, ball)), tramo)
        cases = st.classify(data, params, marks, ball, t300["cut_s"], t300["tol_s"], t300["fp_margin_s"], tramo)
        rows[name] = {"tramo": tramo, "label": "x", **{k: score[k] for k in st._REPRODUCED}, **st.summarize(cases)}
    return {"rows": rows}


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _commit(code: Path) -> None:
    _git(code, "add", ".")
    _git(code, "commit", "-q", "--allow-empty", "-m", "x")


@pytest.fixture
def setup(tmp_path):
    """Datos en `data/` (FinalM_1 y FinalF_1 sintéticos) y la configuración en otro repo, `code/`."""
    root, code = tmp_path / "data", tmp_path / "code"
    bench = code / "benchmarks/serves"
    t, feet = _feet()
    events = [BallEvent(frame_idx=0, t=s + 0.1, kind="hit", uv=(np.nan, np.nan), court_xy=(7.0, 1.5))
              for s in _SERVE_T]
    for name in ("detections.jsonl", "calib.json", "report.json"):
        (root / "runs/T-294").mkdir(parents=True, exist_ok=True)
        (root / "runs/T-294" / name).write_text(name, encoding="utf-8")
    for name in ("detections.jsonl", "calib.json"):
        (root / "runs/T-303").mkdir(parents=True, exist_ok=True)
        (root / "runs/T-303" / name).write_text(name, encoding="utf-8")
    sr.save_inputs(root / "runs/T-300/inputs.npz",
                   sr.Inputs(t, np.arange(len(t)), feet, events, np.ones(len(t), bool)))
    sr.save_inputs(root / "runs/T-303/inputs.npz", sr.Inputs(t, np.arange(len(t)), feet, None, None))
    _write_marks(root / "runs/marks.csv", _SERVE_T)
    _write_marks(root / CONFIG["marks"], _SERVE_T)

    t300 = json.loads((BENCH / "t300.json").read_text(encoding="utf-8"))
    files = {k: f"runs/T-294/{v}" for k, v in (("detections", "detections.jsonl"), ("calib", "calib.json"),
                                              ("report", "report.json"))}
    t300.update(cut_s=18.0, min_marks_rule=2,
                inputs={**{k: {"path": v, "sha256": sha256_file(root / v)} for k, v in files.items()},
                        "marks": {"path": "runs/marks.csv"}},
                profile={"serve_params": json.loads(json.dumps(asdict(ServeParams()))),
                         "marks_sha256": sha256_file(root / "runs/marks.csv"),
                         "cache_sha256": sha256_file(root / "runs/T-300/inputs.npz")})
    _write_json(bench / "t300.json", t300)
    _write_json(bench / "t302_study.json", _reference(t300, root))
    cfg = {**CONFIG, "rule": {**CONFIG["rule"], "min_marks": 3},
           "t300": {"path": "t300.json", "sha256": sha256_file(bench / "t300.json")},
           "sha256": {k: sha256_file(root / "runs/T-303" / v) for k, v in
                      (("detections", "detections.jsonl"), ("calib", "calib.json"), ("cache", "inputs.npz"))}}
    _write_json(bench / "t303_config.json", cfg)
    _git(code, "init", "-q")
    _commit(code)
    return bench / "t303_config.json", root, code


# ----------------------------------------------------------------------------------- SC16: negativas de las medidas
def test_sc16_measure_m_se_niega_y_no_escribe(setup, monkeypatch):
    config, root, code = setup
    out = root / "runs/T-303"

    def refused(match, started=False):
        with pytest.raises(sr.RealError, match=match):
            ss.measure_m(config, root, code)
        assert not (out / "measure_m.json").exists() and not (config.parent / "t303_measure_m.json").exists()
        assert (out / "measure_m.started").exists() is started

    (code / "suelto.py").write_text("", encoding="utf-8")
    refused("sin commit")
    (code / "suelto.py").unlink()
    for path, name in (("runs/T-294/calib.json", "calib"), ("runs/marks.csv", "marks"),
                       ("runs/T-294/detections.jsonl", "detections"), ("runs/T-294/report.json", "report"),
                       ("runs/T-300/inputs.npz", "caché")):
        original = (root / path).read_bytes()
        (root / path).write_bytes(original + b"\n")
        refused(name)
        (root / path).write_bytes(original)
    t300 = config.parent / "t300.json"
    original = t300.read_text(encoding="utf-8")
    t300.write_text(original + "\n", encoding="utf-8")
    _commit(code)
    refused("t300.json")
    t300.write_text(original, encoding="utf-8")
    _commit(code)

    reference = config.parent / "t302_study.json"
    bad = json.loads(reference.read_text(encoding="utf-8"))
    bad["rows"]["ii_ajuste"]["fp_rule"]["3"]["num"] += 1
    _write_json(reference, bad)
    _commit(code)
    scales = []
    original_classify = st.classify
    monkeypatch.setattr(st, "classify",
                        lambda data, params, *a, **k: scales.append(params.server_still_scale)
                        or original_classify(data, params, *a, **k))
    refused("no se reproduce", started=True)
    assert set(scales) == {1.0}  # el «después» no se calcula
    refused("ya existe", started=True)  # una ejecución cortada tampoco se repite sola


def test_sc16_measure_f_se_niega_y_no_escribe(setup, monkeypatch):
    config, root, code = setup
    out = root / "runs/T-303"

    def refused(match):
        with pytest.raises(sr.RealError, match=match):
            ss.measure_f(config, root, code)
        assert not (out / "measure_f.json").exists() and not (out / "measure_f.started").exists()
        assert not (config.parent / "t303_measure_f.json").exists()

    refused("t303_measure_m.json")  # aún no hay medida de FinalM_1
    ss.measure_m(config, root, code)
    refused("sin commit")
    _commit(code)
    for path, name in (("runs/T-303/detections.jsonl", "detections"), ("runs/T-303/calib.json", "calib"),
                       ("runs/T-303/inputs.npz", "cache")):
        original = (root / path).read_bytes()
        (root / path).write_bytes(original + b"\n")
        refused(name)
        (root / path).write_bytes(original)
    real_sha = ss._code_sha()
    monkeypatch.setattr(ss, "_code_sha", lambda: {**real_sha, "serves.py": "0" * 64})
    refused("han cambiado")
    monkeypatch.setattr(ss, "_code_sha", lambda: real_sha)
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace('"server_still_scale": 1.25', '"server_still_scale": 1.5'), encoding="utf-8")
    _commit(code)
    refused("han cambiado")
    config.write_text(text, encoding="utf-8")
    _commit(code)
    marks = root / CONFIG["marks"]
    original = marks.read_bytes()
    marks.unlink()
    refused("marks")
    marks.write_bytes(original)
    (out / "measure_f.started").write_text("", encoding="utf-8")
    with pytest.raises(sr.RealError, match="ya existe"):
        ss.measure_f(config, root, code)
    assert not (out / "measure_f.json").exists()


# ----------------------------------------------------------------------- SC20: medida completa y sólo agregados
_M_TOP = {"schema", "commit", "label", "values", "code_sha256", "sha256", "rows"}
_F_TOP = _M_TOP | {"marks_total", "emissions_outside", "decision", "t300_rule"}
_ROW = {"tramo", "label", "before", "after", "changes"}
_CHANGES = {"recovered", "lost", "fp_new", "fp_gone"}
_SUMMARY = {"fn", "fp", "fn_causes", "fn_details", "fn_thresholds", "fn_sin_margen", "fn_attrs", "fp_rule_context",
            "fp_rule", "fp_context", "fp_role", "fp_margins", "fp_attrs", "fp_two_serves", "unexplained"}
_SCORE = {"marks", "emissions", "tp", "fp", "fn", "recall", "precision", "f1", "offset_median_s",
          "abs_offset_median_s", "abs_offset_p90_s", "within_tol", "tp_within_info", "emissions_two_serves",
          "matched_by_first", "matched_by_second"}


def _check_aggregate(text: str, stdout: str) -> None:
    for s in _SERVE_T:
        for out in (stdout, text):
            assert _clock(s) not in out and f": {s}," not in out and f"[{s}" not in out
    for key in ('"t":', '"inicio":', '"mark":', '"fin":'):
        assert key not in stdout and key not in text


def test_sc20_las_dos_medidas_solo_escriben_agregados(setup, capsys):
    config, root, code = setup

    def run(command):
        assert cli.main([command, "--root", str(root), "--config", str(config)], code_root=code) == 0
        return capsys.readouterr().out

    stdout = run("measure-m")
    text = (config.parent / "t303_measure_m.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    assert json.loads(stdout) == doc == json.loads((root / "runs/T-303/measure_m.json").read_text(encoding="utf-8"))
    assert set(doc) == _M_TOP and set(doc["rows"]) == set(st.ROWS) and doc["label"].startswith("no ciega")
    for name, row in doc["rows"].items():
        assert set(row) == _ROW and set(row["changes"]) == _CHANGES, name
        for when in ("before", "after"):
            assert set(row[when]) == {"score", "summary"}
            assert set(row[when]["score"]) == _SCORE and set(row[when]["summary"]) == _SUMMARY
        assert "jugadores de las etiquetas, no del detector" in row["label"]
    # el saque de 24 s, con el sacador derivando, se recupera en la fila sólo jugadores del tramo de medir
    ii = doc["rows"]["ii_medir"]
    assert (ii["before"]["score"]["fn"], ii["after"]["score"]["fn"], ii["changes"]["recovered"]) == (1, 0, 1)
    assert (root / "runs/T-303/cases_m.json").is_file() and doc["values"] == ss._values(CONFIG)
    assert set(doc["code_sha256"]) == {"serves.py", "serves_real.py", "serves_study.py", "serves_still.py"}
    _check_aggregate(text, stdout)
    assert cli.main(["measure-m", "--root", str(root), "--config", str(config)], code_root=code) == 1
    _commit(code)
    capsys.readouterr()

    stdout = run("measure-f")
    text = (config.parent / "t303_measure_f.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    assert json.loads(stdout) == doc and set(doc) == _F_TOP and set(doc["rows"]) == {"ii"}
    row = doc["rows"]["ii"]
    assert set(row) == _ROW and row["label"] == "jugadores de las etiquetas, no del detector; sin pelota"
    # los saques de 4 y 12 s son un punto (primero fallado y segundo): una emisión para dos marcas, antes y después
    assert (row["before"]["score"]["tp"], row["after"]["score"]["tp"], doc["marks_total"]) == (2, 3, 4)
    assert row["changes"]["recovered"] == 1 and doc["decision"]["result"] == "sí"
    assert doc["sha256"]["marks"] == sha256_file(root / CONFIG["marks"])
    assert doc["emissions_outside"] == {"before": 0, "after": 0} and doc["t300_rule"] == "no usable"
    _check_aggregate(text, stdout)


# ------------------------------------------------------------------------------------------- SC17: los recuentos
def test_sc17_recuperados_perdidos_y_fp_nuevos_y_desaparecidos():
    def fp(t, context):
        return {"t": t, "context": context}

    before = ({"tp": 3, "fp": 2}, {"fn": [{"mark": 1}, {"mark": 2}], "fp": [fp(10.0, 1), fp(50.0, 4)]})
    # se recupera la marca 1, se pierde la 3; el FP de 10 s se mueve 0,9 s (es el mismo) y el de 50 s cambia por otro
    after = ({"tp": 3, "fp": 2}, {"fn": [{"mark": 2}, {"mark": 3}], "fp": [fp(10.9, 1), fp(51.1, 2)]})
    out = ss._changes(before, after, 1.0)
    assert (out["recovered"], out["lost"], out["fp_new"]["total"], out["fp_gone"]["total"]) == (1, 1, 1, 1)
    assert out["fp_new"]["context"] == {"1": 0, "2": 1, "3": 0, "4": 0}
    assert out["fp_gone"]["context"] == {"1": 0, "2": 0, "3": 0, "4": 1}
    # el más cercano primero: dos FP del antes junto a uno del después sólo lo gastan una vez
    near = ({"tp": 0, "fp": 2}, {"fn": [], "fp": [fp(10.0, 1), fp(10.8, 2)]})
    one = ({"tp": 0, "fp": 1}, {"fn": [], "fp": [fp(10.7, 2)]})
    assert ss._changes(near, one, 1.0)["fp_gone"]["context"]["1"] == 1
    for bad in (({"tp": 4, "fp": 2}, after[1]), ({"tp": 3, "fp": 3}, after[1])):
        with pytest.raises(sr.RealError, match="cuadran"):
            ss._changes(before, bad, 1.0)


# ------------------------------------------------------------------------------------------ SC18: la decisión
def _score(tp: int, fn: int, fp: int) -> dict:
    return {"tp": tp, "fn": fn, "fp": fp, "marks": tp + fn, "emissions": tp + fp}


@pytest.mark.parametrize(("before", "after", "result"), [
    (_score(50, 50, 0), _score(55, 45, 0), "sí"),  # 5 puntos justos de recall
    (_score(500, 500, 0), _score(549, 451, 0), "no"),  # 4,9
    (_score(50, 50, 0), _score(77, 23, 2), "no"),  # precisión 100 % → 97,5 %
    (_score(20, 9, 0), _score(29, 0, 0), "provisional"),  # 29 marcas
    (_score(0, 40, 0), _score(30, 10, 0), "no"),  # sin emisiones antes
])
def test_sc18_la_regla_con_fracciones_exactas(before, after, result):
    rule = {"recall_gain": 0.05, "precision_drop": 0.02, "min_marks": 30}
    assert ss._decide(before, after, rule)["result"] == result


def test_sc18_el_borde_de_precision_entra():
    rule = {"recall_gain": 0.05, "precision_drop": 0.02, "min_marks": 30}
    before = _score(40, 60, 10)  # precisión 80 %, recall 40 %
    assert ss._decide(before, _score(78, 22, 22), rule)["result"] == "sí"  # 78 % justo
    assert ss._decide(before, _score(77, 23, 22), rule)["result"] == "no"  # 77,8 %


# ----------------------------------------------------------------------------------------------- SC19: profile
@pytest.mark.parametrize("result", ["sí", "no", "provisional"])
def test_sc19_profile_solo_versiona_el_perfil_si_la_decision_es_si(setup, result):
    config, _, code = setup
    target = config.parent / "t303.json"
    with pytest.raises(sr.RealError, match="t303_measure_f.json"):
        ss.profile(config, code)
    cfg = json.loads(config.read_text(encoding="utf-8"))
    _write_json(config.parent / "t303_measure_f.json",
                {"schema": ss.RESULT_SCHEMA, "values": ss._values(cfg), "decision": {"result": result}})
    with pytest.raises(sr.RealError, match="sin commit"):
        ss.profile(config, code)
    _commit(code)
    if result != "sí":
        with pytest.raises(sr.RealError, match="no se crea"):
            ss.profile(config, code)
        assert not target.exists()
        return
    ss.profile(config, code)
    t300 = json.loads((config.parent / "t300.json").read_text(encoding="utf-8"))
    params = points_params_from_json(json.loads(target.read_text(encoding="utf-8"))).serves
    assert params == replace(sr.profile_params(t300), server_still_scale=1.25, receiver_still_scale=1.1)


# ------------------------------------------------------------------------------- órdenes que leen el vídeo y la pose
def _code(tmp_path: Path, points: dict) -> tuple[Path, Path]:
    code = tmp_path / "code"
    bench = code / "benchmarks"
    (bench / "serves").mkdir(parents=True)
    _write_json(bench / "points/t303.json", points)
    shutil.copy(BENCH / "t300.json", bench / "serves/t300.json")
    _write_json(bench / "serves/t303_config.json", CONFIG)
    _git(code, "init", "-q")
    _commit(code)
    return bench / "serves/t303_config.json", code


def _points_config(**extra) -> dict:
    doc = json.loads((ROOT / "benchmarks/points/t303.json").read_text(encoding="utf-8"))
    return {**doc, **extra}


def test_orden_detections_resuelve_las_rutas_en_la_raiz_de_datos(tmp_path, monkeypatch, capsys):
    require_ffmpeg()
    fx.stub_alignment(monkeypatch)
    scene = fx.scene(tmp_path)
    root = scene.work
    shutil.copy(tmp_path / "pose.json", root / "pose.json")
    points = _points_config(video=scene.config["video"], pose={"path": "pose.json", "sha256": scene.config["pose"]
                                                               ["sha256"]}, expected={"records": 60, "players": 236})
    config, code = _code(tmp_path, points)
    args = ["detections", "--root", str(root), "--config", str(config)]
    video = (root / "v.mp4").read_bytes()
    (root / "v.mp4").write_bytes(video + b"0")
    assert cli.main(args, code_root=code) == 2 and not (root / "runs/T-303/detections.jsonl").exists()
    (root / "v.mp4").write_bytes(video)
    capsys.readouterr()
    assert cli.main(args, code_root=code) == 0
    out = capsys.readouterr().out
    assert "registros: 60; jugadores: 236" in out and (root / "runs/T-303/detections.jsonl").is_file()
    assert sha256_file(root / "runs/T-303/detections.jsonl") in out


def test_orden_calib_escribe_en_runs_y_rechazada_es_codigo_3(tmp_path, monkeypatch, capsys):
    cfg, _, _ = calib_work(tmp_path, monkeypatch, cs.images(), cs.displaced(cs.true_calibration()))
    points = _points_config(calib={**cfg["calib"]}, video={**cfg["video"], "file": "work/v.mp4"},
                            homography={"path": "hom.json", "sha256": cfg["homography"]["sha256"]},
                            pose={"path": "pose.json", "sha256": cfg["pose"]["sha256"]})
    config, code = _code(tmp_path, points)
    args = ["calib", "--root", str(tmp_path), "--config", str(config)]
    assert cli.main(args, code_root=code) == 0
    out = capsys.readouterr().out
    assert "pt100_aligned" in out and sha256_file(tmp_path / "runs/T-303/calib.json") in out
    monkeypatch.setattr(points_real, "read_gray_frames",
                        lambda video, indices: cs.images(("service_near", "center")))
    assert cli.main(args, code_root=code) == 3 and not (tmp_path / "runs/T-303/calib.json").exists()


def test_orden_prepare_deja_los_pies_sin_pelota_y_fija_los_sha(tmp_path, capsys):
    r = simulate_rally(3, 25.0, keypoints=True)
    points = _points_config(video={"file": "v.mp4", "sha256": "a" * 64, "frames": len(r.t), "fps": 25,
                                   "image_size": [r.cam.width, r.cam.height]},
                            expected={"records": len(r.t), "players": 4 * len(r.t)})
    config, code = _code(tmp_path, points)
    root = tmp_path / "data"
    work = root / "runs/T-303"
    work.mkdir(parents=True)
    pc = points_real.load_config(config.parent / CONFIG["points"])
    frames = [replace(f, ball=None) for f in r.frames]
    header = DetectionsHeader(fps=25.0, image_size=(r.cam.width, r.cam.height), meta=points_real.expected_meta(pc))
    write_detections(work / "detections.jsonl", header, frames)
    CourtCalibration.from_points(r.cam.reference_image_points(),
                                 image_size=(r.cam.width, r.cam.height)).save(work / "calib.json")
    doc = json.loads((work / "calib.json").read_text(encoding="utf-8"))
    _write_json(work / "calib.json", {**doc, "source": "pt100"})
    _write_json(work / "calib_report.json", {"decision": "pt100"})
    args = ["prepare", "--root", str(root), "--config", str(config)]
    assert cli.main(args, code_root=code) == 0
    data = sr.load_inputs(work / "inputs.npz")
    assert data.events is None and data.ball_seen is None and data.feet.shape == (len(r.t), 4, 2)
    saved = json.loads(config.read_text(encoding="utf-8"))
    assert saved["sha256"] == {k: sha256_file(work / v) for k, v in
                               (("detections", "detections.jsonl"), ("calib", "calib.json"), ("cache", "inputs.npz"))}
    assert {k: v for k, v in saved.items() if k != "sha256"} == {k: v for k, v in CONFIG.items() if k != "sha256"}
    out = capsys.readouterr().out
    assert all(digest in out for digest in saved["sha256"].values())
    assert not re.search(r"\d:\d\d", out)
    _commit(code)
    (work / "measure_f.started").write_text("", encoding="utf-8")
    assert cli.main(args, code_root=code) == 1
