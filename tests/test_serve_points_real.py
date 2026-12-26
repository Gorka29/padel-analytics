"""T-301 (b, c): cuentas de la medida real y órdenes `fit`, `measure` y `cut`, sólo con datos sintéticos."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from padel.analyze import default_params, run_chain
from padel.bench import serve_points_real as spr
from padel.bench import serves_real as sr
from padel.bench.b03_range import sha256_file
from padel.bench.points_real import InputError
from padel.bench.points_review import wilson
from padel.bench.serve_marks import PointMark
from padel.court import CourtCalibration
from padel.detections_io import DetectionsHeader, read_detection_columns, write_detections
from padel.sim import simulate_rally
from padel.tracking.ball import BallEvent

ROOT = Path(__file__).resolve().parents[1]

RULE = {"recall": 0.85, "precision": 0.85, "start_within_tol": 0.8, "end_abs_median_s": 2.0}


def mark(n, inicio, fin, ganador="cercana"):
    return PointMark(n, inicio, fin, ganador, "", "", "")


def emitted(start, end, loser=None, serves=None):
    return spr.EmittedPoint(start, end, serves or (start,), loser)


def score(marks, points, cut_s=100.0):
    return spr.score_points(marks, points, cut_s=cut_s, tol_s=1.0, fp_margin_s=1.0)


def test_sc13_asignacion_por_mayor_solape():
    truth = [(0.0, 10.0), (10.0, 20.0), (30.0, 40.0)]
    out = spr.assign_points(truth, [(1.0, 5.0), (4.0, 12.0), (18.0, 30.0), (19.0, 21.0)])
    assert out == [1, 1, None]  # 0–10 solapa 4 y 6 s; 10–20 solapa 2, 2 y 1 s: el primero; 30–40 no solapa
    assert spr.assign_points([(0.0, 2.0)], [(1.0, 3.0), (-1.0, 1.0)]) == [0]  # empate: el primero


def test_sc13_cuentas_con_casos_a_mano():
    marks = [mark(1, 50.0, 60.0), mark(2, 110.0, 120.0), mark(3, 130.0, 135.0), mark(4, 138.0, 145.0),
             mark(5, 150.0, 170.0, "lejana"), mark(6, 200.0, 210.0)]
    points = [
        emitted(49.8, 60.0),  # marca de ajuste: ni TP ni FP
        emitted(80.0, 85.0),  # sin marca y antes del corte: no cuenta
        emitted(110.3, 121.0, "far"),  # n = 1, ganador bueno
        emitted(129.8, 145.5, "near", (129.8, 131.0)),  # dos marcas y dos saques
        emitted(150.0, 158.0),  # marca 5 partida: el trozo menor es FP …
        emitted(160.0, 170.2),  # … y el mayor, TP sin ganador
        emitted(210.5, 211.0),  # FP: saque en (100, 211]
        emitted(220.0, 230.0),  # después de T_fin + 1: no cuenta
    ]
    s = score(marks, points)
    assert (s["marks"], s["tp"], s["fp"], s["fn"]) == (5, 3, 2, 2)
    assert s["emitted"] == 5
    assert (s["recall"]["num"], s["recall"]["den"], s["precision"]["num"], s["precision"]["den"]) == (3, 5, 3, 5)
    assert s["recall"]["ci95"] == pytest.approx(list(wilson(3, 5)))
    start, end = s["start_offset"], s["end_offset"]
    assert (start["n"], end["n"]) == (3, 3)
    assert start["median_s"] == pytest.approx(0.3) and start["abs_median_s"] == pytest.approx(0.3)
    assert start["abs_p90_s"] == pytest.approx(np.percentile([0.3, 0.2, 10.0], 90))
    assert end["median_s"] == pytest.approx(0.5) and end["abs_p90_s"] == pytest.approx(np.percentile([1.0, 0.5, 0.2], 90))
    within = {k: (v["num"], v["den"]) for k, v in s["within_tol"].items()}
    assert within == {"start": (2, 5), "end": (3, 5), "both": (1, 5)}
    assert (s["winner"]["unknown"]["num"], s["winner"]["unknown"]["den"]) == (1, 3)
    assert (s["winner"]["correct"]["num"], s["winner"]["correct"]["den"]) == (1, 2)  # con dos marcas, fallado
    assert s["emitted_two_serves"] == 1
    assert spr.verdict(s, RULE, 5) == "no se cumple"
    assert spr.verdict(s, RULE, 30) == "provisional (menos de 30 marcas): la regla no se aplica"


def test_sc13_inicio_con_el_saque_mas_cercano_y_veredicto():
    marks = [mark(1, 10.0, 15.0), mark(2, 20.0, 25.0)]
    good = [emitted(7.0, 16.5, "far", (7.0, 10.4)), emitted(20.0, 25.0, "far")]
    s = score(marks, good, cut_s=0.0)
    assert s["start_offset"]["median_s"] == pytest.approx(0.2)  # 0,4 del segundo saque y 0,0
    assert spr.verdict(s, RULE, 2) == "se cumple"
    for key, value in (("recall", 0.99), ("precision", 0.99), ("start_within_tol", 1.01), ("end_abs_median_s", 0.5)):
        bad = {**RULE, key: value}
        expected = "se cumple" if key in ("recall", "precision") else "no se cumple"
        assert spr.verdict(s, bad, 2) == expected, key


def test_sc13_sin_nada_no_es_medible():
    s = score([], [])
    assert (s["tp"], s["fp"], s["fn"]) == (0, 0, 0)
    assert s["recall"]["value"] is None and s["precision"]["value"] is None and s["precision"]["ci95"] is None
    assert s["start_offset"] == {"n": 0, "median_s": None, "abs_median_s": None, "abs_p90_s": None}
    assert spr.verdict(s, RULE, 0) == "no se cumple"


# ------------------------------------------------------------------------------------ SC14: fit, measure y cut
FPS = 25.0
_P0 = np.array([[7.0, 1.5], [2.5, 7.0], [2.5, 18.0], [7.5, 18.0]])
_SERVE_T = (5.24, 17.24, 29.24, 41.24, 53.24)  # los tres primeros, de ajuste; no coinciden con ningún parámetro
_CUT = 35.0


def _clock(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:05.2f}".replace(".", ",")


def _write_marks(path, starts, length=3.0):
    rows = ["n;inicio;fin;ganador;motivo;golpe;nota"]
    rows += [f"{i + 1};{_clock(s)};{_clock(s + length)};cercana;;;" for i, s in enumerate(starts)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                    "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args], check=True,
                   capture_output=True)


def _pin(cfg_path, root, name):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["inputs"][name]["sha256"] = sha256_file(root / cfg["inputs"][name]["path"])
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _real_setup(root):
    """Cinco saques sintéticos en la caché, marcas, informe, «vídeo» y la configuración en un repo git."""
    t = np.arange(round(64 * FPS)) / FPS
    feet = np.repeat(_P0[None], len(t), axis=0)
    for t_hit in _SERVE_T:
        go = np.clip(t - t_hit - 0.2, 0.0, 1.5) * 3.0 * (t < t_hit + 3.0)
        feet[:, :, 1] += go[:, None] * np.where(_P0[:, 1] < 10, 1.0, -1.0)
    events = [BallEvent(frame_idx=0, t=s + 0.1, kind="hit", uv=(np.nan, np.nan), court_xy=(7.0, 1.5))
              for s in _SERVE_T]
    (root / "runs/T-294").mkdir(parents=True)
    sr.save_inputs(root / "runs/T-300/inputs.npz", sr.Inputs(t, np.arange(len(t)), feet, events,
                                                            np.ones(len(t), bool)))
    for name in ("detections.jsonl", "calib.json", "video.mp4", "report.json"):
        (root / "runs/T-294" / name).write_text(name, encoding="utf-8")
    _write_marks(root / "runs/marks.csv", _SERVE_T)
    serves = json.loads((ROOT / "benchmarks/serves/t300.json").read_text(encoding="utf-8"))
    serves["profile"]["serve_params"].update(break_delay_s=0.2, calm_speed_ms=5.0, second_max_gap_s=6.0)
    (root / "serves.json").write_text(json.dumps(serves), encoding="utf-8")
    cfg = json.loads((ROOT / "benchmarks/serves/t301.json").read_text(encoding="utf-8"))
    files = {"cache": "runs/T-300/inputs.npz", "marks": "runs/marks.csv", "report": "runs/T-294/report.json",
             "detections": "runs/T-294/detections.jsonl", "calib": "runs/T-294/calib.json",
             "video": "runs/T-294/video.mp4", "serves_config": "serves.json"}
    cfg.update(cut_s=_CUT, min_marks_rule=2, profile=None,
               inputs={k: {"path": v, "sha256": sha256_file(root / v)} for k, v in files.items()},
               clips={"before_s": 2.0, "after_s": 2.0, "min_free_gb": 0.0})
    cfg["inputs"]["video"].update(frames=1600, fps=25)
    path = root / "t301.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (root / ".gitignore").write_text("runs/\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "t301.json", "serves.json", ".gitignore")
    _git(root, "commit", "-q", "-m", "x")
    return path


def test_sc14_fit_measure_y_cut(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(spr, "_sides", lambda cfg, root: [(0.0, "T1")])
    monkeypatch.setattr(spr, "report_points", lambda raw: [
        {"start": s + 0.3, "end": s + 3.3, "loser_half": None} for s in _SERVE_T])
    cfg = _real_setup(tmp_path)
    original = cfg.read_text(encoding="utf-8")
    measure_path = tmp_path / "runs/T-301/measure.json"
    aggregate = tmp_path / "benchmarks/serves/t301_measure.json"

    def refused(order, match):
        with pytest.raises(spr.RealError, match=match):
            order(cfg, tmp_path)

    refused(spr.measure, "perfil")
    refused(spr.cut, "después de medir")
    fitted = spr.fit(cfg, tmp_path)
    assert fitted["marks_fit"] == 3 and fitted["fit"]["evaluations"] == 3  # 2 a la siguiente y 1 a la de dos después
    assert len(fitted["grid"]) == 25 and fitted["params"] == json.loads(cfg.read_text())["profile"]["params"]

    # otras marcas después del corte: mismo perfil y mismas cifras
    cfg.write_text(original, encoding="utf-8")
    _write_marks(tmp_path / "runs/marks.csv", [*_SERVE_T[:3], 44.0, 58.0])
    _pin(cfg, tmp_path, "marks")
    again = spr.fit(cfg, tmp_path)
    assert again == fitted
    _write_marks(tmp_path / "runs/marks.csv", _SERVE_T)
    cfg.write_text(original, encoding="utf-8")
    spr.fit(cfg, tmp_path)

    refused(spr.measure, "sin commit")
    _git(tmp_path, "add", "t301.json")
    _git(tmp_path, "commit", "-q", "-m", "perfil")
    calib = tmp_path / "runs/T-294/calib.json"
    calib.write_text("otro", encoding="utf-8")
    refused(spr.measure, "calib")
    calib.write_text("calib.json", encoding="utf-8")
    assert not measure_path.exists() and not aggregate.exists() and not (tmp_path / "runs/T-301").exists()

    out = spr.measure(cfg, tmp_path)
    assert json.loads(measure_path.read_text(encoding="utf-8")) == out
    assert aggregate.read_bytes() == measure_path.read_bytes()
    assert set(out["rows"]) == {"i", "ii", "iii", "iv"} and out["marks_total"] == 5
    for key in ("i", "ii", "iii"):
        row = out["rows"][key]
        assert (row["marks"], row["tp"], row["fp"], row["fn"]) == (2, 2, 0, 0), key
        assert "jugadores de las etiquetas, no del detector" in row["label"] and "provisional" in row["label"]
    assert out["rows"]["iii"]["start_offset"]["median_s"] == pytest.approx(0.3)
    assert out["rows"]["iv"]["marks"] == 2 and out["rows"]["iv"]["end_offset"]["n"] == 2
    # (i) fecha el saque con el golpe (marca + 0,1 s) y (ii) con el arranque de los jugadores: no son intercambiables
    assert out["rows"]["i"]["start_offset"]["median_s"] == pytest.approx(0.1)
    assert out["rows"]["ii"]["start_offset"]["median_s"] == pytest.approx(0.08)  # dos fotogramas tras la marca
    assert "verdict" in out["rows"]["i"] and "verdict" not in out["rows"]["ii"]
    text = measure_path.read_text(encoding="utf-8") + capsys.readouterr().out + json.dumps([fitted, out])
    for s in _SERVE_T:
        assert _clock(s) not in text and f": {s}," not in text and f"[{s}" not in text
    before = measure_path.read_bytes()
    refused(spr.measure, "ya existe")
    refused(spr.fit, "después de medir")
    assert measure_path.read_bytes() == before

    # cortes: ffmpeg no interviene (lo prueban los tests de `clips`)
    plans = []

    def fake_cut(plan, out_dir, **_):
        plans.append(plan)
        Path(out_dir).mkdir(parents=True)
        for c in plan["clips"]:
            (Path(out_dir) / c["file"]).write_bytes(c["file"].encode())

    monkeypatch.setattr(spr, "check_pts", lambda *a: None)
    monkeypatch.setattr(spr, "video_facts", lambda *a, **k: (Fraction(25), 1600, Fraction(25), []))
    monkeypatch.setattr(spr, "cut_clips", lambda *a, **k: (_ for _ in ()).throw(spr.ClipError("clip 1: x")))
    refused(spr.cut, "no se pudo cortar")
    assert sorted(p.name for p in (tmp_path / "runs/T-301").iterdir()) == ["measure.json", spr.POINTS_FILE]
    monkeypatch.setattr(spr, "cut_clips", fake_cut)

    # las negativas de D7, cada una sin cortar nada
    fitted_cfg = cfg.read_text(encoding="utf-8")

    def refused_cut(match):
        refused(spr.cut, match)
        assert sorted(p.name for p in (tmp_path / "runs/T-301").iterdir()) == ["measure.json", spr.POINTS_FILE]
        cfg.write_text(fitted_cfg, encoding="utf-8")

    def edit_cfg(change):
        doc = json.loads(fitted_cfg)
        change(doc)
        cfg.write_text(json.dumps(doc), encoding="utf-8")

    edit_cfg(lambda d: d["profile"]["params"].update(stop_s=d["profile"]["params"]["stop_s"] + 0.5))
    refused_cut("perfil medido")
    for path, match in ((tmp_path / "runs/T-301" / spr.POINTS_FILE, "SHA-256 de los puntos"),
                        (tmp_path / "runs/T-294/video.mp4", "SHA-256 de video")):
        kept = path.read_bytes()
        path.write_bytes(kept + b" ")
        refused_cut(match)
        path.write_bytes(kept)
    edit_cfg(lambda d: d["clips"].update(min_free_gb=1e9))
    refused_cut("GB libres")
    for facts in ((Fraction(25), 1599), (Fraction(30), 1600)):
        with monkeypatch.context() as m:
            m.setattr(spr, "video_facts", lambda *a, facts=facts, **k: (*facts, facts[0], []))
            refused_cut("se esperaban")
    assert not plans

    done = spr.cut(cfg, tmp_path)
    work = tmp_path / "runs/T-301"
    assert done["clips"] == out["emitted_total"] == len(plans[0]["clips"]) == len(list((work / "clips").iterdir()))
    assert len((work / "clips.sha256").read_text().splitlines()) == done["clips"]
    assert done["points_sha256"] == out["sha256"]["measured_points"]
    assert plans[0]["margins"] == {"before_s": 2.0, "after_s": 2.0}
    refused(spr.cut, "ya existe")


def test_sc14_fila_iv_ganador_por_mitades():
    """La mitad ganadora es la contraria de `loser_half`: 2 de 3 con ganador (invertirlas daría 1 de 3)."""
    cases = [("cercana", "far"), ("lejana", "near"), ("cercana", "near"), ("lejana", None)]
    marks = [mark(i + 1, 10.0 * i + 10.0, 10.0 * i + 15.0, winner) for i, (winner, _) in enumerate(cases)]
    points = [SimpleNamespace(point=SimpleNamespace(end=m.fin + 0.5, loser_half=loser))
              for m, (_, loser) in zip(marks, cases)]
    row = spr._mark_row(marks, points, cut_s=0.0, tol_s=1.0)
    assert (row["marks"], row["end_offset"]["median_s"]) == (4, pytest.approx(0.5))
    assert (row["winner"]["correct"]["num"], row["winner"]["correct"]["den"]) == (2, 3)
    assert (row["winner"]["unknown"]["num"], row["winner"]["unknown"]["den"]) == (1, 4)


def _script():
    spec = importlib.util.spec_from_file_location("serve_points_real_script",
                                                  ROOT / "scripts/experiments/serve_points_real.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sc14_el_script_da_codigo_2_y_no_traceback(tmp_path, monkeypatch, capsys):
    cfg = _real_setup(tmp_path)
    (tmp_path / "runs/marks.csv").write_text("no;son;marcas\n", encoding="utf-8")
    _pin(cfg, tmp_path, "marks")
    before = cfg.read_text(encoding="utf-8")
    args = ["--config", str(cfg), "--root", str(tmp_path)]
    script = _script()
    assert script.main(["fit", *args]) == 2
    assert capsys.readouterr().err.startswith("error: marcas:") and cfg.read_text(encoding="utf-8") == before

    def bad_report(*_):
        raise InputError("report.json no tiene ningún punto")

    monkeypatch.setattr(spr, "measure", bad_report)
    assert script.main(["measure", *args]) == 2
    assert "error: report.json no tiene ningún punto" in capsys.readouterr().err


def test_sc14_las_mitades_son_las_de_padel_analyze(tmp_path):
    r = simulate_rally(3, FPS, keypoints=True)
    write_detections(tmp_path / "d.jsonl", DetectionsHeader(fps=FPS, image_size=(r.cam.width, r.cam.height)), r.frames)
    calib = CourtCalibration.from_points(r.cam.reference_image_points(), image_size=(r.cam.width, r.cam.height))
    calib.save(tmp_path / "c.json")
    cfg = {"inputs": {name: {"path": f, "sha256": sha256_file(tmp_path / f)}
                      for name, f in (("detections", "d.jsonl"), ("calib", "c.json"))}}
    chain = run_chain(read_detection_columns(tmp_path / "d.jsonl", embeddings=False), calib, default_params())
    assert chain.sides and spr._sides(cfg, tmp_path) == chain.sides


def test_sc14_la_configuracion_es_la_del_diseno():
    cfg = spr.load_config(ROOT / "benchmarks/serves/t301.json")
    assert cfg["grid"] == {"stop_speed_ms": [0.8, 1.2, 1.6, 2.0, 3.0], "stop_s": [1.5, 2.0, 3.0, 4.0, 99.0]}
    assert (cfg["cut_s"], cfg["tol_s"], cfg["min_marks_rule"], cfg["rule"]) == (640.0, 1.0, 30, RULE)
    assert cfg["inputs"]["serves_config"]["sha256"] == sha256_file(ROOT / "benchmarks/serves/t300.json")


def test_sc13_las_identidades_en_200_casos_al_azar():
    rng = np.random.default_rng(301)
    for _ in range(200):
        edges = np.sort(rng.uniform(0.0, 200.0, 2 * int(rng.integers(0, 12))))
        marks = [mark(i, a, b) for i, (a, b) in enumerate(zip(edges[::2], edges[1::2]))]
        points = [emitted(a, a + float(rng.uniform(0.0, 30.0)))
                  for a in np.sort(rng.uniform(0.0, 210.0, int(rng.integers(0, 12))))]
        s = score(marks, points)
        counted = [m for m in marks if m.inicio > 100.0]
        assign = spr.assign_points([(m.inicio, m.fin) for m in marks], [(p.start, p.end) for p in points])
        hit = {j for m, j in zip(marks, assign) if j is not None and m.inicio > 100.0}
        last = max((m.fin for m in marks), default=100.0) + 1.0
        false = [j for j, p in enumerate(points) if j not in assign and 100.0 < p.start <= last]
        assert s["marks"] == len(counted) == s["tp"] + s["fn"]
        assert s["tp"] == len(hit) and s["fp"] == len(false) and s["emitted"] == len(hit) + len(false)
