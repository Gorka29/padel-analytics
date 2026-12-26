"""T-300 (f): medida real del detector de saques, probada sólo con datos sintéticos en `tmp_path`."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from padel.analytics.serves import ServeParams
from padel.bench import serves_real as sr
from padel.bench.b03_range import sha256_file
from padel.bench.points_review import wilson
from padel.bench.serve_marks import PointMark
from padel.court import CourtCalibration
from padel.detections_io import DetectionsHeader, write_detections
from padel.sim import simulate_rally
from padel.tracking.ball import BallEvent

ROOT = Path(__file__).resolve().parents[1]


def _inputs(root):
    """Detecciones y calibración sintéticas y su `t300.json` sin perfil."""
    r = simulate_rally(3, 25.0, keypoints=True)
    work = root / "runs/T-294"
    work.mkdir(parents=True)
    write_detections(work / "detections.jsonl",
                     DetectionsHeader(fps=25.0, image_size=(r.cam.width, r.cam.height)), r.frames)
    CourtCalibration.from_points(r.cam.reference_image_points(),
                                 image_size=(r.cam.width, r.cam.height)).save(work / "calib.json")
    (work / "report.json").write_text("{}", encoding="utf-8")
    files = {"detections": "runs/T-294/detections.jsonl", "calib": "runs/T-294/calib.json",
             "report": "runs/T-294/report.json"}
    cfg = {"schema": "padel.serves_real/1",
           "inputs": {k: {"path": v, "sha256": sha256_file(root / v)} for k, v in files.items()},
           "cache": "runs/T-300/inputs.npz"}
    path = root / "t300.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path, r


def test_prepare_deja_pies_eventos_y_pelota_en_la_cache(tmp_path):
    cfg, r = _inputs(tmp_path)
    out = sr.prepare(cfg, tmp_path)
    data = sr.load_inputs(tmp_path / "runs/T-300/inputs.npz")
    n = len(r.t)
    assert data.feet.shape == (n, 4, 2) and data.t.shape == (n,) and data.ball_seen.shape == (n,)
    assert data.events and {e.kind for e in data.events} <= {"hit", "bounce", "wall", "other"}
    assert out["n_frames"] == n and out["n_events"] == len(data.events)
    assert out["cache_sha256"] == sha256_file(tmp_path / "runs/T-300/inputs.npz")
    truth = np.stack([r.players_xy[p][0] for p in ("P1", "P2", "P3", "P4")])
    dist = np.linalg.norm(data.feet[0][:, None] - truth[None], axis=2)
    assert dist.min(axis=0).max() < 0.1


def mark(n, inicio, fin):
    return PointMark(n, inicio, fin, "cercana", "", "", "")


def test_sc14_puntuacion_por_punto_con_casos_a_mano():
    # corte en 100 s; T_fin = 160 → FP sólo en (100, 161]
    marks = [mark(1, 50.0, 60.0), mark(2, 99.6, 99.9), mark(3, 110.0, 115.0), mark(4, 120.0, 125.0),
             mark(5, 150.0, 160.0)]
    emissions = [
        [50.2],  # marca de ajuste: no cuenta en la medida
        [100.3],  # casa con la marca 2 (de ajuste): tampoco cuenta como FP
        [107.0, 110.4],  # dos saques, casa por el segundo: un solo TP
        [119.3, 123.0],  # dos saques, casa por el primero a 0,7 s
        [121.5],  # a 1,5 s de la marca 4: FP
        [151.2],  # a 1,2 s: FP, y la marca 5 es FN
        [80.0],  # antes del corte: no cuenta
        [170.0],  # después de T_fin + 1: no cuenta
    ]
    s = sr.score_points(marks, emissions, cut_s=100.0, tol_s=1.0, tol_info_s=0.5, fp_margin_s=1.0,
                        tramo="measure")
    assert (s["marks"], s["tp"], s["fp"], s["fn"]) == (3, 2, 2, 1)
    assert (s["recall"]["num"], s["recall"]["den"], s["precision"]["den"]) == (2, 3, 4)
    assert s["recall"]["ci95"] == pytest.approx(list(wilson(2, 3)))
    assert s["offset_median_s"] == pytest.approx((0.4 - 0.7) / 2)
    assert s["abs_offset_median_s"] == pytest.approx(0.55)
    assert s["abs_offset_p90_s"] == pytest.approx(0.67)
    assert (s["within_tol"]["num"], s["within_tol"]["den"]) == (2, 3)
    assert (s["tp_within_info"]["num"], s["tp_within_info"]["den"]) == (1, 2)
    assert (s["emissions_two_serves"], s["matched_by_first"], s["matched_by_second"]) == (2, 1, 1)
    fit = sr.score_points(marks, emissions, cut_s=100.0, tol_s=1.0, tol_info_s=0.5, fp_margin_s=1.0, tramo="fit")
    assert (fit["marks"], fit["tp"], fit["fp"], fit["fn"]) == (2, 1, 1, 1)  # [80] FP; marca 2 sin emisión ≤ corte
    empty = sr.score_points([], [], cut_s=100.0, tol_s=1.0, tol_info_s=0.5, fp_margin_s=1.0, tramo="measure")
    assert empty["recall"]["value"] is None and empty["f1"] is None and empty["abs_offset_median_s"] is None


def test_sc14_regla_de_usable():
    ok = {"marks": 30, "recall": {"value": 0.9}, "precision": {"value": 0.9}, "within_tol": {"value": 0.8}}
    rule = {"recall": 0.9, "precision": 0.9, "within_tol": 0.8}
    assert sr.verdict(ok, rule, 30) == "usable"
    assert sr.verdict({**ok, "precision": {"value": 0.89}}, rule, 30) == "no usable"
    assert sr.verdict({**ok, "marks": 29}, rule, 30) == "provisional (menos de 30 marcas): la regla no se aplica"


# ------------------------------------------------------------------------------------------- SC15: fit y measure
FPS = 25.0
_P0 = np.array([[7.0, 1.5], [2.5, 7.0], [2.5, 18.0], [7.5, 18.0]])
_SERVE_T = (4.0, 12.0, 24.0, 36.0)  # los dos de medir, a más del hueco máximo de segundo saque
_CUT = 18.0


def _clock(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:05.2f}".replace(".", ",")


def _write_marks(path, starts):
    rows = ["n;inicio;fin;ganador;motivo;golpe;nota"]
    rows += [f"{i + 1};{_clock(s)};{_clock(s + 2.0)};cercana;;;" for i, s in enumerate(starts)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                    "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args], check=True,
                   capture_output=True)


def _real_setup(root):
    """Caché sintética (cuatro saques, dos antes del corte), marcas, informe y configuración en un repo git."""
    t = np.arange(round(42 * FPS)) / FPS
    feet = np.repeat(_P0[None], len(t), axis=0)
    for t_hit in _SERVE_T:
        go = np.clip(t - t_hit - 0.2, 0.0, 1.5) * 3.0 * (t < t_hit + 3.0)
        feet[:, :, 1] += go[:, None] * np.where(_P0[:, 1] < 10, 1.0, -1.0)
    # el golpe, 0,1 s después de la marca: la fila (i), que fecha con él, se distingue de las demás
    events = [BallEvent(frame_idx=0, t=s + 0.1, kind="hit", uv=(np.nan, np.nan), court_xy=(7.0, 1.5))
              for s in _SERVE_T]
    (root / "runs/T-294").mkdir(parents=True)
    sr.save_inputs(root / "runs/T-300/inputs.npz", sr.Inputs(t, np.arange(len(t)), feet, events,
                                                            np.ones(len(t), bool)))
    for name in ("detections.jsonl", "calib.json"):
        (root / "runs/T-294" / name).write_text(name, encoding="utf-8")
    (root / "runs/T-294/report.json").write_text("{}", encoding="utf-8")
    _write_marks(root / "runs/marks.csv", _SERVE_T)
    files = {"detections": "runs/T-294/detections.jsonl", "calib": "runs/T-294/calib.json",
             "report": "runs/T-294/report.json"}
    cfg = json.loads((ROOT / "benchmarks/serves/t300.json").read_text(encoding="utf-8"))
    cfg.update(cut_s=_CUT, min_marks_rule=2, profile=None,
               grid={"break_delay_s": [0.0, 0.2], "still_scale": [1.0], "calm_speed_ms": [5.0],
                     "second_max_gap_s": [6.0]},
               inputs={**{k: {"path": v, "sha256": sha256_file(root / v)} for k, v in files.items()},
                       "marks": {"path": "runs/marks.csv"}})
    path = root / "t300.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (root / ".gitignore").write_text("runs/\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "t300.json", ".gitignore")
    _git(root, "commit", "-q", "-m", "x")
    return path


def test_sc15_fit_solo_usa_el_tramo_de_ajuste_y_measure_se_mide_una_vez(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sr, "report_points", lambda raw: [{"start": s + 0.3} for s in _SERVE_T])
    cfg = _real_setup(tmp_path)
    original = cfg.read_text(encoding="utf-8")
    measure_path = tmp_path / "runs/T-300/measure.json"

    def refused(match):
        with pytest.raises(sr.RealError, match=match):
            sr.measure(cfg, tmp_path)
        assert not measure_path.exists()

    refused("perfil")
    fitted = sr.fit(cfg, tmp_path, workers=1)
    profile = json.loads(cfg.read_text(encoding="utf-8"))["profile"]
    assert fitted["marks_fit"] == 2 and profile["params"] == fitted["params"]

    # otras marcas después del corte: mismo perfil
    cfg.write_text(original, encoding="utf-8")
    _write_marks(tmp_path / "runs/marks.csv", [*_SERVE_T[:2], 27.0, 37.0])
    again = sr.fit(cfg, tmp_path, workers=1)
    assert (again["params"], again["fit"]) == (fitted["params"], fitted["fit"])
    _write_marks(tmp_path / "runs/marks.csv", _SERVE_T)
    cfg.write_text(original, encoding="utf-8")
    sr.fit(cfg, tmp_path, workers=1)

    refused("sin commit")
    _git(tmp_path, "add", "t300.json")
    _git(tmp_path, "commit", "-q", "-m", "perfil")
    _write_marks(tmp_path / "runs/marks.csv", [*_SERVE_T[:2], 27.0, 37.0])
    refused("marks")
    _write_marks(tmp_path / "runs/marks.csv", _SERVE_T)
    calib = tmp_path / "runs/T-294/calib.json"
    calib.write_text("otro", encoding="utf-8")
    refused("calib")
    calib.write_text("calib.json", encoding="utf-8")

    cache = tmp_path / "runs/T-300/inputs.npz"
    fixed = cache.read_bytes()
    data = sr.load_inputs(cache)
    sr.save_inputs(cache, replace(data, feet=data.feet + 0.01))
    refused("caché")
    cache.write_bytes(fixed)

    out = sr.measure(cfg, tmp_path)
    # cada fila se calcula con lo suyo: (i) fecha con el golpe, (ii) con el perfil, (iii) con el informe y (iv) con
    # los parámetros de simulación (sin el retardo ajustado)
    off = {k: row["offset_median_s"] for k, row in out["rows"].items()}
    assert fitted["params"]["break_delay_s"] == 0.2
    assert off["i"] == pytest.approx(0.1) and off["iii"] == pytest.approx(0.3)
    assert off["iv"] - off["ii"] == pytest.approx(0.2)
    assert len({round(v, 3) for v in off.values()}) == 4, off
    with pytest.raises(sr.RealError, match="después de medir"):
        sr.fit(cfg, tmp_path, workers=1)
    saved = json.loads(measure_path.read_text(encoding="utf-8"))
    assert saved == out and set(out["rows"]) == {"i", "ii", "iii", "iv"}
    for key, row in out["rows"].items():
        assert (row["marks"], row["tp"], row["fp"], row["fn"]) == (2, 2, 0, 0), key
        assert "jugadores de las etiquetas, no del detector" in row["label"]
    assert "con detector provisional" in out["rows"]["i"]["label"]
    assert out["rows"]["i"]["verdict"] == "usable" and out["marks_total"] == 4
    before = measure_path.read_bytes()
    with pytest.raises(sr.RealError, match="ya existe"):
        sr.measure(cfg, tmp_path)
    assert measure_path.read_bytes() == before
    text = measure_path.read_text(encoding="utf-8") + capsys.readouterr().out + json.dumps([fitted, out])
    for s in _SERVE_T:
        assert _clock(s) not in text and f": {s}," not in text and f"[{s}" not in text


def test_la_rejilla_real_es_la_del_diseno():
    cfg = json.loads((ROOT / "benchmarks/serves/t300.json").read_text(encoding="utf-8"))
    assert cfg["grid"] == {"break_delay_s": [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8], "still_scale": [1.0, 1.5, 2.0, 3.0],
                           "calm_speed_ms": [2.0, 3.0, 4.0, 5.0, 99.0], "second_max_gap_s": [9.0, 15.0, 20.0]}
    assert cfg["cut_s"] == 640.0
    p = sr._params_for({"break_delay_s": 0.4, "still_scale": 2.0, "calm_speed_ms": 3.0, "second_max_gap_s": 15.0})
    base = ServeParams()
    assert (p.break_delay_s, p.still_speed_ms, p.calm_speed_ms, p.second_max_gap_s) == (
        0.4, 2.0 * base.still_speed_ms, 3.0, 15.0)


def test_prepare_se_niega_con_otro_sha(tmp_path):
    cfg, _ = _inputs(tmp_path)
    (tmp_path / "runs/T-294/calib.json").write_text("{}", encoding="utf-8")
    with pytest.raises(sr.RealError, match="calib"):
        sr.prepare(cfg, tmp_path)
    assert not (tmp_path / "runs/T-300/inputs.npz").exists()
