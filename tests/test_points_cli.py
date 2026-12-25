"""`padel bench points {detections,calib,cut,score}` (T-294): SC9 (i) y los códigos de salida de SC3, SC7 y SC8."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import points_calib_scene as cs
import points_fixtures as fx
import pytest
from report_scenarios import recompute_attribution, report_text
from video_fixtures import gen_coded_video, read_numbers, require_ffmpeg

import padel.cli
from padel.analytics.report import validate_report
from padel.analytics.winners import UNATTRIBUTED_REASONS
from padel.bench import points_real as real
from padel.bench import points_review as pr
from padel.cli import main

# (inicio, fin, ganador, mitad que pierde) → fotogramas inclusivos de un vídeo de 15 s a 30 fps con márgenes de 2,0 s
POINTS = [(1.0, 2.5, "T1", "far"), (5.02, 6.51, "T2", "near"), (9.0, 14.2, "unknown", None)]
RANGES = [(0, 135), (91, 255), (210, 449)]


def report_with(points) -> dict:
    """Informe sintético válido (partido de `padel.sim`) con los puntos dados."""
    doc = json.loads(report_text("W0"))
    template = doc["points"]["points"][0]
    entries = []
    for start, end, winner, loser in points:
        e = copy.deepcopy(template)
        e["point"] |= {"start": start, "end": end, "closed_at": end + 1.0, "winner": winner, "loser_half": loser}
        e |= {"player": None, "kind": None, "reason": next(iter(UNATTRIBUTED_REASONS))}
        entries.append(e)
    doc["points"]["points"] = entries
    recompute_attribution(doc)
    validate_report(doc)
    return doc


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> Path:
    require_ffmpeg()
    path = tmp_path_factory.mktemp("points") / "v.mp4"
    gen_coded_video(path, "30", 15, False)
    return path


def cut_setup(tmp_path: Path, video: Path, report: dict) -> list[str]:
    work = tmp_path / "work"
    (work / "analysis").mkdir(parents=True)
    (work / "v.mp4").symlink_to(video)
    (work / "analysis" / "report.json").write_text(json.dumps(report), encoding="utf-8")
    cfg = copy.deepcopy(fx.BASE_CONFIG)
    cfg["video"] = {"file": "v.mp4", "sha256": fx.sha(video), "frames": 450, "fps": 30, "image_size": [192, 16]}
    cfg["clips"]["min_free_gb"] = 0.0
    path = fx.write_json(tmp_path / "config.json", cfg)
    fx.write_chain(work, cfg)
    return ["bench", "points", "cut", "--config", str(path), "--work", str(work)]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sc9_cuts_and_sheet_from_the_points(tmp_path, video, capsys):
    report = report_with(POINTS)
    rallies = [r["end"] for r in report["ball"]["rallies"]["rallies"]]
    assert not {e for _, e, _, _ in POINTS} & set(rallies)  # los cortes salen de los puntos, no de los rallies
    argv = cut_setup(tmp_path, video, report)
    assert main(argv) == 0
    out = capsys.readouterr().out
    review = tmp_path / "work" / "review"
    index = json.loads((review / "clips" / "clips.json").read_text())
    assert index["cut"] is True and index["margins"] == {"before_s": 2.0, "after_s": 2.0}
    assert [(c["first_frame"], c["last_frame"]) for c in index["clips"]] == RANGES
    for k, (first, last) in enumerate(RANGES, start=1):
        assert read_numbers(review / "clips" / f"rally_{k:03d}.mp4") == list(range(first, last + 1))
    hashes = [ln.split("  ") for ln in (review / "clips.sha256").read_text().splitlines()]
    assert [name for _, name in hashes] == [f"clips/rally_{k:03d}.mp4" for k in (1, 2, 3)]
    assert all(sha(review / name) == digest for digest, name in hashes)

    lines = (review / "revision.csv").read_text(encoding="utf-8-sig").splitlines()
    rows = list(csv.DictReader([ln for ln in lines if not ln.startswith("#")], delimiter=";"))
    assert [(r["id"], r["corte"], r["mitad_ganadora"]) for r in rows] == [
        ("p001", "rally_001.mp4", "cercana"), ("p002", "rally_002.mp4", "lejana"),
        ("p003", "rally_003.mp4", "desconocido")]
    assert (rows[1]["inicio_video"], rows[1]["fin_video"], rows[1]["inicio_corte"]) == ("00:05,0", "00:06,5",
                                                                                        "00:02,0")
    assert all(r[c] == "" for r in rows for c in pr.USER_COLUMNS)
    doc = json.loads((review / "points.json").read_text())
    assert doc["schema"] == pr.POINTS_SCHEMA and doc["label"] == fx.BASE_CONFIG["label"]
    assert doc["video"]["duration_s"] == 15.0 and doc["tolerances"] == {"start_s": 1.0, "end_s": 1.0}
    assert doc["report_sha256"] == sha(tmp_path / "work" / "analysis" / "report.json")

    # sólo recuentos y SHA-256: nada por punto en la salida
    assert "cortes: 3" in out and sha(review / "clips.sha256") in out and sha(review / "revision.csv") in out
    for secret in ("00:05,0", "cercana", "desconocido", "double_bounce", rows[0]["causa"] + ";"):
        assert secret not in out

    # la segunda vez no toca nada
    before = {p.name: (p.stat().st_mtime_ns, sha(p)) for p in [*review.glob("*.csv"), *review.glob("clips/*")]}
    (review / "revision.csv").write_bytes((review / "revision.csv").read_bytes() + b"marcas del usuario\n")
    before["revision.csv"] = ((review / "revision.csv").stat().st_mtime_ns, sha(review / "revision.csv"))
    assert main(argv) == 2
    assert {p.name: (p.stat().st_mtime_ns, sha(p))
            for p in [*review.glob("*.csv"), *review.glob("clips/*")]} == before


@pytest.mark.parametrize("points", [[], None])
def test_cut_without_points_is_an_error(tmp_path, video, points, capsys, monkeypatch):
    report = report_with(POINTS)
    if points is None:  # la sección nula pide su entrada en `missing`: se salta la validación
        report["points"] = None
        monkeypatch.setattr(real, "validate_report", lambda doc: None)
    else:
        report["points"]["points"] = []
        recompute_attribution(report)
    assert main(cut_setup(tmp_path, video, report)) == 2
    assert "punto" in capsys.readouterr().err
    assert not (tmp_path / "work" / "review").exists()


def test_cut_needs_free_disk(tmp_path, video, capsys):
    argv = cut_setup(tmp_path, video, report_with(POINTS))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["clips"]["min_free_gb"] = 1e9
    fx.write_json(tmp_path / "config.json", cfg)
    assert main(argv) == 2
    assert "libres" in capsys.readouterr().err and not (tmp_path / "work" / "review").exists()


def test_detections_and_its_wrong_sha(tmp_path, capsys, monkeypatch):
    require_ffmpeg()
    fx.stub_alignment(monkeypatch)
    scene = fx.scene(tmp_path)
    argv = ["bench", "points", "detections", "--config", str(scene.path), "--work", str(scene.work)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "registros: 60" in out and "jugadores: 236" in out and sha(scene.work / "detections.jsonl") in out
    assert fx.BASE_CONFIG["label"] in out
    (scene.work / "detections.jsonl").unlink()
    scene.config["video"]["sha256"] = "0" * 64
    scene.save()
    assert main(argv) == 2
    assert "SHA-256" in capsys.readouterr().err and not (scene.work / "detections.jsonl").exists()


@pytest.mark.parametrize("names, code", [(cs.PAINTED, 0), (("service_near", "center"), 3)])
def test_calib_exit_codes(tmp_path, monkeypatch, capsys, names, code):
    from test_points_real import calib_work

    cfg, work, _ = calib_work(tmp_path, monkeypatch, cs.images(names), cs.true_calibration())
    path = fx.write_json(tmp_path / "config.json", cfg)
    assert main(["bench", "points", "calib", "--config", str(path), "--work", str(work)]) == code
    cap = capsys.readouterr()
    assert (work / "calib.json").exists() is (code == 0)
    assert "service_near" in cap.out
    if code:
        assert "service_far" in cap.err


def test_cli_help_names_both_causes_of_exit_3():
    """`detections` (pose sin alinear) y `calib` (calibración rechazada) salen con 3: la ayuda nombra los dos."""
    block = padel.cli.__doc__.split("padel bench points score", 1)[1].split("padel profile", 1)[0]
    assert "3 pose sin alinear o calibración rechazada" in " ".join(block.split())


def test_score_cli(tmp_path, capsys):
    from test_points_review import LABEL, MARKS_E, MISSED_E, WINNERS_E, sheet

    folder = sheet(tmp_path, WINNERS_E, MARKS_E, MISSED_E)
    out = tmp_path / "score.json"
    argv = ["bench", "points", "score", "--work", str(folder.parent), "--out", str(out)]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert LABEL in text and "TP 4, FP 2, FN 2" in text and "TP 2, FP 4, FN 4" in text
    assert json.loads(out.read_text())["normal"]["tp"] == 4
    out.unlink()
    (folder / "no_detectados.csv").write_text("inicio;nota\n99:99;privado\n", encoding="utf-8")
    assert main(argv) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and not out.exists()
    assert "no_detectados.csv, fila 2" in cap.err and "privado" not in cap.err
