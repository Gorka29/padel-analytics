"""T-307: la cadena entera con vídeo sintético: `detect` → (`padel clothing`) → `padel analyze --clothing`."""

from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from clothing_scenarios import CALIB, CAM, Light, noisy_box, scene_image
from player_scenarios import gate_side_change, mix_frames
from video_fixtures import require_ffmpeg

from padel.analyze import AnalyzeError, analyze_files
from padel.cli import main
from padel.detection.clothing import add_clothing
from padel.detection.detect import detect_video
from padel.detections_io import DetectionsHeader, read_detections, write_detections
from padel.types import PLAYER_IDS, PlayerDetection

LIGHT = Light(near=1.0, far=0.7, warm="far")


class Simulated:
    """Detector simulado: las detecciones del escenario según el índice del fotograma."""

    def __init__(self, frames, pixel_format: str = "rgb24"):
        self.frames = frames
        self.pixel_format = pixel_format

    def detect(self, frames):
        return [self.frames[f.index].players for f in frames]


def encode(path: Path, images, fps: int = 30) -> None:
    proc = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{CAM.width}x{CAM.height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
         "-crf", "18", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for image in images:
        proc.stdin.write(image.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def scene(seed: int, seconds_after: float | None = 8.0, n_frames: int | None = None):
    """(a2) hasta `seconds_after` s después de que vuelva el último: `(truth, observed, detecciones)`. Las cajas
    llevan 1,5 px de error."""
    t, truth, observed, meta = gate_side_change(seed, "a2")
    n = n_frames or int(np.searchsorted(t, meta["t_last"] + seconds_after))
    truth = {p: v[:n] for p, v in truth.items()}
    observed = {p: v[:n] for p, v in observed.items()}
    frames = mix_frames(CAM, t[:n], observed, seed, 2.0)
    rng = np.random.default_rng((seed, 0xB0))
    for fd in frames:
        people = []
        for det in fd.players:
            pid = PLAYER_IDS[det.track_id]
            people.append(PlayerDetection(noisy_box(observed[pid][fd.frame], rng), det.conf, det.keypoints))
        fd.players = people
    return truth, observed, frames


def build(tmp: Path, seed: int, **kw):
    require_ffmpeg()
    truth, observed, frames = scene(seed, **kw)
    video = tmp / f"v{seed}.mp4"
    encode(video, (scene_image(observed, k, LIGHT) for k in range(len(frames))))
    calib = tmp / "calib.json"
    CALIB.save(calib)
    return truth, frames, video, calib


# ------------------------------------------------------------------ SC12: (f)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sc12_video_detect_y_analyze_con_ropa(tmp_path, seed):
    truth, frames, video, calib = build(tmp_path, seed)
    det = tmp_path / "d.jsonl"
    assert detect_video(video, det, Simulated(frames), clothing=True) == len(frames)
    first = analyze_files(det, calib, clothing=True)
    second = analyze_files(det, calib, clothing=True)
    assert (first.report_json, first.report_md, first.params_json) == (
        second.report_json, second.report_md, second.params_json)
    doc = json.loads(first.params_json)
    assert doc["tracker"]["team_fix"] is True and doc["read"]["embeddings"] is True
    decisions = doc["clothing"]["decisions"]
    assert doc["clothing"]["constants"]["z_min"] == 5.0 and doc["clothing"]["constants"]["delta_min"] == 0.25
    assert any(d["pair"] for d in decisions)
    assert not any(d["mates"]["T1"] for d in decisions)  # P1 y P2 visten igual: no se sabe
    track = first.result.track
    n = len(frames)
    for i, pid in enumerate(PLAYER_IDS):  # la pareja: persona real más cercana a cada identidad en el último segundo
        xy = track.positions[pid][-30:]
        ok = np.isfinite(xy[:, 0])
        dist = [np.linalg.norm(xy[ok] - truth[q][n - 30:n][ok], axis=1).mean() for q in PLAYER_IDS]
        assert int(np.argmin(dist)) // 2 == i // 2, pid


# ------------------------------------------------------------------ SC13: la orden de CPU


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ropa")
    _, frames, video, calib = build(tmp, 0, n_frames=60)
    plain = tmp / "plain.jsonl"
    detect_video(video, plain, Simulated(frames))
    with_clothing = tmp / "clothing.jsonl"
    detect_video(video, with_clothing, Simulated(frames), clothing=True)
    return frames, video, calib, plain, with_clothing


def embeddings(path):
    return [[p.embedding for p in fd.players] for fd in read_detections(path)[1]]


@pytest.mark.parametrize("pixel_format", ["rgb24", "bgr24"])
def test_sc13_la_orden_da_los_descriptores_de_detect(short, tmp_path, pixel_format):
    frames, video, _, _, _ = short
    plain, inside, out = tmp_path / "plain.jsonl", tmp_path / "inside.jsonl", tmp_path / "out.jsonl"
    detect_video(video, plain, Simulated(frames, pixel_format))
    detect_video(video, inside, Simulated(frames, pixel_format), clothing=True)
    assert main(["clothing", str(plain), "--video", str(video), "--out", str(out)]) == 0
    measured = [e for row in embeddings(out) for e in row]
    assert sum(e is not None for e in measured) > 0.8 * len(measured)
    assert embeddings(out) == embeddings(inside)
    assert out.read_bytes() == inside.read_bytes()  # y nada más cambia


def test_sc13_conserva_campos_desconocidos_y_gzip(short, tmp_path):
    _, video, _, plain, with_clothing = short
    lines = plain.read_text().splitlines()
    header = json.loads(lines[0]) | {"extra": "á"}
    rows = [json.loads(line) for line in lines[1:]]
    for row in rows:
        row["nuevo"] = {"ñ": 1}
        for p in row["players"]:
            p["otro"] = 7
    src, out = tmp_path / "in.jsonl.gz", tmp_path / "out.jsonl.gz"
    head = json.dumps(header, ensure_ascii=False)
    with gzip.open(src, "wt", encoding="utf-8") as fh:
        fh.write("\n".join([head, *(json.dumps(r) for r in rows)]) + "\n")
    add_clothing(src, video, out)
    with gzip.open(out, "rt", encoding="utf-8") as fh:
        got = fh.read().splitlines()
    assert got[0] == head
    expected = [[p["embedding"] for p in json.loads(line)["players"]]
                for line in with_clothing.read_text().splitlines()[1:]]
    for row, line, emb in zip(rows, got[1:], expected, strict=True):
        after = json.loads(line)
        assert [p.pop("embedding") for p in after["players"]] == emb
        for p in row["players"]:
            del p["embedding"]
        assert after == row


def variant(path: Path, out: Path, **header) -> Path:
    head, frames = read_detections(path)
    write_detections(out, DetectionsHeader(**({"fps": head.fps, "image_size": head.image_size} | header)), frames)
    return out


@pytest.mark.parametrize("case", ["resolucion", "fps", "falta_fotograma", "ya_hay", "salida_entrada", "salida_video",
                                  "sin_video"])
def test_sc13_errores_sin_salida(short, tmp_path, case, capsys):
    _, video, _, plain, with_clothing = short
    src, out = variant(plain, tmp_path / "in.jsonl"), tmp_path / "out.jsonl"
    if case == "resolucion":
        src = variant(plain, tmp_path / "r.jsonl", image_size=(640, 360))
    elif case == "fps":
        src = variant(plain, tmp_path / "f.jsonl", fps=25.0)
    elif case == "falta_fotograma":
        src = tmp_path / "m.jsonl"
        head, rows = read_detections(plain)
        rows[-1].frame = 1000
        write_detections(src, head, rows)
    elif case == "ya_hay":
        src = with_clothing
    elif case == "salida_entrada":
        out = src
    elif case == "salida_video":
        out = video
    elif case == "sin_video":
        video = tmp_path / "no.mp4"
    before = (src.read_bytes(), video.read_bytes() if video.exists() else None)
    assert main(["clothing", str(src), "--video", str(video), "--out", str(out)]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert (src.read_bytes(), video.read_bytes() if video.exists() else None) == before
    assert not (tmp_path / "out.jsonl").exists() and not list(tmp_path.glob(".tmp-*"))


# ------------------------------------------------------------------ SC8: apagada no cambia nada; errores de analyze


def analyze_cli(det, calib, out, *extra):
    assert main(["analyze", str(det), "--calib", str(calib), "--out", str(out), *extra]) == 0
    return {f.name: f.read_bytes() for f in sorted(out.iterdir())}


def test_sc8_apagada_ignora_los_descriptores_y_no_anade_claves(short, tmp_path):
    _, _, calib, plain, with_clothing = short
    assert all(p is None for row in embeddings(plain) for p in row)
    a = analyze_cli(plain, calib, tmp_path / "a")
    b = analyze_cli(with_clothing, calib, tmp_path / "b")
    assert a["report.json"] == b["report.json"] and a["report.md"] == b["report.md"]
    doc = json.loads(b["analyze_params.json"])
    assert "clothing" not in doc and doc["read"]["embeddings"] is False and doc["tracker"]["team_fix"] is False
    assert sorted(a) == ["analyze_params.json", "report.json", "report.md"]


def test_sin_descriptores_avisa_y_queda_team_fix(short, tmp_path, capsys):
    _, _, calib, plain, _ = short
    analyze_cli(plain, calib, tmp_path / "o", "--clothing")
    assert "sin descriptores" in capsys.readouterr().err
    doc = json.loads((tmp_path / "o" / "analyze_params.json").read_text())
    assert doc["tracker"]["team_fix"] is True and doc["clothing"]["decisions"] == []


def test_descriptores_de_otro_tamano_es_error(short, tmp_path):
    _, _, calib, plain, _ = short
    head, rows = read_detections(plain)
    for fd in rows:
        for p in fd.players:
            p.embedding = [0.0, 1.0, 2.0]
    src = tmp_path / "three.jsonl"
    write_detections(src, head, rows)
    with pytest.raises(AnalyzeError, match="6"):
        analyze_files(src, calib, clothing=True)
    assert analyze_files(src, calib).n_frames == len(rows)  # apagada no los lee
