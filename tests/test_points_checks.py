"""Comprobaciones de la cadena de puntos en vídeo real (T-294, tarea 6b): SC15-SC18 contra `padel.sim`."""

from __future__ import annotations

import json
import shutil

import numpy as np
import points_calib_scene as cs
import points_fixtures as fx
import pytest
from test_points_cli import POINTS, cut_setup, report_with, sha
from video_fixtures import add_pts_jump, gen_coded_video, gen_gray_video, require_ffmpeg

from padel.bench import points_real as real
from padel.bench import points_review as pr
from padel.bench.b03_result import dump_candidates
from padel.bench.result import git_info
from padel.cli import main
from padel.sim import player_bbox
from padel.sim_image import court_frame
from padel.types import PlayerDetection

CALIB = fx.BASE_CONFIG["calib"]
ALIGN = fx.BASE_CONFIG["pose_align"]


def test_config_has_the_added_values():
    assert CALIB["corner_tolerance_m"] == 0.15
    assert ALIGN == {"n_frames": 144, "first_frame": 390, "max_lag": 30, "tolerance_frames": 2, "diff_cap": 50,
                     "min_used_fraction": 0.5}


# ------------------------------------------------------------------------------------------ SC15: esquinas
@pytest.fixture(scope="module")
def lines_images():
    return cs.images()


@pytest.mark.parametrize("deg", [1.0, -1.0])
def test_sc15_i_rotated_homography_is_rejected(lines_images, deg):
    start = cs.transformed(cs.true_calibration(), cs.rotation(deg))
    assert cs.ground_error(start) == pytest.approx(0.195, abs=0.005)
    got, report = real.calibrate(lines_images, start, CALIB)
    assert got is None and report["decision"] == "rejected" and "esquinas" in report["reason"]
    assert max(abs(s["signed_median_m"]) for s in report["before"].values()) <= 0.1  # las medianas no lo ven
    for when in ("before", "after"):
        assert report["extrapolated_m"][when] == pytest.approx(0.195, abs=0.02)


def test_sc15_ii_half_a_degree_is_accepted(lines_images):
    start = cs.transformed(cs.true_calibration(), cs.rotation(0.5))
    got, report = real.calibrate(lines_images, start, CALIB)
    assert got is not None and report["decision"] == "pt100", report["reason"]
    assert report["extrapolated_m"]["after"] == pytest.approx(0.10, abs=0.02)


def test_sc15_iii_the_width_is_not_checked(lines_images):
    """Fija el límite de D4: con el ancho ×1,04 se acepta con 0,2 m de error real."""
    start = cs.transformed(cs.true_calibration(), [[1.04, 0, -0.2], [0, 1, 0], [0, 0, 1]])
    got, report = real.calibrate(lines_images, start, CALIB)
    assert got is not None and report["width_checked"] is False
    assert cs.ground_error(got) == pytest.approx(0.2, abs=0.01) and report["extrapolated_m"]["after"] <= 0.03


def test_sc15_iv_half_a_service_line_unpainted():
    got, report = real.calibrate(cs.images(half_far=True), cs.true_calibration(), CALIB)
    assert got is None and report["before"]["service_far"]["valid"]  # el grupo entero sí llega a la mitad
    assert "service_far derecha" in report["reason"]


# ------------------------------------------------------------------------------------------ SC16: pose
ZONES = [((0.8, 9.2), (0.8, 9.2)), ((0.8, 9.2), (0.8, 9.2)), ((0.8, 9.2), (10.8, 19.2)), ((0.8, 9.2), (10.8, 19.2))]
STRIDE, MARGIN = 70, 5
N_VIDEO = ALIGN["first_frame"] + (ALIGN["n_frames"] - 1) * STRIDE + 1


def window(rng: np.random.Generator, speed: float = 1.0) -> np.ndarray:
    """Posiciones (2·(30+5)+1, 4, 2) con velocidad de Ornstein-Uhlenbeck de `speed` m/s rms por eje."""
    out = np.zeros((2 * (ALIGN["max_lag"] + MARGIN) + 1, 4, 2))
    for p, zone in enumerate(ZONES):
        pos = np.array([rng.uniform(*r) for r in zone])
        v = rng.normal(0, speed, 2)
        for i in range(len(out)):
            out[i, p] = pos
            v += -v / 20 + rng.normal(0, speed * np.sqrt(2 / 20), 2)
            pos = pos + v / 30
            for a, (lo, hi) in enumerate(zone):
                if not lo <= pos[a] <= hi:
                    pos[a] = np.clip(pos[a], lo, hi)
                    v[a] = -v[a]
    return out


@pytest.fixture(scope="module")
def moving_scene():
    """144 fotogramas a mitad de resolución y la caja verdadera de cada jugador alrededor de cada uno."""
    rng = np.random.default_rng([294, 0])
    cov = cs.coverage(cs.PAINTED, 0.0)
    clothes = rng.uniform(30, 240, 4)
    indices = [ALIGN["first_frame"] + i * STRIDE for i in range(ALIGN["n_frames"])]
    frames, boxes = [], []
    centre = ALIGN["max_lag"] + MARGIN
    for i in range(len(indices)):
        tr = window(rng)
        img = court_frame(cov, np.random.default_rng([295, i]), cs.CAM, players=False)
        for p in range(4):
            x1, y1, x2, y2 = (round(float(v)) for v in player_bbox(cs.CAM, tr[centre, p]))
            img[y1:y2, x1:x2] = clothes[p] + rng.normal(0, 25, (y2 - y1, x2 - x1))
        frames.append(np.clip(np.rint(img[::2, ::2]), 0, 255).astype(np.uint8))
        boxes.append(np.array([[player_bbox(cs.CAM, xy) for xy in row] for row in tr], float))
    return indices, frames, boxes


def labels(moving_scene, shift=lambda i: 0, jitter: float = 3.0) -> dict[int, list[PlayerDetection]]:
    """Etiquetas: la que el fichero pone en `t + k` es la del instante `t + k + shift(i)`, con `jitter` px de ruido."""
    indices, _, boxes = moving_scene
    rng = np.random.default_rng([296, 0])
    centre, out = ALIGN["max_lag"] + MARGIN, {}
    for i, t in enumerate(indices):
        for k in range(-ALIGN["max_lag"], ALIGN["max_lag"] + 1):
            noisy = boxes[i][centre + k + shift(i)] + rng.normal(0, jitter, (4, 4))
            out[t + k] = [PlayerDetection(tuple(b), 1.0, []) for b in noisy.tolist()]
    return out


class Reached(Exception):
    """La etapa `detections` pasó la alineación y llegó a escribir."""


def align_run(tmp_path, monkeypatch, moving_scene, players) -> tuple[list[str], fx.Path]:
    """Orden `detections` con fotogramas y etiquetas sintéticos en lugar del vídeo y del JSON de pose."""
    indices, frames, _ = moving_scene
    work = tmp_path / "work"
    work.mkdir()
    (work / "v.mp4").write_bytes(b"video")
    (work / "detections.jsonl").write_text("de una pasada anterior")
    pose = fx.write_json(tmp_path / "pose.json", {})
    cfg = {**fx.BASE_CONFIG, "pose": {"path": str(pose), "sha256": fx.sha(pose)}}
    cfg["video"] = {"file": "v.mp4", "sha256": fx.sha(work / "v.mp4"), "frames": N_VIDEO, "fps": 30,
                    "image_size": [1280, 720]}
    cands = tmp_path / "c.jsonl.gz"
    cands.write_bytes(dump_candidates(fx.candidates_header(cfg), dict.fromkeys(range(N_VIDEO))))
    cfg["detector"] = {**cfg["detector"], "candidates": str(cands), "candidates_sha256": fx.sha(cands)}
    path = fx.write_json(tmp_path / "config.json", cfg)

    def read(video, asked, step=1):
        assert asked == indices and step == 2
        return frames

    def reached(*a, **k):
        raise Reached

    monkeypatch.setattr(real, "check_pts", lambda *a: None)
    monkeypatch.setattr(real, "read_gray_frames", read)
    monkeypatch.setattr(real, "load_pose_players", lambda p: players)
    monkeypatch.setattr(real, "detect_video", reached)
    return ["bench", "points", "detections", "--config", str(path), "--work", str(work)], work


def align_report(work) -> dict:
    return json.loads((work / "align_report.json").read_text(encoding="utf-8"))


def test_sc16_i_aligned_labels_pass(tmp_path, monkeypatch, moving_scene):
    argv, work = align_run(tmp_path, monkeypatch, moving_scene, labels(moving_scene))
    with pytest.raises(Reached):
        main(argv)
    report = align_report(work)
    assert report["ok"] and all(abs(t["lag"]) <= 1 and t["n_used"] == 48 for t in report["thirds"])
    assert all(len(t["scores"]) == 61 for t in report["thirds"])


@pytest.mark.parametrize("case, shift, bad", [
    ("3 fotogramas", lambda i: 3, {0: -3, 1: -3, 2: -3}),  # el hallado se queda a ≤ 1 del verdadero (D2)
    ("5 en el último tercio", lambda i: 5 if i >= 96 else 0, {2: -5}),
])
def test_sc16_ii_iii_shifted_labels_stop_the_chain(tmp_path, monkeypatch, moving_scene, capsys, case, shift, bad):
    argv, work = align_run(tmp_path, monkeypatch, moving_scene, labels(moving_scene, shift))
    assert main(argv) == 3
    assert "pose sin alinear" in capsys.readouterr().err
    assert not (work / "detections.jsonl").exists()
    report = align_report(work)
    assert not report["ok"]
    for k, third in enumerate(report["thirds"]):
        assert abs(third["lag"] - bad.get(k, 0)) <= 1, (case, k, third["lag"])
    assert any(abs(third["lag"]) > 2 for third in report["thirds"])


def test_sc16_iv_too_few_labelled_frames(tmp_path, monkeypatch, moving_scene, capsys):
    players = labels(moving_scene)
    for t in moving_scene[0][48:73]:  # 25 de los 48 del segundo tercio
        del players[t + 10]
    argv, work = align_run(tmp_path, monkeypatch, moving_scene, players)
    assert main(argv) == 3
    assert not (work / "detections.jsonl").exists()
    assert [t["n_used"] for t in align_report(work)["thirds"]] == [48, 23, 48]
    assert "desfases" in capsys.readouterr().err


@pytest.mark.parametrize("shift, code", [(0, 0), (4, 3)])
def test_sc16_whole_stage_on_a_real_video(tmp_path, shift, code):
    """Sin sustituir nada: PTS, lectura a mitad de resolución, medida y `detect_video` sobre un vídeo de 320×192."""
    require_ffmpeg()
    n, rng = 150, np.random.default_rng(294)
    pos, vel = rng.uniform((20, 20), (270, 120), (3, 2)), rng.normal(0, 3, (3, 2))
    truth = []
    for _ in range(n + 10):
        truth.append([(float(x), float(y), 30.0, 50.0) for x, y in pos])
        vel += -vel / 20 + rng.normal(0, 1.2, (3, 2))
        pos = pos + vel
        hit = (pos < (0, 0)) | (pos > (290, 142))
        vel[hit] *= -1
        pos = np.clip(pos, (0, 0), (290, 142))
    frames = []
    for f in range(n):
        img = np.full((192, 320), 90.0) + rng.normal(0, 4, (192, 320))
        for p, (x, y, w, h) in enumerate(truth[f]):
            img[round(y):round(y + h), round(x):round(x + w)] = 170.0 + 30 * p
        frames.append(np.clip(img, 0, 255))
    work = tmp_path / "work"
    work.mkdir()
    gen_gray_video(work / "v.mp4", frames)
    images = [{"id": f + 1, "file_name": f"frame_{f:06d}.PNG"} for f in range(n)]
    anns = [{"id": f * 3 + p + 1, "image_id": f + 1, "bbox": list(truth[f + shift][p]), "keypoints": [0.0] * 51}
            for f in range(n) for p in range(3)]
    pose = fx.write_json(tmp_path / "pose.json", {"images": images, "annotations": anns})
    cfg = {**fx.BASE_CONFIG, "pose": {"path": str(pose), "sha256": fx.sha(pose)},
           "pose_align": {**ALIGN, "n_frames": 60, "first_frame": 8, "max_lag": 6}}
    cfg["video"] = {"file": "v.mp4", "sha256": fx.sha(work / "v.mp4"), "frames": n, "fps": 30,
                    "image_size": [320, 192]}
    cands = tmp_path / "c.jsonl.gz"
    cands.write_bytes(dump_candidates(fx.candidates_header(cfg), dict.fromkeys(range(n))))
    cfg["detector"] = {**cfg["detector"], "candidates": str(cands), "candidates_sha256": fx.sha(cands)}
    path = fx.write_json(tmp_path / "config.json", cfg)
    assert main(["bench", "points", "detections", "--config", str(path), "--work", str(work)]) == code
    assert (work / "detections.jsonl").exists() is (code == 0)
    assert [t["lag"] for t in align_report(work)["thirds"]] == [-shift] * 3


# ------------------------------------------------------------------------------------------ SC17: fps constante
@pytest.mark.parametrize("jump, code", [(False, 0), (True, 2)])
def test_sc17_detections_needs_constant_fps(tmp_path, monkeypatch, capsys, jump, code):
    require_ffmpeg()
    fx.stub_alignment(monkeypatch)
    scene = fx.scene(tmp_path)
    if jump:
        add_pts_jump(scene.work / "v.mp4", scene.work / "j.mp4", at=30)
        (scene.work / "j.mp4").replace(scene.work / "v.mp4")
        scene.config["video"]["sha256"] = fx.sha(scene.work / "v.mp4")
        header = fx.candidates_header(scene.config)
        cands = fx.Path(scene.config["detector"]["candidates"])
        cands.write_bytes(dump_candidates(header, dict.fromkeys(range(fx.N_FRAMES))))
        scene.config["detector"]["candidates_sha256"] = fx.sha(cands)
        scene.save()
    argv = ["bench", "points", "detections", "--config", str(scene.path), "--work", str(scene.work)]
    assert main(argv) == code
    if jump:
        assert "fps no constante" in capsys.readouterr().err
        assert sorted(p.name for p in scene.work.iterdir()) == ["v.mp4"]


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    require_ffmpeg()
    folder = tmp_path_factory.mktemp("sc17")
    gen_coded_video(folder / "v.mp4", "30", 15, False)
    add_pts_jump(folder / "v.mp4", folder / "jump.mp4", at=225)
    return folder


def test_sc17_cut_needs_constant_fps(tmp_path, videos, capsys):
    assert main(cut_setup(tmp_path, videos / "jump.mp4", report_with(POINTS))) == 2
    assert "fps no constante" in capsys.readouterr().err
    assert not (tmp_path / "work" / "review").exists()


# ------------------------------------------------------------------------------------------ SC18: cadena
def edit_json(path, change) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def relink(work) -> None:
    """Pone en `analyze_params.json` los SHA-256 actuales, para que falle la comprobación siguiente."""
    edit_json(work / "analysis" / "analyze_params.json", lambda d: d["inputs"].update(
        {n: {**d["inputs"][n], "sha256": sha(work / f)}
         for n, f in (("detections", "detections.jsonl"), ("calib", "calib.json"))}))


def other_detections(work) -> None:
    lines = (work / "detections.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (work / "detections.jsonl").write_text("".join(lines[:-1]), encoding="utf-8")


def other_meta(work) -> None:
    lines = (work / "detections.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    head = json.loads(lines[0])
    head["meta"]["detector"]["seed"] = 1
    (work / "detections.jsonl").write_text(json.dumps(head) + "\n" + "".join(lines[1:]), encoding="utf-8")
    relink(work)


def calib_without_source(work) -> None:
    edit_json(work / "calib.json", lambda d: d.pop("source"))
    relink(work)


def rules(section, key):
    def change(work) -> None:
        edit_json(work / "analysis" / "report.json",
                  lambda d: d["meta"]["params"][section]["rules"].__setitem__(
                      key, d["meta"]["params"][section]["rules"][key] + 1))

    return change


CHAIN_BREAKS = {
    "detections cambiado": (other_detections, "otro detections.jsonl"),
    "meta de detections": (other_meta, "meta.detector"),
    "calib cambiado": (lambda w: edit_json(w / "calib.json", lambda d: d.update(x=1)), "otro calib.json"),
    "calib ausente": (lambda w: (w / "calib.json").unlink(), "calib.json"),
    "calib sin source": (calib_without_source, "source"),
    "source distinto de la decisión": (
        lambda w: edit_json(w / "calib_report.json", lambda d: d.update(decision="rejected")), "source"),
    "analyze_params ausente": (lambda w: (w / "analysis" / "analyze_params.json").unlink(), "analyze_params.json"),
    "align_report ausente": (lambda w: (w / "align_report.json").unlink(), "align_report.json"),
    "align_report sin ok": (lambda w: edit_json(w / "align_report.json", lambda d: d.update(ok=False)),
                            "align_report.json"),
    "parámetro del tracker": (lambda w: edit_json(
        w / "analysis" / "analyze_params.json",
        lambda d: d["tracker"].__setitem__(next(iter(d["tracker"])), 12345)), "sección tracker"),
    "puntos desde saques": (  # T-301: un informe de `--points-from serves` no es el de por defecto
        lambda w: edit_json(w / "analysis" / "analyze_params.json",
                            lambda d: d.__setitem__("points_from", "serves")), "points_from"),
    "regla de puntos": (rules("points", "net_band_m"), "reglas de points"),
    "regla de rallies": (rules("rallies", None), "reglas de rallies"),
}


@pytest.mark.parametrize("case", list(CHAIN_BREAKS))
def test_sc18_broken_chain_writes_nothing(tmp_path, videos, capsys, case):
    argv = cut_setup(tmp_path, videos / "v.mp4", report_with(POINTS))
    work = tmp_path / "work"
    change, message = CHAIN_BREAKS[case]
    if case == "regla de rallies":
        doc = json.loads((work / "analysis" / "report.json").read_text(encoding="utf-8"))
        change = rules("rallies", next(iter(doc["meta"]["params"]["rallies"]["rules"])))
    change(work)
    assert main(argv) == 2
    assert message in capsys.readouterr().err
    assert not (work / "review").exists() and not (work / ".review.partial").exists()


def test_sc18_un_points_from_rallies_explicito_es_el_de_por_defecto(tmp_path, videos):
    argv = cut_setup(tmp_path, videos / "v.mp4", report_with(POINTS))
    edit_json(tmp_path / "work" / "analysis" / "analyze_params.json",
              lambda d: d.__setitem__("points_from", "rallies"))
    assert main(argv) == 0


def test_sc18_provenance_and_score_outputs(tmp_path, videos, capsys):
    argv = cut_setup(tmp_path, videos / "v.mp4", report_with(POINTS))
    work, cfg_path = tmp_path / "work", tmp_path / "config.json"
    assert main(argv) == 0
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    review = work / "review"
    provenance = json.loads((review / "points.json").read_text(encoding="utf-8"))["provenance"]
    git = git_info(fx.ROOT)
    assert (provenance["commit"], provenance["dirty"], provenance["calib_source"]) == (git["sha"], git["dirty"],
                                                                                       "pt100")
    assert provenance["sha256"] == {
        "config": sha(cfg_path), "video": sha(videos / "v.mp4"),
        "candidates": cfg["detector"]["candidates_sha256"], "weights": cfg["detector"]["weights_sha256"],
        "pose": cfg["pose"]["sha256"], "detections": sha(work / "detections.jsonl"),
        "calib": sha(work / "calib.json"), "analyze_params": sha(work / "analysis" / "analyze_params.json"),
        "report": sha(work / "analysis" / "report.json"), "clips": sha(review / "clips.sha256")}


def test_sc18_score_out_has_only_aggregates(tmp_path, capsys):
    from test_points_review import MARKS_E, MISSED_E, WINNERS_E, sheet

    review = sheet(tmp_path, WINNERS_E, MARKS_E, MISSED_E)
    out = tmp_path / "score.json"
    argv = ["bench", "points", "score", "--work", str(tmp_path), "--out", str(out)]
    assert main(argv) == 0
    assert "filas de no detectados leídas: 1" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8")
    assert "classes" not in text and not any(f"p{k:03d}" in text for k in range(1, 7))
    doc = json.loads(text)
    classes = json.loads((review / "classes.json").read_text(encoding="utf-8"))
    assert sorted(classes["classes"]) == [f"p{k:03d}" for k in range(1, 7)]
    for d in (doc, classes):
        assert d["label"] == fx.BASE_CONFIG["label"] and "provenance" in d
        assert d["sheet_sha256"] == {n: sha(review / n) for n in (pr.POINTS_NAME, pr.SHEET_NAME, pr.MISSED_NAME)}
        git = git_info(fx.ROOT)
        assert d["git"] == {"commit": git["sha"], "dirty": git["dirty"]}
    assert main(argv) == 0  # una salida anterior de `score` sí se sustituye


@pytest.mark.parametrize("target", ["review/revision.csv", "review/no_detectados.csv", "review/points.json",
                                    "review/classes.json", "notas.txt", "review"])
def test_score_out_never_overwrites_other_files(tmp_path, capsys, target):
    from test_points_review import MARKS_E, WINNERS_E, sheet

    review = sheet(tmp_path, WINNERS_E, MARKS_E)
    (tmp_path / "notas.txt").write_text("del usuario")
    before = {p: p.read_bytes() for p in [*review.iterdir(), tmp_path / "notas.txt"]}
    assert main(["bench", "points", "score", "--work", str(tmp_path), "--out", str(tmp_path / target)]) == 2
    assert capsys.readouterr().out == ""
    assert {p: p.read_bytes() for p in [*review.iterdir(), tmp_path / "notas.txt"]} == before


def test_score_out_in_a_missing_folder_writes_nothing(tmp_path, capsys):
    from test_points_review import MARKS_E, WINNERS_E, sheet

    review = sheet(tmp_path, WINNERS_E, MARKS_E)
    argv = ["bench", "points", "score", "--work", str(tmp_path), "--out", str(tmp_path / "no_existe" / "score.json")]
    assert main(argv) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and "no_existe" in cap.err
    assert not (review / "classes.json").exists() and not (tmp_path / "no_existe").exists()


# ------------------------------------------------------------------------------------------ review/ entera o nada
def test_an_interrupted_cut_leaves_no_review(tmp_path, videos, monkeypatch):
    argv = cut_setup(tmp_path, videos / "v.mp4", report_with(POINTS))
    work = tmp_path / "work"

    def interrupted(folder, doc):
        (folder / pr.SHEET_NAME).write_text("a medias")
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(pr, "write_sheet", interrupted)
        with pytest.raises(KeyboardInterrupt):
            main(argv)
    assert not (work / "review").exists() and not (work / ".review.partial").exists()
    (work / ".review.partial").mkdir()  # restos de un proceso matado a mitad
    (work / ".review.partial" / pr.SHEET_NAME).write_text("a medias")
    assert main(argv) == 0
    assert (work / "review" / pr.SHEET_NAME).read_text(encoding="utf-8-sig").startswith("#")


def test_a_failed_ffmpeg_leaves_no_review(tmp_path, videos, capsys):
    argv = cut_setup(tmp_path, videos / "v.mp4", report_with(POINTS))
    work = tmp_path / "work"
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    with pytest.raises(real.InputError, match="cortar"):
        real.run_cut(cfg, work, config_path=tmp_path / "config.json", ffmpeg=shutil.which("false"))
    assert (work / "cut_error.txt").is_file() and not (work / "review").exists()
    assert main(argv) == 0


def test_cut_does_not_delete_an_unknown_review_folder(tmp_path, videos, capsys):
    argv = cut_setup(tmp_path, videos / "v.mp4", report_with(POINTS))
    (tmp_path / "work" / "review").mkdir()
    (tmp_path / "work" / "review" / "apuntes.txt").write_text("del usuario")
    assert main(argv) == 2
    assert (tmp_path / "work" / "review" / "apuntes.txt").read_text() == "del usuario"
