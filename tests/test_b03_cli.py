"""T-140 · órdenes `check-gt`, `check-data` y `score` de `padel bench b03` (con un `cv2` falso: sin OpenCV en el gate)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, render_frame, scaled_camera

from padel import cli
from padel.bench import b03, b03_cli, b03_result, pt100_ball
from padel.bench import manifest as manm
from padel.detection import ball_data
from padel.sim import simulate_rally

CAM = scaled_camera(1920, 1080)


def coco(points: dict[int, tuple[float, float] | None], n: int | None = None, size=10.0) -> dict:
    n = n if n is not None else max(points) + 1
    images = [{"id": f + 7, "file_name": f"clip_{f:06d}.jpg", "width": 1920, "height": 1080} for f in range(n)]
    anns = [{"id": k + 1, "image_id": f + 7, "category_id": 1,
             "bbox": [p[0] - size / 2, p[1] - size / 2, size, size]}
            for k, (f, p) in enumerate((f, p) for f, p in sorted(points.items()) if p is not None)]
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "ball"}]}


def truth_points(seeds, fps=60.0):
    pts = []
    for s in seeds:
        pts += ball_uv_series(CAM, simulate_rally(s, fps=fps, cam=CAM, detections=False).ball_xyz, border=60)
    return pts


# --- cv2 falso ---------------------------------------------------------------------------------------------------
class FakeCv2(types.SimpleNamespace):
    CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS = 3, 4, 5
    COLOR_BGR2GRAY = 6

    def __init__(self, frames, size=(1920, 1080), fps=30.0):
        super().__init__()
        outer = self

        class Cap:
            def __init__(self, path):
                self.i = 0

            def isOpened(self):
                return True

            def read(self):
                if self.i >= len(frames):
                    return False, None
                f = frames(self.i) if callable(frames) else frames[self.i]
                self.i += 1
                return True, f

            def get(self, prop):
                return {3: size[0], 4: size[1], 5: fps}[prop]

            def release(self):
                pass

        outer.VideoCapture = Cap
        outer.cvtColor = lambda f, code: f


class Lazy:
    """Secuencia de fotogramas renderizados bajo demanda (el clip entero no cabe en memoria)."""

    def __init__(self, uv):
        self.uv = uv

    def __len__(self):
        return len(self.uv)

    def __call__(self, i):
        return (render_frame(1920, 1080, self.uv[i], noise=0.0, background=0.3) * 255).astype(np.uint8)


# --- check-gt --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def clip():
    uv = truth_points((2, 6))
    pts = {f: p for f, p in enumerate(uv) if p is not None}
    return uv, pts


def test_check_gt_pasa_con_la_gt_correcta_y_falla_con_la_desfasada(clip, tmp_path, monkeypatch, capsys):
    uv, pts = clip
    monkeypatch.setitem(sys.modules, "cv2", FakeCv2(Lazy(uv)))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"video falso")
    good = tmp_path / "good_ball.json"
    good.write_text(json.dumps(coco(pts, n=len(uv))))
    shifted = tmp_path / "shifted_ball.json"
    shifted.write_text(json.dumps(coco({f - 5: p for f, p in pts.items() if f >= 5}, n=len(uv))))
    out = tmp_path / "out"
    assert b03_cli.check_gt(video, good, gt_version="17020011", clip="FinalF_1", out=out) == 0
    doc = json.loads((out / "gt_check_FinalF_1_17020011.json").read_text())
    assert doc["passed"] and doc["gt_sha256"] == hashlib.sha256(good.read_bytes()).hexdigest()
    assert doc["video_sha256"] == hashlib.sha256(b"video falso").hexdigest()
    assert doc["measure"]["global"]["0"]["hit"] >= 0.7 and doc["sample"]["size"] > 0
    assert b03_cli.check_gt(video, shifted, gt_version="14653706", clip="FinalF_1", out=out) == 1
    bad = json.loads((out / "gt_check_FinalF_1_14653706.json").read_text())
    assert not bad["passed"] and bad["failures"]
    assert "NO PASA" in capsys.readouterr().out
    b03_result.require_gt_check(doc, video_sha256=doc["video_sha256"], gt_sha256=doc["gt_sha256"])
    with pytest.raises(ValueError):
        b03_result.require_gt_check(bad, video_sha256=bad["video_sha256"], gt_sha256=bad["gt_sha256"])


def test_los_recortes_reunidos_en_una_pasada_son_los_del_acceso_directo(clip):
    uv, pts = clip
    boxes = {t: (p[0], p[1], 10.0, 10.0) for t, p in pts.items()}
    sample = ball_data.select_sample(pts, len(uv), per_segment=3)
    need = ball_data.required_patches(boxes, sample, (1920, 1080))
    assert sample and all(0 <= f for f in need) and max(need) <= len(uv) + 17
    t = sample[0][1]
    win = ball_data.patch_window(*boxes[t][:2], (1920, 1080))
    assert win in need[t] and win in need[t + 15 + 2]


# --- check-data ------------------------------------------------------------------------------------------------
def test_check_data_cuenta_por_decodificacion_y_detecta_discrepancias(tmp_path, monkeypatch):
    frames = [np.full((36, 64), i, np.uint8) for i in range(7)]
    monkeypatch.setitem(sys.modules, "cv2", FakeCv2(frames, size=(64, 36), fps=30.0))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"abc")
    sha = hashlib.sha256(b"abc").hexdigest()
    ok = ball_data.check_data(video, {"sha256": sha, "width": 64, "height": 36, "fps": 30.0, "frames": 7})
    assert ok["errors"] == [] and ok["decoded_frames"] == 7
    bad = ball_data.check_data(video, {"sha256": "0" * 64, "width": 1920, "height": 1080, "fps": 25.0, "frames": 9})
    assert len(bad["errors"]) == 4 and any("fotogramas decodificados 7 ≠ 9" in e for e in bad["errors"])


def test_comparacion_de_etiquetas_por_carpeta_y_zip(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "x_ball.json").write_text(json.dumps(coco({0: (10.0, 10.0)}, n=3)))
    (a / "solo_a.json").write_text("{}")
    (b / "x_ball.json").write_text(json.dumps(coco({0: (12.0, 10.0)}, n=3)))
    with zipfile.ZipFile(tmp_path / "b.zip", "w") as z:
        z.write(b / "x_ball.json", "labels/x_ball.json")
    la, lb = b03_cli._label_files(a), b03_cli._label_files(tmp_path / "b.zip")
    assert set(la) == {"x_ball.json", "solo_a.json"} and set(lb) == {"x_ball.json"}
    assert lb["x_ball.json"] == b03_cli._label_files(b)["x_ball.json"]
    d = pt100_ball.diff_ball(pt100_ball.load_ball(a / "x_ball.json"), pt100_ball.load_ball(b / "x_ball.json"))
    assert d["moved_centres"] == 1 and d["moved_max_px"] == pytest.approx(2.0)


# --- score ---------------------------------------------------------------------------------------------------------
N_VAL = 12000
N_TEST_SEEDS = (0, 1, 5, 9)


def _cands(rng, pts, frames):
    out = {}
    for f in frames:
        p = pts[f]
        fc = []
        if p is not None and rng.random() > 0.1:
            fc.append((p[0] + rng.normal(0, 1.5), p[1] + rng.normal(0, 1.5), 0.7 + 0.2 * rng.random()))
        if rng.random() < 0.15:
            fc.append((float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080)), 0.2 + 0.3 * rng.random()))
        out[f] = fc
    return out


@pytest.fixture()
def score_env(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    (root / "labels").mkdir(parents=True)
    base = truth_points((2, 6, 7))
    val_pts = [base[f % len(base)] for f in range(N_VAL)]
    test_pts = truth_points(N_TEST_SEEDS)
    for cid, pts in (("F", val_pts), ("M", test_pts)):
        (root / "labels" / f"{cid}_ball.json").write_text(json.dumps(coco(dict(enumerate(pts)), n=len(pts))))
        for kind in ("homography", "pose"):
            (root / "labels" / f"{cid}_{kind}.json").write_text(json.dumps({"k": kind}))
    spec = {"schema": manm.SPEC_SCHEMA, "set": "PT100-t-FM", "version": "v1", "split_unit": "match", "clips": [
        {"id": cid, "unit": f"match-{cid}", "split": sp, "frames": [0, 99], "video": None,
         "labels": [f"labels/{cid}_{k}.json" for k in ("ball", "homography", "pose")]}
        for cid, sp in (("F", "train"), ("M", "test"))]}
    sp = root / "spec.json"
    sp.write_text(json.dumps(spec))
    man = manm.freeze(manm.load_spec(sp, root), root, phash=False)
    mp = manm.write_manifest(man, tmp_path / "manifests")
    run = tmp_path / "run"
    run.mkdir()
    blocks = b03.validation_blocks(N_VAL)["val"]
    _, val_idx = b03.split_indices(N_VAL)
    head = {"image_size": [1920, 1080], "cuts": []}
    val_frames = [f for a, b in blocks for f in range(a, b)]
    (run / "candidates_val.jsonl.gz").write_bytes(b03_result.dump_candidates(
        {**head, "clip": "F", "n_frames": N_VAL, "video_sha256": "a" * 64}, _cands(rng, val_pts, val_frames)))
    (run / "candidates_test.jsonl.gz").write_bytes(b03_result.dump_candidates(
        {**head, "clip": "M", "n_frames": len(test_pts), "video_sha256": "b" * 64},
        {f: (None if f in (0, len(test_pts) - 1) else c) for f, c in _cands(rng, test_pts, range(len(test_pts))).items()}))
    status = {"n_frames_val_clip": N_VAL, "val_blocks": [list(b) for b in blocks],
              "val_indices_sha256": hashlib.sha256(val_idx.astype("<i8").tobytes()).hexdigest(),
              "train_clips": [{"id": "F", "unit": "match-F", "video_sha256": "a" * 64}],
              "train_manifest": "PT100-t-FM@v1", "weights_sha256": "c" * 64, "epochs_done": 3, "epoch_chosen": 2,
              "batch": 8, "status": "complete"}
    (run / "train_status.json").write_text(json.dumps(status))
    for cid, vsha, gsha in (("F", "a" * 64, val_pts), ("M", "b" * 64, test_pts)):
        gt_sha = hashlib.sha256((root / "labels" / f"{cid}_ball.json").read_bytes()).hexdigest()
        (tmp_path / f"gtc_{cid}.json").write_text(json.dumps({"passed": True, "video_sha256": vsha, "gt_sha256": gt_sha}))
    return types.SimpleNamespace(root=root, run=run, spec=sp, manifest=mp, tmp=tmp_path, status=status)


def _argv(e, out):
    return ["bench", "b03", "score", "--run-dir", str(e.run), "--fold", "FM", "--conjunto", "PT100-M",
            "--model", "wasb@288x512", "--val-gt", str(e.root / "labels/F_ball.json"),
            "--test-gt", str(e.root / "labels/M_ball.json"), "--gt-check-val", str(e.tmp / "gtc_F.json"),
            "--gt-check-test", str(e.tmp / "gtc_M.json"), "--manifest", str(e.manifest), "--spec", str(e.spec),
            "--data-root", str(e.root), "--dataset", "PT100-t-FM@v1", "--gt-version", "17020011",
            "--gt-rel", "labels/M_ball.json", "--host", "mac", "--out", str(out)]


def test_score_escribe_una_fila_por_seleccion_con_lo_pedido(score_env, tmp_path, capsys):
    out = tmp_path / "res"
    assert cli.main(_argv(score_env, out)) == 0
    files = sorted(out.glob("*.json"))
    assert len(files) == 2 and {"raw" in f.name or "tracker" in f.name for f in files} == {True}
    for f in files:
        res = json.loads(f.read_text())
        assert res["suite"] == "B-03-PT100-M-FM" and res["status"] in {"incomplete", "invalid_environment"}
        assert res["metrics"]["ball_f1@8px[f1opt]"]["value"] > 0.5
        assert res["fold"] == "FM" and res["training"]["epoch_chosen"] == 2 and res["gt"]["version"] == "17020011"
        assert res["candidates_sha256"] and res["video_sha256"] == "b" * 64 and res["gt_check_sha256"]
        assert res["windows"]["test_without_window"] == 2
        assert str(score_env.root) not in f.read_text()
    assert {json.loads(f.read_text())["selection"]["mode"] for f in files} == {"raw", "tracker"}


def test_score_sin_gt_check_aprobado_no_escribe_resultado(score_env, tmp_path, capsys):
    gtc = score_env.tmp / "gtc_M.json"
    d = json.loads(gtc.read_text())
    d["passed"] = False
    d["failures"] = ["hit(0) = 0.2"]
    gtc.write_text(json.dumps(d))
    out = tmp_path / "res"
    assert cli.main(_argv(score_env, out)) == 2
    assert not out.exists() or not list(out.glob("*.json"))
    assert "gt_check no aprobado" in capsys.readouterr().err


def test_score_rechaza_test_entre_los_clips_de_entrenamiento_y_indices_de_validacion_ajenos(score_env, tmp_path):
    st = score_env.status
    bad = {**st, "train_clips": [{"id": "M", "unit": "match-M", "video_sha256": "b" * 64}]}
    (score_env.run / "train_status.json").write_text(json.dumps(bad))
    assert cli.main(_argv(score_env, tmp_path / "r1")) == 2
    bad = {**st, "val_indices_sha256": "0" * 64}
    (score_env.run / "train_status.json").write_text(json.dumps(bad))
    assert cli.main(_argv(score_env, tmp_path / "r2")) == 2


def test_score_es_determinista(score_env, tmp_path):
    outs = []
    for k in range(2):
        out = tmp_path / f"r{k}"
        assert cli.main(_argv(score_env, out)) == 0
        outs.append({f.name.split("_", 1)[1]: json.loads(f.read_text())["metrics"] for f in sorted(out.glob("*.json"))})
    assert outs[0] == outs[1]


def test_sc_k6_score_dentro_de_la_tanda_es_el_mismo_que_suelto(score_env, tmp_path, monkeypatch):
    """`score` real, ejecutado por la tanda con `{out}` sustituido y `--max-minutes` añadido, = `score` suelto."""
    import shutil
    from datetime import datetime

    from padel.bench import b03_batch

    monkeypatch.chdir(tmp_path)
    loose = tmp_path / "loose"
    assert cli.main(_argv(score_env, loose)) == 0

    shutil.copytree(score_env.run, tmp_path / "out" / "m1")  # lo que `train` y `predict` dejaron en {out}/<id>
    step = ["score", *_argv(score_env, "{out}")[3:]]
    step[step.index("--run-dir") + 1] = "{out}"
    plan = tmp_path / "plans" / "p.json"
    plan.parent.mkdir()
    plan.write_text(json.dumps({"plan": "k6", "shared": [], "jobs": [{"id": "m1", "steps": [step]}]}))

    def in_process(args, log, timeout_s):
        assert "--max-minutes" in args and "--resume" not in args
        return cli.main(["bench", "b03", *args]), False

    code = b03_batch.run_batch("plans/p.json", tmp_path / "data", tmp_path / "out", 90.0, run_step=in_process,
                               clock=lambda: 0.0, now=lambda: datetime(2026, 12, 18), home=tmp_path / "h", commit="x",
                               echo=lambda s: None)
    assert code == 0
    summ = json.loads((tmp_path / "out" / "batch_summary.json").read_text())
    files = summ["steps"][0]["files"]
    results = sorted(k for k in files if k.endswith(".json") and "B-03" in k)
    assert len(results) == 2
    for name in results:
        assert hashlib.sha256((tmp_path / "out" / "m1" / name).read_bytes()).hexdigest() == files[name]
        a = json.loads((tmp_path / "out" / "m1" / name).read_text())
        b = json.loads((loose / name).read_text())
        assert a == b


def test_el_gate_no_importa_opencv_ni_torch_al_cargar_los_modulos():
    import subprocess

    code = ("import sys, padel.cli, padel.bench.b03_cli, padel.bench.b03_result;"
            "assert 'cv2' not in sys.modules and 'torch' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent, check=False)
    assert r.returncode == 0


def test_sc_rp12_score_lleva_stop_reason_host_device_y_el_tope(score_env, tmp_path):
    new = {"stop_reason": "30 épocas", "host": "runpod", "device": "NVIDIA GeForce RTX 4090", "wall_cap_h": 26.0,
           "wall_cap_default_h": 12.0, "wall_cap_reason": "ampliado de 12 h"}
    (score_env.run / "train_status.json").write_text(json.dumps({**score_env.status, **new}))
    out = tmp_path / "new"
    assert cli.main(_argv(score_env, out)) == 0
    for f in out.glob("*.json"):
        tr = json.loads(f.read_text())["training"]
        assert all(tr[k] == v for k, v in new.items())
    (score_env.run / "train_status.json").write_text(json.dumps(score_env.status))  # anterior a RP8
    out = tmp_path / "old"
    assert cli.main(_argv(score_env, out)) == 0
    for f in out.glob("*.json"):
        tr = json.loads(f.read_text())["training"]
        assert tr["wall_cap_h"] is None and tr["wall_cap_default_h"] is None and tr["wall_cap_reason"] is None
        assert tr["stop_reason"] is None and tr["host"] is None and tr["device"] is None


def test_sc_m2_score_copia_ema_de_train_status_y_es_null_si_no_esta(score_env, tmp_path):
    (score_env.run / "train_status.json").write_text(json.dumps({**score_env.status, "ema": False}))
    out = tmp_path / "con"
    assert cli.main(_argv(score_env, out)) == 0
    for f in out.glob("*.json"):
        assert json.loads(f.read_text())["training"]["ema"] is False
    (score_env.run / "train_status.json").write_text(json.dumps(score_env.status))  # anterior a T-286
    out = tmp_path / "sin"
    assert cli.main(_argv(score_env, out)) == 0
    for f in out.glob("*.json"):
        assert json.loads(f.read_text())["training"]["ema"] is None
