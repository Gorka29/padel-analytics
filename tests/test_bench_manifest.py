"""Tests de los manifiestos congelados y del control de fuga (T-131, SC1-SC7)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_bench_phash import degrade, synth

from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.cli import main
from padel.detections_io import DetectionsHeader, write_detections
from padel.types import BallDetection, FrameDetections

FPS = 30.0


def build_set(root: Path, units=(("final-F", "train"), ("final-M", "test"))) -> dict:
    """2 unidades × 3 clips; vídeo de 4 KiB aleatorio y 1-2 ficheros de etiquetas por clip."""
    rng = np.random.default_rng(7)
    clips = []
    for unit, split in units:
        for k in range(3):
            cid = f"{unit[-1]}-r{k}"
            video = f"videos/{unit}_{k}.mp4"
            labels = [f"labels/{cid}_a.jsonl"] + ([f"labels/{cid}_b.jsonl"] if k == 1 else [])
            (root / "videos").mkdir(parents=True, exist_ok=True)
            (root / "labels").mkdir(parents=True, exist_ok=True)
            (root / video).write_bytes(rng.integers(0, 256, 4096, dtype=np.uint8).tobytes())
            for lab in labels:
                (root / lab).write_text(json.dumps({"clip": cid, "file": lab}) + "\n")
            clips.append({"id": cid, "unit": unit, "split": split, "frames": [k * 100, k * 100 + 59],
                          "video": video, "labels": labels})
    return {"schema": manm.SPEC_SCHEMA, "set": "PT100-FM", "version": "v1", "split_unit": "match",
            "phash_step": 10, "clips": clips}


def write_spec(path: Path, spec: dict) -> Path:
    path.write_text(json.dumps(spec))
    return path


@pytest.fixture
def ds(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    spec = build_set(root)
    return root, spec, write_spec(tmp_path / "spec.json", spec), tmp_path


def freeze_cli(spec_path, root, out, *extra):
    return main(["bench", "manifest", "freeze", "--spec", str(spec_path), "--root", str(root),
                 "--out", str(out), *extra])


def verify_cli(man, spec_path, root):
    return main(["bench", "manifest", "verify", "--manifest", str(man), "--spec", str(spec_path),
                 "--root", str(root)])


def frames_source():
    """Fotogramas sintéticos distintos por (clip, índice)."""
    def src(clip, root):
        for idx in manm.sample_indices(clip, 10):
            seed = (ord(clip.id[0]) * 7919 + hash_int(clip.id) * 131 + idx) % 100000
            yield idx, synth(seed)
    return src


def hash_int(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:6], 16)


# ----------------------------------------------------------------- SC1 / SC1b


def test_freeze_is_byte_identical_and_never_overwrites(ds):
    root, spec, sp, tmp = ds
    assert freeze_cli(sp, root, tmp / "o1", "--no-phash") == 0
    assert freeze_cli(sp, root, tmp / "o2", "--no-phash") == 0
    a = (tmp / "o1" / "PT100-FM@v1.json").read_bytes()
    assert a == (tmp / "o2" / "PT100-FM@v1.json").read_bytes()
    assert freeze_cli(sp, root, tmp / "o1", "--no-phash") == 0  # idempotente
    assert (tmp / "o1" / "PT100-FM@v1.json").read_bytes() == a
    assert sorted(p.name for p in (tmp / "o1").iterdir()) == ["PT100-FM@v1.json"]  # sin temporales
    spec["clips"][0]["frames"] = [0, 58]
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o1", "--no-phash") == 1
    assert (tmp / "o1" / "PT100-FM@v1.json").read_bytes() == a  # intacto


def test_manifest_content(ds):
    root, spec, sp, tmp = ds
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 0
    text = (tmp / "o" / "PT100-FM@v1.json").read_text()
    m = json.loads(text)
    assert m["split_unit"] == "match" and m["phash"] is None
    assert [c["id"] for c in m["clips"]] == sorted(c["id"] for c in spec["clips"])
    for c in m["clips"]:
        assert set(c) == {"id", "unit", "split", "frames", "video", "labels"}
        for e in [c["video"], *c["labels"]]:
            data = (root / e["path"]).read_bytes()
            assert e["sha256"] == hashlib.sha256(data).hexdigest() and e["bytes"] == len(data)
    assert str(root) not in text and str(tmp) not in text  # sin rutas absolutas


# ----------------------------------------------------------------- SC2 / SC3


def mutate_video(root, spec):
    p = root / spec["clips"][0]["video"]
    b = bytearray(p.read_bytes())
    b[100] ^= 1
    p.write_bytes(bytes(b))
    return spec["clips"][0]["video"]


def mutate_labels(root, spec):
    rel = spec["clips"][4]["labels"][1]
    p = root / rel
    b = bytearray(p.read_bytes())
    b[3] ^= 1
    p.write_bytes(bytes(b))
    return rel


def delete_file(root, spec):
    rel = spec["clips"][2]["labels"][0]
    (root / rel).unlink()
    return rel


def add_clip(root, spec):
    c = dict(spec["clips"][0], id="F-extra")
    spec["clips"].append(c)
    return "F-extra"


def change_frames(root, spec):
    spec["clips"][3]["frames"] = [spec["clips"][3]["frames"][0], spec["clips"][3]["frames"][1] + 1]
    return spec["clips"][3]["id"]


def test_verify_passes_on_intact_set(ds, capsys):
    root, _, sp, tmp = ds
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 0
    capsys.readouterr()
    man = tmp / "o" / "PT100-FM@v1.json"
    assert manm.verify(man, sp, root) == []
    assert verify_cli(man, sp, root) == 0
    assert "pHash" in capsys.readouterr().err  # aviso por phash null


@pytest.mark.parametrize("mutation", [mutate_video, mutate_labels, delete_file, add_clip,
                                      change_frames])
def test_verify_detects_each_mutation(ds, capsys, mutation):
    root, spec, sp, tmp = ds
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 0
    capsys.readouterr()
    needle = mutation(root, spec)
    write_spec(sp, spec)
    assert verify_cli(tmp / "o" / "PT100-FM@v1.json", sp, root) == 1
    err = capsys.readouterr().err
    assert needle in err  # nombra el clip o el fichero mutado


# ----------------------------------------------------------------- SC4


def test_unit_leak_is_rejected(ds, capsys):
    root, spec, sp, tmp = ds
    spec["clips"][3]["unit"] = "final-F"  # un clip de test con la unidad de train
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 1
    err = capsys.readouterr().err
    assert "final-F" in err and "train" in err and "test" in err
    assert not (tmp / "o").exists() or not list((tmp / "o").iterdir())


def test_same_video_in_two_splits_is_rejected(ds, capsys):
    root, spec, sp, tmp = ds
    shutil.copy(root / spec["clips"][0]["video"], root / spec["clips"][3]["video"])
    spec["clips"][3]["unit"] = "otro-partido"
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 1
    err = capsys.readouterr().err
    assert "mismo vídeo" in err and spec["clips"][0]["video"] in err and "test" in err
    assert not (tmp / "o").exists() or not list((tmp / "o").iterdir())


# ----------------------------------------------------------------- SC5 / SC6


def test_freeze_with_phash_records_counts(ds):
    root, _spec, sp, _tmp = ds
    man = manm.freeze(manm.load_spec(sp, root), root, frames=frames_source())
    ph = man["phash"]
    assert ph["frames_hashed"] == {"train": 18, "test": 18} and ph["flat_skipped"] == 0
    assert ph["max_hamming"] == 6 and ph["bits"] == 64 and "hashes" not in json.dumps(ph)


def test_freeze_rejects_near_duplicate_across_splits(ds):
    root, spec, sp, _tmp = ds
    dup = degrade(synth(424242), 3)  # copia degradada de un fotograma de train
    train_clip = spec["clips"][0]["id"]
    base = frames_source()

    def src(clip, r):
        yield from base(clip, r)
        if clip.id == train_clip:
            yield 50, synth(424242)
        if clip.id == spec["clips"][3]["id"]:
            yield 50, dup

    with pytest.raises(manm.ManifestError) as ei:
        manm.freeze(manm.load_spec(sp, root), root, frames=src)
    msg = "\n".join(ei.value.problems)
    assert f"train/{train_clip}@50" in msg and f"test/{spec['clips'][3]['id']}@50" in msg
    assert "Hamming" in msg and "1 pares" in msg


def test_cli_rejects_near_duplicate(ds, capsys, monkeypatch):
    root, spec, sp, tmp = ds
    base = frames_source()
    test_clip = spec["clips"][3]["id"]

    def src(clip, r):
        yield from base(clip, r)
        if clip.id == spec["clips"][0]["id"]:
            yield 50, synth(99)
        if clip.id == test_clip:
            yield 50, degrade(synth(99), 1)

    monkeypatch.setattr(manm, "video_frames", lambda c, r, step=10: src(c, r))
    assert freeze_cli(sp, root, tmp / "o") == 1
    assert "casi-duplicado" in capsys.readouterr().err
    assert not (tmp / "o").exists() or not list((tmp / "o").iterdir())


def test_flat_frames_do_not_cause_leaks(ds):
    root, _spec, sp, _tmp = ds
    base = frames_source()

    def src(clip, r):
        yield from base(clip, r)
        yield clip.frames[0], np.zeros((360, 640), np.uint8)  # fundido a negro

    man = manm.freeze(manm.load_spec(sp, root), root, frames=src)
    assert man["phash"]["flat_skipped"] == 6


# ----------------------------------------------------------------- spec y rutas


@pytest.mark.parametrize("bad", ["/etc/passwd", "../fuera.mp4", "a/../../b", "a\\b"])
def test_paths_outside_root_are_rejected(ds, bad):
    root, spec, sp, tmp = ds
    spec["clips"][0]["video"] = bad
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 2


def test_symlink_escaping_root_is_rejected(ds):
    root, spec, sp, tmp = ds
    outside = tmp / "outside.mp4"
    outside.write_bytes(b"x")
    (root / "videos" / "link.mp4").symlink_to(outside)
    spec["clips"][0]["video"] = "videos/link.mp4"
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 2


@pytest.mark.parametrize("edit", [
    lambda s: s["clips"][0].update(frames=[5, 2]),
    lambda s: s["clips"][0].update(frames=[-1, 2]),
    lambda s: s["clips"][0].update(labels=[]),
    lambda s: s["clips"][0].update(split="dev"),
    lambda s: s["clips"][1].update(id=s["clips"][0]["id"]),
    lambda s: s.update(version="1"),
    lambda s: s.update(set="a/b"),
    lambda s: s.update(split_unit="game"),
    lambda s: s.update(phash_step=0),
    lambda s: s.update(schema="otra"),
])
def test_invalid_specs_exit_2(ds, edit, capsys):
    root, spec, sp, tmp = ds
    edit(spec)
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 2
    assert "error:" in capsys.readouterr().err


def test_missing_file_at_freeze_names_it_and_broken_json(ds, capsys):
    root, spec, sp, tmp = ds
    (root / spec["clips"][0]["video"]).unlink()
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 2
    assert spec["clips"][0]["video"] in capsys.readouterr().err
    sp.write_text("{roto")
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 2


# ----------------------------------------------------------------- video_frames (ffmpeg real)


def test_video_frames_samples_with_ffmpeg(tmp_path):
    from test_video import require_ffmpeg
    require_ffmpeg()
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=160x90:rate=30", "-frames:v", "30", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(v)], check=True)
    clip = manm.Clip("c", "u", "train", (0, 29), "v.mp4", ("l.jsonl",))
    got = list(manm.video_frames(clip, tmp_path, 10))
    assert [i for i, _ in got] == [0, 10, 20]
    assert got[0][1].shape == (90, 160, 3)
    with pytest.raises(manm.SpecError, match="acaba antes"):
        list(manm.video_frames(manm.Clip("c", "u", "train", (0, 99), "v.mp4", ("l",)), tmp_path, 10))


# ----------------------------------------------------------------- SC7


@pytest.fixture
def score_env(tmp_path, monkeypatch):
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: {"sha": "a" * 40, "dirty": False})
    root = tmp_path / "data"
    root.mkdir()
    spec = build_set(root)
    gt_rel = spec["clips"][3]["labels"][0]  # clip de test
    frames = [FrameDetections(k, k / FPS, [], BallDetection(100.0 + k, 200.0 + k, 1.0))
              for k in range(20)]
    hdr = DetectionsHeader(fps=FPS, image_size=(1280, 720))
    write_detections(root / gt_rel, hdr, frames)
    write_detections(tmp_path / "pred.jsonl", hdr, frames)
    sp = write_spec(tmp_path / "spec.json", spec)
    return root, spec, sp, tmp_path, root / gt_rel


def run_score(env, out_name, *, dataset="PT100-FM@v1", manifest=True, gt=None, extra=()):
    root, _, sp, tmp, gt_path = env
    argv = ["bench", "score", "--gt", str(gt or gt_path), "--pred", str(tmp / "pred.jsonl"),
            "--suite", "ball@v1", "--dataset", dataset, "--model", "m", "--host", "h",
            "--components", "ball", "--out", str(tmp / out_name)]
    if manifest:
        argv += ["--manifest", str(tmp / "man" / "PT100-FM@v1.json"), "--spec", str(sp),
                 "--data-root", str(root)]
    assert main(argv + list(extra)) == 0
    (p,) = (tmp / out_name).iterdir()
    return json.loads(p.read_text())


def freeze_with_phash(env):
    root, _, sp, tmp, _ = env
    shutil.rmtree(tmp / "man", ignore_errors=True)
    man = manm.freeze(manm.load_spec(sp, root), root, frames=frames_source())
    manm.write_manifest(man, tmp / "man")


def test_score_valid_with_verified_manifest(score_env):
    freeze_with_phash(score_env)
    res = run_score(score_env, "r")
    assert res["status"] == "valid", res["notes"]
    assert "no verificado" not in res["notes"]


def test_score_without_manifest_is_incomplete_as_before(score_env):
    res = run_score(score_env, "r", manifest=False)
    assert res["status"] == "incomplete" and "manifiesto no verificado (T-131)" in res["notes"]


def test_score_invalid_manifest_when_video_modified(score_env):
    freeze_with_phash(score_env)
    root, spec, *_ = score_env
    p = root / spec["clips"][0]["video"]
    b = bytearray(p.read_bytes())
    b[0] ^= 1
    p.write_bytes(bytes(b))
    res = run_score(score_env, "r")
    assert res["status"] == "invalid_manifest"
    vid = spec["clips"][0]["video"]
    assert f"SHA-256 de {vid} no coincide (vídeo modificado)" in res["notes"]


def test_score_incomplete_without_phash(score_env):
    root, _, sp, tmp, _ = score_env
    shutil.rmtree(tmp / "man", ignore_errors=True)
    assert freeze_cli(sp, root, tmp / "man", "--no-phash") == 0
    res = run_score(score_env, "r")
    assert res["status"] == "incomplete" and "sin control pHash" in res["notes"]


def test_score_invalid_manifest_wrong_dataset_or_foreign_gt(score_env):
    freeze_with_phash(score_env)
    res = run_score(score_env, "r1", dataset="OTRO@v1")
    assert res["status"] == "invalid_manifest" and "dataset" in res["notes"]
    root, spec, _sp, tmp, _gt = score_env
    train_gt = root / spec["clips"][0]["labels"][0]  # etiqueta de train, no de test
    hdr = DetectionsHeader(fps=FPS, image_size=(1280, 720))
    write_detections(tmp / "otro_gt.jsonl", hdr,
                     [FrameDetections(k, k / FPS, [], BallDetection(5.0 + k, 7.0, 1.0))
                      for k in range(20)])
    res = run_score(score_env, "r2", gt=tmp / "otro_gt.jsonl")
    assert res["status"] == "invalid_manifest" and "GT" in res["notes"]
    res = run_score(score_env, "r3", extra=["--split", "train"])
    assert res["status"] == "invalid_manifest" and "GT" in res["notes"]
    assert train_gt.exists()


def test_score_metrics_unchanged_with_verified_manifest(score_env):
    """SC5: árbol limpio + manifiesto verificado → valid y métricas idénticas a `score.score`."""
    from padel.bench import score as scorem
    freeze_with_phash(score_env)
    res = run_score(score_env, "r")
    _, _, _, tmp, gt = score_env
    ref, _ = scorem.score(gt, tmp / "pred.jsonl", components=["ball"], seed=0)
    assert res["status"] == "valid"
    assert set(ref) <= set(res["metrics"])
    for k, v in ref.items():
        got = res["metrics"][k]
        assert got["value"] == pytest.approx(v["value"], abs=1e-9)
        if v.get("ci95") is not None:
            assert got["ci95"] == pytest.approx(v["ci95"], abs=1e-9)


def test_score_split_not_test_is_incomplete(score_env):
    """SC6: --split train con un GT de train que sí está en el manifiesto → incomplete (ADR-018)."""
    freeze_with_phash(score_env)
    root, spec, _sp, _tmp, _gt = score_env
    train_gt = root / spec["clips"][0]["labels"][0]
    hdr = DetectionsHeader(fps=FPS, image_size=(1280, 720))
    frames = [FrameDetections(k, k / FPS, [], BallDetection(100.0 + k, 200.0 + k, 1.0))
              for k in range(20)]
    write_detections(train_gt, hdr, frames)
    # el GT cambió → el manifiesto debe volver a congelarse con él
    freeze_with_phash(score_env)
    res = run_score(score_env, "r", gt=train_gt, extra=["--split", "train"])
    assert res["status"] == "incomplete", res["notes"]
    assert resm.split_reason("train") in res["notes"]


def test_score_unreadable_manifest_exits_2_without_result(score_env, capsys):
    """ADR-019: un manifiesto ilegible es un error de uso: stderr, salida 2 y ningún resultado."""
    root, _, sp, tmp, gt = score_env
    (tmp / "man").mkdir()
    (tmp / "man" / "PT100-FM@v1.json").write_bytes(b"\xff\xfe basura {{{")
    out = tmp / "sin_resultado"
    rc = main(["bench", "score", "--gt", str(gt), "--pred", str(tmp / "pred.jsonl"),
               "--suite", "ball@v1", "--dataset", "PT100-FM@v1", "--model", "m", "--host", "h",
               "--components", "ball", "--out", str(out),
               "--manifest", str(tmp / "man" / "PT100-FM@v1.json"), "--spec", str(sp),
               "--data-root", str(root)])
    assert rc == 2
    assert capsys.readouterr().err.startswith("error:")
    assert not out.exists() or list(out.iterdir()) == []


def test_score_manifest_with_leak_is_invalid_leak(score_env):
    """Un clip de train repetido en test en el manifiesto → invalid_leak (antes `incomplete`)."""
    freeze_with_phash(score_env)
    tmp = score_env[3]
    mp = tmp / "man" / "PT100-FM@v1.json"
    man = json.loads(mp.read_text())
    leaked = next(c for c in man["clips"] if c["split"] == "train")
    leaked["split"] = "test"  # misma unidad y mismo vídeo en train y test
    mp.write_text(json.dumps(man))
    res = run_score(score_env, "r")
    assert res["status"] == "invalid_leak"
    assert "fuga" in res["notes"]


def test_score_manifest_requires_spec_and_data_root(score_env):
    _root, _, _sp, tmp, gt = score_env
    with pytest.raises(SystemExit) as e:
        main(["bench", "score", "--gt", str(gt), "--pred", str(tmp / "pred.jsonl"), "--suite", "x",
              "--dataset", "d", "--model", "m", "--host", "h", "--manifest", "m.json"])
    assert e.value.code == 2


# ----------------------------------------------------------------- ronda de revisión


@pytest.mark.parametrize("kind", ["vacia", "plana", "un_split"])
def test_freeze_refuses_phash_that_hashed_nothing(ds, kind):
    root, _spec, sp, _tmp = ds
    base = frames_source()

    def src(clip, r):
        if kind == "vacia":
            return
        if kind == "plana" or clip.split == "test":
            for idx in manm.sample_indices(clip, 10):
                yield idx, np.zeros((360, 640), np.uint8)
        else:
            yield from base(clip, r)

    with pytest.raises(manm.ManifestError):
        manm.freeze(manm.load_spec(sp, root), root, frames=src)


def test_freeze_refuses_clip_without_frames(ds):
    root, spec, sp, _tmp = ds
    base = frames_source()
    skipped = spec["clips"][1]["id"]

    def src(clip, r):
        if clip.id != skipped:
            yield from base(clip, r)

    with pytest.raises(manm.ManifestError, match=skipped):
        manm.freeze(manm.load_spec(sp, root), root, frames=src)


def handmade(ds, edit):
    root, _spec, sp, tmp = ds
    man = manm.freeze(manm.load_spec(sp, root), root, frames=frames_source())
    edit(man)
    path = tmp / "hand.json"
    path.write_text(manm.canonical_json(man))
    return path, sp, root


def test_verify_rejects_handmade_leak_and_bogus_phash(ds, capsys):
    def leak(m):
        m["clips"][3]["unit"] = m["clips"][0]["unit"]
        m["phash"] = {"x": 1}

    path, sp, root = handmade(ds, leak)
    spec = ds[1]
    spec["clips"][3]["unit"] = spec["clips"][0]["unit"]
    write_spec(sp, spec)
    probs = manm.verify(path, sp, root)
    assert any("fuga" in p for p in probs) and any("phash" in p for p in probs)
    assert verify_cli(path, sp, root) == 1


def test_verify_rejects_empty_frames_hashed(ds):
    path, sp, root = handmade(ds, lambda m: m["phash"].update(frames_hashed={"train": 3}))
    assert any("test" in p for p in manm.verify(path, sp, root))


@pytest.mark.parametrize("edit", [
    lambda m: m["clips"].__setitem__(0, 5),
    lambda m: m["clips"][0].update(video={"path": 3}),  # T-132: `video: null` ya es legal (clip sin vídeo)
    lambda m: m["clips"][0].pop("video"),
    lambda m: m["clips"][0].update(labels=[{"path": 3}]),
    lambda m: m.update(phash=7),
])
def test_malformed_manifest_exits_2(ds, edit, capsys):
    path, sp, root = handmade(ds, edit)
    assert verify_cli(path, sp, root) == 2
    assert "error:" in capsys.readouterr().err


def test_duplicate_clip_id_exits_2(ds, capsys):
    path, sp, root = handmade(ds, lambda m: m["clips"].append(dict(m["clips"][0])))
    assert verify_cli(path, sp, root) == 2
    assert "duplicado" in capsys.readouterr().err


@pytest.mark.parametrize("edit", [
    lambda m: m["phash"].update(bits=64.0),
    lambda m: m["phash"].update(max_hamming=6.0),
    lambda m: m["phash"].update(resize=33),
    lambda m: m["phash"].update(dct=9),
    lambda m: m["phash"].update(step=999),
    lambda m: m["phash"].pop("step"),
])
def test_verify_rejects_phash_shape_and_step(ds, edit):
    path, sp, root = handmade(ds, edit)
    assert any("phash" in p for p in manm.verify(path, sp, root))


def test_foreign_gt_via_duplicate_clip_and_fake_phash_is_not_accepted(ds, capsys):
    """Regresión: clip duplicado con SHA ajeno + phash bits 64.0 y step 999 ya no valida."""
    def edit(m):
        dup = json.loads(json.dumps(m["clips"][0]))
        dup["labels"] = [{"path": "labels/x.jsonl", "sha256": "0" * 64, "bytes": 1}]
        m["clips"].append(dup)
        m["phash"].update(bits=64.0, step=999)

    path, sp, root = handmade(ds, edit)
    assert verify_cli(path, sp, root) == 2
    man = json.loads(path.read_text())
    man["clips"].pop()
    path.write_text(manm.canonical_json(man))
    assert manm.verify(path, sp, root)  # bits 64.0 / step 999 siguen fallando


def test_cli_oserror_exits_2(ds, capsys, monkeypatch):
    root, _spec, sp, tmp = ds
    blocker = tmp / "file"
    blocker.write_text("x")
    assert freeze_cli(sp, root, blocker / "sub", "--no-phash") == 2
    assert "error:" in capsys.readouterr().err
    monkeypatch.setattr(manm, "verify", lambda *a: (_ for _ in ()).throw(PermissionError("denegado")))
    assert verify_cli(tmp / "m.json", sp, root) == 2
    assert "denegado" in capsys.readouterr().err


# ----------------------------------------------------------------- T-132: manifiestos sólo de etiquetas (SC1-SC3)


def build_label_only(root: Path) -> dict:
    """Dos clips `video: null` (F train, M test) con una etiqueta cada uno (como PT100)."""
    (root / "labels").mkdir(parents=True, exist_ok=True)
    clips = []
    for unit, split in (("FinalF", "train"), ("FinalM", "test")):
        lab = f"labels/{unit}_1.jsonl"
        frames = [FrameDetections(k, k / FPS, [], None) for k in range(20)]
        write_detections(root / lab, DetectionsHeader(fps=FPS, image_size=(1280, 720)), frames)
        clips.append({"id": f"{unit}_1", "unit": unit, "split": split, "frames": [0, 19],
                      "video": None, "labels": [lab]})
    return {"schema": manm.SPEC_SCHEMA, "set": "LAB-FM", "version": "v1", "split_unit": "match",
            "phash_step": 10, "clips": clips}


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    spec = build_label_only(root)
    return root, spec, write_spec(tmp_path / "spec.json", spec), tmp_path


def test_sc1_label_only_manifest_freezes_and_verifies(lab, capsys):
    root, spec, sp, tmp = lab
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 0
    man = tmp / "o" / "LAB-FM@v1.json"
    m = json.loads(man.read_text())
    assert m["phash"] is None and [c["video"] for c in m["clips"]] == [None, None]
    capsys.readouterr()
    assert verify_cli(man, sp, root) == 0
    assert "pHash" in capsys.readouterr().err
    p = root / spec["clips"][1]["labels"][0]
    b = bytearray(p.read_bytes())
    b[40] ^= 1
    p.write_bytes(bytes(b))
    assert verify_cli(man, sp, root) == 1
    err = capsys.readouterr().err
    assert err.count("error:") == 1 and spec["clips"][1]["labels"][0] in err


def test_sc2_without_no_phash_names_the_clip(lab, capsys):
    root, spec, sp, tmp = lab
    assert freeze_cli(sp, root, tmp / "o") == 2
    err = capsys.readouterr().err
    assert "sin vídeo no hay pHash" in err and spec["clips"][0]["id"] in err
    with pytest.raises(manm.SpecError, match="FinalF_1"):
        manm.freeze(manm.load_spec(sp, root), root)


def test_sc2_video_added_or_removed_is_a_discrepancy(lab):
    root, spec, sp, tmp = lab
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 0
    man = tmp / "o" / "LAB-FM@v1.json"
    (root / "videos").mkdir()
    (root / "videos" / "f.mp4").write_bytes(b"x" * 64)
    spec["clips"][0]["video"] = "videos/f.mp4"  # la spec añade un vídeo que el manifiesto no tiene
    write_spec(sp, spec)
    probs = manm.verify(man, sp, root)
    assert any("FinalF_1" in p and "vídeo añadido" in p for p in probs)
    # al revés: manifiesto con vídeo, spec sin él
    assert freeze_cli(sp, root, tmp / "o2", "--no-phash") == 0
    man2 = tmp / "o2" / "LAB-FM@v1.json"
    spec["clips"][0]["video"] = None
    write_spec(sp, spec)
    assert any("FinalF_1" in p and "vídeo quitado" in p for p in manm.verify(man2, sp, root))


def test_sc2_unit_leak_still_applies_without_video(lab, capsys):
    root, spec, sp, tmp = lab
    spec["clips"][1]["unit"] = "FinalF"  # la misma unidad en train y test
    write_spec(sp, spec)
    assert freeze_cli(sp, root, tmp / "o", "--no-phash") == 1
    assert "fuga" in capsys.readouterr().err


def test_sc2_trained_on_ignores_null_videos(lab):
    root, _, sp, _tmp = lab
    man = manm.freeze(manm.load_spec(sp, root), root, phash=False)
    assert manm.trained_on_leaks(["FinalF"], man, "test") == []
    assert manm.trained_on_leaks(["FinalM_1"], man, "test") != []
    assert manm.check_leaks(man) == []


def test_sc3_run_passes_video_none_to_the_adapter(lab):
    from types import SimpleNamespace

    from padel.bench import run as runm

    root, _, sp, _ = lab
    man = manm.freeze(manm.load_spec(sp, root), root, phash=False)
    (ci,) = runm._clip_inputs(man, SimpleNamespace(split="test", seed=1), root)
    assert ci.id == "FinalM_1" and ci.video is None and ci.frames == (0, 19)


def test_sc3_score_with_label_only_manifest_is_incomplete(lab, monkeypatch):
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: {"sha": "a" * 40, "dirty": False})
    root, spec, sp, tmp = lab
    assert freeze_cli(sp, root, tmp / "man", "--no-phash") == 0
    hdr = DetectionsHeader(fps=FPS, image_size=(1280, 720))
    write_detections(tmp / "pred.jsonl", hdr, [FrameDetections(k, k / FPS, [], None) for k in range(20)])
    gt = root / spec["clips"][1]["labels"][0]
    argv = ["bench", "score", "--gt", str(gt), "--pred", str(tmp / "pred.jsonl"), "--suite", "ball@v1",
            "--dataset", "LAB-FM@v1", "--model", "m", "--host", "h", "--components", "tracking",
            "--out", str(tmp / "r"), "--manifest", str(tmp / "man" / "LAB-FM@v1.json"),
            "--spec", str(sp), "--data-root", str(root)]
    assert main(argv) == 0
    (p,) = (tmp / "r").iterdir()
    res = json.loads(p.read_text())
    assert res["status"] == "incomplete" and "manifiesto sin control pHash" in res["notes"]


def test_status_checks_flags_null_video_even_with_phash(lab):
    root, _, sp, _ = lab
    man = manm.freeze(manm.load_spec(sp, root), root, phash=False)
    assert man["phash"] is None
    ds = f"{man['set']}@{man['version']}"
    assert manm.status_checks(man, sp, root, ds)["incomplete"] == ["manifiesto sin control pHash"]
    man["phash"] = {"step": 1}  # manifiesto manipulado: declara pHash pero un clip no tiene vídeo
    checks = manm.status_checks(man, sp, root, ds)
    assert any("sin vídeo" in r and "FinalM_1" in r for r in checks["incomplete"])


# ----------------------------------------------------------------- T-290: label_rule (SC-M1)

# SHA-256 del manifiesto que escribía el código anterior a T-290 para las etiquetas de relleno de este test.
REF_NO_RULE = "c8095eda7535abd6931b573ca5125f11c2f0c43f18ba61ca195d6fb96994a729"


def _ball_coco(boxes, n):
    images = [{"id": f + 1, "file_name": f"clip_{f:06d}.jpg", "width": 1920, "height": 1080} for f in range(n)]
    anns = [{"id": k + 1, "image_id": f + 1, "category_id": 1, "bbox": [10, 10, 8, 8]} for k, f in enumerate(boxes)]
    return json.dumps({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "ball"}]})


def _ruled_set(tmp, *, rule="labeled-range/v1", n=3000, m_boxes=None, kinds=("ball", "homography", "pose"), first=0):
    """F con cajas hasta el final; M con cajas hasta el 1 999 de 3 000 (1 000 finales sin caja)."""
    root = tmp / "ruled"
    (root / "labels").mkdir(parents=True, exist_ok=True)
    boxes = {"F": [*range(0, n, 60), n - 1], "M": m_boxes if m_boxes is not None else [*range(0, 1999, 60), 1999]}
    clips = []
    for cid, split in (("F", "train"), ("M", "test")):
        labels = []
        for kind in kinds:
            text = _ball_coco(boxes[cid], n) if kind.endswith("ball") else json.dumps({"k": kind, "clip": cid})
            (root / "labels" / f"{cid}_{kind}.json").write_text(text)
            labels.append(f"labels/{cid}_{kind}.json")
        clips.append({"id": cid, "unit": f"match-{cid}", "split": split, "frames": [first, n - 1], "video": None,
                      "labels": labels})
    spec = {"schema": manm.SPEC_SCHEMA, "set": "PT100-t-FM", "version": "v2", "split_unit": "match", "clips": clips}
    if rule is not None:
        spec["label_rule"] = rule
    return root, write_spec(tmp / "ruled.json", spec)


def test_sc_m1_sin_regla_los_bytes_son_los_de_antes(tmp_path):
    root = tmp_path / "data"
    (root / "labels").mkdir(parents=True)
    clips = []
    for cid, split in (("F", "train"), ("M", "test")):
        for kind in ("ball", "homography", "pose"):
            (root / "labels" / f"{cid}_{kind}.json").write_text(json.dumps({"k": kind, "clip": cid}))
        clips.append({"id": cid, "unit": f"match-{cid}", "split": split, "frames": [0, 99], "video": None,
                      "labels": [f"labels/{cid}_{k}.json" for k in ("ball", "homography", "pose")]})
    sp = write_spec(tmp_path / "s.json", {"schema": manm.SPEC_SCHEMA, "set": "PT100-t-FM", "version": "v1",
                                          "split_unit": "match", "clips": clips})
    assert freeze_cli(sp, root, tmp_path / "o", "--no-phash") == 0
    data = (tmp_path / "o" / "PT100-t-FM@v1.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == REF_NO_RULE
    assert verify_cli(tmp_path / "o" / "PT100-t-FM@v1.json", sp, root) == 0


def test_sc_m1_con_regla_rango_correcto_e_idempotente(tmp_path):
    root, sp = _ruled_set(tmp_path)
    assert freeze_cli(sp, root, tmp_path / "o", "--no-phash") == 0
    path = tmp_path / "o" / "PT100-t-FM@v2.json"
    first = path.read_bytes()
    man = json.loads(first)
    assert man["label_rule"] == {"name": "labeled-range/v1", "gap": 900}
    assert {c["id"]: c["labeled_range"] for c in man["clips"]} == {"F": [0, 3000], "M": [0, 2000]}
    assert freeze_cli(sp, root, tmp_path / "o", "--no-phash") == 0 and path.read_bytes() == first
    assert verify_cli(path, sp, root) == 0


@pytest.mark.parametrize("change, want", [("range", "labeled_range cambiado"), ("gap", "label_rule"),
                                          ("gt", "labeled_range cambiado"), ("norule", "label_rule")])
def test_sc_m1_verify_detecta_rango_gap_o_gt_cambiados(tmp_path, capsys, change, want):
    root, sp = _ruled_set(tmp_path)
    assert freeze_cli(sp, root, tmp_path / "o", "--no-phash") == 0
    path = tmp_path / "o" / "PT100-t-FM@v2.json"
    man = json.loads(path.read_text())
    if change == "range":
        man["clips"][1]["labeled_range"] = [0, 2001]
    elif change == "gap":
        man["label_rule"]["gap"] = 901
    elif change == "norule":
        del man["label_rule"]
    else:
        (root / "labels" / "M_ball.json").write_text(_ball_coco([*range(0, 2099, 60), 2099], 3000))
    path.write_text(json.dumps(man))
    capsys.readouterr()
    assert verify_cli(path, sp, root) == 1
    assert want in capsys.readouterr().err


@pytest.mark.parametrize("kw, motivo", [
    ({"kinds": ("ball", "extra_ball", "pose")}, "exactamente una"),
    ({"kinds": ("homography", "pose")}, "exactamente una"),
    ({"first": 1}, "empezar en 0"),
    ({"rule": "labeled-range/v2"}, "desconocida"),
    ({"m_boxes": [0, 950, 2000, 2999]}, "hueco interior"),
])
def test_sc_m1_spec_mala_codigo_2_sin_fichero(tmp_path, capsys, kw, motivo):
    root, sp = _ruled_set(tmp_path, **kw)
    assert freeze_cli(sp, root, tmp_path / "o", "--no-phash") == 2
    assert motivo in capsys.readouterr().err
    assert not (tmp_path / "o").exists() or not list((tmp_path / "o").iterdir())
