"""T-290 · B-03 con rango etiquetado. COCO sintético y `padel.sim`; sin torch ni OpenCV."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, scaled_camera

from padel import cli
from padel.bench import b03, b03_batch, b03_cli, b03_result, pt100_ball
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.sim import simulate_rally

CAM = scaled_camera(1920, 1080)

N_LONG, LAST_LONG = 20000, 11999  # caja cada 60 hasta el 11 999: rango [0, 12 000)


def coco(points: dict[int, tuple[float, float]], n: int, size: float = 10.0) -> dict:
    images = [{"id": f + 7, "file_name": f"clip_{f:06d}.jpg", "width": 1920, "height": 1080} for f in range(n)]
    anns = [{"id": k + 1, "image_id": f + 7, "category_id": 1,
             "bbox": [p[0] - size / 2, p[1] - size / 2, size, size]}
            for k, (f, p) in enumerate(sorted(points.items()))]
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "ball"}]}


def write_gt(path: Path, points, n: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coco(points, n)))
    return path


def sha_idx(x) -> str:
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


@pytest.fixture(scope="module")
def long_gt(tmp_path_factory) -> Path:
    points = {f: (500.0, 500.0) for f in [*range(0, LAST_LONG, 60), LAST_LONG]}
    return write_gt(tmp_path_factory.mktemp("long") / "FinalF_1_ball.json", points, N_LONG)


# --- SC-E4 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("temporal", [True, False])
@pytest.mark.parametrize("cuts", [(), (500, 9000)])
def test_sc_e4_ningun_indice_excluido_entra_en_entrenamiento_ni_validacion(long_gt, temporal, cuts):
    gt = pt100_ball.load_ball(long_gt)
    lab = pt100_ball.labeled_range(gt, N_LONG)
    assert (lab.start, lab.stop) == (0, 12000)
    _, usable = gt.to_list(N_LONG)
    window = b03.windows_ok(N_LONG, cuts) if temporal else np.ones(N_LONG, bool)
    blocks, train, val = b03.train_val_indices(lab, window=window, usable=usable, temporal=temporal)
    assert len(blocks) == 5 and all(0 <= a < b <= 12000 for a, b in blocks)
    assert len(train) and len(val) == 5 * b03.VAL_BLOCK
    reach = 1 if temporal else 0
    assert train.max() + reach < 12000 and val.max() < 12000
    assert not set(train.tolist()) & set(val.tolist())
    if temporal and cuts:
        assert not {499, 500, 8999, 9000} & set(train.tolist())

    full = pt100_ball.LabeledRange(lab.rule, lab.gap, 0, N_LONG, N_LONG, lab.last_box, lab.inside, lab.outside)
    _, t2, v2 = b03.train_val_indices(full, window=window, usable=usable, temporal=temporal)
    assert int((t2 >= 12000).sum()) > 0 and int((v2 >= 12000).sum()) > 0  # control: sin la regla entran


def test_sc_e4_start_desplaza_y_con_cero_es_lo_de_siempre():
    tr0, va0 = b03.split_indices(12000)
    tr, va = b03.split_indices(12000, start=300)
    assert np.array_equal(tr, tr0 + 300) and np.array_equal(va, va0 + 300)
    assert b03.validation_blocks(12000, start=300)["val"] == [(a + 300, b + 300)
                                                              for a, b in b03.validation_blocks(12000)["val"]]


def test_sc_e4_require_full_labels(long_gt):
    gt = pt100_ball.load_ball(long_gt)
    with pytest.raises(ValueError, match=r"rango etiquetado.*\[0, 12000\)"):
        b03.require_full_labels(pt100_ball.labeled_range(gt, N_LONG), "FinalF_1")
    b03.require_full_labels(pt100_ball.labeled_range(gt, 12500), "FinalF_1")  # tramo final < 900: clip entero


@pytest.mark.parametrize("order", ["train", "predict"])
def test_sc_e4_las_ordenes_salen_con_2_sin_torch_ni_cache(long_gt, tmp_path, monkeypatch, capsys, order):
    import sys

    from padel.detection import ball_predict

    def boom(*_a, **_k):
        raise AssertionError("se ha leído la caché")

    monkeypatch.setattr(ball_predict.Cache, "load", boom)
    monkeypatch.setitem(sys.modules, "torch", None)  # un `import torch` daría ImportError con otro mensaje
    common = ["--model", "wasb@288x512", "--fold", "FM", "--clip", "FinalF_1", "--gt", str(long_gt), "--gt-check",
              str(tmp_path / "no-existe.json"), "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out")]
    extra = ["--manifest", "m.json"] if order == "train" else ["--split", "val"]
    assert cli.main(["bench", "b03", order, *common, *extra]) == 2
    assert "rango etiquetado (labeled-range/v1) es [0, 12000)" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


# --- SC-E5 ---------------------------------------------------------------------------------------------------------
def test_sc_e5_con_f_etiquetada_hasta_el_final_la_huella_de_fm_no_cambia(tmp_path):
    n = 45934
    gt = pt100_ball.load_ball(write_gt(tmp_path / "f_ball.json",
                                       {f: (500.0, 500.0) for f in [*range(0, n, 60), n - 1]}, n))
    lab = pt100_ball.labeled_range(gt, n)
    assert lab.is_full
    _, usable = gt.to_list(n)
    _, _, val = b03.train_val_indices(lab, window=b03.windows_ok(n), usable=usable)
    assert sha_idx(val) == "d69d351abb287fc01c9daa9ebc582f1aea6d1fd06d96fcdf8816232b65f40f61"
    train, val0 = b03.split_indices(n)
    assert sha_idx(train) == "11053e7ef4ee680ef6b86a182fa8e267916e12a31f58c8d561e56c353b24bea6"
    assert np.array_equal(val, val0)


# --- SC-E6 ---------------------------------------------------------------------------------------------------------
def test_sc_e6_veredicto_de_la_huella():
    counts = {"point": 1, "empty": 0, "ambiguous": 0, "unlabeled": 0}
    full = pt100_ball.LabeledRange(pt100_ball.LABEL_RULE, 900, 0, 100, 100, 99, counts, counts)
    part = pt100_ball.LabeledRange(pt100_ball.LABEL_RULE, 900, 0, 100, 2000, 99, counts, counts)
    b03.index_fingerprint_verdict("a" * 64, "a" * 64, part)
    with pytest.raises(ValueError, match="índices de validación"):
        b03.index_fingerprint_verdict("b" * 64, "a" * 64, full)
    b03.index_fingerprint_verdict(None, "a" * 64, full)
    with pytest.raises(ValueError, match="no hay huella"):
        b03.index_fingerprint_verdict(None, "a" * 64, part)


# --- SC-E1 ---------------------------------------------------------------------------------------------------------
def truth_points(seeds, fps=60.0):
    pts = []
    for s in seeds:
        pts += ball_uv_series(CAM, simulate_rally(s, fps=fps, cam=CAM, detections=False).ball_xyz, border=60)
    return pts


def with_gaps(seeds, gap=60):
    """Rallies simulados separados por `gap` fotogramas sin pelota."""
    out: list = []
    for s in seeds:
        out += truth_points((s,)) + [None] * gap
    return out


def test_sc_e1_el_tramo_final_sin_etiquetas_sale_de_la_nota_principal(tmp_path):
    main = with_gaps(range(12))
    tail = []
    while len(tail) < 3000:
        tail += truth_points((len(tail) % 7,))
    truth = main + tail[:3000]  # pelota en la verdad del final, sin ninguna caja
    n = len(truth)
    boxes = {f: p for f, p in enumerate(main) if p is not None}
    gt = pt100_ball.load_ball(write_gt(tmp_path / "m_ball.json", boxes, n))
    lab = pt100_ball.labeled_range(gt, n)
    assert (lab.start, lab.stop) == (0, max(boxes) + 1)

    rng = np.random.default_rng(0)
    cands = {f: [] if p is None else [(p[0] + rng.normal(0, 1), p[1] + rng.normal(0, 1), 0.9)]
             for f, p in enumerate(truth)}
    lst, usable = gt.to_list(n)

    def split(segments):
        return b03_result.Split(gt=lst, usable=usable, cands=cands, segments=segments, height=1080)

    s = b03_result.score_selection(split([(0, lab.stop)]), split([(lab.start, lab.stop)]), "raw", full=split([(0, n)]))
    var = s["variants"]["f1opt"]
    assert var["threshold"]["threshold"] == 0.9
    pred = [None if not cands[f] else (cands[f][0][0], cands[f][0][1]) for f in range(n)]
    n_tail_preds = sum(p is not None for p in pred[lab.stop:])
    assert n_tail_preds > 1000
    for tol in (4.0, 8.0, 15.0):
        inside = b03.split_counts(lst[:lab.stop], pred[:lab.stop], 1080, tol, usable[:lab.stop])
        clip = b03.split_counts(lst, pred, 1080, tol, usable)
        assert var["test"][f"{tol:g}"] == inside and var["full"][f"{tol:g}"] == clip
        a, c = inside["all"], clip["all"]
        assert (a["tp"], a["fn"]) == (c["tp"], c["fn"]) and c["fp"] - a["fp"] == n_tail_preds


# --- entorno sintético con versiones v1 y v2 ------------------------------------------------------------------------
N_VAL = 12000
HEAD, TAIL = 1000, 1200  # fotogramas sin caja al principio y al final del clip de test (ambos ≥ 900)
V1_ID, V2_ID = "PT100-t-FM@v1", "PT100-t-FM@v2"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cands(rng, pts, frames):
    """Candidatos con sólo dos valores de `score` (la rejilla de umbrales queda en dos)."""
    out = {}
    for f in frames:
        p, fc = pts[f], []
        if p is not None and rng.random() > 0.1:
            fc.append((p[0] + rng.normal(0, 1.5), p[1] + rng.normal(0, 1.5), 0.9))
        if rng.random() < 0.15:
            fc.append((float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080)), 0.3))
        out[f] = fc
    return out


def _write_cands(path: Path, clip: str, n: int, video: str, cands, **extra):
    head = {"image_size": [1920, 1080], "clip": clip, "n_frames": n, "video_sha256": video, "cuts": [], **extra}
    path.write_bytes(b03_result.dump_candidates(head, cands))


@pytest.fixture(scope="module")
def base_env(tmp_path_factory):
    """Datos, manifiestos v1 y v2, `gt_check` v1 y v2 y una ejecución con candidatos. No se modifica."""
    tmp = tmp_path_factory.mktemp("ruled")
    root = tmp / "data"
    (root / "labels").mkdir(parents=True)
    base = truth_points((2, 6, 7))
    val_pts = [base[f % len(base)] for f in range(N_VAL)]
    core = truth_points((0, 1, 5, 9))
    core = core[next(i for i, p in enumerate(core) if p is not None):]
    while core[-1] is None:
        core.pop()
    test_pts = [None] * HEAD + core + [None] * TAIL
    clips = []
    for cid, split, pts in (("F", "train", val_pts), ("M", "test", test_pts)):
        write_gt(root / "labels" / f"{cid}_ball.json", {f: p for f, p in enumerate(pts) if p is not None}, len(pts))
        for kind in ("homography", "pose"):
            (root / "labels" / f"{cid}_{kind}.json").write_text(json.dumps({"k": kind}))
        clips.append({"id": cid, "unit": f"match-{cid}", "split": split, "frames": [0, len(pts) - 1], "video": None,
                      "labels": [f"labels/{cid}_{k}.json" for k in ("ball", "homography", "pose")]})
    e = types.SimpleNamespace(tmp=tmp, root=root, val_pts=val_pts, test_pts=test_pts, n_test=len(test_pts),
                              test_range=(HEAD, HEAD + len(core)))
    for ver, extra in (("v1", {}), ("v2", {"label_rule": "labeled-range/v1"})):
        sp = root / f"spec_{ver}.json"
        sp.write_text(json.dumps({"schema": manm.SPEC_SCHEMA, "set": "PT100-t-FM", "version": ver,
                                  "split_unit": "match", "clips": clips, **extra}))
        man = manm.freeze(manm.load_spec(sp, root), root, phash=False)
        setattr(e, f"spec_{ver}", sp)
        setattr(e, f"man_{ver}", manm.write_manifest(man, tmp / "manifests"))
    for cid, vsha in (("F", "a" * 64), ("M", "b" * 64)):
        n = N_VAL if cid == "F" else e.n_test
        (tmp / f"gtc_{cid}.json").write_text(json.dumps(
            {"passed": True, "clip": cid, "video_sha256": vsha, "gt_version": "1", "n_frames_gt": n,
             "measure": {"global": {}}, "failures": [], "gt_sha256": _sha(root / "labels" / f"{cid}_ball.json")}))
        assert cli.main(["bench", "b03", "gt-check-range", "--gt-check", str(tmp / f"gtc_{cid}.json"), "--gt",
                         str(root / "labels" / f"{cid}_ball.json"), "--manifest", str(e.man_v2), "--clip", cid,
                         "--out", str(tmp / "v2")]) == 0
    rng = np.random.default_rng(0)
    run = tmp / "run"
    run.mkdir()
    val_frames = [f for a, b in b03.validation_blocks(N_VAL)["val"] for f in range(a, b)]
    e.val_cands = _cands(rng, val_pts, val_frames)
    e.test_cands = _cands(rng, test_pts, range(e.n_test))
    _write_cands(run / "candidates_val.jsonl.gz", "F", N_VAL, "a" * 64, e.val_cands)
    _write_cands(run / "candidates_test.jsonl.gz", "M", e.n_test, "b" * 64, e.test_cands)
    _, val_idx = b03.split_indices(N_VAL)
    (run / "train_status.json").write_text(json.dumps({
        "n_frames_val_clip": N_VAL, "val_blocks": [list(b) for b in b03.validation_blocks(N_VAL)["val"]],
        "val_indices_sha256": sha_idx(val_idx), "train_clips": [{"id": "F", "unit": "match-F", "video_sha256": "a" * 64}],
        "train_manifest": V1_ID, "weights_sha256": "c" * 64, "epochs_done": 3, "epoch_chosen": 2, "batch": 8,
        "status": "complete"}))
    (run / "vram.json").write_text(json.dumps({"host": "pc3080", "peak_mb": 1.0}))
    e.run = run
    return e


@pytest.fixture()
def env(base_env, tmp_path):
    """Copia modificable de la ejecución y de los `gt_check` (datos y manifiestos se comparten, sólo lectura)."""
    e = types.SimpleNamespace(**vars(base_env))
    e.run = tmp_path / "run"
    shutil.copytree(base_env.run, e.run)
    e.gtc = {k: tmp_path / f"gtc_{k}_v1.json" for k in "FM"}
    e.gtc2 = {k: tmp_path / f"gtc_{k}_v2.json" for k in "FM"}
    for k in "FM":
        shutil.copy(base_env.tmp / f"gtc_{k}.json", e.gtc[k])
        shutil.copy(base_env.tmp / "v2" / f"gt_check_{k}_1_v2.json", e.gtc2[k])
    return e


def score_argv(e, out, ver="v2", *, gtc=None, dataset=None, runs=None, manifest=None):
    checks = gtc or (e.gtc2 if ver == "v2" else e.gtc)
    argv = ["bench", "b03", "score", "--fold", "FM", "--conjunto", "PT100-M", "--model", "wasb@288x512",
            "--val-gt", str(e.root / "labels/F_ball.json"), "--test-gt", str(e.root / "labels/M_ball.json"),
            "--gt-check-val", str(checks["F"]), "--gt-check-test", str(checks["M"]),
            "--manifest", str(manifest or (e.man_v2 if ver == "v2" else e.man_v1)),
            "--spec", str(e.spec_v2 if ver == "v2" else e.spec_v1), "--data-root", str(e.root),
            "--dataset", dataset or (V2_ID if ver == "v2" else V1_ID), "--gt-version", "17020011",
            "--gt-rel", "labels/M_ball.json", "--host", "mac", "--out", str(out)]
    for r in runs or [e.run]:
        argv += ["--run-dir", str(r)]
    return argv


def rows(out: Path) -> dict[str, dict]:
    return {d["selection"]["mode"]: d for d in (json.loads(f.read_text()) for f in sorted(out.glob("*.json")))}


# --- SC-E3 ---------------------------------------------------------------------------------------------------------
def _with_missing_images(env, tmp_path: Path, missing: set[int]):
    """Copia de los datos en la que la GT de test no tiene imagen en `missing`, con su FM@v2 y sus `gt_check`."""
    e = types.SimpleNamespace(**vars(env))
    e.root = tmp_path / "data_noimg"
    shutil.copytree(env.root, e.root)
    ball = e.root / "labels/M_ball.json"
    doc = json.loads(ball.read_text())
    drop = {f + 7 for f in missing}
    doc["images"] = [i for i in doc["images"] if i["id"] not in drop]
    doc["annotations"] = [x for x in doc["annotations"] if x["image_id"] not in drop]
    ball.write_text(json.dumps(doc))
    e.spec_v2 = e.root / "spec_v2.json"
    e.man_v2 = manm.write_manifest(manm.freeze(manm.load_spec(e.spec_v2, e.root), e.root, phash=False),
                                   tmp_path / "man_noimg")
    for k in "FM":
        gtc = tmp_path / f"noimg_{k}.json"
        gtc.write_text(env.gtc[k].read_text())
        if k == "M":
            _mutated(gtc, gt_sha256=_sha(ball))
        assert cli.main(["bench", "b03", "gt-check-range", "--gt-check", str(gtc), "--gt",
                         str(e.root / f"labels/{k}_ball.json"), "--manifest", str(e.man_v2), "--clip", k,
                         "--out", str(tmp_path / "gtc_noimg")]) == 0
        e.gtc2 = {**e.gtc2, k: tmp_path / "gtc_noimg" / f"gt_check_{k}_1_v2.json"}
    return e


@pytest.mark.parametrize("cut_at_a", [False, True], ids=["pista_falsa", "corte_en_a"])
def test_sc_e3_el_rango_no_depende_de_las_predicciones_y_el_tracker_empieza_en_a(env, tmp_path, cut_at_a):
    a, b = env.test_range
    e = _with_missing_images(env, tmp_path, {a + 2, a + 200})
    cuts = [a, a + 300] if cut_at_a else [a + 300]
    inside = dict(env.test_cands)
    for c in cuts:
        inside[c - 1] = inside[c] = None  # sin ventana, como los deja `predict`
    # otro juego: igual dentro del rango; fuera, una pista falsa lineal que al extrapolar a `a` cae a 400 px de la pelota
    other = dict(inside)
    x0, y0 = env.test_pts[a]
    far = x0 - 400.0 if x0 > 960 else x0 + 400.0
    for f in [*range(a - 8, a), *range(b, b + 8)]:
        if other[f] is not None:
            other[f] = [(far + 10.0 * (f - a), y0, 0.9)]
    for name, cands in (("a", inside), ("b", other)):
        _write_cands(e.run / "candidates_test.jsonl.gz", "M", e.n_test, "b" * 64, cands, cuts=cuts)
        assert cli.main(score_argv(e, tmp_path / name)) == 0
    one, two = rows(tmp_path / "a"), rows(tmp_path / "b")

    # control: el tracker sobre `[0, n)` recortado después elegiría otra cosa en `[a, a+5)` y contaría distinto
    lst, usable = pt100_ball.load_ball(e.root / "labels/M_ball.json").to_list(e.n_test)
    thr = two["tracker"]["thresholds"]["f1opt"]["threshold"]

    def picks(segment):
        split = b03_result.Split(lst, usable, other, [segment], 1080, cuts)
        return b03_result.run_selection(split, "tracker", thr)

    whole, ranged = picks((0, e.n_test)), picks((a, b))
    differs = [f for f in range(a, a + 5) if whole[f] != ranged[f]]
    if cut_at_a:  # el corte reinicia la historia en `a`: aquí el control no discrimina, lo hace el otro caso
        assert not differs
    else:
        assert differs

        def counts(sel):
            pred = [None if sel[f] is None else sel[f][:2] for f in range(a, b)]
            return b03.split_counts(lst[a:b], pred, 1080, 8.0, usable[a:b])["all"]

        assert counts(whole) != counts(ranged)
        assert two["tracker"]["counts"]["f1opt@8"]["all"] == counts(ranged)
    assert set(one) == set(two) == {"raw", "tracker"}
    for mode in one:
        r1, r2 = one[mode], two[mode]
        assert r1["labeled_range"] == r2["labeled_range"]
        t = r1["labeled_range"]["test"]
        assert (t["start"], t["stop"], t["n_frames"], t["last_box"]) == (a, b, env.n_test, b - 1)
        assert r1["labeled_range"]["val"]["stop"] == N_VAL
        assert r1["label_rule"] == {"name": "labeled-range/v1", "gap": 900}
        assert r1["decision_note"] == b03.DECISION_NOTE and r1["score_scope"] == "rango etiquetado"
        assert r1["dataset"] == V2_ID and r1["latency_host"] == "pc3080"
        for m in ("ball_f1@8px[clip_completo,f1opt]", "ball_precision@4px[f1opt]", "ball_recall@4px[strict]",
                  "ball_fp_per_1000[sin_pelota,clip_completo,lax]"):
            assert m in r1["metrics"], m
        assert set(r1["counts_full_clip"]) == set(r1["counts"])
        assert r1["thresholds"] == r2["thresholds"]
        assert r1["counts"] == r2["counts"]  # nada de fuera del rango (ni antes de `a`) llega a la nota principal
        assert r1["counts_full_clip"] != r2["counts_full_clip"]
        assert r1["counts"]["f1opt@8"]["all"]["frames"] == b - a - 2  # los dos sin imagen no cuentan


# --- SC-M2 ---------------------------------------------------------------------------------------------------------
def test_sc_m2_v1_con_v1_sigue_como_siempre_y_dice_su_alcance(env, tmp_path):
    out = tmp_path / "out"
    assert cli.main(score_argv(env, out, "v1")) == 0
    r = rows(out)
    lst, usable = pt100_ball.load_ball(env.root / "labels/M_ball.json").to_list(env.n_test)
    blocks = [tuple(b) for b in b03.validation_blocks(N_VAL)["val"]]
    vl, vu = pt100_ball.load_ball(env.root / "labels/F_ball.json").to_list(N_VAL)
    for mode, res in r.items():
        want = b03_result.score_selection(
            b03_result.Split(vl, vu, env.val_cands, blocks, 1080),
            b03_result.Split(lst, usable, env.test_cands, [(0, env.n_test)], 1080), mode)
        assert res["counts"]["f1opt@8"]["all"]["frames"] == env.n_test
        assert res["counts"]["f1opt@8"]["all"]["tp"] == want["variants"]["f1opt"]["test"]["8"]["all"]["tp"]
        assert set(res["metrics"]) == set(b03_result.metrics_of(want))
        assert res["label_rule"] is None and res["score_scope"] == "clip entero, sin labeled-range/v1"
        assert not {"counts_full_clip", "labeled_range", "decision_note"} & set(res)


def _mutated(path: Path, **changes) -> Path:
    doc = {**json.loads(path.read_text()), **changes}
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize("case", ["v1+v2_val", "v1+v2_test", "v2+v1", "gap", "rango", "manifiesto_id",
                                  "manifiesto_sha", "dataset"])
def test_sc_m2_mezclar_versiones_sale_con_2_sin_escribir(env, tmp_path, capsys, case):
    out = tmp_path / "out"
    kw: dict = {}
    ver = "v2"
    if case.startswith("v1+v2"):
        ver = "v1"
        k = "F" if case.endswith("val") else "M"
        kw["gtc"] = {**env.gtc, k: env.gtc2[k]}
    elif case == "v2+v1":
        kw["gtc"] = {**env.gtc2, "M": env.gtc["M"]}
    elif case == "gap":
        _mutated(env.gtc2["M"], label_rule={"name": "labeled-range/v1", "gap": 901})
    elif case == "rango":
        _mutated(env.gtc2["M"], labeled_range=[HEAD, env.test_range[1] - 1])
    elif case == "manifiesto_id":
        _mutated(env.gtc2["F"], manifest={**json.loads(env.gtc2["F"].read_text())["manifest"], "id": "X@v2"})
    elif case == "manifiesto_sha":
        _mutated(env.gtc2["M"], manifest={"id": V2_ID, "sha256": "0" * 64})
    else:
        kw["dataset"] = V1_ID
    capsys.readouterr()
    assert cli.main(score_argv(env, out, ver, **kw)) == 2
    assert not out.exists() or not list(out.iterdir())
    err = capsys.readouterr().err
    if case == "dataset":
        assert V1_ID in err and V2_ID in err
    elif ver == "v1":
        assert "sin label_rule" in err and "labeled-range/v1" in err and V2_ID in err
    else:
        assert "con labeled-range/v1" in err or "de labeled-range" in err
        assert "mezcla de versiones" in err and V2_ID in err
        if case == "v2+v1":
            assert "v1, sin label_rule" in err


@pytest.mark.parametrize("rule", [{"name": "labeled-range/v1", "gap": 901}, {"name": "labeled-range/v0", "gap": 900}])
def test_sc_m2_regla_o_gap_distintos_de_los_del_codigo_salen_con_2(env, tmp_path, capsys, rule):
    """Manifiesto y `gt_check` coherentes entre sí, pero de otra regla: el código no los puede recalcular."""
    man = tmp_path / "man.json"
    man.write_text(json.dumps({**json.loads(env.man_v2.read_text()), "label_rule": rule}))
    for k in "FM":
        _mutated(env.gtc2[k], label_rule=rule, manifest={"id": V2_ID, "sha256": _sha(man)})
    assert cli.main(score_argv(env, tmp_path / "out", manifest=man)) == 2
    assert not (tmp_path / "out").exists()
    err = capsys.readouterr().err
    assert rule["name"] in err and str(rule["gap"]) in err and "labeled-range/v1 (gap 900)" in err


def test_sc_e6_score_sin_huella_en_train_status_sigue_saliendo_con_2(env, tmp_path):
    st = json.loads((env.run / "train_status.json").read_text())
    del st["val_indices_sha256"]
    (env.run / "train_status.json").write_text(json.dumps(st))
    for ver in ("v1", "v2"):
        assert cli.main(score_argv(env, tmp_path / ver, ver)) == 2
        assert not (tmp_path / ver).exists()


# --- SC-M3 ---------------------------------------------------------------------------------------------------------
def _range_argv(e, out, *, gtc=None, gt=None, manifest=None, clip="M"):
    return ["bench", "b03", "gt-check-range", "--gt-check", str(gtc or e.gtc["M"]), "--gt",
            str(gt or e.root / "labels/M_ball.json"), "--manifest", str(manifest or e.man_v2), "--clip", clip,
            "--out", str(out)]


def test_sc_m3_gt_check_v2_copia_medidas_y_cuenta_por_estado(env, tmp_path):
    before = _sha(env.gtc["M"])
    out = tmp_path / "o"
    assert cli.main(_range_argv(env, out)) == 0
    v1 = json.loads(env.gtc["M"].read_text())
    doc = json.loads((out / "gt_check_M_1_v2.json").read_text())
    for k in ("passed", "measure", "failures", "clip", "video_sha256", "gt_sha256", "n_frames_gt"):
        assert doc[k] == v1[k]
    a, b = env.test_range
    inside = env.test_pts[a:b]
    points = sum(p is not None for p in inside)
    assert doc["counts_by_state"] == {
        "point": points, "empty": len(inside) - points, "ambiguous": 0, "unlabeled": HEAD + TAIL,
        "unlabeled_breakdown": {"no_image": 0, "outside_range": HEAD + TAIL}}
    assert doc["schema"] == "padel-b03-gt-check/v2" and doc["labeled_range"] == [a, b]
    assert doc["label_rule"] == {"name": "labeled-range/v1", "gap": 900}
    assert doc["manifest"] == {"id": V2_ID, "sha256": _sha(env.man_v2)}
    assert doc["derived_from"] == {"file": env.gtc["M"].name, "sha256": before,
                                   "note": "medidas copiadas; el vídeo no se ha vuelto a leer"}
    assert _sha(env.gtc["M"]) == before
    b03_result.require_gt_check(doc, video_sha256=v1["video_sha256"], gt_sha256=v1["gt_sha256"])
    assert cli.main(_range_argv(env, out)) == 0  # idempotente


@pytest.mark.parametrize("case", ["no_aprobado", "otro_clip", "ya_v2", "gt_distinta", "gt_fuera_del_manifiesto",
                                  "n_frames", "sin_regla", "destino_distinto"])
def test_sc_m3_rechazos_con_2_sin_fichero(env, tmp_path, case):
    out = tmp_path / "o"
    kw: dict = {}
    if case == "no_aprobado":
        _mutated(env.gtc["M"], passed=False)
    elif case == "otro_clip":
        kw["clip"] = "F"
    elif case == "ya_v2":
        kw["gtc"] = env.gtc2["M"]
    elif case == "gt_distinta":
        _mutated(env.gtc["M"], gt_sha256="0" * 64)
    elif case == "gt_fuera_del_manifiesto":
        other = write_gt(tmp_path / "otra_ball.json", {HEAD: (1.0, 1.0)}, env.n_test)
        _mutated(env.gtc["M"], gt_sha256=_sha(other))
        kw["gt"] = other
    elif case == "n_frames":
        _mutated(env.gtc["M"], n_frames_gt=env.n_test - 1)
    elif case == "sin_regla":
        kw["manifest"] = env.man_v1
    else:
        out.mkdir()
        (out / "gt_check_M_1_v2.json").write_text("{}")
    assert cli.main(_range_argv(env, out, **kw)) == 2
    if case == "destino_distinto":
        assert (out / "gt_check_M_1_v2.json").read_text() == "{}"
    else:
        assert not out.exists()


# --- SC-C2 ---------------------------------------------------------------------------------------------------------
def test_sc_c2_varias_carpetas_dan_lo_mismo_y_no_mezclan_modelos(env, tmp_path):
    assert cli.main(score_argv(env, tmp_path / "one")) == 0
    want = {m: (r["metrics"], r["counts"], r["counts_full_clip"]) for m, r in rows(tmp_path / "one").items()}
    a, b = tmp_path / "ra", tmp_path / "rb"
    a.mkdir()
    b.mkdir()
    shutil.copy(env.run / "train_status.json", a)
    shutil.copy(env.run / "candidates_val.jsonl.gz", a)
    for f in ("candidates_test.jsonl.gz", "vram.json"):
        shutil.copy(env.run / f, b)
    shutil.copy(env.run / "train_status.json", b)  # duplicado idéntico: vale
    assert cli.main(score_argv(env, tmp_path / "two", runs=[a, b])) == 0
    got = rows(tmp_path / "two")
    assert {m: (r["metrics"], r["counts"], r["counts_full_clip"]) for m, r in got.items()} == want
    assert got["raw"]["latency_host"] == "pc3080"

    (b / "train_status.json").write_text((a / "train_status.json").read_text() + "\n")
    assert cli.main(score_argv(env, tmp_path / "dup", runs=[a, b])) == 2
    assert not (tmp_path / "dup").exists()


# --- SC-C1 ---------------------------------------------------------------------------------------------------------
def _files(out: Path) -> dict[str, Path]:
    return {json.loads(f.read_text())["selection"]["mode"]: f for f in out.glob("*.json")}


def _compare(*pairs) -> int:
    argv = ["bench", "b03", "compare"]
    for old, new in pairs:
        argv += ["--old", str(old), "--new", str(new)]
    return cli.main(argv)


def test_sc_c1_compare_da_la_tabla_y_rechaza_lo_que_no_casa(env, tmp_path, capsys, monkeypatch):
    # sin depender de que el árbol del repo esté limpio: una v2 `invalid_environment` no se compara
    monkeypatch.setattr(resm, "git_info", lambda *a, **k: {"sha": "a" * 40, "dirty": False})
    assert cli.main(score_argv(env, tmp_path / "v1", "v1")) == 0
    assert cli.main(score_argv(env, tmp_path / "v2")) == 0
    old, new = _files(tmp_path / "v1"), _files(tmp_path / "v2")
    capsys.readouterr()
    assert _compare((old["raw"], new["raw"]), (old["tracker"], new["tracker"])) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("|")]
    assert len(lines) == 2 + 6 and "manifiesto" in lines[0] and "regla" in lines[0]
    for ln in lines[2:]:
        assert (V1_ID in ln and "sin labeled-range" in ln) or (V2_ID in ln and "labeled-range/v1" in ln)
    res = json.loads(new["raw"].read_text())
    a = res["counts"]["f1opt@8"]["all"]
    assert f"| {a['f1']:.4f} |" in lines[3] and f"| {a['tp']} | {a['fp']} | {a['fn']} |" in lines[3]

    def variant(path: Path, change) -> Path:
        doc = json.loads(path.read_text())
        change(doc)
        p = tmp_path / "mut.json"
        p.write_text(json.dumps(doc))
        return p

    def sha(d):
        d["candidates_sha256"] = "0" * 64

    def thr(d):
        d["thresholds"]["f1opt"]["threshold"] = 0.3

    def count(d):
        d["counts_full_clip"]["lax@15"]["all"]["fp"] += 1

    def put(value, *keys):
        def change(d):
            for k in keys[:-1]:
                d = d[k]
            d[keys[-1]] = value

        return change

    bad = [(sha, "candidates_sha256"), (thr, "umbral f1opt"), (count, "recuentos lax@15/all"),
           (put("0" * 64, "gt", "test_sha256"), "gt.test_sha256"), (put("0" * 64, "gt", "val_sha256"), "gt.val_sha256"),
           (put("B-03-otra", "suite"), "suite"), (put([4.0, 8.0], "tolerances_px"), "tolerances_px"),
           (put(9, "selection", "max_gap"), "max_gap"), (put(40.0, "selection", "gate_px"), "gate_px")]
    bad += [(put(s, "status"), s) for s in ("invalid_leak", "invalid_manifest", "invalid_environment")]
    for change, want in bad:
        assert _compare((old["raw"], variant(new["raw"], change))) == 1, want
        out = capsys.readouterr().out
        assert want in out and "|---" not in out
    # la fila v1 real es `invalid_manifest` y sigue valiendo como v1
    assert _compare((variant(old["raw"], put("invalid_manifest", "status")), new["raw"])) == 0
    capsys.readouterr()
    for pair in ((old["raw"], old["raw"]), (new["raw"], new["raw"])):
        assert _compare(pair) == 1
        out = capsys.readouterr().out
        assert "lleva regla" in out and "|---" not in out


# --- SC-C3 ---------------------------------------------------------------------------------------------------------
def test_sc_c3_list_candidates(tmp_path):
    runs = tmp_path / "runs"
    a = runs / "20261220T000000-aaaaaaaa" / "out" / "fm-x-s0"
    b = runs / "20261221T000000-bbbbbbbb" / "out" / "fm-y-s0"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    _write_cands(a / "candidates_test.jsonl.gz", "M", 10, "b" * 64, {0: []}, split="test", model="x",
                 weights_sha256="c" * 64)
    (a / "train_status.json").write_text(json.dumps({"fold": "FM", "weights_sha256": "c" * 64}))
    (a / "2026-12-20_B-03-PT100-M-FM_x-raw_pc3080.json").write_text("{}")
    (b / "candidates_val.jsonl.gz").write_bytes(b"\x1f\x8b roto")
    assert cli.main(["bench", "b03", "list-candidates", "--runs", str(runs), "--out", str(tmp_path / "o")]) == 0
    text = (tmp_path / "o" / "candidates_index.json").read_text()
    good, bad = json.loads(text)["entries"]
    assert (good["run_id"], good["job"], good["fold"], good["split"], good["model"]) == (
        "20261220T000000-aaaaaaaa", "fm-x-s0", "FM", "test", "x")
    assert good["sha256"] == _sha(a / "candidates_test.jsonl.gz") and good["weights_sha256"] == "c" * 64
    assert good["scores"] == ["2026-12-20_B-03-PT100-M-FM_x-raw_pc3080.json"] and "error" not in good
    assert bad["job"] == "fm-y-s0" and bad["error"]
    assert str(tmp_path) not in text
    assert cli.main(["bench", "b03", "list-candidates", "--runs", str(tmp_path / "no"), "--out", str(tmp_path)]) == 2


# --- SC-M4 y SC-M5 -------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
B03 = ROOT / "benchmarks/b03"


def _make_plans():
    spec = importlib.util.spec_from_file_location("make_plans_t290", B03 / "make_plans.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sc_m4_los_planes_v2_solo_cambian_de_version(monkeypatch, tmp_path):
    mod = _make_plans()
    plans = mod.v2_plans()
    assert {k: p["plan"] for k, p in plans.items()} == {"fm-v2": "fm-v2-r1", "fm-w576-eval-v2": "fm-w576-v2-r1"}
    v1 = {j["id"]: j["steps"] for n in ("fm", "fm-w576-eval")
          for j in json.loads((B03 / "plans" / f"{n}.json").read_text())["jobs"]}
    seen = []
    fake = type("M", (), {"cmd_predict": staticmethod(lambda a: seen.append(a) or 0)})
    monkeypatch.setattr(importlib, "import_module", lambda *_a, **_k: fake)
    monkeypatch.setattr(b03_cli, "score", lambda a: seen.append(a) or 0)
    monkeypatch.chdir(ROOT)
    jobs = {}
    for name, doc in plans.items():
        assert json.loads((B03 / "plans" / f"{name}.json").read_text()) == doc
        assert b03_batch.load_plan(f"benchmarks/b03/plans/{name}.json")
        assert not doc.get("shared")
        for job in doc["jobs"]:
            jobs[job["id"]] = job["steps"]
            assert [s[0] for s in job["steps"]] == ["predict", "predict", "score"]
            for old, new in zip(v1[job["id"]][-3:], job["steps"], strict=True):
                changed = {(a, b) for a, b in zip(old, new, strict=True) if a != b}
                assert changed, new
                for a, b in changed:
                    flag = new[new.index(b) - 1]
                    assert flag in ("--manifest", "--spec", "--dataset", "--gt-check", "--gt-check-val",
                                    "--gt-check-test", "--gt-rel"), (flag, a, b)
                    assert b == a.replace("FM@v1", "FM@v2").replace("17020011.json", "17020011_v2.json") or (
                        flag == "--gt-rel" and b == "labels/2022_BCN_FinalM_1_ball.json")
                argv = [t.replace("{data}", str(tmp_path / "d")).replace("{out}", str(tmp_path / "o")) for t in new]
                assert cli.main(["bench", "b03", *argv, "--max-minutes", "5"]) == 0, new
    assert set(jobs) == set(v1) and len(seen) == 3 * len(jobs)


SHA_V1 = {
    "benchmarks/manifests/PT100-z17020011-FM@v1.json": "b335410c1b656139eddac7d5bcbe8a2320decbc62cfca00cad1b7a9b058e038a",
    "benchmarks/specs/PT100-z17020011-FM@v1.json": "5bc9e3d1ef51c05631acc02261f7993f2e0ae4cf044c87229952c09da734b30f",
    "benchmarks/b03/gt_check_FinalF_1_17020011.json": "68b98d6a852f3ea2f7b1b16472389ee7a66e0e7e17d65a69f726944d77505544",
    "benchmarks/b03/gt_check_FinalM_1_17020011.json": "7a01bbf8ab4d2cfeb33f5e6e5ff302fdbe5ccd957d099b94df45cf2110e15820",
    "benchmarks/b03/plans/fm.json": "e5268a88b6a6ec1c36058cddac30ce058ef69a9947e444ad54629ab09b3f8a18",
    "benchmarks/b03/plans/fm-w576-eval.json": "9fd03e98ec9eab5421a15b2fe5e0b8b84b41a1e32fc4c798ca83320971465040",
    "benchmarks/results/2026-12-20_B-03-PT100-M-FM_wasb-288x512-raw_pc3080.json":
        "1f792906a3391bba5135347156e5b256e90e0be2b0e9d7b954e2a479acbc1b01",
    "benchmarks/results/2026-12-20_B-03-PT100-M-FM_wasb-288x512-tracker_pc3080.json":
        "cfd486d5cdddd0c723afa53e2c9d53c7ce459d5d0f44f2fee037bd94f2d01197",
}


@pytest.mark.parametrize("rel", sorted(SHA_V1))
def test_sc_m5_los_ficheros_v1_no_cambian(rel):
    assert _sha(ROOT / rel) == SHA_V1[rel]


# --- SC-D2: los ficheros versionados de FM@v2 ------------------------------------------------------------------------
def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_sc_d2_fm_v2_versionado_casa_con_v1_y_con_los_gt_check():
    v1 = _load("benchmarks/manifests/PT100-z17020011-FM@v1.json")
    path = ROOT / "benchmarks/manifests/PT100-z17020011-FM@v2.json"
    v2 = json.loads(path.read_text(encoding="utf-8"))
    assert (v2["set"], v2["version"], v2["phash"]) == (v1["set"], "v2", None)
    assert v2["label_rule"] == {"name": "labeled-range/v1", "gap": 900}
    ranges = {c["id"]: c["labeled_range"] for c in v2["clips"]}
    assert ranges == {"FinalF_1": [0, 45934], "FinalM_1": [0, 21473]}
    counts = {"FinalF_1": (37903, 8030, 1, 0, 0), "FinalM_1": (19259, 2088, 61, 65, 32480)}
    for old, new in zip(v1["clips"], v2["clips"], strict=True):
        for k in ("id", "unit", "split", "frames", "video"):
            assert old[k] == new[k], k
        cid = new["id"]
        by_kind = {e["path"].rsplit("_", 1)[1]: e for e in new["labels"]}
        assert sorted(e["path"] for e in new["labels"]) == [f"labels/2022_BCN_{cid}_{k}.json"
                                                             for k in ("ball", "homography", "pose")]
        for e in old["labels"]:
            kind = e["path"].rsplit("_", 1)[1]
            assert by_kind[kind]["sha256"] == e["sha256"] and by_kind[kind]["bytes"] == e["bytes"]
        check = _load(f"benchmarks/b03/gt_check_{cid}_17020011.json")
        check2 = _load(f"benchmarks/b03/gt_check_{cid}_17020011_v2.json")
        assert by_kind["ball.json"]["sha256"] == check["gt_sha256"] == check2["gt_sha256"]
        assert check2["measure"] == check["measure"] and check2["passed"]
        assert check2["manifest"] == {"id": "PT100-z17020011-FM@v2", "sha256": _sha(path)}
        assert check2["labeled_range"] == ranges[cid] and check2["label_rule"] == v2["label_rule"]
        assert check2["derived_from"]["sha256"] == _sha(B03 / f"gt_check_{cid}_17020011.json")
        point, empty, ambiguous, no_image, outside = counts[cid]
        assert check2["counts_by_state"] == {
            "point": point, "empty": empty, "ambiguous": ambiguous, "unlabeled": no_image + outside,
            "unlabeled_breakdown": {"no_image": no_image, "outside_range": outside}}
        assert point + empty + ambiguous + no_image + outside == new["frames"][1] + 1


def test_sc_c2_candidatos_de_otros_pesos_salen_con_2(env, tmp_path, capsys):
    _write_cands(env.run / "candidates_test.jsonl.gz", "M", env.n_test, "b" * 64, env.test_cands,
                 weights_sha256="d" * 64)
    assert cli.main(score_argv(env, tmp_path / "out")) == 2
    assert "otros pesos" in capsys.readouterr().err and not (tmp_path / "out").exists()
