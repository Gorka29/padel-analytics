"""T-140 · SC-L1 (fuga por `trained_on`) y SC-R1 (estados y contenido de la fila de B-03)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from helpers.ball_render import ball_uv_series, scaled_camera

from padel.bench import b03_result
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.sim import simulate_rally

GIT = {"sha": "a" * 40, "dirty": False}
HOST = {"name": "pc3080"}
CAM = scaled_camera(1920, 1080)


# --- entorno sintético: spec + manifiesto congelado sin pHash, con o sin la GT de pelota entre las etiquetas -------
def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _spec(root: Path, name: str, test: str, with_ball: bool) -> Path:
    clips = []
    for cid, split in (("F", "train" if test == "M" else "test"), ("M", _test_split(test, "M"))):
        labels = [f"labels/{cid}_homography.json", f"labels/{cid}_pose.json"]
        if with_ball:
            labels.append(f"labels/{cid}_ball.json")
        clips.append({"id": cid, "unit": f"match-{cid}", "split": split, "frames": [0, 99], "video": None,
                      "labels": labels})
    sp = root / f"{name}.json"
    sp.write_text(json.dumps({"schema": manm.SPEC_SCHEMA, "set": name.split("@")[0], "version": "v1",
                              "split_unit": "match", "clips": clips}))
    return sp


def _test_split(test, cid):
    return "test" if test == cid else "train"


@pytest.fixture()
def env(tmp_path):
    root = tmp_path / "data"
    for cid in ("F", "M"):
        for kind in ("homography", "pose", "ball"):
            _write(root / "labels" / f"{cid}_{kind}.json", json.dumps({"k": kind, "clip": cid}))
    out = {"root": root}
    for key, test, with_ball in (("fm_ball", "M", True), ("fm_noball", "M", False), ("mf_ball", "F", True)):
        name = {"fm_ball": "PT100-test-FMB", "fm_noball": "PT100-test-FM", "mf_ball": "PT100-test-MFB"}[key]
        sp = _spec(root, name, test, with_ball)
        man = manm.freeze(manm.load_spec(sp, root), root, phash=False)
        out[key] = (sp, man, f"{name}@v1")
    return out


# --- candidatos sintéticos ----------------------------------------------------------------------------------------
def _split(seeds, rng, *, segments=None):
    """Rallies simulados concatenados (varios bloques de IC); 1 de cada 7 fotogramas sin pelota."""
    truth = []
    for s in seeds:
        truth += ball_uv_series(CAM, simulate_rally(s, fps=60.0, cam=CAM, detections=False).ball_xyz)
    truth = [None if f % 7 == 0 else p for f, p in enumerate(truth)]
    n = len(truth)
    assert n >= 1700
    cands, gt = {}, []
    for f, p in enumerate(truth):
        fc = []
        gt.append(None if p is None else (float(p[0]), float(p[1])))
        if p is not None and rng.random() > 0.10:
            fc.append((p[0] + rng.normal(0, 1.5), p[1] + rng.normal(0, 1.5), 0.7 + 0.2 * rng.random()))
        if rng.random() < 0.15:
            fc.append((float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080)), 0.2 + 0.3 * rng.random()))
        cands[f] = fc
    segs = segments or [(0, n)]
    return b03_result.Split(gt=gt, usable=np.ones(n, bool), cands=cands, segments=segs, height=1080)


def _scored(mode="raw"):
    rng = np.random.default_rng(0)
    return b03_result.score_selection(_split((2, 6, 7), rng, segments=[(20, 1500)]), _split((0, 1, 5, 9), rng), mode)


MODEL = {"name": "wasb@288x512-raw", "weights_sha256": "b" * 64}


def _row(env, key, *, trained_on, gt_name="M_ball.json"):
    sp, man, dataset = env[key]
    checks = b03_result.result_checks(
        man, sp, env["root"], dataset, GIT, [], gt_path=env["root"] / "labels" / gt_name,
        gt_rel=f"labels/{gt_name}", trained_on=trained_on)
    return b03_result.build_row(
        conjunto="PT100-M", fold="FM", selection="raw", model=MODEL, scored=_scored(), dataset=dataset,
        manifest={"path": "m.json", "sha256": "0" * 64}, checks=checks, env={"python": "3"}, host=HOST, git=GIT,
        facts={"candidates_sha256": "c" * 64, "video_sha256": "d" * 64, "gt_check_sha256": "e" * 64})


TRAINED_F = b03_result.trained_on_entries("PT100-test-FM@v1", [{"id": "F", "unit": "match-F", "video_sha256": "f" * 64}])


# --- SC-L1 -----------------------------------------------------------------------------------------------------
def test_sc_l1_un_modelo_fm_evaluado_con_mf_es_invalid_leak(env):
    leak = _row(env, "mf_ball", trained_on=TRAINED_F, gt_name="F_ball.json")  # test = F, entrenado en F
    assert leak["status"] == "invalid_leak" and "trained_on" in leak["notes"]
    ok = _row(env, "fm_ball", trained_on=TRAINED_F)  # test = M
    assert ok["status"] != "invalid_leak"


def test_sc_l1_la_fuga_gana_a_los_demas_motivos(env):
    leak = _row(env, "mf_ball", trained_on=TRAINED_F, gt_name="M_ball.json")  # además, GT que no es del test
    assert leak["status"] == "invalid_leak"
    assert any("no es unas etiquetas" in r for r in leak["notes"].split("; "))


# --- SC-R1 -----------------------------------------------------------------------------------------------------
KEYS = ["ball_f1@8px[f1opt]", "ball_f1@4px[f1opt]", "ball_f1@8px[strict]", "ball_f1@8px[lax]",
        "ball_recall@8px[con_pelota]", "ball_precision@8px[con_pelota]", "ball_fp_per_1000[sin_pelota]",
        "ball_specificity[sin_pelota]"]


def _check_content(res):
    for k in KEYS:
        assert k in res["metrics"], k
    assert res["metrics"]["ball_f1@8px[f1opt]"]["ci95"] is not None
    assert res["metrics"]["ball_fp_per_1000[sin_pelota]"]["ci95"] is not None
    assert res["gt_noise_floor"] == "≈ 2 px, estimado, no medido"
    assert "YOLO" in res["gt_bias_note"] and "validación: bloques" in res["validation_note"]
    for v in ("f1opt", "strict", "lax"):
        assert "threshold" in res["thresholds"][v]
    assert res["candidates_sha256"] == "c" * 64 and res["video_sha256"] == "d" * 64
    assert res["suite"] == "B-03-PT100-M-FM" and res["host"]["name"] == "pc3080"
    resm.validate_result(res)
    json.dumps(res, allow_nan=False)


def test_sc_r1_manifiesto_sin_phash_con_la_gt_entre_las_etiquetas_es_incomplete(env):
    res = _row(env, "fm_ball", trained_on=TRAINED_F)
    assert res["status"] == "incomplete"
    assert "manifiesto sin control pHash" in res["notes"]
    _check_content(res)


def test_sc_r1_manifiesto_fm_v1_sin_la_gt_de_pelota_es_invalid_manifest_con_ruta_relativa(env):
    res = _row(env, "fm_noball", trained_on=TRAINED_F)
    assert res["status"] == "invalid_manifest"
    assert "labels/M_ball.json no es unas etiquetas de un clip del split 'test' del manifiesto" in res["notes"]
    assert str(env["root"]) not in json.dumps(res)  # ninguna ruta del PC
    _check_content(res)


def test_sc_r1_sin_gt_check_aprobado_no_hay_resultado():
    good = {"passed": True, "video_sha256": "v", "gt_sha256": "g"}
    b03_result.require_gt_check(good, video_sha256="v", gt_sha256="g")
    with pytest.raises(ValueError, match="no aprobado"):
        b03_result.require_gt_check({"passed": False, "failures": ["hit(0) = 0.2"]}, video_sha256="v", gt_sha256="g")
    with pytest.raises(ValueError, match="otro vídeo"):
        b03_result.require_gt_check(good, video_sha256="x", gt_sha256="g")
    with pytest.raises(ValueError, match="otro vídeo"):
        b03_result.require_gt_check(good, video_sha256="v", gt_sha256="y")


# --- puntuación: umbrales de validación y selección -------------------------------------------------------------
def test_umbrales_de_validacion_y_metricas_de_test_son_coherentes():
    for mode in ("raw", "tracker"):
        s = _scored(mode)
        f1 = s["variants"]["f1opt"]
        assert f1["threshold"]["threshold"] is not None and f1["threshold"]["f1"] > 0.6
        t8 = f1["test"]["8"]
        assert t8["with_ball"]["tp"] + t8["no_ball"]["tp"] == t8["all"]["tp"]
        assert t8["with_ball"]["fp"] + t8["no_ball"]["fp"] == t8["all"]["fp"]
        strict = s["variants"]["strict"]["threshold"]
        if strict["threshold"] is not None:
            assert strict["precision"] >= 0.95
        m = b03_result.metrics_of(s)
        assert m["ball_f1@8px[f1opt]"]["value"] >= m["ball_f1@4px[f1opt]"]["value"]


def test_los_candidatos_ida_y_vuelta_son_deterministas_y_distinguen_sin_ventana_de_no_evaluado():
    cands = {0: None, 1: [(1.5, 2.5, 0.9)], 3: []}
    header = {"clip": "F", "n_frames": 5}
    data = b03_result.dump_candidates(header, cands)
    assert data == b03_result.dump_candidates(header, cands)
    h, back = b03_result.parse_candidates(data)
    assert h == header and back == {0: None, 1: [(1.5, 2.5, 0.9)], 3: []} and 2 not in back
    with pytest.raises(ValueError):
        b03_result.parse_candidates(__import__("gzip").compress(b'{"schema": "otro", "header": {}}\n'))


def test_variante_no_alcanzable_deja_las_metricas_en_none():
    rng = np.random.default_rng(3)
    val, test = _split((2, 6, 7), rng, segments=[(20, 1500)]), _split((0, 1, 5, 9), rng)
    for f in val.frames():  # todo candidato ruidoso: ninguna precisión llega a 0,95
        val.cands[f] = [(1.0, 1.0, 0.5)]
    s = b03_result.score_selection(val, test, "raw")
    assert s["variants"]["strict"]["test"] is None
    m = b03_result.metrics_of(s)
    assert m["ball_f1@8px[strict]"]["value"] is None
    assert s["variants"]["strict"]["threshold"]["reason"] == "no alcanzable en validación"
