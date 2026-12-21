"""Visor de benchmark (T-273): GT `*_ball.json` de PT100. Sólo API pública (`viewer.load_gt`, `build`, `main`):
tiene que pasar sin tocarlo con el lector provisional y con `pt100_ball.load_ball` (ADR-037)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from bench_viewer_scenarios import camera_1080, degrade_ball, write_pt100_ball

from padel.bench import ball as ballm
from padel.bench import viewer
from padel.detections_io import DetectionsHeader, read_detections, write_detections

SRC = {"gt": {"format": "pt100-ball", "name": "t_ball.json", "sha256": "0" * 64},
       "pred": {"format": "detections", "name": "pred.jsonl", "sha256": "1" * 64}}


@pytest.fixture
def fx(tmp_path):
    coco = tmp_path / "in" / "clip_ball.json"
    coco.parent.mkdir()
    truth = write_pt100_ball(coco)
    cam = camera_1080()
    head = DetectionsHeader(30.0, (cam.width, cam.height))
    pred = coco.parent / "pred.jsonl"
    write_detections(pred, head, degrade_ball(truth["frames"], 1080))
    return coco, pred, truth


def test_sc2_lector_y_identidad(fx):
    coco, pred, truth = fx
    gt = viewer.load_gt(coco)
    assert gt.fmt == "pt100-ball" and gt.image_size == (1920, 1080)
    for k, (u, v) in truth["centers"].items():
        assert gt.frames[k].state == "point"
        assert gt.frames[k].ball == pytest.approx((u, v), abs=1e-9)
    assert gt.frames[truth["duplicate"]].state == "point"  # cajas idénticas: un punto
    assert gt.frames[truth["ambiguous"]].state == "ambiguous"
    assert gt.frames[truth["unlabeled"]].state == "unlabeled"
    assert gt.frames[truth["start"] + 45].state == "empty"  # fotograma tapado por la red
    ph, pf = read_detections(pred)
    doc = viewer.build(gt, ph, pf, sources=SRC)
    ne = doc["not_evaluated"]
    assert (ne["gt_ambiguous"], ne["gt_unlabeled"], ne["pred_without_gt"]) == (1, 1, 0)
    fr = doc["frames"]
    for k in (truth["ambiguous"], truth["unlabeled"]):
        i = fr["frame"].index(k)
        assert all(doc["classes"][key][i] == "not_evaluated" for key in doc["classes"])
        assert all(f["frame"] != k for key in doc["failures"] for f in doc["failures"][key])
    assert fr["gt_boxes"][0] == [] and fr["pred_boxes"][0] != []  # sin cajas de jugadores en la GT
    usable = [f for f in truth["frames"] if f.frame not in (truth["ambiguous"], truth["unlabeled"])]
    pm = {f.frame: f for f in pf}
    g = [truth["centers"].get(f.frame) for f in usable]
    p = [(pm[f.frame].ball.u, pm[f.frame].ball.v) if pm[f.frame].ball else None for f in usable]
    for tau in (4.0, 8.0, 15.0):
        c = ballm.ball_counts(g, p, 1080, tau)
        n = doc["counts"][f"{tau:g}"]
        assert n["missed"] + n["large_error"] == c.fn.sum() == n["fn"]
        assert n["false_positive"] + n["large_error"] == c.fp.sum() == n["fp"]
        assert n["large_error"] >= 1 and n["missed"] >= 1 and n["false_positive"] >= 1


def test_sc2_main_con_pt100(fx, tmp_path):
    coco, pred, _ = fx
    out = tmp_path / "o" / "v.json"
    assert viewer.main(["--gt", str(coco), "--pred", str(pred), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["sources"]["gt"]["format"] == "pt100-ball"


def _coco(path: Path, **over):
    d = {"images": [{"id": 1, "file_name": "frame_000001.jpg", "width": 1920, "height": 1080},
                    {"id": 2, "file_name": "frame_000002.jpg", "width": 1920, "height": 1080}],
         "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 4, 4]}],
         "categories": [{"id": 1, "name": "Ball"}]}
    d.update(over)
    path.write_text(json.dumps(d))
    return path


def test_lector_minimo_a_mano(tmp_path):
    gt = viewer.load_gt(_coco(tmp_path / "a_ball.json"))
    assert gt.frames[1].state == "point" and gt.frames[1].ball == (12.0, 12.0)
    assert gt.frames[2].state == "empty"


BAD = {
    "categoria": ({"categories": [{"id": 1, "name": "Person"}]}, "categoría `ball`"),
    "tamano": ({"images": [{"id": 1, "file_name": "frame_000001.jpg", "width": 1280, "height": 720}]},
               "image_size"),
    "indice_repetido": ({"images": [{"id": 1, "file_name": "frame_000001.jpg", "width": 1920, "height": 1080},
                                     {"id": 2, "file_name": "x_000001.jpg", "width": 1920, "height": 1080}]},
                        "mismo índice"),
    "otra_categoria": ({"categories": [{"id": 1, "name": "Ball"}, {"id": 2, "name": "Player"}],
                            "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [1, 1, 1, 1]}]},
                       "otra categoría"),
    "imagen_inexistente": ({"annotations": [{"id": 1, "image_id": 99, "category_id": 1, "bbox": [1, 1, 1, 1]}]},
                           "imagen inexistente"),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_sc3_coco_roto(tmp_path, capsys, case):
    over, cause = BAD[case]
    (tmp_path / "in").mkdir()
    coco = _coco(tmp_path / "in" / "rota_ball.json", **over)
    pred = tmp_path / "in" / "pred.jsonl"
    write_detections(pred, DetectionsHeader(30.0, (1920, 1080)), [])
    out = tmp_path / "out" / "v.json"
    with pytest.raises(ValueError, match=cause):
        viewer.load_gt(coco)
    assert viewer.main(["--gt", str(coco), "--pred", str(pred), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "rota_ball.json" in err and cause in err
    assert not out.exists() and not out.parent.exists()


def test_sc6_pt100_con_prediccion_1280x720(tmp_path, capsys):
    coco = _coco(tmp_path / "a_ball.json")
    pred = tmp_path / "pred.jsonl"
    write_detections(pred, DetectionsHeader(30.0, (1280, 720)), [])
    out = tmp_path / "o" / "v.json"
    assert viewer.main(["--gt", str(coco), "--pred", str(pred), "--out", str(out)]) == 2
    assert "image_size" in capsys.readouterr().err and not out.exists()


def test_formato_por_nombre(tmp_path, capsys):
    with pytest.raises(ValueError, match="formato"):
        viewer.guess_gt_format("x.csv")
    assert viewer.guess_gt_format("a.jsonl.gz") == "detections"
    assert viewer.guess_gt_format("a_ball.json") == "pt100-ball"


@pytest.mark.parametrize("case", ["sin_width", "sin_bbox", "sin_category_id", "sin_images", "bbox_corta"])
def test_coco_con_campo_ausente_es_codigo_2(tmp_path, capsys, case):
    img = {"id": 1, "file_name": "frame_000001.jpg", "width": 1920, "height": 1080}
    ann = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2]}
    over = {
        "sin_width": {"images": [{k: v for k, v in img.items() if k != "width"}], "annotations": []},
        "sin_bbox": {"images": [img], "annotations": [{k: v for k, v in ann.items() if k != "bbox"}]},
        "sin_category_id": {"images": [img],
                            "annotations": [{k: v for k, v in ann.items() if k != "category_id"}]},
        "sin_images": {"images": None},
        "bbox_corta": {"images": [img], "annotations": [{**ann, "bbox": [1, 2]}]},
    }[case]
    (tmp_path / "in").mkdir()
    coco = _coco(tmp_path / "in" / "rota_ball.json", **over)
    pred = tmp_path / "in" / "pred.jsonl"
    write_detections(pred, DetectionsHeader(30.0, (1920, 1080)), [])
    out = tmp_path / "out" / "v.json"
    assert viewer.main(["--gt", str(coco), "--pred", str(pred), "--out", str(out)]) == 2
    assert "rota_ball.json" in capsys.readouterr().err
    assert not out.exists() and not out.parent.exists()
