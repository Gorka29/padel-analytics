"""T-290 · B-03 con rango etiquetado. COCO sintético y `padel.sim`; sin torch ni OpenCV."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from padel import cli
from padel.bench import b03, pt100_ball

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
