"""T-140 · SC-D1 (lector de la GT de pelota de PT100) y SC-D3 (comparación de dos versiones de etiquetas)."""

from __future__ import annotations

import json

import pytest

from padel.bench.pt100_ball import (
    AMBIGUOUS,
    EMPTY,
    POINT,
    UNLABELED,
    choose_gt,
    diff_ball,
    load_ball,
)


def coco(frames: dict, *, cat="ball", size=(1920, 1080), id_shift=1000, extra_cat=None):
    """`frames`: índice de fotograma → lista de cajas `[x, y, w, h]`. `image_id` desfasado del índice."""
    images, anns = [], []
    for f, boxes in frames.items():
        iid = f + id_shift
        images.append({"id": iid, "file_name": f"clip_{f:06d}.jpg", "width": size[0], "height": size[1]})
        for b in boxes:
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, "bbox": list(b)})
    if extra_cat:
        anns.append({"id": 999, "image_id": images[0]["id"], "category_id": 2, "bbox": [0, 0, 1, 1]})
    cats = [{"id": 1, "name": cat}]
    if extra_cat:
        cats.append({"id": 2, "name": extra_cat})
    return {"images": images, "annotations": anns, "categories": cats}


def write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return p


def test_sc_d1_centros_estados_y_recuentos(tmp_path):
    frames = {
        0: [[100, 200, 10, 8]],  # punto
        1: [],  # vacío
        2: [[10, 10, 4, 4], [50, 50, 4, 4]],  # ambiguo
        3: [[7, 9, 2, 2], [7, 9, 2, 2]],  # duplicado idéntico: resuelto
        # 4 y 5: sin imagen → sin etiqueta
        6: [[300, 300, 10, 10]],
    }
    gt = load_ball(write(tmp_path, "a_ball.json", coco(frames)))
    assert gt.points[0] == (105.0, 204.0)  # centro exacto, índice por file_name y no por image_id
    assert gt.points[3] == (8.0, 10.0)
    assert gt.points[6] == (305.0, 305.0)
    assert [gt.state(f) for f in range(7)] == [POINT, EMPTY, AMBIGUOUS, POINT, UNLABELED, UNLABELED, POINT]
    assert gt.counts["ambiguous"] == 1 and gt.counts["duplicates_resolved"] == 1 and gt.counts["unlabeled"] == 2
    assert gt.counts["point"] == 3 and gt.counts["empty"] == 1
    lst, usable = gt.to_list()
    assert lst[1] is None and lst[0] == (105.0, 204.0)
    assert usable.tolist() == [True, True, False, True, False, False, True]  # ni ambiguo ni sin etiqueta valen
    assert gt.recount(n_frames=9)["unlabeled"] == 4  # el rango del vídeo puede ser mayor que el de las imágenes


def test_sc_d1_categoria_ajena_y_tamano_son_errores(tmp_path):
    with pytest.raises(ValueError, match="categoría"):
        load_ball(write(tmp_path, "b.json", coco({0: [[1, 1, 2, 2]]}, extra_cat="player")))
    with pytest.raises(ValueError, match="`ball`"):
        load_ball(write(tmp_path, "c.json", coco({0: []}, cat="person")))
    with pytest.raises(ValueError, match="image_size"):
        load_ball(write(tmp_path, "d.json", coco({0: []}, size=(1280, 720))))


def test_sc_d1_la_categoria_real_de_pt100_se_llama_Ball_con_mayuscula(tmp_path):
    """Medido en `pc3080` (2026-12-18): en los `*_ball.json` reales la categoría 1 es `Ball`; `Wall` etc. van vacías."""
    doc = coco({0: [[1, 1, 2, 2]], 1: []}, cat="Ball")
    doc["categories"].append({"id": 2, "name": "Wall"})  # declarada y vacía, como en los ficheros reales
    gt = load_ball(write(tmp_path, "e.json", doc))
    assert gt.points == {0: (2.0, 2.0)} and gt.empty == {1}


def test_sc_d1_la_etiqueta_no_depende_del_orden_ni_del_image_id(tmp_path):
    a = coco({0: [[0, 0, 4, 4]], 1: [[10, 10, 4, 4]]}, id_shift=0)
    b = coco({1: [[10, 10, 4, 4]], 0: [[0, 0, 4, 4]]}, id_shift=5000)
    ga, gb = load_ball(write(tmp_path, "a.json", a)), load_ball(write(tmp_path, "b.json", b))
    assert ga.points == gb.points


def test_sc_d3_identicos_por_sha_y_diferencia_semantica(tmp_path):
    base = {0: [[100, 100, 10, 10]], 1: [[110, 100, 10, 10]], 2: [[120, 100, 10, 10]], 3: [[130, 100, 10, 10]],
            4: [[140, 100, 10, 10]], 5: []}
    a = load_ball(write(tmp_path, "a.json", coco(base)))
    a2 = load_ball(write(tmp_path, "a2.json", coco(base)))
    assert diff_ball(a, a2) == {"identical": True, "sha256": a.sha256}

    other = {k: [list(b) for b in v] for k, v in base.items()}
    for f, dx in ((0, 2.0), (1, 2.0), (2, 1.0)):  # 3 cajas movidas ≤ 2 px (el centro se mueve igual que la caja)
        other[f][0][0] += dx
    other[3] = []  # punto → vacío
    other[6] = [[1, 1, 2, 2]]  # una imagen de más
    b = load_ball(write(tmp_path, "b.json", coco(other)))
    d = diff_ball(a, b)
    assert d["identical"] is False
    assert d["moved_centres"] == 3 and d["moved_max_px"] == pytest.approx(2.0) and d["moved_median_px"] == pytest.approx(2.0)
    assert d["state_changes"] == 1
    assert d["frames_only_in_b"] == 1 and d["frames_only_in_a"] == 0


def test_sc_d3_regla_de_eleccion_de_gt():
    assert choose_gt(True, True) == "17020011"
    assert choose_gt(False, True) == "14653706"
    assert choose_gt(True, False) == "17020011"
    assert choose_gt(False, False) is None
