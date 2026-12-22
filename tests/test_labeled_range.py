"""T-290 · regla `labeled-range/v1` (SC-E2, SC-E2b). GT hecha a mano: la regla sólo mira etiquetas y longitud."""

from __future__ import annotations

import pytest

from padel.bench import pt100_ball


def make_gt(n_images: int, boxes, *, ambiguous=(), no_image=()) -> pt100_ball.BallGT:
    """GT con imagen en `[0, n_images)` salvo `no_image`; con caja en `boxes`; `ambiguous` con dos cajas."""
    points = {f: (100.0, 100.0) for f in boxes if f not in ambiguous}
    amb = frozenset(ambiguous)
    empty = frozenset(f for f in range(n_images) if f not in points and f not in amb and f not in set(no_image))
    return pt100_ball.BallGT(name="x_ball.json", sha256="0" * 64, image_size=(1920, 1080), points=points, empty=empty,
                             ambiguous=amb, lo=0, hi=n_images - 1)


def every(a: int, b: int, step: int = 60) -> list[int]:
    """Cajas cada `step` en `[a, b]`, con `a` y `b` incluidos."""
    return sorted({*range(a, b + 1, step), b})


def test_la_regla_es_v1_con_900_fotogramas():
    assert (pt100_ball.LABEL_RULE, pt100_ball.LABEL_GAP) == ("labeled-range/v1", 900)


@pytest.mark.parametrize("tail, stop", [(899, 3000), (900, 2100)])
def test_sc_e2_final_sin_caja(tail, stop):
    gt = make_gt(3000, every(0, 2999 - tail))
    r = pt100_ball.labeled_range(gt, 3000)
    assert (r.start, r.stop, r.n_frames, r.last_box) == (0, stop, 3000, 2999 - tail)
    assert r.is_full is (stop == 3000)


@pytest.mark.parametrize("head, start", [(899, 0), (900, 900)])
def test_sc_e2_principio_sin_caja(head, start):
    r = pt100_ball.labeled_range(make_gt(3000, every(head, 2999)), 3000)
    assert (r.start, r.stop) == (start, 3000)


def test_sc_e2_final_sin_imagen_y_n_mayor_que_hi():
    # imagen hasta el 2599, de 2000 en adelante parte sin imagen, n = 3000: sin imagen = sin caja
    gt = make_gt(2600, every(0, 1999), no_image=range(2100, 2400))
    r = pt100_ball.labeled_range(gt, 3000)
    assert (r.start, r.stop) == (0, 2000)
    assert r.outside == {"point": 0, "empty": 300, "ambiguous": 0, "unlabeled": 700}


def test_sc_e2_el_ambiguo_es_caja():
    gt = make_gt(3000, [*every(0, 1999), 2500], ambiguous=[2500])
    r = pt100_ball.labeled_range(gt, 3000)
    assert (r.stop, r.last_box) == (3000, 2500)


def test_sc_e2_hueco_interior_899_se_conserva():
    gt = make_gt(3000, [*every(0, 1000), *every(1900, 2999)])  # 1001..1899 = 899 sin caja
    r = pt100_ball.labeled_range(gt, 3000)
    assert r.is_full


def test_sc_e2_hueco_interior_900_es_error_con_los_indices():
    gt = make_gt(3000, [*every(0, 1000), *every(1901, 2999)])
    with pytest.raises(ValueError, match=r"del 1001 al 1900"):
        pt100_ball.labeled_range(gt, 3000)


def test_sc_e2_sin_cajas_y_caja_de_mas_son_error():
    with pytest.raises(ValueError, match="ninguna caja"):
        pt100_ball.labeled_range(make_gt(100, []), 100)
    with pytest.raises(ValueError, match="fuera de"):
        pt100_ball.labeled_range(make_gt(100, [99]), 99)


def test_sc_e2b_recuentos_por_estado_suman_n():
    # 3000 fotogramas: 17 puntos (0, 60, …, 960), 1 ambiguo (961), 5 sin imagen dentro (10..14), tramo final fuera
    gt = make_gt(3000, [*range(0, 961, 60), 961], ambiguous=[961], no_image=range(10, 15))
    r = pt100_ball.labeled_range(gt, 3000)
    assert (r.start, r.stop) == (0, 962)
    c = r.counts_by_state()
    assert c == {"point": 17, "empty": 962 - 17 - 1 - 5, "ambiguous": 1, "unlabeled": 5 + 2038,
                 "unlabeled_breakdown": {"no_image": 5, "outside_range": 2038}}
    assert c["point"] + c["empty"] + c["ambiguous"] + c["unlabeled"] == 3000
    assert gt.counts == {}  # la regla no toca los recuentos de la GT
