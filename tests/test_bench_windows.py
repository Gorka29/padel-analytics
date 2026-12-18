"""T-141 SC1 y SC2: métrica de ventanas uno a uno, casos exactos (sin audio)."""

from __future__ import annotations

import pytest

from padel.bench.ball import prf
from padel.bench.stats import bootstrap_ci, group_sums
from padel.bench.windows import center_windows, match_windows

PAD = 0.05


def test_sc1_two_detections_in_one_window_is_one_tp_one_fp():
    m = match_windows([(1.0, 1.4)], [1.1, 1.2], PAD)
    assert m.counts == (1, 1, 0)
    assert len(m.pairs) == 1


def test_sc1_one_detection_between_two_overlapping_padded_windows_counts_once():
    # la detección cae en las dos ventanas ampliadas; sólo puede casar con una
    m = match_windows([(1.0, 1.2), (1.22, 1.4)], [1.21], PAD)
    assert m.counts == (1, 0, 1)


def test_sc1_detection_one_ms_beyond_pad_is_outside():
    assert match_windows([(1.0, 1.4)], [1.0 - PAD - 0.001], PAD).counts == (0, 1, 1)
    assert match_windows([(1.0, 1.4)], [1.4 + PAD + 0.001], PAD).counts == (0, 1, 1)
    # y a 1 ms dentro del borde, dentro
    assert match_windows([(1.0, 1.4)], [1.0 - PAD + 0.001], PAD).counts == (1, 0, 0)
    assert match_windows([(1.0, 1.4)], [1.4 + PAD - 0.001], PAD).counts == (1, 0, 0)


def test_sc1_exact_border_is_inside_despite_float_rounding():
    assert match_windows([(1.0, 1.4)], [1.0 - PAD], PAD).counts == (1, 0, 0)
    assert match_windows([(1.0, 1.4)], [1.4 + PAD], PAD).counts == (1, 0, 0)


def test_sc1_no_detections_and_no_windows():
    assert match_windows([(0.0, 0.3), (1.0, 1.3), (2.0, 2.3)], [], PAD).counts == (0, 0, 3)
    assert match_windows([], [0.1, 0.2, 0.3, 0.4], PAD).counts == (0, 4, 0)
    assert match_windows([], [], PAD).counts == (0, 0, 0)


@pytest.mark.parametrize("order", ["asc", "desc"])
def test_sc1_greedy_fails_but_maximum_cardinality_matches_both(order):
    # A=[0, 1], B=[0,9, 1,2]; 0,95 admisible para las dos, 0,5 sólo para A: un voraz que da 0,95 a A deja 0,5 sin par.
    windows = [(0.0, 1.0), (0.9, 1.2)]
    dets = [0.95, 0.5] if order == "desc" else [0.5, 0.95]
    m = match_windows(windows, dets, 0.0)
    assert m.counts == (2, 0, 0)
    by_window = {i: dets[j] for i, j in m.pairs}
    assert by_window == {0: 0.5, 1: 0.95}


def test_sc1_tie_prefers_nearest_window_center():
    # una detección admisible para dos ventanas y una sola ventana por detección: se queda con la de centro más cercano
    m = match_windows([(1.0, 1.2), (1.1, 1.5)], [1.15], PAD)
    assert m.counts == (1, 0, 1)
    assert m.pairs == ((0, 0),)


def test_sc1_rejects_bad_input():
    with pytest.raises(ValueError):
        match_windows([(2.0, 1.0)], [1.5], PAD)
    with pytest.raises(ValueError):
        match_windows([(1.0, 2.0)], [1.5], -0.1)


def test_sc2_never_matches_across_rallies():
    # el mismo instante 5,0 es golpe en el rally A y detección en el rally B: no se cruzan
    rally_a = ([(5.0, 5.3)], [])
    rally_b = ([], [5.1])
    a = match_windows(*rally_a, PAD)
    b = match_windows(*rally_b, PAD)
    assert a.counts == (0, 0, 1)
    assert b.counts == (0, 1, 0)
    tp, fp, fn = (a.tp + b.tp, a.fp + b.fp, a.fn + b.fn)
    assert (tp, fp, fn) == (0, 1, 1)


def test_sc2_center_reference_exact_counts():
    windows = [(1.0, 1.5), (3.0, 3.2), (6.0, 7.0)]  # centros 1,25 / 3,1 / 6,5
    cw = center_windows(windows)
    assert cw == [(1.25, 1.25), (3.1, 3.1), (6.5, 6.5)]
    # 1,30 (a 50 ms: dentro), 3,16 (a 60 ms: fuera), 6,2 (dentro de la ventana anotada pero a 300 ms del centro)
    dets = [1.30, 3.16, 6.2]
    assert match_windows(cw, dets, PAD).counts == (1, 2, 2)
    # contra la ventana anotada completa (pad 50 ms) las tres son TP: la referencia es más estricta
    assert match_windows(windows, dets, PAD).counts == (3, 0, 0)


def test_sc2_center_windows_with_half_width():
    assert center_windows([(1.0, 2.0)], 0.05) == [(1.45, 1.55)]
    with pytest.raises(ValueError):
        center_windows([(1.0, 2.0)], -1.0)


def test_sc2_counts_feed_group_sums_prf_and_bootstrap_by_rally():
    rallies = {
        "r1": ([(1.0, 1.2), (2.0, 2.2)], [1.1, 2.1]),  # 2,0,0
        "r2": ([(1.0, 1.2)], [1.1, 3.0]),  # 1,1,0
        "r3": ([(1.0, 1.2), (2.0, 2.2)], [1.1]),  # 1,0,1
    }
    counts = {k: match_windows(w, d, PAD).counts for k, (w, d) in rallies.items()}
    assert counts == {"r1": (2, 0, 0), "r2": (1, 1, 0), "r3": (1, 0, 1)}
    tot = [sum(c[i] for c in counts.values()) for i in range(3)]
    assert tot == [4, 1, 1]
    s = prf(*tot)
    assert s["precision"] == pytest.approx(0.8)
    assert s["recall"] == pytest.approx(0.8)
    assert s["f1"] == pytest.approx(0.8)
    # los contadores por rally son la entrada de group_sums / bootstrap_ci (bloque = rally)
    ids, sums = group_sums([c for c in counts.values()], list(counts))
    assert ids == ["r1", "r2", "r3"]
    assert sums.tolist() == [[2, 0, 0], [1, 1, 0], [1, 0, 1]]
    ci = bootstrap_ci(sums, lambda s: prf(*s)["f1"], n_boot=200)
    assert ci is not None and 0.0 <= ci[0] <= ci[1] <= 1.0
