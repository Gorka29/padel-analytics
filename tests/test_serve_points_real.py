"""T-301 (b, c): cuentas de la medida real y órdenes `fit`, `measure` y `cut`, sólo con datos sintéticos."""

from __future__ import annotations

import numpy as np
import pytest

from padel.bench import serve_points_real as spr
from padel.bench.points_review import wilson
from padel.bench.serve_marks import PointMark

RULE = {"recall": 0.85, "precision": 0.85, "start_within_tol": 0.8, "end_abs_median_s": 2.0}


def mark(n, inicio, fin, ganador="cercana"):
    return PointMark(n, inicio, fin, ganador, "", "", "")


def emitted(start, end, loser=None, serves=None):
    return spr.EmittedPoint(start, end, serves or (start,), loser)


def score(marks, points, cut_s=100.0):
    return spr.score_points(marks, points, cut_s=cut_s, tol_s=1.0, fp_margin_s=1.0)


def test_sc13_asignacion_por_mayor_solape():
    truth = [(0.0, 10.0), (10.0, 20.0), (30.0, 40.0)]
    out = spr.assign_points(truth, [(1.0, 5.0), (4.0, 12.0), (18.0, 30.0), (19.0, 21.0)])
    assert out == [1, 1, None]  # 0–10 solapa 4 y 6 s; 10–20 solapa 2, 2 y 1 s: el primero; 30–40 no solapa
    assert spr.assign_points([(0.0, 2.0)], [(1.0, 3.0), (-1.0, 1.0)]) == [0]  # empate: el primero


def test_sc13_cuentas_con_casos_a_mano():
    marks = [mark(1, 50.0, 60.0), mark(2, 110.0, 120.0), mark(3, 130.0, 135.0), mark(4, 138.0, 145.0),
             mark(5, 150.0, 170.0, "lejana"), mark(6, 200.0, 210.0)]
    points = [
        emitted(49.8, 60.0),  # marca de ajuste: ni TP ni FP
        emitted(80.0, 85.0),  # sin marca y antes del corte: no cuenta
        emitted(110.3, 121.0, "far"),  # n = 1, ganador bueno
        emitted(129.8, 145.5, "near", (129.8, 131.0)),  # dos marcas y dos saques
        emitted(150.0, 158.0),  # marca 5 partida: el trozo menor es FP …
        emitted(160.0, 170.2),  # … y el mayor, TP sin ganador
        emitted(210.5, 211.0),  # FP: saque en (100, 211]
        emitted(220.0, 230.0),  # después de T_fin + 1: no cuenta
    ]
    s = score(marks, points)
    assert (s["marks"], s["tp"], s["fp"], s["fn"]) == (5, 3, 2, 2)
    assert s["emitted"] == 5
    assert (s["recall"]["num"], s["recall"]["den"], s["precision"]["num"], s["precision"]["den"]) == (3, 5, 3, 5)
    assert s["recall"]["ci95"] == pytest.approx(list(wilson(3, 5)))
    start, end = s["start_offset"], s["end_offset"]
    assert (start["n"], end["n"]) == (3, 3)
    assert start["median_s"] == pytest.approx(0.3) and start["abs_median_s"] == pytest.approx(0.3)
    assert start["abs_p90_s"] == pytest.approx(np.percentile([0.3, 0.2, 10.0], 90))
    assert end["median_s"] == pytest.approx(0.5) and end["abs_p90_s"] == pytest.approx(np.percentile([1.0, 0.5, 0.2], 90))
    within = {k: (v["num"], v["den"]) for k, v in s["within_tol"].items()}
    assert within == {"start": (2, 5), "end": (3, 5), "both": (1, 5)}
    assert (s["winner"]["unknown"]["num"], s["winner"]["unknown"]["den"]) == (1, 3)
    assert (s["winner"]["correct"]["num"], s["winner"]["correct"]["den"]) == (1, 2)  # con dos marcas, fallado
    assert s["emitted_two_serves"] == 1
    assert spr.verdict(s, RULE, 5) == "no se cumple"
    assert spr.verdict(s, RULE, 30) == "provisional (menos de 30 marcas): la regla no se aplica"


def test_sc13_inicio_con_el_saque_mas_cercano_y_veredicto():
    marks = [mark(1, 10.0, 15.0), mark(2, 20.0, 25.0)]
    good = [emitted(7.0, 16.5, "far", (7.0, 10.4)), emitted(20.0, 25.0, "far")]
    s = score(marks, good, cut_s=0.0)
    assert s["start_offset"]["median_s"] == pytest.approx(0.2)  # 0,4 del segundo saque y 0,0
    assert spr.verdict(s, RULE, 2) == "se cumple"
    for key, value in (("recall", 0.99), ("precision", 0.99), ("start_within_tol", 1.01), ("end_abs_median_s", 0.5)):
        bad = {**RULE, key: value}
        expected = "se cumple" if key in ("recall", "precision") else "no se cumple"
        assert spr.verdict(s, bad, 2) == expected, key


def test_sc13_sin_nada_no_es_medible():
    s = score([], [])
    assert (s["tp"], s["fp"], s["fn"]) == (0, 0, 0)
    assert s["recall"]["value"] is None and s["precision"]["value"] is None and s["precision"]["ci95"] is None
    assert s["start_offset"] == {"n": 0, "median_s": None, "abs_median_s": None, "abs_p90_s": None}
    assert spr.verdict(s, RULE, 0) == "no se cumple"


def test_sc13_las_identidades_en_200_casos_al_azar():
    rng = np.random.default_rng(301)
    for _ in range(200):
        edges = np.sort(rng.uniform(0.0, 200.0, 2 * int(rng.integers(0, 12))))
        marks = [mark(i, a, b) for i, (a, b) in enumerate(zip(edges[::2], edges[1::2]))]
        points = [emitted(a, a + float(rng.uniform(0.0, 30.0)))
                  for a in np.sort(rng.uniform(0.0, 210.0, int(rng.integers(0, 12))))]
        s = score(marks, points)
        counted = [m for m in marks if m.inicio > 100.0]
        assign = spr.assign_points([(m.inicio, m.fin) for m in marks], [(p.start, p.end) for p in points])
        hit = {j for m, j in zip(marks, assign) if j is not None and m.inicio > 100.0}
        last = max((m.fin for m in marks), default=100.0) + 1.0
        false = [j for j, p in enumerate(points) if j not in assign and 100.0 < p.start <= last]
        assert s["marks"] == len(counted) == s["tp"] + s["fn"]
        assert s["tp"] == len(hit) and s["fp"] == len(false) and s["emitted"] == len(hit) + len(false)
