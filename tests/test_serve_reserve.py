"""SC11 (T-263, reapertura b′): reglas de `reserve_failures` y relleno de `score`, sin simular semillas de reserva."""

from __future__ import annotations

import numpy as np
import pytest
from serve_scenarios import Metrics, reserve_failures, score

from padel.analytics.serve_judge import ServeCall
from padel.sim import simulate_serve


def _m(**kw) -> Metrics:
    base = {"n_firm": 100, "n_firm_ok": 100, "n_nonnet": 100, "n_nodata": 0}
    base.update(kw)
    return Metrics(**base)


def test_reserve_firmes_equivocadas_en_el_borde():
    assert reserve_failures(_m(n_firm=100, n_firm_ok=99)) == []  # 1/100 = 1 %: pasa
    fails = reserve_failures(_m(n_firm=100, n_firm_ok=98))
    assert len(fails) == 1 and "firmes equivocadas 2/100" in fails[0]


def test_reserve_cuenta_los_net_firmes_en_el_denominador_y_como_error():
    m = _m(n_firm=99, n_firm_ok=99, n_net_firm=1)
    assert m.n_firm_all == 100 and m.n_firm_wrong == 1
    assert reserve_failures(m) == []
    m = _m(n_firm=99, n_firm_ok=98, n_net_firm=1)  # 2/100
    assert len(reserve_failures(m)) == 1


def test_reserve_sin_datos_en_el_borde():
    assert reserve_failures(_m(n_nodata=3)) == []
    fails = reserve_failures(_m(n_nodata=4))
    assert len(fails) == 1 and "sin datos 4/100" in fails[0]


def test_reserve_denominador_cero_falla_cerrado():
    assert len(reserve_failures(_m(n_firm=0, n_firm_ok=0))) == 1
    assert len(reserve_failures(_m(n_nonnet=0))) == 1


def _call(sv, decision: str, dx: float = 0.0, dy: float = 0.0, signed: float = 0.1) -> ServeCall:
    return ServeCall(decision=decision, t_bounce=sv.t_bounce, bounce_xy=(sv.bounce_xy[0] + dx, sv.bounce_xy[1] + dy),
                     box=sv.box, line="service", signed_distance_m=signed, band_m=0.05)


def _serve(net: bool):
    for s in range(200):
        sv = simulate_serve(s)
        if (sv.call == "net") == net:
            return sv
    raise AssertionError("sin saque de esa clase en 0-199")


def test_score_no_net_firme_equivocada_rellena_la_entrada():
    sv = _serve(False)
    wrong = "out" if sv.call == "in" else "in"
    m = Metrics()
    score(sv, _call(sv, wrong, dx=0.12, dy=-0.05, signed=-0.3), m)
    assert (m.n_firm, m.n_firm_ok, m.n_net_firm) == (1, 0, 0)
    assert m.n_firm_all == 1 and m.n_firm_wrong == 1
    (e,) = m.firm_wrong
    assert e["seed"] == sv.seed and e["truth"] == sv.call and e["decision"] == wrong
    assert e["dx_cm"] == pytest.approx(12.0, abs=1e-9) and e["dy_cm"] == pytest.approx(-5.0, abs=1e-9)
    assert e["err_cm"] == pytest.approx(np.hypot(12.0, 5.0), abs=1e-9)
    assert e["true_signed_cm"] == pytest.approx(100 * sv.signed_distance_m, abs=1e-9)
    assert e["judged_signed_cm"] == pytest.approx(-30.0, abs=1e-9)


def test_score_firme_correcta_y_dudoso_no_generan_entrada():
    sv = _serve(False)
    m = Metrics()
    score(sv, _call(sv, sv.call), m)
    score(sv, _call(sv, "doubtful", signed=0.0), m)
    assert m.firm_wrong == [] and m.n_firm == 1 and m.n_firm_wrong == 0


def test_score_net_llamado_firme_cuenta_como_equivocada():
    sv = _serve(True)
    m = Metrics()
    score(sv, _call(sv, "in", dx=0.02), m)
    assert m.n_net_firm == 1 and m.n_net_wrong == 1 and m.n_firm == 0
    assert m.n_firm_all == 1 and m.n_firm_wrong == 1
    (e,) = m.firm_wrong
    assert e["truth"] == "net" and e["true_signed_cm"] is None and e["seed"] == sv.seed
    # «dudoso» sobre un net: mal para (a)/net, pero no es una llamada firme
    m2 = Metrics()
    score(sv, _call(sv, "doubtful"), m2)
    assert m2.n_net_firm == 0 and m2.firm_wrong == []
