"""T-244: regla (b2) y realizaciones del barrido `scripts/experiments/sweep_player_tracker.py`."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_EXP = Path(__file__).resolve().parents[1] / "scripts" / "experiments"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sw = _load("sweep_player_tracker")

NAMES = ("cruce_ocluido", "corre_hacia_companero", "publico_y_ausente", "coinciden")
CELLS = [(n, px) for n in NAMES for px in (0.0, 1.0, 2.0)]
GEO = {c: 0 for c in CELLS}
GEO[("coinciden", 1.0)], GEO[("coinciden", 2.0)], GEO[("cruce_ocluido", 2.0)] = 18, 16, 1


def _app():
    """Tabla buena: las dos celdas clave por debajo de la geometría, el resto igual que ella."""
    app = {c: [g] * 8 for c, g in GEO.items()}
    app[("cruce_ocluido", 2.0)] = [0] * 8
    app[("coinciden", 2.0)] = [10] * 8
    return app


def test_d1_decide_b2_pass():
    ok, why = sw.decide_b2(GEO, _app(), 8)
    assert ok and why == []


def test_d1_decide_b2_mean_equal_to_geometry_in_key_cell():
    ok, why = sw.decide_b2(GEO, _app() | {("cruce_ocluido", 2.0): [1] * 8}, 8)
    assert not ok and any("cruce_ocluido 2.0" in w and "no es menor" in w for w in why)


def test_d1_decide_b2_only_five_of_eight_below_with_lower_mean():
    vals = [0, 0, 0, 0, 0, 2, 2, 2]  # media 0,75 < 1; 5 de 8 <= 1
    ok, why = sw.decide_b2(GEO, _app() | {("cruce_ocluido", 2.0): vals}, 8)
    assert not ok and any("5/8" in w for w in why)
    vals = [0, 0, 0, 0, 0, 0, 2, 2]  # 6 de 8: pasa
    assert sw.decide_b2(GEO, _app() | {("cruce_ocluido", 2.0): vals}, 8)[0]


def test_d1_decide_b2_three_of_eight_above_with_lower_mean():
    vals = [10, 10, 10, 10, 10, 17, 17, 17]  # media 12,6 < 16, pero 3 de 8 por encima de 16
    ok, why = sw.decide_b2(GEO, _app() | {("coinciden", 2.0): vals}, 8)
    assert not ok and any("coinciden 2.0" in w and "5/8" in w for w in why)


def test_d1_decide_b2_zero_cell_above_geometry():
    app = _app() | {("publico_y_ausente", 0.0): [0, 0, 0, 0, 0, 0, 0, 1]}  # media 0,125 sobre 0
    ok, why = sw.decide_b2(GEO, app, 8)
    assert not ok and any("publico_y_ausente 0.0" in w and "por encima" in w for w in why)


@pytest.fixture
def recorded(monkeypatch):
    calls = []
    real = sw.track_players

    def spy(calib, frames, **kw):
        calls.append(frames)
        return real(calib, frames, **kw)

    monkeypatch.setattr(sw, "track_players", spy)
    return calls


def _embs(frames):
    return [d.embedding for fd in frames for d in fd.players]


def _geom(frames):
    return [(d.track_id, tuple(d.bbox)) for fd in frames for d in fd.players]


def test_d2_realizations(recorded):
    """r = 0 da las mismas estadísticas que sin `realizations`; r = 1 cambia sólo los descriptores."""
    kw = {"appearance": True}
    plain = sw.main(range(1), "contaminado", kw, quiet=True)
    n_plain = len(recorded)
    assert n_plain == 12
    two = sw.main(range(1), "contaminado", kw, realizations=2, quiet=True)
    assert len(two["reals"]) == 2
    assert two["reals"][0] == plain["reals"][0]
    r0, r1 = recorded[n_plain : 2 * n_plain], recorded[2 * n_plain :]
    assert len(r0) == len(r1) == 12
    for a, b in zip(r0, r1, strict=True):
        assert _geom(a) == _geom(b)  # escenario, barajado y ruido de tobillos: iguales
    assert any(_embs(a) != _embs(b) for a, b in zip(r0, r1, strict=True))
    for a, b in zip(recorded[:n_plain], r0, strict=True):
        assert _embs(a) == _embs(b)
    acc = two["acc"][None]
    assert acc["near_n"] > 0 and acc["rest_n"] > 0 and np.isfinite(acc["near_ok"])
