"""T-246: pasos largos del repartidor (plazo renovable por progreso, tope absoluto, cortes con progreso).

Integración con el repartidor real, `claude` simulado y tiempos inyectados (nada de esperas de una hora).
Reutiliza los helpers de `test_harness_lanes.py` sin cambiarlos.
"""

from __future__ import annotations

import sys

import pytest
from harness_fakes import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl
import lanes_run


def _knobs(**env):
    import json
    cfg = json.loads((ROOT / ".claude" / "harness.json").read_text())
    return lanes_run.Knobs.from_env(env, cfg)


def test_knobs_step_max_defaults_and_validation():
    k = _knobs()
    assert k.step_max == 4 * k.iter_timeout
    assert k.max_cuts == 6
    k = _knobs(ITER_TIMEOUT="100")
    assert k.step_max == 400
    assert _knobs(ITER_TIMEOUT="10", STEP_MAX="10", MAX_CUTS="3").max_cuts == 3
    with pytest.raises(hl.Refusal) as e:
        _knobs(ITER_TIMEOUT="100", STEP_MAX="50")
    assert e.value.code == "usage"
    assert "STEP_MAX" in e.value.reason
