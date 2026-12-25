"""El script de la medida de T-047 (`scripts/experiments/camera_fit_eval.py`): reservas, veredictos y avisos.

Ningún test mide de verdad: el pool y, donde hace falta, las subórdenes van sustituidos, así que ninguno ejecuta las
semillas de las reservas de QA.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
from camera_fit_scenarios import CAMERAS

from padel.court import CameraFit


class _NoPool:
    """Sustituye al pool de procesos: nada se mide."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, *args, **kwargs):
        raise AssertionError("este test no debe medir nada")


@pytest.fixture
def eval_module(monkeypatch):
    path = Path(__file__).parents[1] / "scripts" / "experiments" / "camera_fit_eval.py"
    spec = importlib.util.spec_from_file_location("camera_fit_eval", path)
    module = importlib.util.module_from_spec(spec)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS"):  # el script los fija al importarse: monkeypatch los restaura
        monkeypatch.setenv(var, os.environ.get(var, "1"))
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ProcessPoolExecutor", _NoPool)
    return module


@pytest.mark.parametrize("argv", [
    ["dev", "--seeds", "9000-9004"], ["robust", "--seeds", "8990-9000"], ["heights", "--seeds", "9004"],
    ["dev", "--reserve-b", "--seeds", "0-4"], ["dev", "--reserve-b", "--reserve"], ["robust", "--reserve-b"],
    ["heights", "--reserve-b"], ["serve", "--reserve-b"], ["ground", "--reserve-b"],
])
def test_sc18_the_eval_script_refuses_reserve_b(argv, capsys, eval_module, monkeypatch):
    _assert_refused(argv, capsys, eval_module, monkeypatch)


@pytest.mark.parametrize("argv", [["dev", "--seeds", "20-24"], ["robust", "--seeds", "24-30"],
                                  ["heights", "--seeds", "0-20"], ["dev", "--reserve", "--seeds", "0-4"]])
def test_the_eval_script_refuses_the_qa_reserve_seeds(argv, capsys, eval_module, monkeypatch):
    _assert_refused(argv, capsys, eval_module, monkeypatch)


def _assert_refused(argv, capsys, eval_module, monkeypatch):
    def forbidden(seeds, pool):  # ni siquiera se calibra: un rechazo que falle no llega a tocar la reserva
        raise AssertionError(f"se habrían ejecutado las semillas {seeds}")

    for name, (_, seeds) in list(eval_module.COMMANDS.items()):
        monkeypatch.setitem(eval_module.COMMANDS, name, (forbidden, seeds))
    with pytest.raises(SystemExit) as e:
        eval_module.main(argv)
    assert e.value.code == 2 and "reserva" in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "seeds"), [("--reserve", range(20, 25)), ("--reserve-b", range(9000, 9005))])
def test_sc18_each_reserve_flag_selects_its_seeds(flag, seeds, eval_module, monkeypatch):
    got = []
    monkeypatch.setitem(eval_module.COMMANDS, "dev", (lambda s, pool: got.append(s) or True, range(5)))
    assert eval_module.main(["dev", flag]) == 0
    assert got == [seeds]


def _fake_rows(cells, n_fail=0):
    m = {"bounce_recall": 1.0, "bounce_pos_err_mean": 0.01, "wall_recall": 1.0, "false_pos": 0}
    fit = CameraFit(True, "", 6, 1.0, 1.0, 1.0, 1.0)
    return [c | {"m": m, "pp": 1.0, "fit": fit, "notes": [], "fails": ["FP"] if i < n_fail else []}
            for i, c in enumerate(cells)]


@pytest.mark.parametrize(("seeds", "n_fail", "code", "verdict"), [
    ("100-159", 0, 0, "robust: PASA"), ("100-159", 3, 1, "robust: NO PASA"),
    ("100-129", 0, 3, "robust: SIN VEREDICTO"), ("100-129", 2, 3, "robust: SIN VEREDICTO"),
    ("100-129", 3, 1, "robust: NO PASA"), ("100-160", 0, 3, "robust: SIN VEREDICTO"),
])
def test_a_chunk_of_robust_gives_no_global_verdict(seeds, n_fail, code, verdict, eval_module, monkeypatch, capsys):
    """El tope de 2 fallos es de 60 semillas: dos trozos con 2 fallos cada uno no pueden dar PASA."""
    monkeypatch.setattr(eval_module, "measure", lambda cells, pool: _fake_rows(cells, n_fail))
    assert eval_module.main(["robust", "--seeds", seeds]) == code
    assert verdict in capsys.readouterr().out.splitlines()[-1]


@pytest.mark.parametrize(("notes", "warned"), [([], False), (["aviso de prueba"], True)])
def test_sc4_a_warning_in_a_centered_cell_fails(notes, warned, eval_module, monkeypatch):
    real = eval_module.calibrate
    monkeypatch.setattr(eval_module, "calibrate", lambda *a, **k: (real(*a, **k)[0], notes))
    good = {"bounce_recall": 1.0, "bounce_pos_err_mean": 0.01, "wall_recall": 1.0, "false_pos": 0}
    monkeypatch.setattr(eval_module, "event_metrics", lambda pairs: good)

    class Pool:
        def map(self, fn, jobs):
            return [[] for _ in jobs]

    [row] = eval_module.measure(eval_module._cells(("default",), ("zero",), (0,)), Pool())
    assert row["notes"] == notes and row["fails"] == (["avisos: 1"] if warned else [])


def test_sc14_the_script_measures_random_and_same_sign_height_errors(eval_module, monkeypatch):
    seen = []

    def fake(cells, pool):
        seen.extend((c["dz"], c["bias"], c["cam"], c["shift"]) for c in cells)
        return _fake_rows(cells)

    monkeypatch.setattr(eval_module, "measure", fake)
    assert eval_module.main(["heights"]) == 0
    assert {(dz, bias) for dz, bias, *_ in seen} == {(0.02, 0.0), (0.05, 0.0), (0.0, 0.10), (0.0, -0.10)}
    assert {(c, s) for dz, bias, c, s in seen if bias} >= {(c, s) for c in CAMERAS for s in ("plus", "minus")}
