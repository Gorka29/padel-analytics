"""T-304 (SC5): el tope por test de `pytest-timeout` corta el test colgado, lo nombra y deja seguir a la suite."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

INI = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
    "pytest"
]["ini_options"]

MODULE = """\
import time


def test_asleep():
    time.sleep({sleep})


def test_fine():
    pass
"""


def _run(tmp_path, sleep, *opts):
    """Pytest aparte, fuera de `tests/` (sin el conftest ni el ini del repo), con 2 trabajadores de xdist."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_nap.py").write_text(MODULE.format(sleep=sleep), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-rA", "-p", "no:cacheprovider", *opts],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_repo_configures_the_cap():
    """600 s por test, con señal (falla sólo ese test) y volcado de trazas después, para cuelgues en código C."""
    assert INI["timeout"] == 600
    assert INI["timeout_method"] == "signal"
    assert INI["faulthandler_timeout"] > INI["timeout"]


def test_cap_names_the_hung_test_and_the_rest_still_passes(tmp_path):
    got = _run(tmp_path, 30, "-o", "timeout=1", "-o", f"timeout_method={INI['timeout_method']}")
    out = got.stdout + got.stderr
    assert got.returncode == 1, out
    assert "FAILED test_nap.py::test_asleep - Failed: Timeout" in out
    assert "PASSED test_nap.py::test_fine" in out


def test_without_the_cap_a_slow_test_is_not_cut(tmp_path):
    """Control negativo: el mismo montaje sin la opción de tope deja acabar a un test más largo que aquel tope."""
    got = _run(tmp_path, 2)
    out = got.stdout + got.stderr
    assert got.returncode == 0, out
    assert "PASSED test_nap.py::test_asleep" in out
