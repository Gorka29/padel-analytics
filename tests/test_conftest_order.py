"""T-257 y T-304: orden de los tests pesados y reparto en trozos de `conftest.py`, sin perder ni duplicar tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import (
    HEAVY,
    parse_shard,
    pytest_collection_modifyitems,
    pytest_configure,
    pytest_terminal_summary,
    pytest_testnodedown,
    split,
)

TESTS = Path(__file__).parent
HEAVY_IDS = [f"tests/{name}" for name, _ in HEAVY]


def _collect_ids(nodeids):
    """Recoge esos identificadores en un pytest aparte (0,6 s); con uno que no existe sale con 4."""
    env = {k: v for k, v in os.environ.items() if k not in ("PADEL_SHARD", "PYTEST_ADDOPTS")}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-n", "0", "-p", "no:cacheprovider", *nodeids],
        cwd=TESTS.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_run_first_entries_are_real_tests():
    """Cada entrada de `HEAVY` se recoge tal cual, con sus parámetros (un renombrado la mataría)."""
    assert HEAVY
    assert len({name for name, _ in HEAVY}) == len(HEAVY)
    assert all(seconds > 0 for _, seconds in HEAVY)
    got = _collect_ids(HEAVY_IDS)
    assert got.returncode == 0, got.stdout + got.stderr
    assert set(HEAVY_IDS) <= set(got.stdout.splitlines())


def test_t304_heavy_entry_with_a_missing_parameter_is_detected():
    """La función existe pero el parámetro no: mirar sólo el nombre no lo veía."""
    got = _collect_ids(["tests/test_heatmap.py::test_sc3_parado_en_una_celda[rows99-cols99]"])
    assert got.returncode == 4, got.stdout + got.stderr


class _Item:
    def __init__(self, nodeid):
        self.nodeid = nodeid


class _Config:
    def __init__(self):
        self.deselected = []
        self.hook = self

    def pytest_deselected(self, items):
        self.deselected += items


def _collect(nodeids):
    config, items = _Config(), [_Item(n) for n in nodeids]
    pytest_collection_modifyitems(config, items)
    return config, [i.nodeid for i in items]


REST = ["tests/test_a.py::test_x", "tests/test_b.py::test_y[1]", "tests/test_b.py::test_y[2]"]


def test_reorder_moves_only_the_listed_tests_to_the_front_and_keeps_the_rest_in_order(monkeypatch):
    """Sin `PADEL_SHARD`: los pesados van primero de mayor a menor coste, nada se quita y el resto conserva
    su orden relativo."""
    monkeypatch.delenv("PADEL_SHARD", raising=False)
    slow = [f"tests/{name}" for name, _ in sorted(HEAVY, key=lambda p: -p[1])]
    config, got = _collect(REST[:1] + HEAVY_IDS[::-1] + REST[1:])
    assert got[len(slow) :] == REST
    costs = dict(zip(HEAVY_IDS, (s for _, s in HEAVY), strict=True))
    assert sorted(got[: len(slow)]) == sorted(slow)
    assert [costs[n] for n in got[: len(slow)]] == [costs[n] for n in slow]
    assert config.deselected == []


@pytest.mark.parametrize("n", range(1, 7))
@pytest.mark.parametrize("size", [0, 1, 7, 6000])
def test_sc4_split_puts_every_test_in_exactly_one_shard(size, n):
    nodeids = (HEAVY_IDS + [f"tests/test_s.py::test_n[{i}]" for i in range(size)])[:size]
    masks = [split(nodeids, k, n) for k in range(1, n + 1)]
    assert all(len(m) == size for m in masks)
    assert [sum(col) for col in zip(*masks, strict=True)] == [1] * size


def test_split_balances_heavy_cost_and_deals_the_rest_by_position():
    """Voraz: la diferencia de coste entre trozos no pasa del test más caro. El resto va por posición."""
    rest = [f"tests/test_s.py::test_n[{i}]" for i in range(23)]
    nodeids = rest[:5] + HEAVY_IDS + rest[5:]
    cost = {f"tests/{name}": s for name, s in HEAVY}
    loads = []
    for k in range(1, 6):
        picked = [n for n, keep in zip(nodeids, split(nodeids, k, 5), strict=True) if keep]
        loads.append(sum(cost.get(n, 0) for n in picked))
        assert [n for n in picked if n not in cost] == rest[k - 1 :: 5]
    assert max(loads) - min(loads) <= max(cost.values())


def test_hook_keeps_one_shard_and_reports_the_others_as_deselected(monkeypatch):
    nodeids = REST + HEAVY_IDS
    seen = []
    for k in range(1, 6):
        monkeypatch.setenv("PADEL_SHARD", f"{k}/5")
        config, got = _collect(nodeids)
        assert sorted(got + [i.nodeid for i in config.deselected]) == sorted(nodeids)
        assert config.padel_shard_counts == (len(got), len(nodeids))
        seen += got
    assert sorted(seen) == sorted(nodeids)


@pytest.mark.parametrize("value", ["0/5", "6/5", "5", "a/b", "", "1/0", "1/5/2", " 1/5", "-1/5"])
def test_sc4_bad_shard_fails_closed(monkeypatch, value):
    with pytest.raises(pytest.UsageError):
        parse_shard(value)
    monkeypatch.setenv("PADEL_SHARD", value)
    with pytest.raises(pytest.UsageError):
        pytest_configure(_Config())


def test_good_shard_values(monkeypatch):
    assert parse_shard(None) == (1, 1)
    assert parse_shard("5/5") == (5, 5)
    monkeypatch.setenv("PADEL_SHARD", "2/5")
    pytest_configure(_Config())


def test_summary_line_reports_shard_counts_sent_by_the_workers(monkeypatch):
    """Con xdist la colección ocurre en los trabajadores: el recuento llega al controlador al cerrarse."""
    monkeypatch.setenv("PADEL_SHARD", "2/5")
    lines = []

    class Reporter:
        write_line = staticmethod(lines.append)

    node = SimpleNamespace(config=_Config(), workeroutput={"padel_shard": [11, 55]})
    pytest_testnodedown(node, None)
    node.config.option = None
    pytest_terminal_summary(Reporter(), node.config)
    assert len(lines) == 1
    assert lines[0].startswith("[T-257] ")
    assert "cpu_model=" in lines[0]
    assert lines[0].endswith("trozo=2/5 tests=11/55")
