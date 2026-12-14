"""T-257: el orden `RUN_FIRST` de `conftest.py` no se queda con entradas muertas ni deja tests fuera."""

from __future__ import annotations

import ast
from pathlib import Path

from conftest import RUN_FIRST, pytest_collection_modifyitems

TESTS = Path(__file__).parent


def test_run_first_entries_are_real_tests():
    """Cada entrada de `RUN_FIRST` es una función `test_*` que existe en su fichero (un renombrado la mataría)."""
    assert RUN_FIRST
    for entry in RUN_FIRST:
        fname, func = entry.split("::")
        tree = ast.parse((TESTS / fname).read_text(encoding="utf-8"))
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert func in names, entry


class _Item:
    def __init__(self, nodeid):
        self.nodeid = nodeid


def test_reorder_moves_only_the_listed_tests_to_the_front_and_keeps_the_rest_in_order():
    """Con una colección sintética: los listados van primero (en el orden de `RUN_FIRST`), nada se pierde ni
    se duplica y el resto conserva su orden relativo (también las variantes parametrizadas)."""
    slow = [f"tests/{e}" for e in RUN_FIRST]
    rest = ["tests/test_a.py::test_x", "tests/test_b.py::test_y[1]", "tests/test_b.py::test_y[2]"]
    items = [_Item(n) for n in rest[:1] + slow[::-1] + rest[1:]]
    pytest_collection_modifyitems(items)
    got = [i.nodeid for i in items]
    assert got == slow + rest
