"""`ball_events_dump.compare` detecta listas de golpes de distinta longitud (T-212)."""

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "ball_events_dump", Path(__file__).resolve().parents[1] / "scripts/experiments/ball_events_dump.py"
)
dump = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dump)

_EV = ["bounce", 10, None, "0.5", ["1.0", "2.0"]]


def _write(tmp_path, name, shots):
    p = tmp_path / name
    p.write_text(json.dumps({"k": shots}))
    return str(p)


def test_compare_detecta_distinto_numero_de_golpes(tmp_path):
    a = _write(tmp_path, "a.json", [[_EV], [_EV]])
    b = _write(tmp_path, "b.json", [[_EV]])
    assert dump.compare(a, b) == 1


def test_compare_iguales(tmp_path):
    a = _write(tmp_path, "a.json", [[_EV]])
    assert dump.compare(a, a) == 0
