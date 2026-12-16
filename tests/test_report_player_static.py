"""T-053: comprobaciones sin navegador del reproductor web del informe (`web/report_player/`) y del extra `e2e`."""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("license_gate", ROOT / "scripts/harness/license_gate.py")
license_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(license_gate)


def test_sc_g5_playwright_only_in_e2e_extra():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = meta["optional-dependencies"]
    assert any(r.lower().startswith("playwright") for r in extras["e2e"])
    assert not any(r.lower().startswith("playwright") for r in meta["dependencies"])
    assert not any(r.lower().startswith("playwright") for r in extras["dev"])
    assert "e2e" in license_gate.EXTRAS
