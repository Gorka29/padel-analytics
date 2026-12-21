"""T-136: comparación cruzada de `padel.bench.tracking` con TrackEval (oráculo de tests, ADR-010).

Contrato de empaquetado (SC7). Las secciones de métricas se añaden más abajo.
"""

from __future__ import annotations

import copy
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_RE = re.compile(
    r"^trackeval\s*@\s*git\+https://github\.com/JonathonLuiten/TrackEval(\.git)?@[0-9a-f]{40}$"
)
NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")


def _name(req: str) -> str:
    m = NAME_RE.match(req)
    return m.group(1).lower().replace("_", "-") if m else ""


def packaging_violations(pyproject: dict, src: Path) -> list[str]:
    """Violaciones del contrato SC7: TrackEval sólo en el extra `bench`, fijado por SHA, sin uso en `src/`."""
    out: list[str] = []
    proj = pyproject["project"]
    for r in proj.get("dependencies", []):
        if _name(r) == "trackeval":
            out.append(f"trackeval en [project.dependencies]: {r}")
    extras = proj.get("optional-dependencies", {})
    for extra, reqs in extras.items():
        if extra != "bench":
            out += [f"trackeval fuera de bench ({extra}): {r}" for r in reqs if _name(r) == "trackeval"]
    bench = extras.get("bench")
    if bench is None or len(bench) != 1:
        out.append(f"bench debe tener exactamente una entrada: {bench}")
    elif not PIN_RE.match(bench[0]):
        out.append(f"bench no es el repositorio oficial fijado por SHA de 40 hex: {bench[0]}")
    imp = re.compile(r"^\s*(import|from)\s+trackeval\b", re.MULTILINE)
    for f in sorted(src.rglob("*.py")):
        if imp.search(f.read_text(encoding="utf-8")):
            out.append(f"import de trackeval en {f}")
    return out


def _real() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_sc7_real_packaging_has_no_violations():
    assert packaging_violations(_real(), ROOT / "src") == []


def _mutated(mut) -> list[str]:
    d = copy.deepcopy(_real())
    mut(d)
    return packaging_violations(d, ROOT / "src")


def _set_bench(d: dict, req: str) -> None:
    d["project"]["optional-dependencies"]["bench"] = [req]


def test_sc7_mutations_are_detected():
    sha = "12c8791b303e0a0b50f753af204249e622d0281a"
    url = "git+https://github.com/JonathonLuiten/TrackEval.git@"
    cases = {
        "fork de PyPI": lambda d: _set_bench(d, "trackeval>=1"),
        "master": lambda d: _set_bench(d, f"trackeval @ {url}master"),
        "SHA de 7": lambda d: _set_bench(d, f"trackeval @ {url}{sha[:7]}"),
        "kovalp": lambda d: _set_bench(
            d, f"trackeval @ git+https://github.com/kovalp/TrackEval.git@{sha}"
        ),
        "en dependencies": lambda d: d["project"]["dependencies"].append(f"trackeval @ {url}{sha}"),
        "en dev": lambda d: d["project"]["optional-dependencies"]["dev"].append("trackeval"),
    }
    for label, mut in cases.items():
        assert _mutated(mut), f"mutación no detectada: {label}"


def test_sc7_import_in_src_is_detected(tmp_path):
    (tmp_path / "m.py").write_text("import numpy\nfrom trackeval.metrics import HOTA\n", encoding="utf-8")
    assert packaging_violations(_real(), tmp_path)


def test_sc7_pin_matches_probe_sha():
    pin = _real()["project"]["optional-dependencies"]["bench"][0]
    assert pin.endswith("@12c8791b303e0a0b50f753af204249e622d0281a")
