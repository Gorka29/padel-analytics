"""T-218 (c): toda acción de los workflows va fijada por SHA de 40 hex con la versión en un comentario."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"

_ANY_USES = re.compile(r"""\buses["']?\s*:""")
_PINNED = re.compile(
    r"^\s*(?:- )?uses: [\w.-]+/[\w.-]+(?:/[\w./-]+)?@[0-9a-f]{40} # v\d+(?:\.\d+)*\s*$"
)


def pin_violations(text: str) -> list[str]:
    """Líneas `uses:` que no son `owner/repo[/ruta]@<sha40> # vN[.N…]`; sin `uses:` reconocido, también falla."""
    bad: list[str] = []
    found = 0
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#") or not _ANY_USES.search(line):
            continue
        found += 1
        if not _PINNED.match(line):
            bad.append(f"{n}: {line.strip()}")
    if found == 0:
        bad.append("sin ningún `uses:` reconocido")
    return bad


def _workflows() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


SHA = "a" * 40
GOOD = f"      - uses: actions/checkout@{SHA} # v4.4.0\n"


def test_sc8_los_workflows_reales_estan_fijados_por_sha():
    files = _workflows()
    assert {f.name for f in files} >= {"ci.yml", "gpu-image.yml"}
    counts = {}
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert pin_violations(text) == [], f.name
        counts[f.name] = sum(1 for ln in text.splitlines() if _ANY_USES.search(ln) and not ln.lstrip().startswith("#"))
    assert counts["ci.yml"] == 3 and counts["gpu-image.yml"] == 3  # T-304: + actions/cache


def test_sc8_la_buena_pasa():
    assert pin_violations(GOOD) == []
    assert pin_violations(f"      - uses: docker/x/sub@{SHA} # v3\n") == []


@pytest.mark.parametrize(
    "line",
    [
        "      - uses: actions/checkout@v4\n",
        "      - uses: actions/checkout@main\n",
        "      - uses: actions/checkout@abc1234 # v4.4.0\n",
        f"      - uses: actions/checkout@{'A' * 40} # v4.4.0\n",
        f"      - uses: actions/checkout@{SHA}\n",
        f'      - "uses": actions/checkout@{SHA} # v4.4.0\n',
        f"      - {{uses: actions/checkout@{SHA} # v4.4.0}}\n",
        "      - uses: ./local\n",
        "      - uses: docker://alpine:3\n",
    ],
)
def test_sc8_mutaciones_son_violaciones(line):
    assert pin_violations("steps:\n" + line)


def test_sc8_workflow_sin_uses_es_violacion():
    assert pin_violations("jobs:\n  x:\n    steps:\n      - run: ls\n")
