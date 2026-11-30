"""Contrato del CI (T-208): el workflow corre el gate de licencias y lintea lo mismo que el gate local.

Lector mínimo del subconjunto de YAML que usa `ci.yml` (sin `pyyaml`, que no es dependencia de `dev`).
Si no reconoce la estructura, devuelve una violación: falla cerrado.
"""

from __future__ import annotations

import copy
import json
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"
HARNESS_JSON = ROOT / ".claude" / "harness.json"

_KEY = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):(?:\s+(?P<val>.*))?$")
_NOT_RECOGNIZED = "estructura no reconocida: no se pudo leer el job `test` de ci.yml"


def _scalar(val: str | None) -> str:
    val = (val or "").strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
        return val[1:-1]
    return val


def _parse(ci_text: str) -> tuple[dict, list[dict]] | None:
    """Devuelve (claves del job `test`, pasos) o None si la estructura no se reconoce."""
    lines = [ln.rstrip() for ln in ci_text.splitlines()]
    try:
        i = lines.index("jobs:")
    except ValueError:
        return None
    job: dict = {}
    steps: list[dict] = []
    in_job = in_steps = False
    cur: dict | None = None
    for ln in lines[i + 1 :]:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip())
        body = ln.strip()
        if indent == 0:
            break
        if indent == 2:
            if in_job:
                break
            in_job = body == "test:"
            continue
        if not in_job:
            continue
        if indent == 4:
            in_steps = body == "steps:"
            m = _KEY.match(body)
            if m and not in_steps:
                job[m["key"]] = _scalar(m["val"])
            continue
        if in_steps:
            if indent == 6 and body.startswith("- "):
                cur = {}
                steps.append(cur)
                body, indent = body[2:], 8
            if indent == 8 and cur is not None:
                m = _KEY.match(body)
                if m:
                    cur[m["key"]] = _scalar(m["val"])
        elif indent == 8 and body.startswith("python-version:"):
            job["python-version"] = _scalar(body.split(":", 1)[1])
    if not in_job or not steps:
        return None
    return job, steps


def _matrix(job: dict) -> set[str] | None:
    raw = job.get("python-version", "")
    if not (raw.startswith("[") and raw.endswith("]")):
        return None
    return {_scalar(v) for v in raw[1:-1].split(",") if v.strip()}


def ci_violations(ci_text: str, harness_cfg: dict) -> list[str]:
    parsed = _parse(ci_text)
    if parsed is None:
        return [_NOT_RECOGNIZED]
    job, steps = parsed
    out: list[str] = []

    def tokens(step: dict) -> list[str] | None:
        run = step.get("run", "")
        if run in ("|", ">", "|-", ">-", "|+", ">+"):
            return None
        try:
            return shlex.split(run)
        except ValueError:
            return None

    def block(step: dict) -> bool:
        return step.get("run", "") in ("|", ">", "|-", ">-", "|+", ">+")

    # L1-L3: gate de licencias
    lic = [
        (n, s)
        for n, s in enumerate(steps)
        if tokens(s) in (["python", "scripts/harness/license_gate.py"], ["python3", "scripts/harness/license_gate.py"])
    ]
    any_gate = [n for n, s in enumerate(steps) if "license_gate" in s.get("run", "")]
    if len(lic) != 1 or len(any_gate) != 1:
        out.append(
            "L1: debe haber exactamente un paso `python scripts/harness/license_gate.py` sin argumentos "
            "ni modificadores"
        )
    if lic:
        n, step = lic[0]
        inst = [k for k, s in enumerate(steps) if 'pip install -e ".[dev]"' in s.get("run", "")]
        if not inst or n < inst[0]:
            out.append("L2: el gate de licencias debe ir después de instalar `.[dev]`")
        if "continue-on-error" in step or "if" in step or "continue-on-error" in job or "if" in job:
            out.append("L3: el gate de licencias no admite continue-on-error ni if")
    for _, s in [(n, s) for n, s in enumerate(steps) if "license_gate" in s.get("run", "")]:
        if re.search(r"\|\||[|;]|&&|\bexit\b", s.get("run", "")) or block(s):
            out.append("L3: el gate de licencias no puede tragar su código de salida (|, ||, ;, &&, exit)")
        if "continue-on-error" in s or "if" in s:
            out.append("L3: el gate de licencias no admite continue-on-error ni if")
    if "continue-on-error" in job:
        out.append("L3: el job no admite continue-on-error")

    # R1: lint con las rutas de commands.lint
    lint_cfg = harness_cfg.get("commands", {}).get("lint", [])
    ruff = [
        s
        for s in steps
        if (t := tokens(s)) and len(t) >= 2 and Path(t[0]).name == "ruff" and t[1] == "check"
    ]
    if any(block(s) and "ruff" in s.get("run", "") for s in steps) or any(
        s.get("run", "") in ("|", ">") for s in steps if s.get("name") == "Lint"
    ):
        out.append("R1: el paso de lint debe ser una sola línea (sin run de bloque)")
    elif len(lint_cfg) < 2 or lint_cfg[1] != "check":
        out.append("R1: commands.lint de harness.json debe ser `<ruff> check <rutas...>`")
    elif len(ruff) != 1:
        out.append("R1: debe haber exactamente un paso `ruff check` en el CI")
    else:
        if tokens(ruff[0])[2:] != lint_cfg[2:]:
            out.append(
                f"R1: las rutas del lint del CI {tokens(ruff[0])[2:]} difieren de commands.lint {lint_cfg[2:]}"
            )
        if "continue-on-error" in ruff[0] or "if" in ruff[0]:
            out.append("R1: el lint no admite continue-on-error ni if")

    # N1: nombres de los checks
    matrix = _matrix(job)
    required = set(harness_cfg.get("ci", {}).get("requiredChecks", []))
    if "name" in job:
        out.append("N1: el job `test` no puede tener `name:` propio (cambiaría el nombre del check)")
    elif matrix is None or {f"test ({v})" for v in matrix} != required:
        out.append(f"N1: los checks del job {sorted(matrix or [])} no coinciden con ci.requiredChecks {sorted(required)}")
    return out


def _real() -> tuple[str, dict]:
    return CI_YML.read_text(encoding="utf-8"), json.loads(HARNESS_JSON.read_text(encoding="utf-8"))


def test_ci_real_cumple_el_contrato():
    ci, cfg = _real()
    assert ci_violations(ci, cfg) == []


GATE = "      - name: Licencias (gate T-151)\n        run: python scripts/harness/license_gate.py\n"
LINT = "        run: ruff check src tests scripts/harness\n"


def _mut(old: str, new: str):
    def f(text: str) -> str:
        assert old in text, old
        return text.replace(old, new, 1)

    return f


MUTATIONS = {
    "sin_paso_licencias": ("L1", _mut(GATE, "")),
    "continue_on_error": ("L3", _mut(GATE, GATE + "        continue-on-error: true\n")),
    "or_true": ("L1", _mut("license_gate.py\n", "license_gate.py || true\n")),
    "input": ("L1", _mut("license_gate.py\n", "license_gate.py --input x.json\n")),
    "if_matriz": ("L3", _mut(GATE, GATE + "        if: matrix.python-version == '3.13'\n")),
    "antes_de_instalar": (
        "L2",
        lambda t: _mut(GATE, "")(t).replace("      - name: Instalar\n", GATE + "      - name: Instalar\n", 1),
    ),
    "lint_sin_harness": ("R1", _mut(LINT, "        run: ruff check src tests\n")),
    "lint_ruta_extra": ("R1", _mut(LINT, "        run: ruff check src tests scripts/harness docs\n")),
    "lint_reordenado": ("R1", _mut(LINT, "        run: ruff check tests src scripts/harness\n")),
    "job_continue_on_error": ("L3", _mut("    timeout-minutes: 20\n", "    timeout-minutes: 20\n    continue-on-error: true\n")),
    "sin_py313": ("N1", _mut('["3.11", "3.13"]', '["3.11"]')),
    "job_con_name": ("N1", _mut("  test:\n", "  test:\n    name: pruebas\n")),
    "lint_bloque": ("R1", _mut(LINT, "        run: |\n          ruff check src tests scripts/harness\n")),
    "vacio": ("estructura no reconocida", lambda t: ""),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_mutaciones_del_ci_se_detectan(name):
    rule, mutate = MUTATIONS[name]
    ci, cfg = _real()
    violations = ci_violations(mutate(ci), cfg)
    assert any(rule in v for v in violations), (name, violations)


def test_mutacion_de_harness_json_se_detecta():
    ci, cfg = _real()
    cfg2 = copy.deepcopy(cfg)
    cfg2["commands"]["lint"].append("docs")
    assert any("R1" in v for v in ci_violations(ci, cfg2))


def test_borrar_el_paso_en_copia_temporal_falla(tmp_path):
    ci, cfg = _real()
    copia = tmp_path / "ci.yml"
    copia.write_text(ci.replace(GATE, ""), encoding="utf-8")
    assert any("L1" in v for v in ci_violations(copia.read_text(encoding="utf-8"), cfg))
