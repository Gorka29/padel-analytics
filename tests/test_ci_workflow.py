"""Contrato del CI (T-208): el workflow corre el gate de licencias y lintea lo mismo que el gate local.

Lector mínimo del subconjunto de YAML que usa `ci.yml` (sin `pyyaml`, que no es dependencia de `dev`).
Si no reconoce la estructura, devuelve una violación: falla cerrado.
"""

from __future__ import annotations

import copy
import json
import re
import shlex
import tomllib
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
    in_job = in_steps = in_env = False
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
                in_env = False
                m = _KEY.match(body)
                if m and m["key"] == "env" and not (m["val"] or "").strip():
                    cur["env"] = {}  # T-136: variables del paso (un nivel de anidado)
                    in_env = True
                elif m:
                    cur[m["key"]] = _scalar(m["val"])
            elif indent == 10 and in_env and cur is not None:
                m = _KEY.match(body)
                if m:
                    cur["env"][m["key"]] = _scalar(m["val"])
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

    # T1-T2 (T-136): `.[bench]` instalado tras `.[dev]` y antes del gate de licencias y de pytest; el paso de pytest
    # lleva PADEL_REQUIRE_TRACKEVAL=1 (en el CI los tests vivos de TrackEval nunca se saltan)
    dev_at = [k for k, s in enumerate(steps) if tokens(s) == ["pip", "install", "-e", ".[dev]"]]
    bench_at = [k for k, s in enumerate(steps) if tokens(s) == ["pip", "install", "-e", ".[bench]"]]
    pytest_at = [k for k, s in enumerate(steps) if (t := tokens(s)) and Path(t[0]).name == "pytest"]
    if len(bench_at) != 1 or len(dev_at) != 1 or len(pytest_at) != 1:
        out.append('T1: debe haber un paso `pip install -e ".[dev]"`, uno `pip install -e ".[bench]"` y uno de pytest')
    else:
        if not dev_at[0] < bench_at[0] < pytest_at[0] or (lic and lic[0][0] < bench_at[0]):
            out.append('T1: `.[bench]` va después de `.[dev]` y antes del gate de licencias y de pytest')
        env = steps[pytest_at[0]].get("env")
        if not isinstance(env, dict) or env.get("PADEL_REQUIRE_TRACKEVAL") != "1":
            out.append('T2: el paso de pytest debe declarar `env: PADEL_REQUIRE_TRACKEVAL: "1"`')
        if "continue-on-error" in steps[bench_at[0]] or "if" in steps[bench_at[0]]:
            out.append("T1: el paso de `.[bench]` no admite continue-on-error ni if")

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
BENCH = '      - name: Instalar TrackEval (extra bench, T-136)\n        run: pip install -e ".[bench]"\n'
ENV = '        env:\n          PADEL_REQUIRE_TRACKEVAL: "1"\n'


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
    "job_continue_on_error": ("L3", _mut("    timeout-minutes: 40\n", "    timeout-minutes: 40\n    continue-on-error: true\n")),
    "sin_py313": ("N1", _mut('["3.11", "3.13"]', '["3.11"]')),
    "job_con_name": ("N1", _mut("  test:\n", "  test:\n    name: pruebas\n")),
    "lint_bloque": ("R1", _mut(LINT, "        run: |\n          ruff check src tests scripts/harness\n")),
    "vacio": ("estructura no reconocida", lambda t: ""),
    "sin_paso_bench": ("T1", _mut(BENCH, "")),
    "bench_con_if": ("T1", _mut(BENCH, BENCH + "        if: matrix.python-version == '3.13'\n")),
    "bench_tras_licencias": ("T1", lambda t: _mut(BENCH, "")(t).replace(GATE, GATE + BENCH, 1)),
    "bench_tras_pytest": ("T1", lambda t: _mut(BENCH, "")(t) + BENCH),
    "sin_variable": ("T2", _mut(ENV, "")),
    "variable_a_cero": ("T2", _mut(ENV, ENV.replace('"1"', '"0"'))),
    "variable_en_otro_paso": ("T2", lambda t: _mut(ENV, "")(t).replace(LINT, LINT + ENV, 1)),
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


# ---------------------------------------------------------------- T-257: el gate corre en paralelo (SC6)

PYPROJECT = ROOT / "pyproject.toml"
LANES_PY = ROOT / "scripts" / "harness" / "lanes.py"


def parallel_violations(pyproject: str, lanes: str, ci: str, cfg: dict) -> list[str]:
    """P1-P4: el reparto con xdist vive en `addopts`, la dependencia en `dev`, el venv de los carriles la
    exige y ninguna orden del gate lo desactiva (`-n 0`, `-n0`, `-p no:xdist`)."""
    out: list[str] = []
    data = tomllib.loads(pyproject)
    opts = shlex.split(data["tool"]["pytest"]["ini_options"].get("addopts", ""))
    if not any(a == "-n" and i + 1 < len(opts) and opts[i + 1] == "auto" for i, a in enumerate(opts)):
        out.append("P1: addopts de pytest debe llevar `-n auto`")
    if not any(re.match(r"pytest-xdist\b", d) for d in data["project"]["optional-dependencies"].get("dev", [])):
        out.append("P2: `pytest-xdist` debe estar en el extra `dev`")
    probe = re.search(r'^_VENV_PROBE\s*=\s*("[^"\n]*")', lanes, re.MULTILINE)  # sólo el literal, no el comentario
    if not probe or "xdist" not in probe[1]:
        out.append("P3: `_VENV_PROBE` de lanes.py debe importar `xdist`")
    unit = " ".join(cfg.get("commands", {}).get("unitTest", []))
    ci_run = " ".join(ln for ln in ci.splitlines() if "pytest" in ln)
    for where, text in (("ci.yml", ci_run), ("commands.unitTest", unit)):
        if re.search(r"(^|\s)-n\s*0(\s|$)|no:xdist", text):
            out.append(f"P4: la orden del gate en {where} desactiva xdist")
    if not unit or not ci_run:
        out.append("P4: no se encontró la orden del gate")
    return out


def _parallel_real() -> tuple[str, str, str, dict]:
    ci, cfg = _real()
    return PYPROJECT.read_text(encoding="utf-8"), LANES_PY.read_text(encoding="utf-8"), ci, cfg


def test_t257_sc6_gate_corre_en_paralelo():
    assert parallel_violations(*_parallel_real()) == []


def _cfg_unit(extra: list[str]):
    def f(cfg: dict) -> dict:
        cfg = copy.deepcopy(cfg)
        cfg["commands"]["unitTest"] = [*cfg["commands"]["unitTest"], *extra]
        return cfg

    return f


PARALLEL_MUTATIONS = {
    "sin_n_auto": ("P1", 0, _mut("-q -n auto --dist worksteal --durations=30", "-q")),
    "n_cero_en_addopts": ("P1", 0, _mut("-n auto", "-n 0")),
    "xdist_fuera_de_dev": ("P2", 0, _mut('"pytest-xdist>=3.6,<4", ', "")),
    "probe_sin_xdist": ("P3", 1, _mut("import padel, pytest, xdist;", "import padel, pytest;")),
    "ci_n_cero": ("P4", 2, _mut('pytest -m "not gpu', 'pytest -n 0 -m "not gpu')),
    "ci_n0": ("P4", 2, _mut('pytest -m "not gpu', 'pytest -n0 -m "not gpu')),
    "ci_sin_xdist": ("P4", 2, _mut('pytest -m "not gpu', 'pytest -p no:xdist -m "not gpu')),
    "unit_test_n_cero": ("P4", 3, _cfg_unit(["-n", "0"])),
    "unit_test_sin_xdist": ("P4", 3, _cfg_unit(["-p", "no:xdist"])),
}


@pytest.mark.parametrize("name", sorted(PARALLEL_MUTATIONS))
def test_t257_sc6_mutaciones_se_detectan(name):
    rule, idx, mutate = PARALLEL_MUTATIONS[name]
    srcs = list(_parallel_real())
    srcs[idx] = mutate(srcs[idx])
    violations = parallel_violations(*srcs)
    assert any(v.startswith(rule) for v in violations), (name, violations)


def test_borrar_el_paso_en_copia_temporal_falla(tmp_path):
    ci, cfg = _real()
    copia = tmp_path / "ci.yml"
    copia.write_text(ci.replace(GATE, ""), encoding="utf-8")
    assert any("L1" in v for v in ci_violations(copia.read_text(encoding="utf-8"), cfg))
