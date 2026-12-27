"""Contrato del CI (T-208): el workflow corre el gate de licencias y lintea lo mismo que el gate local.

Lector mínimo del subconjunto de YAML que usa `ci.yml` (sin `pyyaml`, que no es dependencia de `dev`).
Si no reconoce la estructura, devuelve una violación: falla cerrado.
"""

from __future__ import annotations

import copy
import json
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"
HARNESS_JSON = ROOT / ".claude" / "harness.json"

_KEY = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):(?:\s+(?P<val>.*))?$")
_NOT_RECOGNIZED = "estructura no reconocida: no se pudieron leer los jobs `suite` y `test` de ci.yml"
_BLOCK = ("|", ">", "|-", ">-", "|+", ">+")


def _scalar(val: str | None) -> str:
    val = (val or "").strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
        return val[1:-1]
    return val


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _node(lines: list[str], i: int, indent: int):
    """Mapa o lista que empieza en `lines[i]` con sangría `indent`; devuelve (nodo, línea siguiente).

    De un bloque (`run: |`) sólo se guarda la marca. Lo que no se reconoce lanza `ValueError`."""
    is_list = lines[i].strip().startswith("- ")
    out: list | dict = [] if is_list else {}
    while i < len(lines) and _indent(lines[i]) >= indent:
        body = lines[i].strip()
        if _indent(lines[i]) > indent or body.startswith("- ") != is_list:
            raise ValueError(lines[i])
        if is_list:
            lines[i] = " " * (indent + 2) + body[2:]
            item, i = _node(lines, i, indent + 2)
            out.append(item)
            continue
        m = _KEY.match(body)
        if not m or m["key"] in out:
            raise ValueError(lines[i])
        value = (m["val"] or "").strip()
        i += 1
        if value in _BLOCK:
            while i < len(lines) and _indent(lines[i]) > indent:
                i += 1
        elif not value and i < len(lines) and _indent(lines[i]) > indent:
            value, i = _node(lines, i, _indent(lines[i]))
        else:
            value = _scalar(value)
        out[m["key"]] = value
    return out, i


def _parse(ci_text: str) -> dict | None:
    """El workflow como mapas y listas, o None si no tiene la forma esperada (falla cerrado)."""
    lines = [
        ln.rstrip() for ln in ci_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    try:
        doc, _ = _node(lines, 0, 0)
        for name in ("suite", "test"):
            job = doc["jobs"][name]
            if not job["steps"] or not all(isinstance(s, dict) for s in job["steps"]):
                return None
            if not isinstance(job["strategy"]["matrix"], dict):
                return None
        if not isinstance(doc["on"], dict):
            return None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    return doc


def _flow(raw) -> list[str] | None:
    """`["a", "b"]` en línea."""
    if not (isinstance(raw, str) and raw.startswith("[") and raw.endswith("]")):
        return None
    return [_scalar(v) for v in raw[1:-1].split(",") if v.strip()]


def _exact_pytest_step(step: dict) -> bool:
    try:
        words = shlex.split(step.get("run", ""))
    except ValueError:
        return False
    env = step.get("env")
    return (
        words == ["pytest", "-m", "not gpu and not e2e"]
        and set(step) == {"name", "run", "env"}
        and isinstance(env, dict)
        and set(env) == {"PADEL_SHARD", "PADEL_REQUIRE_TRACKEVAL"}
    )


def workflow_violations(doc: dict) -> list[str]:
    """T-304: trozos (S), job agregador (G), eventos (E) y topes (M)."""
    out: list[str] = []
    suite, test = doc["jobs"]["suite"], doc["jobs"]["test"]

    matrix = suite["strategy"]["matrix"]
    shards = _flow(matrix.get("shard")) or []
    n = len(shards)
    if n < 2 or set(shards) != {f"{k}/{n}" for k in range(1, n + 1)}:
        out.append(f"S1: `suite` debe tener los trozos 1/n…n/n, cada uno una vez: {shards}")
    if set(matrix) != {"python-version", "shard"}:
        out.append("S1: la matriz de `suite` sólo lleva `python-version` y `shard` (sin include ni exclude)")
    runs_pytest = [s for s in suite["steps"] if str(s.get("run", "")).startswith("pytest ")]
    for step in runs_pytest:
        env = step.get("env")
        if not isinstance(env, dict) or env.get("PADEL_SHARD") != "${{ matrix.shard }}":
            out.append("S2: el paso de pytest debe declarar `PADEL_SHARD: ${{ matrix.shard }}`")
        if "if" in step or "continue-on-error" in step:
            out.append("S2: el paso de pytest no admite continue-on-error ni if")
    if _flow(matrix.get("python-version")) != _flow(test["strategy"]["matrix"].get("python-version")):
        out.append("S3: `suite` y `test` deben tener las mismas versiones")

    if test.get("needs") != "suite":
        out.append("G1: `test` debe declarar `needs: suite`")
    if test.get("if") != "always()":
        out.append("G2: `test` debe llevar `if: always()` (un `skipped` pasa por verde)")
    steps = test["steps"]
    if not (
        len(steps) == 1
        and set(steps[0]) == {"name", "run", "env"}
        and steps[0]["run"] == 'test "$SUITE" = "success"'
        and steps[0]["env"] == {"SUITE": "${{ needs.suite.result }}"}
    ):
        out.append('G3: `test` debe tener un único paso que compare `needs.suite.result` con "success"')

    # S4 (D4): la orden de los trozos es exacta y nada de fuera del paso puede cambiar lo que hace
    if len(runs_pytest) != 1 or not _exact_pytest_step(runs_pytest[0]):
        out.append(
            'S4: un solo paso `pytest -m "not gpu and not e2e"`, sólo con `name`, `run` y `env` '
            "(`PADEL_SHARD` y `PADEL_REQUIRE_TRACKEVAL`)"
        )
    for where, node in (("el workflow", doc), *((f"`{n}`", j) for n, j in doc["jobs"].items())):
        if "env" in node or "defaults" in node:
            out.append(f"S4: {where} no puede llevar `env` ni `defaults`")

    for name, job in doc["jobs"].items():
        if any("continue-on-error" in x for x in (job, *job.get("steps", []))):
            out.append(f"L3: `{name}` no admite continue-on-error")
        if not str(job.get("timeout-minutes", "")).isdigit():
            out.append(f"M1: `{name}` debe declarar `timeout-minutes`")

    on = doc["on"]
    if on.get("push") != {"branches": "[main]"}:
        out.append("E1: `push` debe limitarse a `branches: [main]`")
    if on.get("pull_request") != "":
        out.append("E2: `pull_request` debe estar y sin filtros")
    return out


def ci_violations(ci_text: str, harness_cfg: dict) -> list[str]:
    doc = _parse(ci_text)
    if doc is None:
        return [_NOT_RECOGNIZED]
    job, test = doc["jobs"]["suite"], doc["jobs"]["test"]
    steps = job["steps"]
    out: list[str] = workflow_violations(doc)
    # S4: un paso anterior podría meter `PYTEST_ADDOPTS` por `GITHUB_ENV`, y el lector no mira dentro de los bloques
    if any("GITHUB_ENV" in ln for ln in ci_text.splitlines() if not ln.lstrip().startswith("#")):
        out.append("S4: ningún paso puede escribir en `GITHUB_ENV`")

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
    matrix = _flow(test["strategy"]["matrix"].get("python-version"))
    required = set(harness_cfg.get("ci", {}).get("requiredChecks", []))
    if "name" in test or set(test["strategy"]["matrix"]) != {"python-version"}:
        out.append("N1: `test` no puede tener `name:` ni otra dimensión de matriz (cambiaría el nombre del check)")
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
ENV = '          PADEL_REQUIRE_TRACKEVAL: "1"\n'
SHARD = "          PADEL_SHARD: ${{ matrix.shard }}\n"
SHARDS = '["1/5", "2/5", "3/5", "4/5", "5/5"]'
VERSIONS = '["3.11", "3.13"]'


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
    "job_continue_on_error": ("L3", _mut("    timeout-minutes: 30\n", "    timeout-minutes: 30\n    continue-on-error: true\n")),
    "test_continue_on_error": ("L3", _mut("    timeout-minutes: 5\n", "    timeout-minutes: 5\n    continue-on-error: true\n")),
    "sin_py313": ("N1", lambda t: _mut(VERSIONS, '["3.11"]')(t).replace(VERSIONS, '["3.11"]')),
    "job_con_name": ("N1", _mut("  test:\n", "  test:\n    name: pruebas\n")),
    "falta_un_trozo": ("S1", _mut(SHARDS, '["1/5", "2/5", "4/5", "5/5"]')),
    "falta_el_ultimo_trozo": ("S1", _mut(SHARDS, '["1/5", "2/5", "3/5", "4/5"]')),
    "trozo_repetido": ("S1", _mut(SHARDS, '["1/5", "2/5", "3/5", "4/5", "4/5"]')),
    "trozo_de_mas": ("S1", _mut(SHARDS, '["1/5", "2/5", "3/5", "4/5", "5/5", "5/5"]')),
    "matriz_con_exclude": ("S1", _mut("        shard: ", '        exclude: [{shard: "5/5"}]\n        shard: ')),
    "sin_shard": ("S2", _mut(SHARD, "")),
    "shard_fijo": ("S2", _mut(SHARD, '          PADEL_SHARD: "1/5"\n')),
    "versiones_distintas": ("S3", _mut(VERSIONS, '["3.13"]')),
    "sin_needs": ("G1", _mut("    needs: suite\n", "")),
    "sin_if_always": ("G2", _mut("    if: always()\n", "")),
    "sin_comparar_con_success": ("G3", _mut('test "$SUITE" = "success"', "true")),
    "distinto_de_failure": ("G3", _mut('test "$SUITE" = "success"', 'test "$SUITE" != "failure"')),
    "push_sin_limitar": ("E1", _mut("    branches: [main]\n", "")),
    "push_otra_rama": ("E1", _mut("branches: [main]", 'branches: [main, "task/**"]')),
    "sin_pull_request": ("E2", _mut("  pull_request:\n", "")),
    "pull_request_filtrado": ("E2", _mut("  pull_request:\n", "  pull_request:\n    paths: [src/**]\n")),
    "suite_sin_timeout": ("M1", _mut("    timeout-minutes: 30\n", "")),
    "test_sin_timeout": ("M1", _mut("    timeout-minutes: 5\n", "")),
    "lint_bloque": ("R1", _mut(LINT, "        run: |\n          ruff check src tests scripts/harness\n")),
    "vacio": ("estructura no reconocida", lambda t: ""),
    "sin_paso_bench": ("T1", _mut(BENCH, "")),
    "bench_con_if": ("T1", _mut(BENCH, BENCH + "        if: matrix.python-version == '3.13'\n")),
    "bench_tras_licencias": ("T1", lambda t: _mut(BENCH, "")(t).replace(GATE, GATE + BENCH, 1)),
    "bench_tras_pytest": ("T1", lambda t: _mut("\n  test:\n", BENCH + "\n  test:\n")(_mut(BENCH, "")(t))),
    "sin_variable": ("T2", _mut(ENV, "")),
    "variable_a_cero": ("T2", _mut(ENV, ENV.replace('"1"', '"0"'))),
    "variable_en_otro_paso": ("T2", lambda t: _mut(ENV, "")(t).replace(LINT, LINT + "        env:\n" + ENV, 1)),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_mutaciones_del_ci_se_detectan(name):
    rule, mutate = MUTATIONS[name]
    ci, cfg = _real()
    violations = ci_violations(mutate(ci), cfg)
    assert any(rule in v for v in violations), (name, violations)


RUN = '        run: pytest -m "not gpu and not e2e"\n'
TEST_RUN = '        run: test "$SUITE" = "success"\n'
STEPS = "    steps:\n"
BASH = "defaults:\n  run:\n    shell: bash {0} || true\n"

# T-304 (D4): la orden de los trozos y el agregador son exactos; nada de fuera puede cambiar lo que hacen
STRICT_MUTATIONS = {
    "orden_or_true": ("S4", _mut(RUN, RUN.replace('e2e"', 'e2e" || true'))),
    "orden_con_k": ("S4", _mut(RUN, RUN.replace('e2e"', 'e2e" -k ball'))),
    "orden_solo_recoge": ("S4", _mut(RUN, RUN.replace('e2e"', 'e2e" --co'))),
    "addopts_en_el_paso": ("S4", _mut(SHARD, SHARD + "          PYTEST_ADDOPTS: --co\n")),
    "shell_en_el_paso": ("S4", _mut(RUN, RUN + "        shell: bash {0} || true\n")),
    "otro_directorio": ("S4", _mut(RUN, RUN + "        working-directory: docs\n")),
    "env_en_el_workflow": ("S4", _mut("jobs:\n", "env:\n  PYTEST_ADDOPTS: --co\njobs:\n")),
    "env_en_el_job": ("S4", _mut(STEPS, "    env:\n      PYTEST_ADDOPTS: --co\n" + STEPS)),
    "defaults_en_el_workflow": ("S4", _mut("jobs:\n", BASH + "jobs:\n")),
    "defaults_en_el_job": ("S4", _mut(STEPS, "    " + BASH.replace("\n  ", "\n      ") + STEPS)),
    "github_env_en_un_bloque": (
        "S4",
        _mut("          ffmpeg -version\n", '          echo "PYTEST_ADDOPTS=--co" >> "$GITHUB_ENV"\n'),
    ),
    "shell_en_el_agregador": ("G3", _mut(TEST_RUN, TEST_RUN + "        shell: bash {0} || true\n")),
}


@pytest.mark.parametrize("name", sorted(STRICT_MUTATIONS))
def test_t304_sc6_orden_y_agregador_exactos(name):
    rule, mutate = STRICT_MUTATIONS[name]
    ci, cfg = _real()
    violations = ci_violations(mutate(ci), cfg)
    assert any(v.startswith(rule) for v in violations), (name, violations)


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
    if not probe or "xdist" not in probe[1] or "pytest_timeout" not in probe[1]:
        out.append("P3: `_VENV_PROBE` de lanes.py debe importar `xdist` y `pytest_timeout`")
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
    "probe_sin_xdist": ("P3", 1, _mut("import padel, pytest, xdist, ", "import padel, pytest, ")),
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


def test_t304_sc14_probe_sin_pytest_timeout_se_detecta():
    srcs = list(_parallel_real())
    srcs[1] = _mut(", pytest_timeout;", ";")(srcs[1])
    assert any(v.startswith("P3") for v in parallel_violations(*srcs))


def test_borrar_el_paso_en_copia_temporal_falla(tmp_path):
    ci, cfg = _real()
    copia = tmp_path / "ci.yml"
    copia.write_text(ci.replace(GATE, ""), encoding="utf-8")
    assert any("L1" in v for v in ci_violations(copia.read_text(encoding="utf-8"), cfg))


# ---------------------------------------------------------------- T-304: el paso de ffmpeg, ejecutado con dobles

# El script real de «Instalar ffmpeg» corre con `sudo`, `timeout`, `apt-get` y `dpkg` falsos en un PATH cerrado.
# Puede usar la red todo `apt-get` sin `--no-download` (así bajó 66,4 MB en 20 min teniendo los .deb); `dpkg` nunca.
_FAKES = {
    "sudo": 'exec "$@"',
    # timeout [-k N] SEGUNDOS orden…
    "timeout": '[ "$1" = "-k" ] && shift 2\n'
    'secs="$1"; shift\n'
    'echo "timeout $secs" >>"$FAKE_LOG"\n'
    # corta la orden que lleve el argumento $CUT_ON (`--download-only` o `update`), las primeras $CUTS veces
    'case " $* " in *" $CUT_ON "*)\n'
    '  if [ "$(grep -c "^cut$" "$FAKE_LOG")" -lt "$CUTS" ]; then\n'
    '    echo cut >>"$FAKE_LOG"\n'
    '    [ "$CUT_ON" = update ] || : >"$HOME/ffmpeg-debs/partial/half.deb"\n'
    "    exit 124\n"
    "  fi ;;\n"
    "esac\n"
    'LIMIT="$secs" exec "$@"',
    # como apt: sin `-y` o sin paquete no hace nada, sólo escribe en la carpeta que le den y sin red necesita los .deb
    "apt-get": 'echo "apt-get limit=${LIMIT:-none} $*" >>"$FAKE_LOG"\n'
    'dir=""; yes=""; pkg=""; download=""; offline=""\n'
    'for a in "$@"; do\n'
    '  case "$a" in\n'
    "    update) exit 0 ;;\n"
    '    Dir::Cache::archives=*) dir="${a#*=}" ;;\n'
    "    -y) yes=1 ;;\n"
    "    --download-only) download=1 ;;\n"
    "    --no-download) offline=1 ;;\n"
    "    ffmpeg|*.deb) pkg=1 ;;\n"
    "  esac\n"
    "done\n"
    '[ -n "$yes" ] && [ -n "$pkg" ] || exit 100\n'
    'if [ -n "$download" ]; then\n'
    '  if [ -n "$dir" ]; then : >"$dir/ffmpeg.deb"; : >"$dir/lock"; fi\n'
    "  exit 0\n"
    "fi\n"
    'if [ -n "$offline" ]; then\n'
    '  [ -n "$dir" ] || exit 100\n'
    '  set -- "$dir"/*.deb; [ -e "$1" ] || exit 100\n'
    "fi\n"
    "install_ffmpeg",
    "dpkg": 'echo "dpkg limit=${LIMIT:-none} $*" >>"$FAKE_LOG"\n[ "$DPKG_RC" = 0 ] || exit "$DPKG_RC"\ninstall_ffmpeg',
    "install_ffmpeg": '[ "$NO_BINARY" = 1 ] && exit 0\n'
    'printf "#!/bin/sh\\nexit 0\\n" >"$FAKE_BIN/ffmpeg"; chmod +x "$FAKE_BIN/ffmpeg"',
}


def _ffmpeg_script(ci_text: str) -> str:
    lines = ci_text.splitlines()
    i = lines.index("      - name: Instalar ffmpeg")
    assert lines[i + 1] == "        run: |"
    body = []
    for line in lines[i + 2 :]:
        if line.strip() and _indent(line) < 10:
            break
        body.append(line[10:])
    return "\n".join(body) + "\n"


def _run_ffmpeg_step(
    script: str,
    root: Path,
    *,
    cached: bool,
    dpkg_rc: int = 0,
    cuts: int = 0,
    cut_on: str = "--download-only",
    no_binary: int = 0,
):
    """(código de salida, llamadas registradas, carpeta de la caché)."""
    bin_dir, home, log = root / "bin", root / "home", root / "log"
    bin_dir.mkdir(parents=True)
    home.mkdir()
    log.touch()
    for name, body in _FAKES.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    for tool in ("chmod", "grep", "mkdir", "rm"):
        (bin_dir / tool).symlink_to(shutil.which(tool))
    debs = home / "ffmpeg-debs"
    if cached:
        debs.mkdir()
        (debs / "ffmpeg.deb").touch()
    env = {"PATH": str(bin_dir), "HOME": str(home), "FAKE_BIN": str(bin_dir), "FAKE_LOG": str(log)}
    env |= {"DPKG_RC": str(dpkg_rc), "CUTS": str(cuts), "CUT_ON": cut_on, "NO_BINARY": str(no_binary)}
    done = subprocess.run(
        [shutil.which("bash"), "-e", "-c", script], env=env, cwd=root, capture_output=True, timeout=60, check=False
    )
    return done.returncode, log.read_text(encoding="utf-8").splitlines(), debs


def _network(calls: list[str]) -> list[str]:
    return [c for c in calls if c.startswith("apt-get ") and "--no-download" not in c]


def _leftovers(debs: Path) -> list[str]:
    return [n for n in ("partial", "lock") if (debs / n).exists()]


def ffmpeg_step_violations(script: str, root: Path) -> list[str]:
    """F1-F6: caché sin red, reserva acotada y reintentada, sin caché a medias y sin ffmpeg el job falla."""
    out: list[str] = []
    code, calls, _ = _run_ffmpeg_step(script, root / "hit", cached=True)
    if code != 0 or _network(calls) or not any(c.startswith("dpkg ") for c in calls):
        out.append(f"F1: con la caché restaurada se instala de los .deb sin poder tocar la red: {code} {calls}")

    for name, kwargs in (("miss", {"cached": False}), ("broken", {"cached": True, "dpkg_rc": 1})):
        code, calls, debs = _run_ffmpeg_step(script, root / name, **kwargs)
        if code != 0 or not any("--download-only" in c for c in calls) or not (debs / "ffmpeg.deb").exists():
            out.append(f"F2: sin caché útil ({name}) se descarga, se instala y se llena la caché: {code} {calls}")
        if _leftovers(debs):
            out.append(f"F5: la caché ({name}) se guarda sin restos de la descarga: {_leftovers(debs)}")
        if any("limit=none" in c for c in _network(calls)):
            out.append(f"F3: toda orden que use la red va bajo `timeout`: {calls}")
        if any("limit=" in c and "limit=none" not in c and "--download-only" not in c and " update" not in c
               for c in calls):
            out.append(f"F3: la instalación no se corta a medias (sin `timeout`): {calls}")

    for name, cut_on in (("download", "--download-only"), ("update", "update")):
        code, calls, _ = _run_ffmpeg_step(script, root / f"retry_{name}", cached=False, cuts=2, cut_on=cut_on)
        if code != 0:
            out.append(f"F4: dos cortes de {name} se reintentan: {code} {calls}")

        code, calls, debs = _run_ffmpeg_step(script, root / f"down_{name}", cached=False, cuts=99, cut_on=cut_on)
        spent = sum(int(c.split()[1]) for c in calls if c.startswith("timeout "))
        if code == 0:
            out.append(f"F6: con {name} siempre cortado no hay ffmpeg y el paso debe fallar")
        if any("--no-download" in c for c in calls):
            out.append(f"F6: con {name} siempre cortado el paso acaba ahí, sin intentar instalar: {calls}")
        if spent > 660:
            out.append(f"F4: los topes con {name} cortado suman {spent} s; el paso no puede pasar de 660 s")
        if debs.exists():
            out.append(f"F5: con {name} siempre cortado no queda caché que guardar")

    code, _, _ = _run_ffmpeg_step(script, root / "nobin", cached=True, no_binary=1)
    if code == 0:
        out.append("F6: sin `ffmpeg` tras instalar, el paso debe fallar")
    return out


def test_t304_ffmpeg_paso_real(tmp_path):
    assert ffmpeg_step_violations(_ffmpeg_script(_real()[0]), tmp_path) == []


_DPKG = 'sudo dpkg -i "$debs"/*.deb'
_GET = 'sudo timeout -k 10 150 "${apt[@]}"'
FFMPEG_MUTATIONS = {
    # la línea que tenía el paso
    "cache_con_apt": ("F1", _mut(_DPKG, 'sudo apt-get install -y --no-install-recommends "$debs"/*.deb')),
    "sin_reserva": ("F2", _mut(_DPKG, _DPKG + " || true")),
    "descarga_sin_tope": ("F3", _mut(_GET, 'sudo "${apt[@]}"')),
    "update_sin_tope": ("F3", _mut("sudo timeout -k 10 60 apt-get update", "sudo apt-get update")),
    "instalacion_con_tope": ("F3", _mut('sudo "${apt[@]}" --no-download', 'sudo timeout 150 "${apt[@]}" --no-download')),
    "instalacion_con_red": ("F3", _mut(" --no-download install", " install")),
    "sin_reintentos": ("F4", _mut("for attempt in 1 2 3; do", "for attempt in 1; do")),
    "tope_enorme": ("F4", _mut("timeout -k 10 150", "timeout -k 10 1500")),
    "deja_restos": ("F5", _mut('sudo rm -rf "$debs/partial" "$debs/lock"', "true")),
    "cache_a_medias": (
        "F5",
        _mut('sudo rm -rf "$debs"\n      echo "::error::', 'true\n      echo "::error::'),
    ),
    "sigue_sin_descarga": ("F6", _mut("    exit 1\n", "")),
    "sin_comprobar_ffmpeg": ("F6", _mut("ffmpeg -version", "true")),
    "sin_carpeta_de_cache": ("F2", _mut(' -o Dir::Cache::archives="$debs"', "")),
    "sin_y": ("F2", _mut("apt=(apt-get -y ", "apt=(apt-get ")),
    "paquete_mal_escrito": ("F2", _mut("--download-only install ffmpeg", "--download-only install ffmpg")),
    "update_fuera_del_reintento": (
        "F4",
        _mut(
            'if sudo timeout -k 10 60 apt-get update && sudo',
            'sudo timeout -k 10 60 apt-get update\n    if sudo',
        ),
    ),
    "tope_de_update_enorme": ("F4", _mut("timeout -k 10 60", "timeout -k 10 6000")),
}


@pytest.mark.parametrize("name", sorted(FFMPEG_MUTATIONS))
def test_t304_ffmpeg_mutaciones_se_detectan(tmp_path, name):
    rule, mutate = FFMPEG_MUTATIONS[name]
    violations = ffmpeg_step_violations(mutate(_ffmpeg_script(_real()[0])), tmp_path)
    assert any(v.startswith(rule) for v in violations), (name, violations)
