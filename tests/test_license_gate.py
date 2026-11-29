"""Gate de licencias (T-151): datos simulados de `pip-licenses` + grafo inyectado, sin red."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("license_gate", ROOT / "scripts/harness/license_gate.py")
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)

EMPTY_POLICY = {"exceptions": [], "pending": {"ultralytics": "pendiente de ADR-006 (T-153)"}}


def pkg(name, lic, version="1.0"):
    return {"Name": name, "Version": version, "License": lic}


def run(tmp_path, capsys, packages, production, extras=None, policy=None, requires=None, raw=None):
    """Ejecuta el CLI con ficheros en tmp_path; devuelve (código, stdout)."""
    inp = tmp_path / "pip.json"
    inp.write_text(raw if raw is not None else json.dumps(packages))
    graph = tmp_path / "graph.json"
    graph.write_text(
        json.dumps({"production": production, "extras": extras or {}, "requires": requires or {}})
    )
    pol = tmp_path / "policy.json"
    pol.write_text(json.dumps(EMPTY_POLICY if policy is None else policy))
    code = lg.main(["--input", str(inp), "--graph", str(graph), "--policy", str(pol)])
    return code, capsys.readouterr().out


def fails(out):
    return {
        (m.group(1), m.group(2))
        for m in (re.match(r"FAIL (\S+) (.+) \(\w+\)$", ln) for ln in out.splitlines())
        if m
    }


SC1 = [
    pkg("ok-mit", "MIT"),
    pkg("bad-agpl", "AGPL-3.0"),
    pkg("bad-nc", "CC BY-NC 4.0"),
    pkg("bad-pml", "PML 1.0"),
    pkg("bad-unknown", "UNKNOWN"),
    pkg("bad-gpl", "GPL-3.0"),
]
SC1_NAMES = [p["Name"] for p in SC1]


def test_sc1_five_forbidden_named_exactly(tmp_path, capsys):
    code, out = run(tmp_path, capsys, SC1, SC1_NAMES)
    assert code == 1
    assert fails(out) == {
        ("bad-agpl", "AGPL-3.0"),
        ("bad-nc", "CC BY-NC 4.0"),
        ("bad-pml", "PML 1.0"),
        ("bad-unknown", "UNKNOWN"),
        ("bad-gpl", "GPL-3.0"),
    }


def test_sc2_only_permissive_passes_and_lists_all(tmp_path, capsys):
    pk = [
        pkg("a", "MIT"),
        pkg("b", "BSD-3-Clause"),
        pkg("c", "Apache-2.0"),
        pkg("d", "Apache Software License"),
    ]
    code, out = run(tmp_path, capsys, pk, ["a", "b", "c", "d"])
    assert code == 0
    assert not fails(out)
    assert "FAIL" not in out
    for n in "abcd":
        assert re.search(rf"^{n} \|", out, re.MULTILINE)


def test_sc3_extras_only_warn_and_pending_note(tmp_path, capsys):
    pk = SC1 + [pkg("ultralytics", "AGPL-3.0")]
    prod = ["ok-mit", "bad-nc", "bad-pml", "bad-unknown"]
    code, out = run(tmp_path, capsys, pk, prod, extras={"gpu": ["bad-agpl", "bad-gpl", "ultralytics"]})
    assert code == 1
    assert fails(out) == {
        ("bad-nc", "CC BY-NC 4.0"),
        ("bad-pml", "PML 1.0"),
        ("bad-unknown", "UNKNOWN"),
    }
    avisos = [ln for ln in out.splitlines() if ln.startswith("AVISO")]
    assert {ln.split()[1] for ln in avisos} == {"bad-agpl", "bad-gpl", "ultralytics"}
    (ul,) = [ln for ln in avisos if ln.split()[1] == "ultralytics"]
    assert "pendiente de ADR-006 (T-153)" in ul


def test_sc3_extras_alone_never_fail(tmp_path, capsys):
    code, out = run(
        tmp_path, capsys, [pkg("x", "MIT"), pkg("ultralytics", "AGPL-3.0")], ["x"],
        extras={"gpu": ["ultralytics", "torch"]},
    )
    assert code == 0
    assert "no instalado" in out  # torch no está en la entrada: no falla


def test_sc4_empty_license_is_unknown(tmp_path, capsys):
    code, out = run(tmp_path, capsys, [pkg("blank", "")], ["blank"])
    assert code == 1
    assert [n for n, _ in fails(out)] == ["blank"]
    assert lg.classify_license("")[0] == "unknown"


def test_sc5_exceptions(tmp_path, capsys):
    pk = [pkg("bad-gpl", "GPL-3.0")]
    exc = {"package": "bad-gpl", "license": "GPL-3.0", "reason": "uso interno", "decided_by": "humano",
           "date": "2026-11-29"}
    code, out = run(tmp_path, capsys, pk, ["bad-gpl"], policy={"exceptions": [exc], "pending": {}})
    assert code == 0 and not fails(out)
    # la licencia del paquete cambia: la excepción ya no vale
    code, out = run(tmp_path, capsys, [pkg("bad-gpl", "GPL-2.0")], ["bad-gpl"],
                    policy={"exceptions": [exc], "pending": {}})
    assert code == 1 and fails(out) == {("bad-gpl", "GPL-2.0")}
    # sin reason: fichero inválido
    bad = dict(exc, reason="")
    code, _ = run(tmp_path, capsys, pk, ["bad-gpl"], policy={"exceptions": [bad], "pending": {}})
    assert code == 2


@pytest.mark.parametrize(
    "text,cat",
    [
        ("LGPL-3.0", "permissive"),
        ("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "permissive"),
        ("BSD-2-Clause AND Apache-2.0 WITH LLVM-exception", "permissive"),
        ("MIT OR GPL-3.0", "permissive"),
        ("GPL-3.0 AND MIT", "gpl"),
        ("AGPL-3.0", "agpl"),
        ("Foo License 1.0", "unrecognized"),
        ("BSD License", "permissive"),
        ("GNU Lesser General Public License v3 (LGPLv3)", "permissive"),
        ("GNU General Public License v3", "gpl"),
        ("CC BY-NC 4.0", "nc"),
        ("MIT Non Commercial", "nc"),
        ("LGPL-3.0, GPL-3.0", "gpl"),
        ("GNU Lesser General Public License v3; GNU General Public License v3", "gpl"),
        ("PML 1.0", "pml"),
        ("Apache-2.0 with Commons Clause", "nc"),
        ("MIT + Commons Clause", "nc"),
        ("Apache-2.0 with Commons-Clause-1.0", "nc"),
        ("Elastic-License-2.0", "nc"),
        ("SSPL-1.0", "nc"),
        ("Server Side Public License", "nc"),
        ("BUSL-1.1", "nc"),
        ("Business Source License 1.1", "nc"),
        ("Elastic License 2.0", "nc"),
        ("MIT AND GPL-3.0-OR-LATER", "gpl"),
        ("GPL-2.0-AND-LATER", "gpl"),
        ("Proprietary", "unknown"),
    ],
)
def test_sc6_classification(text, cat):
    assert lg.classify_license(text)[0] == cat


def test_sc7_transitive_closure_ignores_extra_requirements():
    graph = {
        "production": ["x"],
        "extras": {},
        "requires": {"x": ["y"], "y": ["z", 'foo; extra == "test"'], "foo": ["bar"]},
    }
    assert lg.production_closure(graph) == {"x", "y", "z"}


def test_names_are_normalized_pep503(tmp_path, capsys):
    pk = [pkg("typing_extensions", "PSF-2.0"), pkg("PyYAML", "MIT")]
    code, out = run(tmp_path, capsys, pk, ["typing-extensions", "pyyaml"])
    assert code == 0
    assert "typing-extensions" in out


def test_long_license_text_uses_classifier(tmp_path, capsys):
    long_text = "Copyright (c) 2001\nAll rights reserved.\nRedistribution and use in source ..."
    entry = pkg("scipy-like", long_text)
    entry["Classifiers"] = ["License :: OSI Approved :: BSD License"]
    code, out = run(tmp_path, capsys, [entry], ["scipy-like"])
    assert code == 0
    assert "classifier" in out


def test_license_expression_used_when_unknown(tmp_path, capsys):
    entry = pkg("numpy-like", "UNKNOWN")
    entry["License-Expression"] = "BSD-3-Clause AND MIT"
    code, out = run(tmp_path, capsys, [entry], ["numpy-like"])
    assert code == 0
    assert "License-Expression" in out


def test_production_dependency_not_installed_fails_closed(tmp_path, capsys):
    code, _ = run(tmp_path, capsys, [pkg("a", "MIT")], ["a", "missing"])
    assert code == 2


def test_sc9_corrupt_json_is_tool_error(tmp_path, capsys):
    code, _ = run(tmp_path, capsys, None, ["a"], raw="{no es json")
    assert code == 2


def test_padel_analytics_itself_is_excluded(tmp_path, capsys):
    pk = [pkg("a", "MIT"), pkg("padel-analytics", "")]
    code, out = run(tmp_path, capsys, pk, ["a", "padel-analytics"])
    assert code == 0
    assert "padel-analytics" not in out


def test_json_output(tmp_path, capsys):
    inp = tmp_path / "pip.json"
    inp.write_text(json.dumps([pkg("a", "MIT")]))
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"production": ["a"], "extras": {}, "requires": {}}))
    pol = tmp_path / "p.json"
    pol.write_text(json.dumps(EMPTY_POLICY))
    code = lg.main(["--input", str(inp), "--graph", str(g), "--policy", str(pol), "--json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["rows"][0]["name"] == "a"


def test_real_environment_passes_and_lists_production():
    """SC8 (parcial, en el .venv del test): el gate sobre el entorno real sale 0."""
    pytest.importorskip("piplicenses")
    code = lg.main([])
    assert code == 0
    assert lg.production_closure(lg.graph_from_metadata()) >= {"numpy", "scipy", "numba", "llvmlite"}


def test_committed_policy_has_no_exceptions_and_ultralytics_pending():
    policy = json.loads((ROOT / "research/inventory/license_exceptions.json").read_text())
    assert policy["exceptions"] == []
    assert "T-153" in policy["pending"]["ultralytics"]


@pytest.mark.parametrize(
    "text",
    ["MIT) GPL-3.0", "MIT AND AND GPL-3.0", "(MIT AND GPL-3.0", "MIT AND", "AND MIT", "MIT OR", "MIT WITH", "()"],
)
def test_h1_malformed_expression_fails_closed(text):
    assert lg.classify_license(text)[0] == "unrecognized"


@pytest.mark.parametrize(
    "text,cat",
    [
        ("Apache License, Version 2.0", "permissive"),
        ("BSD License, Version 3", "permissive"),
        ("GPL-3.0/MIT", "gpl"),  # `/` cuenta como AND (conservador)
        ("MIT; GPL-3.0", "gpl"),  # `;` cuenta como AND
        ("MIT, GPL-3.0", "gpl"),  # la coma no separa: el término entero se clasifica
        ("(MIT OR Apache-2.0) AND BSD-3-Clause", "permissive"),
    ],
)
def test_m3_separators_are_conservative(text, cat):
    assert lg.classify_license(text)[0] == cat


def test_m4_multiple_classifiers_are_anded(tmp_path, capsys):
    entry = pkg("multi", "UNKNOWN")
    entry["Classifiers"] = ["License :: OSI Approved :: MIT License",
                            "License :: OSI Approved :: GNU General Public License v3 (GPLv3)"]
    code, out = run(tmp_path, capsys, [entry], ["multi"])
    assert code == 1 and [n for n, _ in fails(out)] == ["multi"]


@pytest.mark.parametrize(
    "policy,graph,packages",
    [
        ({"exceptions": [{"package": "a", "license": 3, "reason": "x", "decided_by": "y"}], "pending": {}},
         None, None),
        ({"exceptions": [], "pending": []}, None, None),
        (None, [], None),
        (None, {"production": ["a"], "requires": {"a": ["no es ((un requisito"]}}, None),
        (None, {"production": [3]}, None),
        (None, None, [{"Name": "a", "Version": "1", "License": 5}]),
    ],
)
def test_h2_malformed_inputs_exit_2(tmp_path, capsys, policy, graph, packages):
    inp, gr, pol = tmp_path / "i.json", tmp_path / "g.json", tmp_path / "p.json"
    inp.write_text(json.dumps(packages if packages is not None else [pkg("a", "MIT")]))
    gr.write_text(json.dumps(graph if graph is not None else {"production": ["a"]}))
    pol.write_text(json.dumps(policy if policy is not None else EMPTY_POLICY))
    assert lg.main(["--input", str(inp), "--graph", str(gr), "--policy", str(pol)]) == 2


def test_m2_duplicate_normalized_names_take_worst(tmp_path, capsys):
    pk = [pkg("Foo_Bar", "GPL-3.0"), pkg("foo.bar", "MIT")]
    code, _ = run(tmp_path, capsys, pk, ["foo-bar"])
    assert code == 1
    pk.reverse()
    code, _ = run(tmp_path, capsys, pk, ["foo-bar"])
    assert code == 1
