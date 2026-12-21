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


# ---------------------------------------------------------------------------------------------------------------
# Comparación de métricas (SC1–SC6). Rápidos: sólo el fichero congelado; vivos (`trackeval`): TrackEval instalado.
# ---------------------------------------------------------------------------------------------------------------

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, str(ROOT / "tests"))
from trackeval_oracle import METRICS, numpy_aliases, trackeval_commit, trackeval_metrics
from trackeval_sequences import CORE, DATA, load, to_frames

from padel.bench.tracking import TrackFrame, block_parts, clear, identity, tracking_metrics

TOL = 1e-6
NAN = float("nan")
PIN_SHA = "12c8791b303e0a0b50f753af204249e622d0281a"
ALIAS_NAMES = ("float", "int", "bool")
# Diferencias deliberadas (ADR-010, D1–D2): (secuencia, métrica) -> (nuestro valor, valor de TrackEval).
# D1: sin GT nuestro NaN (nada que medir), TrackEval 0 (LocA 1; MOTA 0 porque `CLEAR.eval_sequence` sale antes de
# calcular los campos finales, no −FP como suponía el diseño). D2: MOTP sin ningún TP, nuestro NaN y TrackEval 0.
DELIBERATE: dict[tuple[str, str], tuple[float, float]] = {("S4a", "MOTP"): (NAN, 0.0)}
for _s in ("S4b", "S4c"):
    for _m in ("HOTA", "DetA", "AssA", "IDF1", "IDP", "IDR", "MOTA", "MOTP"):
        DELIBERATE[(_s, _m)] = (NAN, 0.0)
    DELIBERATE[(_s, "LocA")] = (NAN, 1.0)
SEQS = ("S1", "S2", "S3", "S3b", "S4a", "S4b", "S4c")


@pytest.fixture(scope="module")
def doc() -> dict:
    return load()


def _same(a: float, b: float, tol: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


def _ours(doc: dict, name: str) -> dict[str, float]:
    return tracking_metrics(to_frames(doc["sequences"][name]))


MISSING = object()


def _alias_state() -> dict:
    return {n: getattr(np, n, MISSING) for n in ALIAS_NAMES}


def test_reference_file_provenance(doc):
    assert DATA.stat().st_size <= 256 * 1024
    prov = doc["trackeval"]
    assert prov["commit"] == PIN_SHA == _real()["project"]["optional-dependencies"]["bench"][0].rsplit("@", 1)[1]
    assert set(doc["sequences"]) == set(SEQS)
    assert prov["n_frames"] == 150 and prov["sim_version"] == 1
    for k in ("python", "numpy", "scipy", "platform", "seeds", "date"):
        assert prov[k]


@pytest.mark.parametrize("name", SEQS)
def test_matches_trackeval_on_stored_inputs(doc, name):
    """SC1–SC5: nuestras métricas sobre las entradas guardadas = valores guardados de TrackEval a 1e-6."""
    ours, ref = _ours(doc, name), doc["sequences"][name]["trackeval"]
    assert set(ref) == set(METRICS)
    for m in METRICS:
        if (name, m) in DELIBERATE:
            continue
        assert _same(ours[m], ref[m], TOL), f"{name} {m}: nuestro {ours[m]!r}, TrackEval {ref[m]!r}"


def test_sc1_perfect(doc):
    ref = doc["sequences"]["S1"]["trackeval"]
    assert [ref[m] for m in CORE] == [1, 1, 1, 1, 1, 1, 0, 0]


def test_sc2_swap(doc):
    seq = doc["sequences"]["S2"]
    ref = seq["trackeval"]
    assert ref["IDSW"] == 4 and ref["DetA"] == 1 and ref["IDF1"] < 1 and ref["AssA"] < 1
    # el escenario conserva su objeto: en cada intercambio los compañeros están a > 1 m
    for k, (a, b) in zip(seq["swap_frames"], ((0, 1), (2, 3)), strict=True):
        gt = np.array(seq["frames"][k][1])
        assert np.linalg.norm(gt[a] - gt[b]) > 1.0


def test_sc3_gaps_and_noise(doc):
    ref = doc["sequences"]["S3"]["trackeval"]
    assert 0 < ref["HOTA"] < 1 and ref["LocA"] < 1 and ref["DetA"] < 1
    assert ref["IDSW"] >= 1 and ref["Frag"] >= 1 and ref["MOTA"] < 1


def test_sc3_has_the_designed_events(doc):
    frames = doc["sequences"]["S3"]["frames"]
    assert any(not p_ids for _, _, p_ids, _ in frames)  # un fotograma sin predicciones
    assert any(900 in p_ids for _, _, p_ids, _ in frames)  # fantasma fuera de pista
    assert any(len(g_ids) == 3 for g_ids, _, _, _ in frames)  # P4 ausente del GT
    assert {201, 202, 203, 204} <= {i for _, _, p_ids, _ in frames for i in p_ids}  # ids nuevos tras un hueco


def test_sc4_boxes(doc):
    seq = doc["sequences"]["S3b"]
    assert seq["kind"] == "boxes"
    ref = seq["trackeval"]
    assert 0 < ref["HOTA"] < 1 and ref["IDSW"] >= 1 and ref["Frag"] >= 1


def test_sc5_deliberate_differences(doc):
    """Las dos listas de la tabla D1–D2: nuestro valor (calculado) y el de TrackEval (guardado)."""
    for (name, m), (ours_v, te_v) in DELIBERATE.items():
        assert _same(_ours(doc, name)[m], ours_v, TOL), (name, m)
        assert _same(doc["sequences"][name]["trackeval"][m], te_v, TOL), (name, m)


def test_sc5_s4a_equal_where_defined(doc):
    ours, ref = _ours(doc, "S4a"), doc["sequences"]["S4a"]["trackeval"]
    keys = ("HOTA", "LocA", "IDF1", "MOTA")
    assert [ours[m] for m in keys] == [0.0, 1.0, 0.0, 0.0]
    assert [ref[m] for m in keys] == [0.0, 1.0, 0.0, 0.0]


def test_numpy_aliases_are_restored():
    before = _alias_state()
    with numpy_aliases():
        assert np.float is float and np.int is int
    assert _alias_state() == before
    with pytest.raises(RuntimeError), numpy_aliases():
        raise RuntimeError
    assert _alias_state() == before


# --- vivos -----------------------------------------------------------------------------------------------------


def _require_trackeval() -> None:
    try:
        import trackeval  # noqa: F401
    except ImportError:
        if os.environ.get("PADEL_REQUIRE_TRACKEVAL") == "1":
            raise
        pytest.skip("extra [bench] no instalado (T-136)")


@pytest.mark.trackeval
def test_sc6_live_installed_commit_is_pin_and_file():
    _require_trackeval()
    doc = json.loads(DATA.read_text(encoding="utf-8"))
    assert trackeval_commit() == PIN_SHA == doc["trackeval"]["commit"]


@pytest.mark.trackeval
@pytest.mark.parametrize("name", SEQS)
def test_sc6_live_trackeval_reproduces_stored_and_matches_ours(doc, name):
    _require_trackeval()
    before = _alias_state()
    seq = doc["sequences"][name]
    frames = to_frames(seq)
    live = trackeval_metrics(frames)
    assert _alias_state() == before  # los alias no se filtran al proceso
    ours = tracking_metrics(frames)
    for m in METRICS:
        assert _same(live[m], seq["trackeval"][m], 1e-9), f"{name} {m}: vivo {live[m]!r}, guardado {seq['trackeval'][m]!r}"
        if (name, m) in DELIBERATE:
            assert _same(ours[m], DELIBERATE[(name, m)][0], TOL), (name, m)
            assert _same(live[m], DELIBERATE[(name, m)][1], TOL), (name, m)
        else:
            assert _same(ours[m], live[m], TOL), f"{name} {m}: nuestro {ours[m]!r}, TrackEval {live[m]!r}"


# --- D4: umbral de `Identity` sin eps (el fuente de TrackEval usa `sim >= THRESHOLD`) ---------------------------


def _one_pair_frames(sim: float, n: int = 3) -> list:
    return [TrackFrame(np.array([1]), np.array([7]), np.array([[sim]])) for _ in range(n)]


def test_d4_identity_threshold_has_no_eps():
    """Una similitud un ulp por debajo de 0,5 no es IDTP (como TrackEval), aunque CLEAR sí la empareja (con eps)."""
    below = float(np.nextafter(0.5, 0.0))
    assert below < 0.5
    f = _one_pair_frames(below)
    i = identity(f)
    assert i["IDTP"] == 0 and i["IDF1"] == 0.0
    assert clear(f)["CLR_TP"] == 3  # CLEAR conserva su `threshold - eps`, también en TrackEval
    assert block_parts(f, [0, 0, 0]).co.sum() == 0  # las coocurrencias del IDF1 son las de `identity`
    on = _one_pair_frames(0.5)
    assert identity(on)["IDF1"] == 1.0 and block_parts(on, [0, 0, 0]).co.sum() == 3


@pytest.mark.trackeval
def test_d4_live_trackeval_agrees_at_the_threshold():
    _require_trackeval()
    for sim in (float(np.nextafter(0.5, 0.0)), 0.5, float(np.nextafter(0.5, 1.0))):
        f = _one_pair_frames(sim)
        live, ours = trackeval_metrics(f), tracking_metrics(f)
        for m in ("IDF1", "IDP", "IDR", "MOTA", "IDSW", "Frag"):
            assert _same(ours[m], live[m], TOL), f"sim={sim!r} {m}: nuestro {ours[m]!r}, TrackEval {live[m]!r}"
