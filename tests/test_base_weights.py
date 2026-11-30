"""T-200: pesos base (`base_weights`) con licencia en la ficha (SC1-SC9).

Pesos ficticios en `tmp_path`; sin torch ni GPU.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import pytest

from padel import model_card as mc

WEIGHTS = b"fake-weights-v1"
SHA = hashlib.sha256(WEIGHTS).hexdigest()
H = "a" * 64


def valid_card() -> dict:
    return {
        "schema": "padel-model-card",
        "version": 1,
        "name": "ball-rfdetr-s",
        "weights_sha256": SHA,
        "datasets": [{"name": "PadelTracker100-labels", "license": "CC-BY-4.0"}],
        "training_commit": "abc1234",
        "mlflow_run_id": None,
        "usage": "production",
    }


def make(tmp_path: Path, card: dict) -> Path:
    w = tmp_path / "m.onnx"
    w.write_bytes(WEIGHTS)
    mc.card_path(w).write_text(json.dumps(card), encoding="utf-8")
    return w


def with_bw(bw) -> dict:
    c = valid_card()
    c["base_weights"] = bw
    return c


def reasons_of(w: Path) -> tuple[str, ...]:
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    return e.value.reasons


def bw(lic="MIT", name="yolo11n", sha=H) -> dict:
    return {"name": name, "sha256": sha, "license": lic}


@pytest.mark.parametrize(
    "lic", ["AGPL-3.0", "", "   ", "Llama-2-Community", "unknown", "mıt", "BSD-3-Clauſe"]
)
def test_sc1_bad_license_rejected(tmp_path, lic):
    w = make(tmp_path, with_bw([bw(lic)]))
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("base_weights_license",)
    assert "base_weights_license" in str(e.value) and "yolo11n" in str(e.value)


@pytest.mark.parametrize("lic", ["MIT", "mit", " Apache-2.0 "])
def test_sc2_allowed(tmp_path, lic):
    w = make(tmp_path, with_bw([bw(lic, sha=H.upper())]))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = mc.load_weights(w)
    assert not [x for x in rec if issubclass(x.category, mc.ModelCardWarning)]
    assert r.issues == () and r.data == WEIGHTS
    assert r.card.base_weights[0].sha256 == H.lower()


def test_sc3_empty_list(tmp_path):
    r = mc.load_weights(make(tmp_path, with_bw([])))
    assert r.issues == () and r.card.base_weights == ()


def test_sc4_legacy_card(tmp_path):
    r = mc.load_weights(make(tmp_path, valid_card()))
    assert r.issues == () and r.card.base_weights == ()


@pytest.mark.parametrize(
    "item",
    [
        {"sha256": H, "license": "MIT"},
        {"name": "n", "license": "MIT"},
        {"name": "n", "sha256": H},
        {"name": "", "sha256": H, "license": "MIT"},
        {"name": "n", "sha256": H, "license": None},
        {"name": "n", "sha256": H, "license": 3},
    ],
)
def test_sc5_missing_fields(tmp_path, item):
    assert reasons_of(make(tmp_path, with_bw([item]))) == ("invalid_card",)


@pytest.mark.parametrize("sha", ["a" * 63, "a" * 65, "g" * 64, " " + "a" * 62 + " ", None, "０" * 64])
def test_sc6_bad_sha(tmp_path, sha):
    assert reasons_of(make(tmp_path, with_bw([bw(sha=sha)]))) == ("invalid_card",)


@pytest.mark.parametrize("val", [None, {}, "MIT", ["MIT"]])
def test_sc7_bad_shape(tmp_path, val):
    assert reasons_of(make(tmp_path, with_bw(val))) == ("invalid_card",)


def test_sc8_research_mode(tmp_path):
    w = make(tmp_path, with_bw([bw("AGPL-3.0")]))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = mc.load_weights(w, mode="research")
    mine = [x for x in rec if issubclass(x.category, mc.ModelCardWarning)]
    assert len(mine) == 1 and "base_weights_license" in str(mine[0].message)
    assert r.issues == ("base_weights_license",)
    assert r.data == WEIGHTS and r.card is not None


def test_sc9_multiple(tmp_path):
    c = with_bw([bw("MIT"), bw("AGPL-3.0", name="other")])
    c["usage"] = "research_only"
    c["datasets"].append({"name": "NC", "license": "CC-BY-NC-4.0"})
    r = reasons_of(make(tmp_path, c))
    assert set(r) == {"research_only", "dataset_license", "base_weights_license"}
    assert r.count("base_weights_license") == 1
