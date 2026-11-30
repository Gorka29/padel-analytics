"""T-150: ficha de modelo y bloqueo de modelos `research_only` (SC1-SC10).

Pesos ficticios (bytes) en `tmp_path`; sin torch ni GPU.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from padel import model_card as mc

WEIGHTS = b"fake-weights-v1"
SHA = hashlib.sha256(WEIGHTS).hexdigest()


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


def make(tmp_path: Path, card: dict | str | None) -> Path:
    w = tmp_path / "m.onnx"
    w.write_bytes(WEIGHTS)
    if card is not None:
        text = card if isinstance(card, str) else json.dumps(card)
        mc.card_path(w).write_text(text, encoding="utf-8")
    return w


def reasons_of(w: Path) -> tuple[str, ...]:
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    return e.value.reasons


def test_card_path(tmp_path):
    assert mc.card_path(Path("a/rfdetr_s.onnx")) == Path("a/rfdetr_s.onnx.card.json")


def test_sc1_research_only(tmp_path):
    c = valid_card()
    c["usage"] = "research_only"
    w = make(tmp_path, c)
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("research_only",)
    assert "research_only" in str(e.value)


def test_sc2_missing_card(tmp_path):
    w = make(tmp_path, None)
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("missing_card",)
    assert str(mc.card_path(w)) in str(e.value)


def test_sc3_sha_mismatch(tmp_path):
    c = valid_card()
    other = hashlib.sha256(b"other").hexdigest()
    c["weights_sha256"] = other
    w = make(tmp_path, c)
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("sha_mismatch",)
    assert other[:12] in str(e.value) and SHA[:12] in str(e.value)


@pytest.mark.parametrize("lic", ["CC-BY-NC-SA-4.0", "UNKNOWN", "", "research only",
                                 "\u0131t", "m\u0131t", "\u017fome", "CC-BY-4.0\u200b"])
def test_sc4_dataset_license(tmp_path, lic):
    c = valid_card()
    c["datasets"].append({"name": "BadSet", "license": lic})
    w = make(tmp_path, c)
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("dataset_license",)
    assert "BadSet" in str(e.value) and repr(lic) in str(e.value)


@pytest.mark.parametrize("field", ["schema", "version", "name", "weights_sha256", "datasets", "training_commit", "usage"])
def test_sc5_missing_field(tmp_path, field):
    c = valid_card()
    del c[field]
    w = make(tmp_path, c)
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("invalid_card",)
    assert field in str(e.value)


def test_sc5_empty_datasets(tmp_path):
    c = valid_card()
    c["datasets"] = []
    w = make(tmp_path, c)
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("invalid_card",)
    assert "datasets" in str(e.value)


def test_sc5_corrupt_json(tmp_path):
    w = make(tmp_path, "{no json")
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(w)
    assert e.value.reasons == ("invalid_card",)
    assert "JSON" in str(e.value)


@pytest.mark.parametrize("patch", [
    {"version": 2},
    {"version": 1.0},
    {"version": True},
    {"weights_sha256": "xyz"},
    {"training_commit": "zzz"},
    {"usage": "other"},
    {"mlflow_run_id": 5},
    {"datasets": [{"name": "d", "license": None}]},
])
def test_invalid_forms(tmp_path, patch):
    c = valid_card()
    c.update(patch)
    assert reasons_of(make(tmp_path, c)) == ("invalid_card",)


def test_not_object(tmp_path):
    assert reasons_of(make(tmp_path, "[1]")) == ("invalid_card",)


@pytest.mark.parametrize("variant", ["absent", "null", "abc123", "license", "upper-sha"])
def test_sc6_valid(tmp_path, variant):
    c = valid_card()
    if variant == "absent":
        del c["mlflow_run_id"]
    elif variant == "abc123":
        c["mlflow_run_id"] = "abc123"
    elif variant == "license":
        c["datasets"][0]["license"] = "cc by 4.0"
    elif variant == "upper-sha":
        c["weights_sha256"] = SHA.upper()
    w = make(tmp_path, c)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = mc.load_weights(w)
    assert r.data == WEIGHTS and r.sha256 == SHA and r.issues == ()
    assert r.card is not None and r.path == w


def _case(tmp_path, kind):
    c = valid_card()
    if kind == "research_only":
        c["usage"] = "research_only"
    elif kind == "sha_mismatch":
        c["weights_sha256"] = hashlib.sha256(b"x").hexdigest()
    elif kind == "dataset_license":
        c["datasets"].append({"name": "NC", "license": "CC-BY-NC-4.0"})
    elif kind == "base_weights_license":
        c["base_weights"] = [{"name": "yolo11n", "sha256": "a" * 64, "license": "AGPL-3.0"}]
    elif kind == "invalid_card":
        del c["name"]
    if kind == "missing_card":
        return make(tmp_path, None)
    if kind == "unsafe_format":
        w = tmp_path / "m.pt"
        w.write_bytes(WEIGHTS)
        mc.card_path(w).write_text(json.dumps(c), encoding="utf-8")
        return w
    return make(tmp_path, c)


@pytest.mark.parametrize("kind", list(mc.REASONS))
def test_sc7_research_mode(tmp_path, kind):
    w = _case(tmp_path, kind)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = mc.load_weights(w, mode="research")
    mine = [x for x in rec if issubclass(x.category, mc.ModelCardWarning)]
    assert len(mine) == 1 and kind in str(mine[0].message)
    assert r.data == WEIGHTS
    assert r.issues == (kind,)
    if kind in ("missing_card", "invalid_card"):
        assert r.card is None


def test_sc8_multiple(tmp_path):
    c = valid_card()
    c["usage"] = "research_only"
    c["datasets"].append({"name": "NC", "license": "CC-BY-NC-4.0"})
    c["weights_sha256"] = hashlib.sha256(b"x").hexdigest()
    with pytest.raises(mc.ModelCardError) as e:
        mc.load_weights(make(tmp_path, c))
    assert set(e.value.reasons) == {"research_only", "dataset_license", "sha_mismatch"}


def test_sc9_missing_weights_and_bad_mode(tmp_path):
    for mode in ("production", "research"):
        with pytest.raises(FileNotFoundError):
            mc.load_weights(tmp_path / "nope.onnx", mode=mode)
    w = make(tmp_path, valid_card())
    with pytest.raises(ValueError):
        mc.load_weights(w, mode="otro")  # type: ignore[arg-type]


def test_sc10_light_core():
    code = (
        "import sys, padel.model_card;"
        "bad=[m for m in ('torch','ultralytics','cv2','mlflow') if m in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
