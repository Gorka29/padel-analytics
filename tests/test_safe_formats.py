"""T-202: `load_weights` sólo acepta formatos seguros en producción."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import pytest

import padel.model_card as mc
from padel.model_card import ModelCardError, ModelCardWarning, load_weights

WEIGHTS = b"fake-weights-v2"
SHA = hashlib.sha256(WEIGHTS).hexdigest()
CARD = {
    "schema": "padel-model-card",
    "version": 1,
    "name": "fake",
    "weights_sha256": SHA,
    "datasets": [{"name": "d", "license": "CC-BY-4.0"}],
    "training_commit": "abcdef1",
    "usage": "production",
}
UNSAFE = ["m.pt", "m.pth", "m.pkl", "m.bin", "m.ckpt", "m.PT", "m.Pth", "m", "m.onnx.pt"]
SAFE = ["m.onnx", "m.ONNX", "m.safetensors", "m.SafeTensors"]


def make(tmp_path: Path, name: str, card: bool = True) -> Path:
    w = tmp_path / name
    w.write_bytes(WEIGHTS)
    if card:
        mc.card_path(w).write_text(json.dumps(CARD), encoding="utf-8")
    return w


@pytest.mark.parametrize("name", UNSAFE)
def test_sc1_unsafe_rejected_in_production(tmp_path, name):
    w = make(tmp_path, name)
    with pytest.raises(ModelCardError) as e:
        load_weights(w)
    assert e.value.reasons == ("unsafe_format",)
    assert "unsafe_format" in str(e.value)
    assert repr(w.suffix) in str(e.value)


def test_sc2_no_file_access(tmp_path, monkeypatch):
    w = make(tmp_path, "m.pt")

    def boom(*a, **k):
        raise AssertionError("no debe tocar el fichero")

    monkeypatch.setattr(Path, "read_bytes", boom)
    monkeypatch.setattr(Path, "exists", boom)
    with pytest.raises(ModelCardError) as e:
        load_weights(w)
    assert e.value.reasons == ("unsafe_format",)
    with pytest.raises(ModelCardError):
        load_weights(tmp_path / "nope.pt")


@pytest.mark.parametrize("name", SAFE)
def test_sc3_safe_accepted(tmp_path, name):
    w = make(tmp_path, name)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = load_weights(w)
    assert r.issues == () and r.data == WEIGHTS
    assert not [x for x in rec if issubclass(x.category, ModelCardWarning)]


@pytest.mark.parametrize("name", UNSAFE)
def test_sc4_research_warns(tmp_path, name):
    w = make(tmp_path, name)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = load_weights(w, mode="research")
    mine = [x for x in rec if issubclass(x.category, ModelCardWarning)]
    assert len(mine) == 1 and "unsafe_format" in str(mine[0].message)
    assert r.issues == ("unsafe_format",) and r.data == WEIGHTS


def test_sc5_research_accumulates(tmp_path):
    w = make(tmp_path, "m.pt", card=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = load_weights(w, mode="research")
    assert r.issues == ("unsafe_format", "missing_card")
    assert len([x for x in rec if issubclass(x.category, ModelCardWarning)]) == 1


@pytest.mark.parametrize("suffix", [".оnnx", ".ＯＮＮＸ"])
def test_sc6_homoglyph_suffix(tmp_path, suffix):
    w = make(tmp_path, "m" + suffix)
    with pytest.raises(ModelCardError) as e:
        load_weights(w)
    assert e.value.reasons == ("unsafe_format",)


# --- SC8: sincronía con LICENSE_AUDIT.md ---
DOC = Path(__file__).resolve().parents[1] / "docs/research/LICENSE_AUDIT.md"


def doc_suffixes(text: str) -> list[str]:
    if text.count("safe-formats:begin") != 1 or text.count("safe-formats:end") != 1:
        raise AssertionError("debe haber exactamente un bloque safe-formats")
    b = text.index("safe-formats:begin")
    e = text.index("safe-formats:end")
    assert b < e, "safe-formats:begin debe ir antes de safe-formats:end"
    found = re.findall(r"`([^`]*)`", text[b:e])
    assert found, "el bloque safe-formats no tiene fragmentos entre comillas invertidas"
    return [f.lower() for f in found]


def _diff(text: str) -> tuple[set[str], set[str]]:
    d = doc_suffixes(text)
    assert len(d) == len(set(d)), "duplicados en el doc"
    return set(mc.SAFE_WEIGHT_SUFFIXES) - set(d), set(d) - set(mc.SAFE_WEIGHT_SUFFIXES)


def test_sc8_doc_in_sync():
    text = DOC.read_text(encoding="utf-8")
    assert _diff(text) == (set(), set()), "código vs doc"


@pytest.mark.parametrize("sfx", sorted(mc.SAFE_WEIGHT_SUFFIXES))
def test_sc8_sensitive_to_removal(sfx):
    text = DOC.read_text(encoding="utf-8")
    b, e = text.index("safe-formats:begin"), text.index("safe-formats:end")
    block = text[b:e].replace(f"`{sfx}`", "", 1)
    assert _diff(text[:b] + block + text[e:]) == ({sfx}, set())


def test_sc8_sensitive_to_addition():
    text = DOC.read_text(encoding="utf-8")
    e = text.index("safe-formats:end")
    assert _diff(text[:e] + " `.pt`" + text[e:]) == (set(), {".pt"})
