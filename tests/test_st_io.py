"""T-140 · SC-W1 (formato de pesos propio, sin pickle) y SC-C1 (ficha `research_only` y carga)."""

from __future__ import annotations

import json
import struct
import warnings

import numpy as np
import pytest

from padel.detection import st_io
from padel.model_card import ModelCardError, ModelCardWarning, load_weights, read_card


def _tensors():
    rng = np.random.default_rng(0)
    return {
        "w.conv1": rng.normal(size=(3, 4, 5)).astype(np.float32),
        "w.half": rng.normal(size=(7,)).astype(np.float16),
        "opt.step": np.array([12345678901], dtype=np.int64),
        "rng.state": rng.integers(0, 256, size=(2, 3, 5), dtype=np.uint8),
        "scalar": np.array(3.5, dtype=np.float32),
        "empty": np.zeros((0, 4), dtype=np.float32),
    }


def _raw(header: dict, body: bytes) -> bytes:
    hb = json.dumps(header).encode()
    return struct.pack("<Q", len(hb)) + hb + body


def test_sc_w1_ida_y_vuelta_bit_a_bit():
    t = _tensors()
    data = st_io.dump(t, {"epoch": "3"})
    back, meta = st_io.parse(data)
    assert meta == {"epoch": "3"} and set(back) == set(t)
    for k, v in t.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape
        assert back[k].tobytes() == np.ascontiguousarray(v).tobytes()
    assert st_io.dump(t, {"epoch": "3"}) == data  # determinista


def test_sc_w1_dtype_no_admitido_y_metadatos_no_str():
    with pytest.raises(ValueError, match="dtype"):
        st_io.dump({"a": np.zeros(2, dtype=np.float64)})
    with pytest.raises(ValueError, match="metadatos"):
        st_io.dump({"a": np.zeros(2, np.float32)}, {"k": 1})  # type: ignore[dict-item]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d[:5],  # más corto que la longitud
        lambda d: struct.pack("<Q", 10**9) + d[8:],  # longitud de cabecera absurda
        lambda d: struct.pack("<Q", len(d)) + d[8:],  # longitud mayor que el fichero
        lambda d: d[:8] + b"{no es json" + d[8 + 11 :],  # JSON roto
        lambda d: d[:-3],  # el cuerpo no cubre el último tensor
        lambda d: d + b"\x00",  # bytes sobrantes
    ],
)
def test_sc_w1_cabeceras_corruptas_son_value_error(corrupt):
    data = st_io.dump({"a": np.arange(6, dtype=np.float32), "b": np.arange(4, dtype=np.uint8)})
    with pytest.raises(ValueError):
        st_io.parse(corrupt(data))


def test_sc_w1_desplazamientos_dtype_y_forma_invalidos():
    body = bytes(16)
    ok = {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]}}
    assert set(st_io.parse(_raw(ok, body))[0]) == {"a", "b"}
    cases = {
        "solapados": {**ok, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}},
        "fuera de rango": {**ok, "b": {"dtype": "F32", "shape": [2], "data_offsets": [8, 24]}},
        "invertidos": {**ok, "b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 8]}},
        "hueco": {**ok, "b": {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]}},
        "dtype": {**ok, "b": {"dtype": "BF16", "shape": [2], "data_offsets": [8, 16]}},
        "forma negativa": {**ok, "b": {"dtype": "F32", "shape": [-2], "data_offsets": [8, 16]}},
        "tamaño": {**ok, "b": {"dtype": "F32", "shape": [3], "data_offsets": [8, 16]}},
        "campo extra": {**ok, "b": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16], "x": 1}},
        "no es objeto": {**ok, "b": [1, 2]},
        "metadatos": {**ok, "__metadata__": {"k": 3}},
    }
    for label, hdr in cases.items():
        with pytest.raises(ValueError):
            st_io.parse(_raw(hdr, body))
        assert label  # cada corrupción falla por separado
    with pytest.raises(ValueError):
        st_io.parse(_raw([1, 2], b""))  # la cabecera no es un objeto


def test_sc_w1_escritura_atomica_deja_el_fichero_y_ningun_temporal(tmp_path):
    p = tmp_path / "ckpt" / "last.safetensors"
    sha = st_io.write_atomic(p, b"abc")
    assert p.read_bytes() == b"abc" and len(sha) == 64
    st_io.write_atomic(p, b"abcd")
    assert p.read_bytes() == b"abcd"
    assert [x.name for x in p.parent.iterdir()] == ["last.safetensors"]


def test_sc_c1_ficha_research_only_y_carga_con_load_weights(tmp_path):
    t = {"a": np.arange(12, dtype=np.float32).reshape(3, 4)}
    p = tmp_path / "wasb.safetensors"
    sha = st_io.export_weights(p, t, name="wasb@288x512", training_commit="abc1234", mlflow_run_id="run1")
    card = read_card(str(p) + ".card.json")
    assert card.usage == "research_only" and card.weights_sha256 == sha and card.base_weights == ()
    assert card.mlflow_run_id == "run1" and card.training_commit == "abc1234"
    assert any("PadelTracker100" in d.name for d in card.datasets)
    assert {d.license for d in card.datasets} == {"CC-BY-4.0", "LicenseRef-WPT-broadcast"}

    with pytest.raises(ModelCardError) as e:  # producción: rechaza
        load_weights(p)
    assert "research_only" in e.value.reasons

    with pytest.warns(ModelCardWarning):  # investigación: carga con aviso
        lw = load_weights(p, mode="research")
    assert lw.sha256 == sha and "research_only" in lw.issues
    back, _ = st_io.parse(lw.data)
    assert back["a"].tobytes() == t["a"].tobytes()


def test_sc_c1_cambiar_los_pesos_rompe_el_sha_de_la_ficha(tmp_path):
    p = tmp_path / "m.safetensors"
    st_io.export_weights(p, {"a": np.zeros(3, np.float32)}, name="m", training_commit="abc1234")
    p.write_bytes(st_io.dump({"a": np.ones(3, np.float32)}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ModelCardWarning)
        assert "sha_mismatch" in load_weights(p, mode="research").issues


def test_export_exige_extension_safetensors(tmp_path):
    with pytest.raises(ValueError):
        st_io.export_weights(tmp_path / "m.pt", {}, name="m", training_commit="abc1234")
