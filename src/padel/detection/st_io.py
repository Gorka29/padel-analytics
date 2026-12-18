"""Subconjunto de safetensors escrito y leído por nosotros: stdlib + numpy, sin pickle ni dependencia nueva (ADR-036).

Formato (el de safetensors): 8 bytes little-endian con la longitud `N` de la cabecera, `N` bytes de JSON
`{nombre: {"dtype", "shape", "data_offsets": [ini, fin]}, "__metadata__": {str: str}}` y los tensores contiguos
(little-endian, orden C). Dtypes admitidos: F32, F16, I64, U8. `parse` valida cada campo y falla con `ValueError` sin
devolver tensores a medias; se usa con bytes propios del mismo entrenamiento (checkpoint de reanudación) y con los pesos
que entrega `padel.model_card.load_weights`.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

_DTYPES: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "U8": np.dtype("u1"),
}
_NAME_OF = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("int64"): "I64", np.dtype("uint8"): "U8"}
MAX_HEADER = 100 * 1024 * 1024  # como safetensors


def dump(tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> bytes:
    """Serializa `tensors` (orden alfabético de nombre) y `metadata` (str → str)."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    pos = 0
    for name in sorted(tensors):
        a = np.asarray(tensors[name])
        dt = _NAME_OF.get(a.dtype.newbyteorder("="))
        if dt is None:
            raise ValueError(f"dtype {a.dtype} no admitido para {name!r} (F32, F16, I64, U8)")
        raw = np.ascontiguousarray(a.astype(_DTYPES[dt], copy=False)).tobytes()
        header[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    if metadata:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise ValueError("los metadatos deben ser str → str")
        header["__metadata__"] = dict(metadata)
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hb += b" " * (-len(hb) % 8)  # relleno con espacios, como safetensors
    return struct.pack("<Q", len(hb)) + hb + b"".join(blobs)


def parse(data: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Devuelve `(tensores, metadatos)`; cualquier irregularidad de la cabecera → `ValueError`."""
    if len(data) < 8:
        raise ValueError("fichero demasiado corto para tener cabecera")
    (n,) = struct.unpack("<Q", data[:8])
    if n > MAX_HEADER or 8 + n > len(data):
        raise ValueError(f"longitud de cabecera {n} fuera de rango")
    try:
        header = json.loads(data[8 : 8 + n].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"cabecera JSON ilegible: {e}") from e
    if not isinstance(header, dict):
        raise ValueError("la cabecera no es un objeto")  # noqa: TRY004 (el contrato es ValueError)
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise ValueError("`__metadata__` debe ser str → str")
    body = memoryview(data)[8 + n :]
    spans: list[tuple[int, int, str]] = []
    for name, info in header.items():
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"entrada {name!r} mal formada")
        if info["dtype"] not in _DTYPES:
            raise ValueError(f"dtype desconocido {info['dtype']!r} en {name!r}")
        shape, offs = info["shape"], info["data_offsets"]
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError(f"forma inválida en {name!r}")
        if not (isinstance(offs, list) and len(offs) == 2 and all(type(o) is int for o in offs)):
            raise ValueError(f"desplazamientos inválidos en {name!r}")
        a, b = offs
        if not 0 <= a <= b <= len(body):
            raise ValueError(f"desplazamientos de {name!r} fuera de rango")
        if b - a != int(np.prod(shape, dtype=object)) * _DTYPES[info["dtype"]].itemsize:
            raise ValueError(f"tamaño de {name!r} no coincide con forma y dtype")
        spans.append((a, b, name))
    spans.sort()
    end = 0
    for a, b, name in spans:
        if a != end:
            raise ValueError(f"tensores solapados o con huecos en {name!r}")
        end = b
    if end != len(body):
        raise ValueError("bytes sobrantes tras el último tensor")
    out = {}
    for a, b, name in spans:
        info = header[name]
        arr = np.frombuffer(body[a:b], dtype=_DTYPES[info["dtype"]]).reshape(info["shape"])
        out[name] = arr.astype(arr.dtype.newbyteorder("="), copy=True)
    return out, dict(meta)


def write_atomic(path: str | Path, data: bytes) -> str:
    """Escribe `data` en `path` con un temporal y un renombrado (atómico en el mismo disco); devuelve su SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


PT100_DATASETS = (
    {"name": "PadelTracker100 labels (Zenodo 14653706 / 17020011)", "license": "CC-BY-4.0"},
    {"name": "PadelTracker100 video frames (WPT broadcast)", "license": "LicenseRef-WPT-broadcast"},
)


def export_weights(
    path: str | Path,
    tensors: dict[str, np.ndarray],
    *,
    name: str,
    training_commit: str,
    mlflow_run_id: str | None = None,
    metadata: dict[str, str] | None = None,
) -> str:
    """Escribe los pesos y su ficha `<pesos>.card.json` (`research_only`: fotogramas de PT100). Devuelve el SHA-256.

    Los pesos publicables se leen siempre con `padel.model_card.load_weights(..., mode="research")`. `base_weights`
    va vacío: ningún preentrenamiento de terceros.
    """
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("los pesos exportados llevan extensión .safetensors")
    sha = write_atomic(path, dump(tensors, metadata))
    card = {
        "schema": "padel-model-card",
        "version": 1,
        "name": name,
        "weights_sha256": sha,
        "datasets": list(PT100_DATASETS),
        "base_weights": [],
        "training_commit": training_commit,
        "mlflow_run_id": mlflow_run_id,
        "usage": "research_only",
    }
    write_atomic(path.with_name(path.name + ".card.json"), json.dumps(card, indent=2).encode("utf-8"))
    return sha
