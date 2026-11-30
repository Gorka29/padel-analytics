"""Versiones del runtime de GPU (CUDA, cuDNN, TensorRT) para el registro del entorno (T-137, ADR-017).

Único sitio donde se puede importar torch para esto, y de forma perezosa. Lo que no se puede medir es
`None` explícito: nunca se deduce (p. ej. de la cabecera de `nvidia-smi`) ni se supone.
"""

from __future__ import annotations

from typing import Any


def runtime_versions() -> dict[str, Any]:
    out: dict[str, Any] = {"cuda": None, "cudnn": None, "trt": None}
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        cuda = getattr(torch.version, "cuda", None)
        out["cuda"] = str(cuda) if cuda else None
        try:
            cudnn = torch.backends.cudnn.version()
        except Exception:  # noqa: BLE001 - sin cuDNN utilizable: no medido
            cudnn = None
        out["cudnn"] = str(cudnn) if cudnn else None
    try:
        import tensorrt
        out["trt"] = str(tensorrt.__version__)
    except ImportError:
        pass
    return out
