"""Versiones del runtime de GPU (CUDA, cuDNN, TensorRT) para el registro del entorno (T-137, ADR-017).

Único sitio donde se puede importar torch para esto, y de forma perezosa. Lo que no se puede medir es
`None` explícito: nunca se deduce (p. ej. de la cabecera de `nvidia-smi`) ni se supone.
"""

from __future__ import annotations

import contextlib
from typing import Any


def _cudnn_text(v: Any) -> str | None:
    """Entero de `cudnn.version()` → «M.m.p» (cuDNN ≥ 9: M·10000; cuDNN 8: M·1000). No interpretable → None."""
    if isinstance(v, str) and v.isascii() and v.isdigit():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1000:
        return None
    base = 10000 if v >= 10000 else 1000
    major, rest = divmod(v, base)
    if major > 99:
        return None
    return f"{major}.{rest // 100}.{rest % 100}"


def runtime_versions() -> dict[str, Any]:
    out: dict[str, Any] = {"cuda": None, "cudnn": None, "trt": None}
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch ausente o roto (OSError CUDA, RuntimeError...): no medido
        torch = None
    if torch is not None:
        try:
            cuda = getattr(torch.version, "cuda", None)
        except Exception:  # noqa: BLE001
            cuda = None
        out["cuda"] = str(cuda) if cuda else None
        try:
            cudnn = torch.backends.cudnn.version()
        except Exception:  # noqa: BLE001 - sin cuDNN utilizable: no medido
            cudnn = None
        out["cudnn"] = _cudnn_text(cudnn)
    with contextlib.suppress(Exception):  # TensorRT ausente o roto: no medido
        import tensorrt
        out["trt"] = str(tensorrt.__version__)
    return out
