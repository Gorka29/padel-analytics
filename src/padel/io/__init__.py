"""Entrada/salida: contratos entre etapas (detecciones) y, más adelante, vídeo (T-032)."""

from padel.io.detections import (
    SCHEMA,
    SCHEMA_VERSION,
    DetectionsFormatError,
    DetectionsHeader,
    DetectionsWriter,
    iter_detections,
    read_detections,
    write_detections,
)

__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "DetectionsFormatError",
    "DetectionsHeader",
    "DetectionsWriter",
    "iter_detections",
    "read_detections",
    "write_detections",
]
