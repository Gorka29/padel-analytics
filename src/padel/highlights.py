"""Jugadas destacadas por gesto (T-279): plan de cortes filtrado y JSON.

Etapa de exportación, fuera de `analytics` porque reutiliza `padel.clips` (T-264). Se planifica con **todos** los
puntos y después se filtra, así que `clip`, `file` (`rally_NNN.mp4`) y `source_index` conservan el número original.
`doc["clips"]` es un plan de `padel.clips` y va tal cual a `cut_clips`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from padel.analytics.points import Point
from padel.clips import DEFAULT_AFTER_S, DEFAULT_BEFORE_S, plan_clips

SCHEMA_VERSION = "1.0"
KIND = "padel.highlights"


def plan_highlights(marks: dict, points: Sequence[Point] | None, fps: Fraction, n_frames: int | None,
                    video: str | Path, before_s: float = DEFAULT_BEFORE_S,
                    after_s: float = DEFAULT_AFTER_S) -> dict:
    """Documento de destacados a partir de lo que devuelve `attribute_gestures` y de los mismos `points`.

    Sin datos (`status="no_data"`), `highlights`, `rejected` y `clips` son None, nunca listas vacías."""
    doc = {"schema_version": SCHEMA_VERSION, "kind": KIND, **marks, "clips": None}
    if marks["status"] != "ok":
        return doc
    plan = plan_clips([p.to_dict() for p in points], fps, n_frames, before_s, after_s, video)
    marked = {h["point_index"] for h in marks["highlights"]}
    plan["clips"] = [c for c in plan["clips"] if c["source_index"] in marked]
    files = {c["source_index"]: c["file"] for c in plan["clips"]}
    doc["highlights"] = [{**h, "clip": files[h["point_index"]]} for h in marks["highlights"]]
    doc["clips"] = plan
    return doc


def highlights_json(doc: dict) -> str:
    """JSON canónico (determinista: claves ordenadas, sin hora ni host, sin NaN)."""
    return json.dumps(doc, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
