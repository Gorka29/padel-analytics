"""Medida del detector de saques en vídeo real (T-300 (f), diseño D9): `prepare`, `fit` y `measure`.

Los datos (PT100, `research_only`) y todo lo derivado viven en `runs/`; lo que se imprime y lo que se escribe en
`measure.json` son sólo recuentos, cifras agregadas y SHA-256, nunca un tiempo por punto ni por saque.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from padel.analytics.serves import feet_from_frames
from padel.analyze import default_params, run_chain
from padel.bench.b03_range import sha256_file
from padel.court import CourtCalibration
from padel.detections_io import read_detection_columns
from padel.tracking.ball import BallEvent
from padel.tracking.lens_input import prepare as prepare_lens

SCHEMA = "padel.serves_real/1"


class RealError(RuntimeError):
    """Negativa de una orden de la medida real (entrada que no es la fijada, orden repetida…)."""


@dataclass
class Inputs:
    t: np.ndarray
    frame_idx: np.ndarray
    feet: np.ndarray
    events: list[BallEvent] | None
    ball_seen: np.ndarray | None


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != SCHEMA:
        raise RealError(f"configuración no válida: se esperaba el esquema {SCHEMA}")
    return cfg


def check_input(cfg: dict[str, Any], root: Path, name: str) -> Path:
    """Ruta de la entrada `name` si su SHA-256 es el fijado en la configuración."""
    entry = cfg["inputs"][name]
    path = Path(root) / entry["path"]
    if not path.is_file():
        raise RealError(f"falta la entrada {name}: {entry['path']}")
    got = sha256_file(path)
    if got != entry["sha256"]:
        raise RealError(f"SHA-256 de {name} distinto del fijado: {got}")
    return path


def prepare(config_path: str | Path, root: str | Path) -> dict[str, Any]:
    """Entradas del detector: pies (`feet_from_frames`), eventos y pelota vista como los de `padel analyze`
    (`run_chain` con `default_params()`). Escribe la caché `cfg["cache"]` y devuelve sólo recuentos y SHA-256."""
    cfg, root = load_config(config_path), Path(root)
    det = check_input(cfg, root, "detections")
    calib_path = check_input(cfg, root, "calib")
    cols = read_detection_columns(det, embeddings=False)
    calib = CourtCalibration.load(calib_path)
    prep = prepare_lens(cols.to_frames(), calib, cols.header.image_size)
    feet = feet_from_frames(prep.frames, prep.calib)
    seen = np.array([f.ball is not None for f in prep.frames], bool)
    del prep
    events = run_chain(cols, calib, default_params()).events
    out = root / cfg["cache"]
    out.parent.mkdir(parents=True, exist_ok=True)
    ev = events or []
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, t=np.asarray(cols.t, float), frame_idx=np.asarray(cols.frames, np.int64), feet=feet, ball_seen=seen,
        has_events=np.array(events is not None),
        event_t=np.array([e.t for e in ev], float), event_kind=np.array([e.kind for e in ev], dtype="U8"),
        event_xy=np.array([(np.nan, np.nan) if e.court_xy is None else e.court_xy for e in ev],
                          float).reshape(-1, 2))
    tmp.replace(out)
    return {"n_frames": len(cols), "n_events": len(ev), "n_ball_frames": int(seen.sum()),
            "cache_sha256": sha256_file(out)}


def load_inputs(path: str | Path) -> Inputs:
    with np.load(path, allow_pickle=False) as z:
        events = None
        ball_seen = None
        if bool(z["has_events"]):
            events = [BallEvent(frame_idx=0, t=float(t), kind=str(k), uv=(float("nan"),) * 2,
                                court_xy=None if np.isnan(xy).any() else (float(xy[0]), float(xy[1])))
                      for t, k, xy in zip(z["event_t"], z["event_kind"], z["event_xy"])]
            ball_seen = z["ball_seen"]
        return Inputs(t=z["t"], frame_idx=z["frame_idx"], feet=z["feet"], events=events, ball_seen=ball_seen)
