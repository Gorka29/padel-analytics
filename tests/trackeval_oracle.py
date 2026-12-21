"""T-136: adaptador de `TrackFrame` a TrackEval (oráculo de tests, ADR-010). Nunca se importa desde `src/`.

TrackEval@12c8791b usa los alias `np.float` y `np.int`, que numpy ≥ 1.24 quitó (decisión a2 del diseño): se
restauran sólo si faltan y se quitan en un `finally` al terminar cada llamada, para no contaminar el proceso.
No se usan el `Evaluator` ni los lectores de ficheros de TrackEval: sólo `HOTA/CLEAR/Identity.eval_sequence`.
"""

from __future__ import annotations

import contextlib
import json
from importlib import metadata

import numpy as np

from padel.bench.tracking import TrackFrame

ALIASES = {"float": float, "int": int}  # los únicos nombres que usan HOTA/CLEAR/Identity (diario T-136)
METRICS = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "IDP", "IDR", "MOTA", "MOTP", "IDSW", "Frag")


@contextlib.contextmanager
def numpy_aliases():
    """Pone `np.float`/`np.int` sólo si faltan y los quita al salir (`finally`)."""
    added = []
    try:
        for name, value in ALIASES.items():
            if not hasattr(np, name):
                setattr(np, name, value)
                added.append(name)
        yield
    finally:
        for name in added:
            if getattr(np, name, None) is ALIASES[name]:
                delattr(np, name)


def trackeval_commit() -> str:
    """Commit instalado de TrackEval, leído de `direct_url.json` (`vcs_info.commit_id`)."""
    txt = metadata.distribution("trackeval").read_text("direct_url.json")
    if txt is None:
        raise RuntimeError("trackeval no se instaló desde un VCS (falta direct_url.json)")
    return json.loads(txt)["vcs_info"]["commit_id"]


def to_data(frames: list[TrackFrame]) -> dict:
    """`data` de TrackEval: ids reetiquetados 0…n−1 con `np.unique` propio (no con `tracking._index`)."""
    gt_all = np.concatenate([f.gt_ids for f in frames] or [np.zeros(0, int)])
    pr_all = np.concatenate([f.pred_ids for f in frames] or [np.zeros(0, int)])
    gt_u, pr_u = np.unique(gt_all), np.unique(pr_all)
    return {
        "num_timesteps": len(frames),
        "num_gt_ids": len(gt_u),
        "num_tracker_ids": len(pr_u),
        "num_gt_dets": int(sum(len(f.gt_ids) for f in frames)),
        "num_tracker_dets": int(sum(len(f.pred_ids) for f in frames)),
        "gt_ids": [np.searchsorted(gt_u, f.gt_ids).astype(int) for f in frames],
        "tracker_ids": [np.searchsorted(pr_u, f.pred_ids).astype(int) for f in frames],
        "similarity_scores": [np.asarray(f.sim, float).reshape(len(f.gt_ids), len(f.pred_ids)) for f in frames],
    }


def trackeval_metrics(frames: list[TrackFrame]) -> dict[str, float]:
    """Métricas de TrackEval sobre `frames` (HOTA promediada sobre los 19 α, como su resumen)."""
    with numpy_aliases():
        from trackeval.metrics import CLEAR, HOTA, Identity  # perezoso: sólo con el extra [bench]

        data = to_data(frames)
        cfg = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
        h = HOTA().eval_sequence(data)
        c = CLEAR(cfg).eval_sequence(data)
        i = Identity(cfg).eval_sequence(data)
    out = {k: float(np.mean(h[k])) for k in ("HOTA", "DetA", "AssA", "LocA")}
    out.update({k: float(i[k]) for k in ("IDF1", "IDP", "IDR")})
    out.update({k: float(c[k]) for k in ("MOTA", "MOTP", "IDSW", "Frag")})
    return out
