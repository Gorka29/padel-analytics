"""Validación cruzada dejando fuera un grupo (torneo) para los detectores de golpes por audio (T-141). Puro, sin E/S.

Entrada: lista de `RallyData` (rally, grupo, ventanas anotadas, caché del audio sin etiquetas). Para cada grupo `g`
se entrena y se eligen los parámetros **sólo** con los grupos `≠ g` y se predice `g`; el resultado de cada rally
sale, pues, de un pliegue que no vio su torneo.

- Línea base: `(δ, r)` maximizando la F1 micro de los rallies de entrenamiento (`onsets.baseline_combos`).
- Método: para elegir `(r, τ)` sin sesgo, LOTO interno sobre los grupos de entrenamiento da probabilidades fuera de
  muestra (el modelo que predice el grupo `h` no vio ni `g` ni `h`); con ellas se eligen `(r, τ)`; luego se reajusta
  con todos los de entrenamiento y se aplica a `g`.

Métrica: `bench.windows.match_windows` por rally (tolerancia `tol_s` sobre la ventana), contadores `(tp, fp, fn)`
por rally, IC95 por bootstrap con el rally como bloque (`bench.stats`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from padel.audio.hits import (
    ClipCache,
    LogisticModel,
    label_candidates,
    rtau_combos,
    rtau_counts,
    select_hits,
)
from padel.audio.onsets import baseline_combos, baseline_counts, choose_best, detect_onsets
from padel.bench.ball import prf
from padel.bench.stats import (
    N_BOOTSTRAP,
    bootstrap_ci,
    f1_from_counts,
    group_sums,
    recall_from_counts,
)
from padel.bench.windows import center_windows, match_windows

VIABLE_F1 = 0.85
VIABLE_CI_LO = 0.80
MIN_GROUP_F1 = 0.70
VERDICT_VIABLE = "viable"
VERDICT_NOT_VIABLE = "no viable aún"
_NDIGITS = 4


@dataclass(frozen=True)
class RallyData:
    rally_id: str
    group: str
    windows: tuple[tuple[float, float], ...]
    cache: ClipCache
    zone: tuple[float, float] | None = None  # sólo se evalúan detecciones dentro (s, tiempo del clip)


@dataclass
class LotoResult:
    method: str
    dets: dict[str, np.ndarray]  # rally_id → instantes detectados (zona aplicada)
    counts: dict[str, tuple[int, int, int]]
    folds: dict[str, dict]  # grupo → parámetros elegidos y grupos de entrenamiento
    models: dict[str, LogisticModel] = field(default_factory=dict)  # sólo el método


def _in_zone(t: np.ndarray, zone) -> np.ndarray:
    if zone is None:
        return t
    return t[(t >= zone[0]) & (t <= zone[1])]


def _groups(rallies: Sequence[RallyData]) -> list[str]:
    return sorted({r.group for r in rallies})


def _peaks(r: RallyData) -> tuple[np.ndarray, np.ndarray]:
    c = r.cache
    if r.zone is None:
        return c.peak_t, c.peak_z
    m = (c.peak_t >= r.zone[0]) & (c.peak_t <= r.zone[1])
    return c.peak_t[m], c.peak_z[m]


def loto_baseline(rallies: Sequence[RallyData], tol_s: float) -> LotoResult:
    """Línea base de onsets en validación cruzada por grupos: `(δ, r)` elegidos en los grupos de entrenamiento."""
    combos = baseline_combos()
    table = {r.rally_id: baseline_counts(*_peaks(r), r.windows, tol_s, combos) for r in rallies}
    dets, counts, folds = {}, {}, {}
    for g in _groups(rallies):
        train = [r for r in rallies if r.group != g]
        tot = sum(table[r.rally_id] for r in train)
        d, rr = combos[choose_best(tot)]
        folds[g] = {"delta": float(d), "r_s": float(rr), "train_groups": _groups(train)}
        for r in rallies:
            if r.group != g:
                continue
            pt, pz = _peaks(r)
            det = detect_onsets(pt, pz, d, rr)
            dets[r.rally_id] = det
            counts[r.rally_id] = match_windows(r.windows, det, tol_s).counts
    return LotoResult("baseline", dets, counts, folds)


def _fit(rows: Sequence[tuple[RallyData, np.ndarray]]) -> LogisticModel:
    X = np.vstack([r.cache.feats for r, _ in rows])
    y = np.concatenate([lab for _, lab in rows])
    return LogisticModel.fit(X, y)


def loto_method(rallies: Sequence[RallyData], tol_s: float) -> LotoResult:
    """Método de dos etapas en validación cruzada por grupos con `(r, τ)` elegidos fuera de muestra."""
    labels = {r.rally_id: label_candidates(r.cache.cand_t, r.windows, tol_s) for r in rallies}
    groups = _groups(rallies)
    by_group = {g: [r for r in rallies if r.group == g] for g in groups}
    combos = rtau_combos()
    pair_models: dict[frozenset, LogisticModel] = {}

    def pair_model(excluded: frozenset) -> LogisticModel:
        # el modelo que no ve ni `g` ni `h` es el mismo en los pliegues de g (interno h) y de h (interno g)
        if excluded not in pair_models:
            pair_models[excluded] = _fit([(r, labels[r.rally_id]) for g in groups if g not in excluded
                                          for r in by_group[g]])
        return pair_models[excluded]

    dets, counts, folds, models = {}, {}, {}, {}
    for g in groups:
        train_groups = [h for h in groups if h != g]
        tot = np.zeros((len(combos), 3), dtype=np.int64)
        for h in train_groups:
            m = pair_model(frozenset((g, h)))
            for r in by_group[h]:
                tot += rtau_counts(r.cache.cand_t, m.predict_proba(r.cache.feats), r.windows, tol_s, r.zone)
        r_s, tau = combos[choose_best(tot)]
        model = _fit([(r, labels[r.rally_id]) for h in train_groups for r in by_group[h]])
        models[g] = model
        folds[g] = {"r_s": float(r_s), "tau": float(tau), "train_groups": train_groups,
                    "n_filled": int(model.n_filled)}
        for r in by_group[g]:
            c = r.cache
            det = _in_zone(select_hits(c.cand_t, model.predict_proba(c.feats), r_s, tau), r.zone) \
                if len(c.cand_t) else np.zeros(0)
            dets[r.rally_id] = det
            counts[r.rally_id] = match_windows(r.windows, det, tol_s).counts
    return LotoResult("method", dets, counts, folds, models)


def reference_center(rallies: Sequence[RallyData], dets: dict[str, np.ndarray], pad_s: float = 0.05
                     ) -> dict[str, tuple[int, int, int]]:
    """Referencia «centro de la ventana ±pad»: las mismas detecciones contra ventanas `[c, c]`."""
    return {r.rally_id: match_windows(center_windows(r.windows), dets[r.rally_id], pad_s).counts
            for r in rallies}


def _r4(v):
    if v is None:
        return None
    v = float(v)
    return None if not np.isfinite(v) else round(v, _NDIGITS)


def _precision_from_counts(c: np.ndarray) -> float:
    return float(c[0] / (c[0] + c[1])) if (c[0] + c[1]) else float("nan")


def _block(counts: np.ndarray, ids: list, n_boot: int, seed: int) -> dict:
    """P/R/F1 micro con IC95 de unos contadores por rally (filas) y su número de rallies y de golpes."""
    _, sums = group_sums(counts, ids)  # un bloque por rally
    tot = counts.sum(axis=0)
    p = prf(tot[0], tot[1], tot[2])
    out = {"n_rallies": len(ids), "n_hits": int(tot[0] + tot[2]), "tp": int(tot[0]), "fp": int(tot[1]),
           "fn": int(tot[2]), "precision": _r4(p["precision"]), "recall": _r4(p["recall"]), "f1": _r4(p["f1"])}
    for key, stat in (("precision", _precision_from_counts), ("recall", recall_from_counts),
                      ("f1", f1_from_counts)):
        ci = bootstrap_ci(sums, stat, n_boot=n_boot, seed=seed)
        out[f"{key}_ci95"] = None if ci is None else [_r4(ci[0]), _r4(ci[1])]
    return out


def summarize(rallies: Sequence[RallyData], res: LotoResult, n_boot: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """Resumen JSON (floats a 4 decimales): P/R/F1 micro total y por grupo con IC95 (bloque = rally) y parámetros."""
    ids = [r.rally_id for r in rallies]
    arr = np.array([res.counts[i] for i in ids], dtype=float).reshape(-1, 3)
    out = {"method": res.method, "total": _block(arr, ids, n_boot, seed), "per_group": {}, "folds": res.folds}
    for g in _groups(rallies):
        sel = [k for k, r in enumerate(rallies) if r.group == g]
        out["per_group"][g] = _block(arr[sel], [ids[k] for k in sel], n_boot, seed)
    return out


def verdict_from_result(rallies: Sequence[RallyData], res: LotoResult, n_boot: int = N_BOOTSTRAP,
                        seed: int = 0) -> dict:
    """Veredicto con los valores SIN redondear (el redondeo a 4 decimales es sólo para el JSON)."""
    ids = [r.rally_id for r in rallies]
    arr = np.array([res.counts[i] for i in ids], dtype=float).reshape(-1, 3)
    _, sums = group_sums(arr, ids)
    f1 = f1_from_counts(arr.sum(axis=0))
    ci = bootstrap_ci(sums, f1_from_counts, n_boot=n_boot, seed=seed)
    per_group = {}
    for g in _groups(rallies):
        sel = [k for k, r in enumerate(rallies) if r.group == g]
        per_group[g] = f1_from_counts(arr[sel].sum(axis=0))
    label = verdict(f1, None if ci is None else ci[0], list(per_group.values()))
    return {"label": label, "f1": f1, "ci95_lo": None if ci is None else ci[0], "per_group_f1": per_group}


def to_json(obj) -> str:
    """Serialización determinista: claves ordenadas, sin NaN."""
    return json.dumps(obj, sort_keys=True, indent=1, allow_nan=False)


def verdict(f1: float | None, ci_lo: float | None, per_group_f1: Sequence[float | None]) -> str:
    """Regla (d) fijada antes de medir: viable si F1 ≥ 0,85, IC95 inferior ≥ 0,80 y ningún grupo < 0,70."""
    def ok(v, lim):
        return v is not None and np.isfinite(v) and v >= lim

    if ok(f1, VIABLE_F1) and ok(ci_lo, VIABLE_CI_LO) and len(per_group_f1) > 0 \
            and all(ok(v, MIN_GROUP_F1) for v in per_group_f1):
        return VERDICT_VIABLE
    return VERDICT_NOT_VIABLE
