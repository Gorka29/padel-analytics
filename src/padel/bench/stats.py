"""Estadística del benchmark: IC95 por bootstrap por rally y latencia p50/p95/p99 (protocolo §3–4).

El bootstrap remuestrea **rallies**, no fotogramas: los fotogramas de un rally están correlacionados
y remuestrearlos sueltos daría intervalos falsamente estrechos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

N_BOOTSTRAP = 2000
WARMUP_S = 30.0


def group_sums(
    values: np.ndarray, groups: Sequence, exclude: Sequence = ()
) -> tuple[list, np.ndarray]:
    """Suma por grupo (rally) de un array (N, k) o (N,). Devuelve (ids de grupo, sumas (G, k)).

    Los grupos de `exclude` (p. ej. "fuera": fotogramas fuera de todo rally, segmentos sin
    relación entre sí) no entran: no son una unidad de remuestreo.
    """
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    groups = np.asarray(groups)
    if len(groups) != len(values):
        raise ValueError("groups y values con distinta longitud")
    ids = [g for g in dict.fromkeys(groups.tolist()) if g not in set(exclude)]
    if not ids:
        return [], np.zeros((0, values.shape[1]))
    sums = np.stack([values[groups == g].sum(0) for g in ids])
    return ids, sums


def bootstrap_ci(
    group_values: np.ndarray,
    stat: Callable[[np.ndarray], float],
    n_boot: int = N_BOOTSTRAP,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """IC por percentiles remuestreando grupos con reemplazo.

    `group_values` (G, k): contadores sumados por rally; `stat` recibe la suma (k,) de una muestra.
    Con menos de 2 rallies no hay intervalo (se devuelve None, no un intervalo inventado).
    """
    group_values = np.asarray(group_values, float)
    n = len(group_values)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = group_values[idx].sum(axis=1)  # (n_boot, k)
    vals = np.array([stat(s) for s in samples])
    vals = vals[np.isfinite(vals)]  # remuestreos sin nada medible (p. ej. sin GT) no cuentan
    if vals.size < n_boot // 2:
        return None
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def f1_from_counts(c: np.ndarray) -> float:
    tp, fp, fn = c[0], c[1], c[2]
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")


def recall_from_counts(c: np.ndarray) -> float:
    tp, fn = c[0], c[2]
    return float(tp / (tp + fn)) if (tp + fn) else float("nan")


def latency_summary(
    repetitions: Sequence[Sequence[float]], warmup_s: float = WARMUP_S
) -> dict[str, float]:
    """Latencia por fotograma (ms) de N repeticiones: p50/p95/p99 de cada una y su mediana.

    Supone ejecución SECUENCIAL (un fotograma tras otro): el reloj del calentamiento es la suma
    acumulada de latencias y `fps_inverse_latency` = 1000 / latencia media. Con un pipeline
    concurrente ninguna de las dos es tiempo de pared ni «FPS sostenidos»; eso lo medirá
    `bench run` con marcas de tiempo monotónicas por etapa (T-137).
    Se descartan los fotogramas que empiezan antes de `warmup_s` (calentamiento de la GPU,
    compilación de kernels…). Sin muestras tras el calentamiento → error, no un cero.
    """
    per_rep = []
    for lat in repetitions:
        lat = np.asarray(lat, float)
        if lat.size == 0 or np.any(~np.isfinite(lat)) or np.any(lat < 0):
            raise ValueError("latencias vacías, negativas o no finitas")
        start_s = np.concatenate([[0.0], np.cumsum(lat)[:-1]]) / 1000.0
        kept = lat[start_s >= warmup_s]
        if kept.size == 0:
            raise ValueError(f"ninguna muestra tras {warmup_s} s de calentamiento")
        p50, p95, p99 = np.percentile(kept, [50, 95, 99])
        per_rep.append((p50, p95, p99, 1000.0 / kept.mean(), kept.size))
    arr = np.array(per_rep)
    med = np.median(arr, axis=0)
    return {
        "p50": float(med[0]), "p95": float(med[1]), "p99": float(med[2]),
        "fps_inverse_latency": float(med[3]), "n_samples": int(arr[:, 4].min()),
        "repetitions": len(per_rep),
    }
