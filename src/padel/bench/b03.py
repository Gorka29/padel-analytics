"""B-03 (detector de pelota): la parte de CPU y numpy puro del benchmark (T-140).

Aquí no hay vídeo, torch ni OpenCV: bloques de validación, ventanas, recuentos con y sin pelota, intervalos de
confianza por bloques y elección de umbrales. La GPU (`padel.detection`) sólo guarda candidatos; esto los puntúa.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from padel.bench.ball import ball_counts, prf
from padel.bench.stats import bootstrap_ci, group_sums

# --- textos fijos del informe (C, D2) -----------------------------------------------------------------------------
GT_NOISE_FLOOR_FALLBACK = "≈ 2 px, estimado, no medido"
GT_BIAS_NOTE = (
    "La GT de pelota de PT100 es semiautomática (YOLOv8 con revisión que sólo quitó falsos positivos): faltan pelotas "
    "difíciles, un detector temporal que las encuentra cuenta como falso positivo y el sesgo favorece a los "
    "detectores tipo YOLO."
)
VALIDATION_NOTE = (
    "validación: bloques del partido de entrenamiento (separados por huecos); test: otro partido; "
    "el test no se usa para elegir época, umbral ni constante."
)
# Rótulos de alcance y nota fija de la regla `labeled-range/v1` (T-290)
SCOPE_RANGE = "rango etiquetado"
SCOPE_FULL = "clip entero, sin labeled-range/v1"
DECISION_NOTE = (
    "La regla labeled-range/v1 se fijó después de ver la primera nota de test (WASB 288×512 en todo el clip) y la sube. "
    "Sale sólo de las etiquetas y da lo mismo con cualquier modelo; no toca pesos, época, umbral ni tracker, elegidos "
    "en el partido de entrenamiento, cuyo rango es el clip entero; se aplica a todos los modelos y la nota del clip "
    "entero se sigue publicando. No arregla las pelotas sin etiquetar de los fotogramas vacíos del rango."
)

# --- validación (D2) ----------------------------------------------------------------------------------------------
N_VAL_BLOCKS = 5
VAL_BLOCK = 1350  # 45 s a 30 fps
VAL_GAP = 150
CI_BLOCK = 900  # bloques del bootstrap (ADR-021: PT100 no marca rallies)
PRECISION_STRICT = 0.95
PRECISION_LAX = 0.80


def validation_blocks(
    n: int, n_blocks: int = N_VAL_BLOCKS, block: int = VAL_BLOCK, gap: int = VAL_GAP, start: int = 0
) -> dict[str, list[tuple[int, int]]]:
    """Bloques de validación `[ini, fin)` centrados en `(k + ½)·n/n_blocks` y huecos a cada lado. Determinista.

    Devuelve `val` y `gaps` (fuera de entrenamiento y de validación). Los huecos se recortan a `[0, n)`. Con `start`,
    `n` es la longitud del rango etiquetado y todos los índices salen desplazados en `start`.
    """
    if n <= 0 or n_blocks <= 0 or block <= 0 or gap < 0:
        raise ValueError("n, n_blocks y block deben ser > 0 y gap ≥ 0")
    val: list[tuple[int, int]] = []
    gaps: list[tuple[int, int]] = []
    for k in range(n_blocks):
        centre = (k + 0.5) * n / n_blocks
        a = round(centre - block / 2)
        b = a + block
        if a - gap < 0 or b + gap > n:
            raise ValueError(f"el bloque {k} (+hueco) se sale del clip de {n} fotogramas")
        if val and a - gap < val[-1][1] + gap:
            raise ValueError("bloques de validación (+huecos) solapados")
        val.append((a, b))
        gaps.append((a - gap, a))
        gaps.append((b, b + gap))
    return {k: [(a + start, b + start) for a, b in v] for k, v in (("val", val), ("gaps", gaps))}


def split_indices(n: int, start: int = 0, **kw) -> tuple[np.ndarray, np.ndarray]:
    """(índices de entrenamiento, de validación): todo salvo validación y huecos / los bloques de validación."""
    vb = validation_blocks(n, **kw)
    role = np.zeros(n, dtype=np.int8)  # 0 entrenamiento, 1 validación, 2 hueco
    for a, b in vb["gaps"]:
        role[a:b] = 2
    for a, b in vb["val"]:
        role[a:b] = 1
    return np.flatnonzero(role == 0) + start, np.flatnonzero(role == 1) + start


def train_val_indices(
    labeled: Any, *, window: np.ndarray, usable: np.ndarray, temporal: bool = True
) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """(bloques de validación, índices de entrenamiento, de validación) dentro del rango etiquetado (T-290).

    `window` y `usable` son máscaras de todo el clip. Un índice de entrenamiento tiene ventana completa, es utilizable
    y, si el modelo es `temporal`, `t−1` y `t+1` son utilizables y están **dentro** del rango. Los de validación son los
    de los bloques, sin filtrar (la huella que guarda `train_status.json`).
    """
    a, b = labeled.start, labeled.stop
    blocks = validation_blocks(b - a, start=a)["val"]
    train, val = split_indices(b - a, start=a)

    def ok(t: int) -> bool:
        if not (window[t] and usable[t]):
            return False
        return not temporal or (t - 1 >= a and t + 1 < b and bool(usable[t - 1]) and bool(usable[t + 1]))

    return blocks, np.array([t for t in train if ok(t)], dtype=np.int64), val


def index_fingerprint_verdict(saved: str | None, expected: str, labeled: Any) -> None:
    """Huella de validación guardada frente a la que toca (SC-E6): igual → sigue; distinta → `ValueError`; ausente →
    sigue sólo si el rango etiquetado es el clip entero (entonces es la de siempre)."""
    if saved is None:
        if not labeled.is_full:
            raise ValueError(f"no hay huella de validación y el rango etiquetado [{labeled.start}, {labeled.stop}) no es "
                             f"el clip entero ({labeled.n_frames} fotogramas)")
        return
    if saved != expected:
        raise ValueError(f"los índices de validación de train_status ({saved[:12]}…) no son los de `validation_blocks` "
                         f"sobre el rango etiquetado ({expected[:12]}…)")


def require_full_labels(labeled: Any, clip: str) -> None:
    """`train` y `predict --split val` sólo aceptan un clip cuyo rango etiquetado es el clip entero (T-290)."""
    if not labeled.is_full:
        raise ValueError(f"{clip}: el rango etiquetado ({labeled.rule}) es [{labeled.start}, {labeled.stop}) de "
                         f"{labeled.n_frames} fotogramas: entrenar o validar metería fotogramas sin etiquetar")


def assert_train_clips(split_of: dict[str, str], clips: Sequence[str]) -> None:
    """`train` sólo acepta clips del split `train` del manifiesto; falla antes de leer ningún dato."""
    for c in clips:
        if c not in split_of:
            raise ValueError(f"el clip {c!r} no está en el manifiesto")
        if split_of[c] != "train":
            raise ValueError(f"el clip {c!r} es del split {split_of[c]!r}: el test no se usa para entrenar ni validar")


def windows_ok(n: int, cuts: Sequence[int] = ()) -> np.ndarray:
    """Máscara (n,) de fotogramas con ventana centrada (t−1, t, t+1) completa y sin cruzar un corte.

    `cuts` son los fotogramas `c` que abren un plano nuevo (corte entre `c−1` y `c`). Sin ventana: el primer y el último
    fotograma del clip y los dos contiguos a cada corte (`c−1` y `c`). Esos fotogramas no tienen predicción.
    """
    ok = np.ones(n, dtype=bool)
    if n:
        ok[0] = ok[-1] = False
    for c in cuts:
        for f in (c - 1, c):
            if 0 <= f < n:
                ok[f] = False
    return ok


# --- recuentos con y sin pelota (a) -------------------------------------------------------------------------------
def frame_counts(gt: Sequence, pred: Sequence, image_height: int, tol_px: float, usable: np.ndarray | None = None) -> dict:
    """Vectores por fotograma `tp, fp, fn, has_gt` y máscara de fotogramas evaluados (ambiguos y sin etiqueta fuera)."""
    c = ball_counts(gt, pred, image_height, tol_px)
    has_gt = np.array([g is not None for g in gt])
    use = np.ones(len(gt), dtype=bool) if usable is None else np.asarray(usable, bool)
    if len(use) != len(gt):
        raise ValueError("usable con distinta longitud que la GT")
    return {"tp": c.tp * use, "fp": c.fp * use, "fn": c.fn * use, "has_gt": has_gt & use, "use": use}


def _metrics(tp: float, fp: float, fn: float) -> dict[str, float | None]:
    m = prf(tp, fp, fn)
    return {k: (None if np.isnan(v) else float(v)) for k, v in m.items()}


def split_counts(gt: Sequence, pred: Sequence, image_height: int, tol_px: float, usable: np.ndarray | None = None) -> dict:
    """Recuentos globales, con pelota y sin pelota; suman exactamente los globales.

    En fotogramas sin pelota sólo hay falsos positivos: la precisión es 0 o `null` y el recall `null` por definición;
    lo informativo es `fp_per_1000` (falsos positivos por cada 1000 fotogramas vacíos) y la especificidad.
    """
    f = frame_counts(gt, pred, image_height, tol_px, usable)
    wb, nb = f["has_gt"], f["use"] & ~f["has_gt"]

    def tot(mask) -> dict[str, int]:
        return {"tp": int(f["tp"][mask].sum()), "fp": int(f["fp"][mask].sum()), "fn": int(f["fn"][mask].sum())}

    allm, withm, nom = tot(f["use"]), tot(wb), tot(nb)
    n_empty = int(nb.sum())
    out = {
        "all": {**allm, "frames": int(f["use"].sum()), **_metrics(allm["tp"], allm["fp"], allm["fn"])},
        "with_ball": {**withm, "frames": int(wb.sum()), **_metrics(withm["tp"], withm["fp"], withm["fn"])},
        "no_ball": {
            **nom,
            "frames": n_empty,
            "precision": None if nom["fp"] == 0 else 0.0,
            "recall": None,
            "fp_per_1000": (1000.0 * nom["fp"] / n_empty) if n_empty else None,
            "specificity": (1.0 - nom["fp"] / n_empty) if n_empty else None,
        },
    }
    return out


def block_ci(values: np.ndarray, stat: Callable[[np.ndarray], float], block: int = CI_BLOCK, seed: int = 0):
    """IC95 por bootstrap de bloques de `block` fotogramas contiguos sobre sumas por bloque `(N, k)`.

    `stat` recibe la suma `(k,)` de una muestra. Con menos de 2 bloques → `None` (no hay intervalo inventado).
    """
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    ids, sums = group_sums(values, np.arange(len(values)) // block)
    if len(ids) < 2:
        return None
    return bootstrap_ci(sums, stat, seed=seed)


def row_cis(gt: Sequence, pred: Sequence, image_height: int, tol_px: float, usable: np.ndarray | None = None,
            block: int = CI_BLOCK, seed: int = 0) -> dict[str, Any]:
    """IC95 de `f1`, `recall[con_pelota]` y `fp_per_1000` por bootstrap de bloques de fotogramas."""
    f = frame_counts(gt, pred, image_height, tol_px, usable)
    empty = f["use"] & ~f["has_gt"]
    vals = np.stack([f["tp"], f["fp"], f["fn"], f["fp"] * empty, empty], 1).astype(float)

    def f1(s):
        d = 2 * s[0] + s[1] + s[2]
        return 2 * s[0] / d if d else np.nan

    def rec(s):
        d = s[0] + s[2]
        return s[0] / d if d else np.nan

    def fp1000(s):
        return 1000.0 * s[3] / s[4] if s[4] else np.nan

    return {
        "f1": block_ci(vals, f1, block, seed),
        "recall_with_ball": block_ci(vals, rec, block, seed),
        "fp_per_1000": block_ci(vals, fp1000, block, seed),
    }


# --- «las cajas caen sobre la pelota» (`check-gt`) ----------------------------------------------------------------
GT_HIT_MIN = 0.70  # hit(0) global
GT_MED_MAX_PX = 4.0  # med(0) global
GT_SEG_MIN_N = 20  # un tramo cuenta si tiene al menos tantos fotogramas en la muestra...
GT_SEG_HIT_MIN = 0.40  # ... y entonces su hit(0) debe llegar a esto


def gt_check_verdict(measure: dict[str, Any]) -> dict[str, Any]:
    """Veredicto de `check-gt` sobre las medidas de `ball_data.gt_motion_probe` (umbrales fijados antes de medir).

    Pasa si `hit(0) ≥ 0,70`, `med(0) ≤ 4 px`, `med(0) < med(d)` para todo `d ≠ 0` y, en cada tramo con ≥ 20 fotogramas,
    `hit(0) ≥ 0,40`. Devuelve `passed` y la lista de `failures` con su causa; nunca relaja un umbral.
    """
    g = measure["global"]
    z = g.get("0")
    fails: list[str] = []
    if not z or not z["n"]:
        return {"passed": False, "failures": ["sin muestra para el desfase 0"]}
    if z["hit"] < GT_HIT_MIN:
        fails.append(f"hit(0) = {z['hit']:.3f} < {GT_HIT_MIN}")
    if z["med"] > GT_MED_MAX_PX:
        fails.append(f"med(0) = {z['med']:.2f} px > {GT_MED_MAX_PX}")
    for d, v in g.items():
        if d != "0" and v["n"] and not z["med"] < v["med"]:
            fails.append(f"med(0) = {z['med']:.2f} px no es menor que med({d}) = {v['med']:.2f} px")
    for seg, per in measure["per_segment"].items():
        s0 = per.get("0")
        if s0 and s0["n"] >= GT_SEG_MIN_N and s0["hit"] < GT_SEG_HIT_MIN:
            fails.append(f"tramo {seg}: hit(0) = {s0['hit']:.3f} < {GT_SEG_HIT_MIN} con {s0['n']} fotogramas")
    return {"passed": not fails, "failures": fails}


# --- umbrales (d) -------------------------------------------------------------------------------------------------
def threshold_grid(scores: Sequence[float], decimals: int = 3) -> list[float]:
    """Umbrales candidatos: los `score` distintos de los candidatos (redondeados), de menor a mayor."""
    s = np.asarray(list(scores), float)
    s = s[np.isfinite(s)]
    return sorted({float(v) for v in np.round(s, decimals)})


def choose_thresholds(
    thresholds: Sequence[float], evaluate: Callable[[float], dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """`f1opt`, `strict` y `lax` sobre la validación (diseño T-140, «Umbrales»).

    `evaluate(t)` devuelve `precision`, `recall`, `f1` (`None`/NaN si no medible) del `ball_f1@8px` con el umbral `t`.
    - `f1opt`: el que maximiza `f1` (empate → el más alto).
    - `strict`: el menor con `precision ≥ 0,95` (cinemática).
    - `lax`: el de mayor `recall` con `precision ≥ 0,80` (cobertura; empate → el más alto).
    Si ninguno llega a la precisión pedida: `threshold = None`, `reason` y la mejor precisión obtenida (sin umbral
    inventado).
    """
    ts = sorted(float(t) for t in thresholds)
    if not ts:
        raise ValueError("sin umbrales candidatos")
    rows = []
    for t in ts:
        m = evaluate(t)
        rows.append({"threshold": t, **{k: _num(m.get(k)) for k in ("precision", "recall", "f1")},
                     **{k: v for k, v in m.items() if k not in ("precision", "recall", "f1")}})

    def pick(r):
        return {k: v for k, v in r.items()}

    best = None
    for r in rows:  # ascendente: `>=` deja el más alto en empate
        # Sólo cuentan umbrales con alguna predicción (`precision` None = tp + fp = 0): sin ellas el F1 es 0 en todos y
        # el empate «el más alto» daba un 0,95 sin sentido (T-286).
        if r["precision"] is not None and r["f1"] is not None and (best is None or r["f1"] >= best["f1"]):
            best = r
    no_preds = None
    if best is None and all(r["precision"] is None for r in rows):
        any_row = rows[-1]  # sin predicciones todos los umbrales dan los mismos recuentos
        no_preds = {"threshold": None, "reason": "ninguna predicción con ningún umbral", "best_precision": None,
                    "precision": None, "recall": any_row["recall"], "f1": any_row["f1"]}
    best_precision = max((r["precision"] for r in rows if r["precision"] is not None), default=None)

    def unreachable():
        return {"threshold": None, "reason": "no alcanzable en validación", "best_precision": best_precision}

    strict = next((r for r in rows if r["precision"] is not None and r["precision"] >= PRECISION_STRICT), None)
    lax = None
    for r in rows:
        if r["precision"] is not None and r["precision"] >= PRECISION_LAX and r["recall"] is not None and (
            lax is None or r["recall"] >= lax["recall"]
        ):
            lax = r
    return {
        "f1opt": pick(best) if best else (no_preds or {"threshold": None, "reason": "sin F1 medible",
                                                       "best_precision": best_precision}),
        "strict": pick(strict) if strict else unreachable(),
        "lax": pick(lax) if lax else unreachable(),
    }


def _num(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return None if np.isnan(v) else v


# --- lote de entrenamiento (12h): sonda `probe/v2` --------------------------------------------------------------------
PROBE_RULE = "probe/v2"
EFFECTIVE_BATCH = 16  # ejemplos por paso del optimizador, para todos los modelos
VRAM_MARGIN_MB = 512.0  # holgura sobre la VRAM libre inicial: reservado + margen ≤ libre
TIME_TOLERANCE = 1.10  # el mayor lote que no pasa de 1,10 × el mejor tiempo por ejemplo


def choose_batch(tried: Sequence[dict[str, Any]], free_mb: float | None) -> tuple[int | None, str]:
    """Elige el micro-lote de la sonda `probe/v2` (función pura). Cada entrada de `tried`: `batch`, `oom` (bool),
    `reserved_mb` (pico reservado) y `sec_per_example` (mediana). **Cabe** si no hubo OOM y reservado + 512 MB ≤ VRAM libre
    inicial (`None`: decide sólo el tiempo). De los que caben, el **mayor** cuyo tiempo por ejemplo no pasa de 1,10 × el
    mejor. Devuelve `(lote | None, motivo)`; `None` si no cabe ninguno."""
    fits = []
    for t in tried:
        if t.get("oom") or t.get("sec_per_example") is None:
            continue
        if free_mb is not None and float(t["reserved_mb"]) + VRAM_MARGIN_MB > free_mb:
            continue
        fits.append(t)
    if not fits:
        return None, "ningún lote cabe (OOM o reservado + 512 MB por encima de la VRAM libre)"
    best = min(fits, key=lambda t: float(t["sec_per_example"]))
    limit = TIME_TOLERANCE * float(best["sec_per_example"])
    pick = max((t for t in fits if float(t["sec_per_example"]) <= limit), key=lambda t: int(t["batch"]))
    return int(pick["batch"]), (
        f"lote {int(pick['batch'])}: el mayor que cabe con {float(pick['sec_per_example']):.4f} s/ejemplo, "
        f"≤ {TIME_TOLERANCE:g} × el mejor ({int(best['batch'])}: {float(best['sec_per_example']):.4f} s/ejemplo)")


# --- dónde se entrena cada modelo (RP1) -------------------------------------------------------------------------------
DEFAULT_HOST = "pc3080"
HOSTS = ("pc3080", "runpod")
# Un modelo, un host: `(pliegue, modelo)` → host. Lo que no está aquí se entrena en `pc3080`.
TRAIN_HOST: dict[tuple[str, str], str] = {("FM", "wasb@576x1024"): "runpod"}


def train_host(fold: str, model: str) -> str:
    """Host donde se entrena `(pliegue, modelo)`."""
    return TRAIN_HOST.get((fold, model), DEFAULT_HOST)


def check_train_host(fold: str, model: str, host: str | None, *, platform: str | None = None,
                     environ: Any = None) -> str:
    """Falla (`ValueError`) si `host` no es el de `TRAIN_HOST` para `(fold, model)`, antes de leer datos. `host` ausente =
    `pc3080` (para no cambiar los argv ya hechos). `runpod` exige Linux y `RUNPOD_POD_ID`; `pc3080`, que esa variable
    no exista. Devuelve el host."""
    import os
    import sys

    host = host or DEFAULT_HOST
    platform = sys.platform if platform is None else platform
    env = os.environ if environ is None else environ
    if host not in HOSTS:
        raise ValueError(f"host desconocido {host!r} (permitidos: {', '.join(HOSTS)})")
    want = train_host(fold, model)
    if host != want:
        raise ValueError(f"{model} en el pliegue {fold} se entrena en `{want}` (`--host {want}`), no en `{host}`")
    if host == "runpod":
        if not platform.startswith("linux"):
            raise ValueError("`--host runpod` exige Linux")
        if not env.get("RUNPOD_POD_ID"):
            raise ValueError("`--host runpod` exige `RUNPOD_POD_ID` (sólo existe dentro de un pod)")
    elif env.get("RUNPOD_POD_ID"):
        raise ValueError("`--host pc3080` no puede ejecutarse dentro de un pod (hay `RUNPOD_POD_ID`)")
    return host


# --- tope de reloj por modelo (RP8, sexta enmienda) --------------------------------------------------------------------
WALL_CAP_DEFAULT_H = 12.0
# Un modelo, un tope: `(pliegue, modelo)` → (horas, motivo). Lo que no está aquí tiene `WALL_CAP_DEFAULT_H`.
_WASB576_CAP_REASON = ("ampliado de 12 h por decisión del usuario del 2026-12-22 (PR #228) "
                       "para llegar a las 30 épocas")
WALL_CAP: dict[tuple[str, str], tuple[float, str]] = {("FM", "wasb@576x1024"): (26.0, _WASB576_CAP_REASON)}


def wall_cap_h(fold: str, model: str) -> float:
    """Tope de reloj (horas, sumando tramos) del entrenamiento de `(pliegue, modelo)`."""
    return float(WALL_CAP.get((fold, model), (WALL_CAP_DEFAULT_H, ""))[0])


def wall_cap_exceeded(wall_s: float, fold: str, model: str) -> str | None:
    """Motivo de parada si `wall_s` supera estrictamente el tope de `(pliegue, modelo)`; si no, `None`."""
    h = wall_cap_h(fold, model)
    if wall_s > h * 3600:
        return f"tope de {h:g} h de reloj: se queda el mejor de validación"
    return None


def wall_cap_facts(fold: str, model: str) -> dict[str, Any]:
    """Tope declarado en `train_status.json`: horas, horas por defecto y motivo (`None` con el tope por defecto)."""
    entry = WALL_CAP.get((fold, model))
    return {"wall_cap_h": wall_cap_h(fold, model), "wall_cap_default_h": WALL_CAP_DEFAULT_H,
            "wall_cap_reason": entry[1] if entry else None}


# --- previsión del ensayo en RunPod (RP4)----------------------------------------------------------------------------
FORECAST_CAP_H = WALL_CAP_DEFAULT_H  # tope por defecto; la orden usa el de `wall_cap_h`
FORECAST_EPOCHS = 30  # `ball_train.MAX_EPOCHS`
FORECAST_RATE_EUR_H = 0.85  # tarifa de la plantilla del pod
FORECAST_TOTAL_CAP_EUR = 35.0  # tope total de gasto por debajo de los 40 € aprobados


def forecast(seconds_per_epoch: float | None, *, epochs_done: int = 0, spent_eur: float = 0.0,
             rate_eur_h: float = FORECAST_RATE_EUR_H, cap_h: float = FORECAST_CAP_H, max_epochs: int = FORECAST_EPOCHS,
             go_s: float | None = None, stop_s: float | None = None,
             total_cap_eur: float = FORECAST_TOTAL_CAP_EUR) -> dict[str, Any]:
    """Previsión del entrenamiento de `wasb@576x1024` en RunPod a partir de los segundos `S` de la **última época completa**
    (función pura). `epochs_done`: épocas ya hechas; `spent_eur`: lo ya gastado (el `ledger.csv`).

    Épocas previstas = las que caben en el tope de reloj (`cap_h`, sobre todo el entrenamiento) con un máximo de
    `max_epochs`; `go_s` = cap_h·3600/max_epochs y `stop_s` = 2·go_s por defecto (con 12 h: 1 440 y 2 880; con 26 h: 3 120 y
    6 240); euros restantes = las que faltan × S × tarifa. Veredicto: `seguir` (S ≤ 1 440), `preguntar`
    (go_s < S ≤ stop_s: seguir con el tope o ampliar), `parar` (S > stop_s o ninguna época completa). **En cualquier caso**, si
    lo gastado más lo previsto pasa de 35 € → `parar`. La suma se hace en céntimos enteros: 35,00 no pasa de 35."""
    if seconds_per_epoch is not None and not (float(seconds_per_epoch) > 0.0 and np.isfinite(float(seconds_per_epoch))):
        raise ValueError(f"segundos por época inválidos: {seconds_per_epoch!r}")
    if not (np.isfinite(float(spent_eur)) and float(spent_eur) >= 0.0):
        raise ValueError(f"lo gastado (--spent-eur) debe ser finito y ≥ 0: {spent_eur!r}")
    if not (np.isfinite(float(rate_eur_h)) and float(rate_eur_h) > 0.0):
        raise ValueError(f"la tarifa (--rate) debe ser finita y > 0: {rate_eur_h!r}")
    if int(epochs_done) < 0:
        raise ValueError(f"epochs_done debe ser ≥ 0: {epochs_done!r}")
    if seconds_per_epoch is None:
        return {"verdict": "parar", "reason": "ninguna época completa: no hay con qué prever", "seconds_per_epoch": None,
                "epochs_predicted": None, "epochs_predicted_with_overrun": None, "hours_remaining": None,
                "eur_remaining": None, "eur_total": None, "eur_total_with_overrun": None, "eur_if_max_epochs": None, "epochs_done": epochs_done,
                "spent_eur": spent_eur}
    s = float(seconds_per_epoch)
    cap_s = cap_h * 3600.0
    go_s = cap_s / max_epochs if go_s is None else go_s
    stop_s = 2.0 * go_s if stop_s is None else stop_s
    fit = min(max_epochs, int(np.floor(cap_s / s + 1e-9)))  # épocas completas dentro del tope
    over = min(max_epochs, int(np.ceil(cap_s / s - 1e-9)))  # el tope se mira al empezar cada época: puede pasarse en una
    remaining = max(0, fit - int(epochs_done))
    hours = remaining * s / 3600.0
    cents = round(hours * rate_eur_h * 100.0)
    full_cents = round(max(0, max_epochs - int(epochs_done)) * s / 3600.0 * rate_eur_h * 100.0)
    over_cents = round(max(0, over - int(epochs_done)) * s / 3600.0 * rate_eur_h * 100.0)  # con la época que pasa del tope
    spent_cents = round(float(spent_eur) * 100.0)
    total_cents = spent_cents + cents
    total_over_cents = spent_cents + over_cents
    if total_over_cents > round(total_cap_eur * 100.0):
        verdict, reason = "parar", (f"lo gastado ({spent_eur:.2f} €) más lo previsto ({cents / 100:.2f} €, "
                                    f"{over_cents / 100:.2f} € si el tope de reloj se pasa en una época) = "
                                    f"{total_cents / 100:.2f} € ({total_over_cents / 100:.2f} € con esa época) pasa de "
                                    f"{total_cap_eur:g} €")
    elif s > stop_s:
        verdict, reason = "parar", f"S = {s:g} s > {stop_s:g} s: a ese precio no compensa"
    elif s > go_s:
        verdict, reason = "preguntar", (f"{go_s:g} s < S = {s:g} s ≤ {stop_s:g} s: no caben las {max_epochs} épocas en "
                                        f"{cap_h:g} h; seguir con {cap_h:g} h ({cents / 100:.2f} €) o ampliar "
                                        f"({full_cents / 100:.2f} € para las {max_epochs})")
    else:
        verdict, reason = "seguir", f"S = {s:g} s ≤ {go_s:g} s: caben las {max_epochs} épocas en {cap_h:g} h"
    return {"verdict": verdict, "reason": reason, "seconds_per_epoch": s, "epochs_predicted": fit,
            "epochs_predicted_with_overrun": over, "hours_remaining": round(hours, 4), "eur_remaining": cents / 100.0,
            "eur_total": total_cents / 100.0, "eur_total_with_overrun": total_over_cents / 100.0, "eur_if_max_epochs": full_cents / 100.0, "epochs_done": int(epochs_done),
            "spent_eur": float(spent_eur)}


# --- T-286: salud de la cabeza, diagnóstico del colapso de validación y pasada de test ------------------------------
HEALTH_SCORE = 0.1  # confianza mínima para contar un fotograma como «con algo»


def health_add(health: dict[str, Any], nonfinite: int, max_score: float | None) -> None:
    """Acumula una ventana: `nonfinite` valores no finitos en la salida de la cabeza y su confianza máxima. Un `max_score`
    no finito (o `None`) no cuenta como máximo (`np.nan_to_num` prohibido: no se convierte en 0)."""
    health["frames"] = health.get("frames", 0) + 1
    health["nonfinite_values"] = health.get("nonfinite_values", 0) + int(nonfinite)
    if nonfinite:
        health["nonfinite_frames"] = health.get("nonfinite_frames", 0) + 1
    if max_score is not None and np.isfinite(max_score):
        m = float(max_score)
        health["max_score"] = m if health.get("max_score") is None else max(health["max_score"], m)
        if m >= HEALTH_SCORE:
            health["frames_ge_0_1"] = health.get("frames_ge_0_1", 0) + 1


def health_summary(health: dict[str, Any]) -> dict[str, Any]:
    return {"frames": int(health.get("frames", 0)), "frames_ge_0_1": int(health.get("frames_ge_0_1", 0)),
            "max_score": health.get("max_score"), "nonfinite_values": int(health.get("nonfinite_values", 0)),
            "nonfinite_frames": int(health.get("nonfinite_frames", 0))}


def _empty(row: dict[str, Any] | None, control: float = 0.0) -> bool:
    """«Vacía»: F1 nulo o por debajo de la mitad del F1 de control (con control 0, F1 0)."""
    if row is None or row.get("val_f1_8px") is None:
        return True
    f1 = float(row["val_f1_8px"])
    return f1 == 0.0 or f1 < 0.5 * control


def _find(rows: Sequence[dict[str, Any]], source: str, weights: str, precision: str) -> dict[str, Any] | None:
    return next((r for r in rows if (r.get("source"), r.get("weights"), r.get("precision")) == (source, weights, precision)),
                None)


def diagnose_verdict(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Causa del colapso de validación según la regla fijada en el diseño T-286 (función pura, sólo mira la validación).

    Cada fila lleva `source` (`best`/`ckpt`), `weights` (`ema`/`model`), `precision` (`fp16`/`fp32`), `val_f1_8px`,
    `nonfinite_values`, `frames_ge_0_1` y `frames_with_cand_ge_0_1`. «Vacía» = `val_f1_8px` nulo, 0 o menor que la mitad del
    de la fila de control `best`/EMA/FP16 (enmienda del 2026-12-22 tras G1). Orden: D, A, B, C."""
    e16 = _find(rows, "ckpt", "ema", "fp16")
    e32 = _find(rows, "ckpt", "ema", "fp32")
    m32 = _find(rows, "ckpt", "model", "fp32")
    if e16 is None or e32 is None:
        raise ValueError("faltan las combinaciones ckpt/EMA en FP16 y FP32")
    ctl = _find(rows, "best", "ema", "fp16")
    control = float(ctl["val_f1_8px"]) if ctl is not None and ctl.get("val_f1_8px") is not None else 0.0
    if not _empty(e16, control):
        return {"case": "D", "cause": "El colapso no se reproduce fuera del entrenamiento"}
    if not _empty(e32, control):
        sub = "A-desbordamiento" if (e16.get("nonfinite_values") or 0) > 0 else "A-precision"
        return {"case": sub, "cause": "Evaluación en FP16"}
    cand = e32.get("frames_with_cand_ge_0_1")  # clave ausente o None: sin pruebas, no puede ser B
    if (e32.get("frames_ge_0_1") or 0) > 0 and cand is not None and cand == 0:
        return {"case": "B", "cause": "La cabeza da confianza >= 0,1 pero la decodificación (NMS, cajas) la pierde"}
    if m32 is None:  # sin la fila ckpt/modelo/FP32 no se distingue C-ema de C-modelo
        return {"case": "C", "cause": "Se vacía el ckpt (EMA); sin la fila ckpt/modelo FP32 no se sabe si el modelo plano está sano"}
    if not _empty(m32, control):
        return {"case": "C-ema", "cause": "Se vacían los pesos EMA; el modelo plano está sano"}
    return {"case": "C-modelo", "cause": "El modelo de verdad se vacía (también sin EMA)"}


def test_pass_minutes(ms_mean: float, n_frames: int) -> float:
    """Minutos de una pasada de test con lote 1: `ms_mean × n_frames / 60 000`."""
    return float(ms_mean) * int(n_frames) / 60000.0


def epochs_in_cap(epoch_s_median: float, fold: str, model: str) -> int:
    """Épocas enteras que caben en el tope de reloj de `(pliegue, modelo)`."""
    if not (float(epoch_s_median) > 0.0 and np.isfinite(float(epoch_s_median))):
        raise ValueError(f"segundos por época inválidos: {epoch_s_median!r}")
    return int(np.floor(wall_cap_h(fold, model) * 3600.0 / float(epoch_s_median) + 1e-9))


OVERFIT_F1 = 0.95  # umbral de SC-GPU2 (`f1@4px`); no se baja
# `desfase` (R-a, T-289): con estas ventanas, y todo ello frente al mismo vecino
OFFSET_MIN_WINDOWS, OFFSET_MAX_PX, OFFSET_MAX_RATIO, OFFSET_MIN_CLOSER = 8, 8.0, 0.5, 0.8


def overfit_verdict(row: dict[str, Any]) -> str:
    """Primera causa que explica una fila de SC-GPU2 que no llega (tabla de T-289, en este orden). Sólo lee la fila; no
    cambia `ok`.

    `f1_4px_ideal`: mapa ideal decodificado; `err_t_px`/`err_prev_px`/`err_next_px`: error mediano al centro de `t`, `t−1`
    y `t+1`, sobre `offset_windows` ventanas; `closer_prev`/`closer_next`: fracción de ellas más cerca de cada vecino que de
    `t`; `measures_error`/`diagnose.error`: medidas que fallaron; `f1_4px_bn_train`: con BatchNorm en modo entrenamiento; `diagnose.f1_4px`: tirada de 2 000 pasos; `n_pred` y
    `n_windows`, `f1_8px`."""
    def reaches(v: Any) -> bool:
        return v is not None and v >= OVERFIT_F1

    ideal = row.get("f1_4px_ideal")
    if ideal is not None and ideal < OVERFIT_F1:
        return "referencia"
    now = row.get("err_t_px")
    if now is not None and (row.get("offset_windows") or 0) >= OFFSET_MIN_WINDOWS:
        for side in ("prev", "next"):
            err, closer = row.get(f"err_{side}_px"), row.get(f"closer_{side}")
            if (err is not None and closer is not None and err <= OFFSET_MAX_PX and err <= OFFSET_MAX_RATIO * now
                    and closer >= OFFSET_MIN_CLOSER):
                return "desfase"
    if row.get("measures_error") or (row.get("diagnose") or {}).get("error"):
        return "no medida"
    if reaches(row.get("f1_4px_bn_train")):
        return "batchnorm"
    if reaches((row.get("diagnose") or {}).get("f1_4px")):
        return "convergencia"
    if row.get("n_pred") is not None and row.get("n_pred") == row.get("n_windows") and reaches(row.get("f1_8px")):
        return "localización"
    return "sin explicar"


LATENCY_FRAMES = 5400  # la latencia se mide siempre sobre los primeros 5 400 fotogramas (3 min a 30 fps; 12g)


def trim_latency(repetitions: Sequence[Sequence[float]], n: int, cuts: Sequence[int] = (),
                 temporal: bool = True) -> tuple[list[list[float]], str]:
    """Recorta cada repetición a los fotogramas medidos de los primeros `LATENCY_FRAMES` (los que tienen ventana si el
    modelo es `temporal`): así una latencia de clip completo (semilla 0) y una de 5 400 fotogramas se comparan igual.
    Devuelve las repeticiones y el texto de `latency_scope`."""
    first = min(int(n), LATENCY_FRAMES)
    count = int(windows_ok(n, cuts)[:first].sum()) if temporal else first
    return [list(r[:count]) for r in repetitions], (f"primeros {first} fotogramas, {count} medidos por repetición "
                                                    "antes de descartar el calentamiento")


def pass_fits(elapsed_s: float, frames_done: int, frames_total: int, remaining_s: float,
              margin: float = 1.10) -> tuple[bool, float]:
    """¿Cabe la pasada entera en `remaining_s`? Estimación `elapsed / hechos × total × margen` (función pura)."""
    if frames_done <= 0:
        raise ValueError("sin fotogramas hechos no hay estimación")
    est = float(elapsed_s) / frames_done * frames_total * margin
    return est <= float(remaining_s), est
