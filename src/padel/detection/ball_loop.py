"""Bucle de entrenamiento por lotes con cortes a mitad de época (T-140, 12f). Sin `torch`: todo lo que toca el modelo entra por
funciones inyectadas (`batches`, `step`, `validate`, `save_mid`, `end_epoch`, `clock`), así que el gate lo prueba entero.

Reglas (diseño «Cortes a mitad de época»):

1. Antes de cada lote, si `ahora ≥ plazo − RESERVE_S`, guarda `mid` y sale `partial` (código 10). Nunca se corta dentro de una
   acumulación: un lote es el efectivo.
2. Guarda cada `SAVE_EVERY_S` y al acabar los lotes de la época, antes de validar. Cada guardado deja una línea en el log.
3. La validación no se parte: antes de empezarla se exige que quepa `VAL_MARGIN × su duración` (la última medida o, si no hay,
   lotes de validación × segundos medios por lote de entrenamiento). Si no cabe, `partial` con todos los lotes hechos.
4. El orden de los lotes es el de siempre (`batches(epoch, skip)` salta los `skip` primeros **sin leer sus imágenes**), así que
   un entrenamiento cortado y reanudado es idéntico al seguido.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

RESERVE_S = 60.0  # para guardar y cerrar
SAVE_EVERY_S = 600.0
VAL_MARGIN = 1.25


class SkipFirst:
    """`batch_sampler` que consume el mismo orden que `inner` y descarta sus `skip` primeros lotes (sin leer imágenes: sólo
    son listas de índices). Con `skip = 0` es `inner`."""

    def __init__(self, inner: Iterable[list[int]], skip: int = 0):
        self.inner, self.skip = inner, max(0, int(skip))

    def __iter__(self) -> Iterator[list[int]]:
        return itertools.islice(iter(self.inner), self.skip, None)

    def __len__(self) -> int:
        return max(0, len(self.inner) - self.skip)  # type: ignore[arg-type]


def pick_mid(ckpt_epoch: int | None, mid_state: dict[str, Any] | None, *, batch: int, train_fp: str,
             n_batches: int | None = None) -> dict[str, Any] | None:
    """¿Se usa `mid`? Función pura sobre los metadatos. `ckpt_epoch`: épocas hechas del `ckpt` (`None` si no hay).
    `mid_state`: el estado guardado en `mid` (con su sección `mid`). `mid` vale si es de la misma época que `ckpt` (o, sin
    `ckpt`, de la época 0); de una época anterior se ignora (`None`). Con otro lote o con otra huella de los índices de
    entrenamiento → `ValueError`: no se mezclan."""
    if not mid_state:
        return None
    mid = mid_state.get("mid") or {}
    epoch = int(mid_state.get("epoch", -1))
    want = 0 if ckpt_epoch is None else int(ckpt_epoch)
    if epoch != want:
        return None
    if int(mid.get("batch", -1)) != int(batch):
        raise ValueError(f"mid se guardó con lote {mid.get('batch')} y ahora es {batch}: no se mezclan "
                         "(revisa la carpeta del modelo antes de relanzar)")
    if mid.get("train_fp") != train_fp:
        raise ValueError("mid se guardó con otros índices de entrenamiento (otra huella): no se mezclan")
    b = int(mid.get("batch_in_epoch", -1))
    if b < 0 or (n_batches is not None and b > n_batches):
        raise ValueError(f"mid con batch_in_epoch {b} fuera de rango (la época tiene {n_batches} lotes)")
    return mid_state


def estimate_val_s(last_val_s: float | None, epoch_s: float, batches_done: int, n_val_batches: int) -> float:
    """Duración prevista de la validación: la última medida o, si no hay, lotes de validación × s medios por lote."""
    if last_val_s is not None:
        return float(last_val_s)
    if batches_done <= 0:
        return 0.0
    return n_val_batches * float(epoch_s) / batches_done


CHUNK = 300  # fotogramas por trozo de la pasada de `predict` (12g)


@dataclass
class PassResult:
    status: str  # "partial" | "complete"
    cands: dict[int, Any] = field(default_factory=dict)
    inferred: int = 0  # fotogramas inferidos en este proceso
    seconds: float = 0.0  # tiempo de esos trozos


def run_pass(
    n: int, done: dict[int, Any], *, infer: Callable[[list[int]], dict[int, Any]],
    save: Callable[[dict[int, Any]], None], clock: Callable[[], float] = time.monotonic, deadline: float | None = None,
    chunk: int = CHUNK, save_every_s: float = SAVE_EVERY_S, reserve_s: float = RESERVE_S,
    log: Callable[[str], None] | None = None, stop_after: int | None = None,
) -> PassResult:
    """Una pasada por `n` fotogramas en trozos de `chunk`, saltando lo que ya trae `done` (12g).

    `infer(frames)` devuelve `{fotograma: candidatos}` de los que faltan de un trozo. `save(cands)` escribe todo lo hecho:
    se llama cada `save_every_s`, antes de salir por plazo (`ahora ≥ deadline − reserve_s`, código 10 del llamante) y al
    acabar. `stop_after` (pruebas de corte): sale por el mismo camino que el plazo cuando ya se han inferido en este
    proceso al menos esos fotogramas y queda algo por hacer."""
    res = PassResult("partial", dict(done))
    last_save, unsaved = clock(), False

    def flush() -> None:
        nonlocal last_save, unsaved
        if unsaved:
            save(res.cands)
            (log or _default_log)(f"guardado predict: {len(res.cands)}/{n} fotogramas")
            last_save, unsaved = clock(), False

    for c0 in range(0, n, chunk):
        todo = [f for f in range(c0, min(n, c0 + chunk)) if f not in res.cands]
        if not todo:
            continue
        if (deadline is not None and clock() >= deadline - reserve_s) or (
                stop_after is not None and res.inferred >= stop_after):
            flush()
            return res
        t0 = clock()
        res.cands.update(infer(todo))
        res.seconds += clock() - t0
        res.inferred += len(todo)
        unsaved = True
        if clock() - last_save >= save_every_s:
            flush()
    flush()
    res.status = "complete"
    return res


def fresh_progress() -> dict[str, Any]:
    return {"batch_in_epoch": 0, "losses": [], "epoch_s": 0.0}


@dataclass
class LoopResult:
    status: str  # "partial" | "complete"
    reason: str | None = None
    saves: list[tuple[int, int]] = field(default_factory=list)  # (época, lote) de cada guardado de `mid`
    batches_done: int = 0


def _default_log(msg: str) -> None:
    print(msg, flush=True)


def run_loop(
    state: dict[str, Any], prog: dict[str, Any] | None, *, max_epochs: int, n_batches: int, n_val_batches: int,
    batches: Callable[[int, int], Iterable[Any]], step: Callable[[int, int, Any], float],
    validate: Callable[[int], Any], save_mid: Callable[[dict[str, Any], dict[str, Any]], None],
    end_epoch: Callable[[dict[str, Any], dict[str, Any], Any, float], str | None],
    clock: Callable[[], float] = time.monotonic, deadline: float | None = None,
    wall_exceeded: Callable[[], str | None] | None = None, save_every_s: float = SAVE_EVERY_S,
    reserve_s: float = RESERVE_S, stop_after_epoch: int | None = None, stop_at: tuple[int, int] | None = None,
    log: Callable[[str], None] = _default_log,
) -> LoopResult:
    """Sigue desde `state["epoch"]` (épocas hechas) y `prog` (lotes ya hechos de esa época; `None` = ninguno).

    - `batches(e, skip)`: iterable de lotes de la época `e` sin los `skip` primeros.
    - `step(e, i, item)`: aplica el lote `i` de la época `e` y devuelve su pérdida.
    - `validate(e)`: valida y devuelve sus métricas (lo mide el bucle con `clock`).
    - `save_mid(state, prog)`: escribe `mid` (modelo y todo lo demás; `prog` lleva `batch_in_epoch`, `losses`, `epoch_s`).
    - `end_epoch(state, prog, val, val_s)`: cierra la época (curvas, mejor, `ckpt`, `state["epoch"] += 1`) y devuelve un
      motivo de parada (parada temprana) o `None`.
    - `wall_exceeded()`: motivo (texto) si se pasó el tope de reloj; se mira al empezar cada época.
    - `stop_at=(e, i)`: corta antes del lote `i` de la época `e` (pruebas); `stop_after_epoch`: corta tras esa época.
    """
    res = LoopResult("partial")
    last_save = clock()
    unsaved = 0

    def save(e: int, p: dict[str, Any]) -> None:
        nonlocal last_save, unsaved
        save_mid(state, p)
        i = int(p["batch_in_epoch"])
        res.saves.append((e, i))
        per = (p["epoch_s"] / i) if i else 0.0
        log(f"guardado mid: época {e + 1} lote {i}/{n_batches} ({per:.2f} s/lote)")
        last_save, unsaved = clock(), 0

    col = state.get("val_collapse")
    if col:  # reanudado tras un colapso: no se sigue entrenando
        res.status, res.reason = "complete", str(col.get("reason", "colapso de validación"))
        return res

    while state["epoch"] < max_epochs:
        if wall_exceeded is not None:
            why = wall_exceeded()
            if why:
                res.status, res.reason = "complete", why
                return res
        e = int(state["epoch"])
        p = prog if prog is not None else fresh_progress()
        prog = None
        i = int(p["batch_in_epoch"])
        it = iter(batches(e, i))
        t_mark = clock()
        while i < n_batches:
            if (deadline is not None and clock() >= deadline - reserve_s) or stop_at == (e, i):
                if unsaved:
                    save(e, p)
                return res  # partial
            item = next(it)
            loss = step(e, i, item)
            i += 1
            now = clock()
            p["losses"].append(float(loss))
            p["batch_in_epoch"] = i
            p["epoch_s"] += now - t_mark
            t_mark = now
            res.batches_done += 1
            unsaved += 1
            if now - last_save >= save_every_s:
                save(e, p)
                t_mark = clock()
        if unsaved:
            save(e, p)  # al acabar los lotes, antes de validar
        curves = state.get("curves") or []
        est = estimate_val_s(curves[-1].get("val_seconds") if curves else None, p["epoch_s"], i, n_val_batches)
        if deadline is not None and clock() + VAL_MARGIN * est + reserve_s > deadline:
            return res  # partial: la validación no cabe; la tanda siguiente empieza validando
        t_val = clock()
        val = validate(e)
        val_s = clock() - t_val
        why = end_epoch(state, p, val, val_s)
        if why:
            res.status, res.reason = "complete", why
            return res
        if stop_after_epoch is not None and state["epoch"] >= stop_after_epoch and state["epoch"] < max_epochs:
            return res
    res.status = "complete"
    return res


# --- cierre de época puro (T-286): el colapso de validación se señala y para el entrenamiento -------------------------
EXIT_PARTIAL, EXIT_COLLAPSE = 10, 3


@dataclass
class EpochClose:
    improved: bool
    stop_reason: str | None


def _pos(v: Any) -> bool:
    return v is not None and v > 0


def close_epoch(state: dict[str, Any], row: dict[str, Any], *, patience: int) -> EpochClose:
    """Añade `row` a `curves`, pone `epoch` y decide, en este orden: colapso de validación (F1@8 0 o `None` tras alguna
    época con F1@8 > 0: se señala en `state["val_collapse"]`, no suma a `bad` y para), mejora o época sin mejora.
    Un F1 0 antes de cualquier F1 > 0 no se señala. Sin torch: lo prueba el gate."""
    curves = state.setdefault("curves", [])
    prior = [r for r in curves if _pos(r.get("val_f1_8px"))]
    curves.append(row)
    state["epoch"] = int(row["epoch"])
    f1 = row.get("val_f1_8px")
    if prior and not _pos(f1):
        ok = prior[-1]
        kind = "sin_predicciones" if row.get("val_threshold") is None else "f1_cero"
        what = "0 predicciones con cualquier umbral" if kind == "sin_predicciones" else "F1@8 0 con predicciones"
        reason = (f"colapso de validación en la época {row['epoch']}: {what} tras F1@8 {ok['val_f1_8px']:.3f} en la "
                  f"época {ok['epoch']}; se queda la mejor (época {state.get('best_epoch')})")
        state["val_collapse"] = {"epoch": int(row["epoch"]), "last_ok_epoch": int(ok["epoch"]),
                                 "last_ok_f1": float(ok["val_f1_8px"]), "kind": kind,
                                 "nonfinite_values": row.get("val_nonfinite_values"), "reason": reason}
        return EpochClose(False, reason)
    if (-1.0 if f1 is None else f1) > state.get("best_f1", -1.0):
        state.update(best_f1=f1, best_epoch=int(row["epoch"]), bad=0)
        return EpochClose(True, None)
    state["bad"] = state.get("bad", 0) + 1
    if state["bad"] >= patience:
        return EpochClose(False, f"parada temprana: {patience} épocas sin mejorar la validación")
    return EpochClose(False, None)


_HEALTH_KEYS = ("val_frames_ge_0_1", "val_max_score", "val_nonfinite_values")


def epoch_log_payload(row: dict[str, Any], state: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    """Métricas y etiquetas de MLflow del cierre de una época (función pura). Con colapso: `val_collapse = 1` y las
    etiquetas `val_collapse_epoch` y `stop_reason`."""
    metrics = {k: row.get(k) for k in ("train_loss", "val_f1_8px", "val_precision", "val_recall", *_HEALTH_KEYS)
               if k in row}
    metrics["vram_peak_mb"] = state.get("vram_peak_mb")
    tags: dict[str, str] = {}
    col = state.get("val_collapse")
    if col and int(col["epoch"]) == int(row["epoch"]):
        metrics["val_collapse"] = 1
        tags = {"val_collapse_epoch": str(col["epoch"]), "stop_reason": str(col["reason"])}
    return metrics, tags


def train_exit_code(doc: dict[str, Any]) -> int:
    """10 si `partial`, 3 si el entrenamiento acabó con colapso de validación, 0 si no."""
    if doc.get("status") == "partial":
        return EXIT_PARTIAL
    return EXIT_COLLAPSE if doc.get("val_collapse") else 0


def uses_ema(kind: str) -> bool:
    """¿Se evalúa, elige y exporta con una media móvil (EMA) de los pesos? Ninguno de los tipos la usa.

    YOLO la tenía en la receta de ADR-039, pero con ella `yolo11s@1280` en FM se vació en las épocas 10 a 12 mientras los
    pesos del modelo seguían en 0,875 (T-286, `benchmarks/b03/diagnose_fm-yolo11s1280-s0.json`). Para revertir: que
    devuelva `True` para `"yolo"`."""
    return False
