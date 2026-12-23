"""Diagnóstico del colapso de validación de `yolo11s@1280` (T-286, criterio (a)). `torch` es perezoso.

`padel bench b03 diagnose` evalúa sobre las ventanas de validación **del partido de entrenamiento** (mismos índices,
misma GT, misma caché y mismo `infer_indices` que `validate`) seis combinaciones: `best` (EMA) y `ckpt` (modelo y EMA),
cada una en FP16 (autocast) y FP32. Por combinación da fotogramas con confianza ≥ 0,1, confianza máxima, valores no
finitos y `val_f1_8px`. Además copia las curvas del `ckpt` y cronometra una pasada de lote 1 (para planificar la
repetición). **No lee ningún fotograma ni etiqueta del test**: del clip de test sólo `n_frames` de su índice.

Sólo lee: no mueve ni escribe nada en la carpeta del modelo. Salida atómica tras cada combinación:
`{out}/diagnose_<trabajo>.json` (esquema `padel-b03-diagnose/v1`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import b03, b03_result, pt100_ball
from padel.detection import ball_train as bt
from padel.detection import st_io
from padel.detection.ball_models import Spec, build_net, get_spec
from padel.detection.ball_predict import (
    Cache,
    best_f1,
    infer_indices,
    load_numpy_state,
    pick_device,
    timed_pass,
    val_split,
)

SCHEMA = "padel-b03-diagnose/v1"
CONTROL_TOL = 0.01  # |Δ| máximo entre el F1 del diagnóstico y el que apuntó el entrenamiento (cuDNN no es determinista)
TEST_PASS_LIMIT = 3000  # fotogramas de la pasada cronometrada (lote 1) sobre el clip de entrenamiento
# (fuente, pesos, prefijo en el fichero, precisión) en el orden de la tabla del diseño
COMBOS = (
    ("best", "ema", "", "fp16"), ("best", "ema", "", "fp32"),
    ("ckpt", "model", "m.", "fp16"), ("ckpt", "model", "m.", "fp32"),
    ("ckpt", "ema", "ema.", "fp16"), ("ckpt", "ema", "ema.", "fp32"),
)


def default_job(fold: str, model: str, seed: int) -> str:
    """Mismo identificador de trabajo que `benchmarks/b03/make_plans.job_id`."""
    short = model.replace("@", "").replace("tracknetv2bg", "tnbg").replace("tracknetv2", "tn")
    return f"{fold.lower()}-{short}-s{seed}"[:32].lower()


def top_running_var(tensors: dict[str, np.ndarray], prefix: str, k: int = 3) -> list[dict[str, Any]]:
    """Los `k` `running_var` más grandes (nombre y valor máximo) de los tensores que empiezan por `prefix`."""
    found = []
    for name, arr in tensors.items():
        if name.startswith(prefix) and name.endswith("running_var"):
            a = np.asarray(arr, dtype=np.float64)
            if a.size and np.isfinite(a).any():
                found.append({"name": name[len(prefix):], "max": float(np.max(a[np.isfinite(a)]))})
    return sorted(found, key=lambda d: -d["max"])[:k]


def _sub(tensors: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    return {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}


def median_epoch_s(curves: list[dict[str, Any]]) -> float | None:
    secs = [float(r["seconds"]) for r in curves if r.get("seconds") is not None]
    return float(np.median(secs)) if secs else None


def _write(path: Path, doc: dict[str, Any]) -> None:
    st_io.write_atomic(path, (json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def run_diagnose(
    spec: Spec, *, data: str | Path, out: str | Path, fold: str, clip: str, gt_path: str | Path,
    gt_check: dict[str, Any], seed: int = 0, test_clip: str, job: str | None = None, device=None,
    workers: int | None = None, deadline: float | None = None, limit: int = TEST_PASS_LIMIT,
) -> tuple[dict[str, Any], int]:
    """Devuelve `(documento, código)`: 0 completo, 1 si el control no pasa (el diagnóstico no mide lo mismo que la
    validación del entrenamiento: se para y se pregunta al TL), 10 si se acaba el tiempo."""
    import os

    import torch

    data, out = Path(data), Path(out)
    device = device or pick_device()
    job = job or default_job(fold, spec.name, seed)
    path = out / f"diagnose_{job}.json"
    mdir = bt.model_dir(data, fold, spec, seed)
    for name in (bt.BEST, bt.CKPT):
        if not (mdir / name).is_file():
            raise ValueError(f"falta {name} en {mdir.name}: no se reentrena para reproducir (pregunta al TL)")
    gt = pt100_ball.load_ball(gt_path)
    cache = Cache.load(data, clip)
    b03_result.require_gt_check(gt_check, video_sha256=cache.index["video_sha256"], gt_sha256=gt.sha256)
    if cache.index.get("gt_sha256") != gt.sha256:
        raise ValueError("la caché se hizo con otra GT (SHA-256 distinto)")
    n = cache.n_frames
    _, val_idx = b03.split_indices(n)
    bt.check_frame_counts(n, gt_check, val_idx, fold=fold, default_val=True)
    blocks = b03.validation_blocks(n)["val"]
    window = bt._dataset_indices(spec, n, cache.cuts)
    val_windows = np.array([t for t in val_idx if window[t]], dtype=np.int64)
    n_test = Cache.load(data, test_clip).n_frames  # sólo el índice de la caché del test
    probe = json.loads((mdir / "probe.json").read_text(encoding="utf-8")) if (mdir / "probe.json").is_file() else {}
    batch = max(2, int(probe.get("batch") or 2))
    workers = workers if workers is not None else max(0, min(8, (os.cpu_count() or 2) - 2))

    best_t, best_meta = st_io.parse((mdir / bt.BEST).read_bytes())
    ck_t, ck_meta = st_io.parse((mdir / bt.CKPT).read_bytes())
    ck_state = json.loads(ck_meta["state"])
    ck_curves = ck_state.get("curves") or []
    sources = {"best": {"tensors": best_t, "epoch": int(best_meta.get("epoch", 0))},
               "ckpt": {"tensors": ck_t, "epoch": int(ck_state["epoch"])}}
    doc: dict[str, Any] = {
        "schema": SCHEMA, "job": job, "model": spec.name, "fold": fold, "seed": seed, "clip": clip, "test_clip": test_clip,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "batch": batch, "workers": workers, "n_val_windows": len(val_windows),
        "status": "partial", "rows": [], "control": None, "verdict": None,
        "running_var": {f"{s}/{w}": top_running_var(sources[s]["tensors"], p)
                        for s, w, p, pr in COMBOS if pr == "fp16"},
        "ckpt_training": {"epoch": sources["ckpt"]["epoch"], "wall_s": ck_state.get("wall_s"), "curves": ck_curves,
                          "epoch_s_median": median_epoch_s(ck_curves), "val_collapse": ck_state.get("val_collapse")},
        "test_pass": None,
    }
    med = doc["ckpt_training"]["epoch_s_median"]
    doc["ckpt_training"]["epochs_in_cap"] = b03.epochs_in_cap(med, fold, spec.name) if med else None
    _write(path, doc)

    def out_of_time() -> bool:
        return deadline is not None and time.monotonic() > deadline

    nets: dict[tuple[str, str], Any] = {}

    def net_for(source: str, weights: str, prefix: str):
        key = (source, weights)
        if key not in nets:
            net = build_net(spec)
            load_numpy_state(net, _sub(sources[source]["tensors"], prefix) if prefix else sources[source]["tensors"])
            nets[key] = net.to(device).eval()
        return nets[key]

    for source, weights, prefix, prec in COMBOS:
        if out_of_time():
            _write(path, doc)
            return doc, 10
        net = net_for(source, weights, prefix)
        health: dict[str, Any] = {}
        t0 = time.monotonic()
        cands = infer_indices(spec, net, cache, val_windows, batch=batch, device=device, workers=workers,
                              amp=(prec == "fp16" and device.type == "cuda"), health=health)
        res = best_f1(val_split(gt, cache, cands, blocks, window))
        h = b03.health_summary(health)
        row = {
            "source": source, "weights": weights, "precision": prec, "epoch": sources[source]["epoch"],
            "frames": h["frames"], "frames_ge_0_1": h["frames_ge_0_1"],
            "frames_with_cand_ge_0_1": int(health.get("frames_with_cand_ge_0_1", 0)), "max_score": h["max_score"],
            "nonfinite_values": h["nonfinite_values"], "nonfinite_frames": h["nonfinite_frames"],
            "nonfinite_raw": health.get("nonfinite_raw"),  # None: el modelo no devuelve las salidas crudas por nivel
            "val_f1_8px": res["f1"], "val_precision": res["precision"], "val_recall": res["recall"],
            "val_threshold": res["threshold"], "seconds": round(time.monotonic() - t0, 1),
        }
        doc["rows"].append(row)
        if (source, weights, prec) == ("best", "ema", "fp16"):
            want = next((r.get("val_f1_8px") for r in ck_curves if int(r["epoch"]) == row["epoch"]), None)
            got = row["val_f1_8px"]
            ok = want is not None and got is not None and abs(float(got) - float(want)) <= CONTROL_TOL
            doc["control"] = {"epoch": row["epoch"], "curve_val_f1_8px": want, "diagnose_val_f1_8px": got,
                              "tolerance": CONTROL_TOL, "ok": bool(ok)}
            if not ok:  # el diagnóstico no mide lo mismo que la validación: se para
                doc["status"] = "control_failed"
                _write(path, doc)
                return doc, 1
        _write(path, doc)
    doc["verdict"] = b03.diagnose_verdict(doc["rows"])

    # cronometraje de la pasada de lote 1 (clip de entrenamiento, misma resolución y caché que el test)
    net = net_for("best", "ema", "")
    tp: dict[str, Any] = {"clip": clip, "n_frames_test_clip": n_test, "test_clip": test_clip, "batch": 1}
    for prec in ("fp16", "fp32"):
        if out_of_time():
            _write(path, doc)
            return doc, 10
        t0 = time.monotonic()
        _, lat = timed_pass(spec, net, cache, window, device=device, amp=(prec == "fp16" and device.type == "cuda"),
                            limit=limit, deadline=deadline)
        ms = float(np.mean(lat)) if lat else None
        tp[prec] = {"frames": len(lat), "ms_mean": ms, "ms_median": float(np.median(lat)) if lat else None,
                    "est_minutes": b03.test_pass_minutes(ms, n_test) if ms is not None else None,
                    "seconds": round(time.monotonic() - t0, 1)}
        doc["test_pass"] = tp
        _write(path, doc)
    doc["status"] = "complete"
    _write(path, doc)
    return doc, 0


def cmd_diagnose(a) -> int:
    spec = get_spec(a.model)
    gt_check = json.loads(Path(a.gt_check).read_text(encoding="utf-8"))
    deadline = None if getattr(a, "max_minutes", None) is None else time.monotonic() + float(a.max_minutes) * 60.0
    doc, code = run_diagnose(spec, data=a.data, out=a.out, fold=a.fold, clip=a.clip, gt_path=a.gt, gt_check=gt_check,
                             seed=a.seed, test_clip=a.test_clip, job=getattr(a, "job", None), workers=a.workers,
                             deadline=deadline)
    for r in doc["rows"]:
        print(f"diagnose {r['source']}/{r['weights']}/{r['precision']} época {r['epoch']}: F1@8 {r['val_f1_8px']} "
              f"ventanas>=0,1 {r['frames_ge_0_1']}/{r['frames']} no finitos {r['nonfinite_values']}")
    if doc["status"] == "control_failed":
        print(f"diagnose: el control falla ({doc['control']}): el diagnóstico no mide lo que la validación; "
              "pregunta al TL con estas cifras")
    elif doc["verdict"]:
        print(f"diagnose: caso {doc['verdict']['case']}: {doc['verdict']['cause']}")
    return code
