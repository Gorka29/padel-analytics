"""`padel bench b03 selftest`: los escenarios SC-GPU1–4 de T-140 sin `pytest` (el runner de `pc3080` sólo ejecuta `padel
bench|detect …` y el extra instalado no incluye `pytest`). Escribe `{out}/selftest.json` con los números medidos, fila a
fila en SC-GPU2 y SC-GPU4 (T-289): un corte sólo pierde la fila en curso.

Los tests `@pytest.mark.gpu` (`tests/test_ball_models_gpu.py`) llaman a las mismas funciones. Los datos son sintéticos
(un clip de pelota que rebota sobre un fondo con ruido) y se escriben en una carpeta temporal que se borra al terminar.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from padel.detection import ball_heatmap, ball_loop, st_io
from padel.detection.ball_models import SPECS, Spec, build_net, n_params

SRC = (1920, 1080)
CACHE = (1280, 720)
K = SRC[0] / CACHE[0]  # 1,5: de la caché a los píxeles originales
KINDS = ("wasb", "tracknetv2", "yolo")


# --- clip sintético -------------------------------------------------------------------------------------------------
def _trajectory(i: int, seed: int) -> tuple[float, float, bool]:
    """Centro (píxeles de la caché) de la pelota en el fotograma `i` y si la hay: tramos de 30 fotogramas, 1 de cada 5 sin."""
    seg, ph = divmod(i, 30)
    r2 = np.random.default_rng([seed, seg])
    x0, x1 = r2.uniform(150, 1100), r2.uniform(150, 1100)
    y0 = r2.uniform(200, 560)
    x = x0 + (x1 - x0) * ph / 29.0
    y = y0 - 140.0 * (1.0 - (2.0 * ph / 29.0 - 1.0) ** 2) + 40.0 * np.sin(seg)
    return x, y, (seg % 5) != 4


def _scene(i: int, seed: int, path: str) -> tuple[tuple[float, float], bool, tuple[float, float]]:
    """`(pelota, visible, mancha)` del fotograma `i`, en píxeles de la caché: la única fuente del dibujo, de la verdad y de
    las ventanas. `v1` (T-140): tramos de 30 fotogramas y una mancha que vuelve atrás cada 50. `v2` (T-292, sólo SC-GPU2):
    arcos de 32 fotogramas encadenados sin saltos, pelota siempre visible."""
    if path == "v1":
        x, y, has = _trajectory(i, seed)
        return (x, y), has, (300.0 + 12.0 * i % 600.0, 450.0)
    if path == "v2":
        p = (i % 32) / 32.0
        return (200.0 + 9.0 * i, 380.0 - 640.0 * p * (1.0 - p)), True, (300.0 + 6.0 * i, 450.0)
    raise ValueError(f"path desconocido: {path!r} (v1 o v2)")


def scene_points(n: int, seed: int, path: str = "v1") -> tuple[dict, dict]:
    """`(pelota, mancha)` por fotograma en píxeles originales; en la pelota faltan los fotogramas sin ella."""
    ball, blob = {}, {}
    for i in range(n):
        (x, y), has, (mx, my) = _scene(i, seed, path)
        if has:
            ball[i] = (x * K, y * K)
        blob[i] = (mx * K, my * K)
    return ball, blob


def clip_points(n: int, seed: int, path: str = "v1") -> dict[int, tuple[float, float]]:
    """Verdad del clip de `make_clip` en píxeles originales (sólo numpy). El píxel de centro `(j, i)` está en `(j, i)`: el
    disco se dibuja centrado en `(x, y)`."""
    return scene_points(n, seed, path)[0]


def mixed_windows(ball: dict, blob: dict | None, idx, max_step: float = 60.0) -> list[int]:
    """Ventanas `t` de `idx` que mezclan tramos: la pelota o la mancha dan un paso de más de `max_step` px originales entre
    `t−1`→`t` o `t`→`t+1`, o falta la pelota en alguno de los tres fotogramas. `blob=None`: sólo la pelota."""
    bad = []
    for t in (int(v) for v in idx):
        for series in (ball, blob):
            if series is None:
                continue
            pts = [series.get(t + d) for d in (-1, 0, 1)]
            if any(p is None for p in pts) or np.hypot(*np.diff(np.array(pts), axis=0).T).max() > max_step:
                bad.append(t)
                break
    return bad


def overfit_windows(path: str = "v2") -> np.ndarray:
    """Ventanas que cuenta SC-GPU2 con el clip `path`; `ValueError` si alguna mezcla dos tramos."""
    bad = mixed_windows(*scene_points(OVERFIT_N, OVERFIT_SEED, path), OVERFIT_WINDOWS)
    if bad:
        raise ValueError(f"el clip {path} mezcla dos tramos en las ventanas {', '.join(map(str, bad))}")
    return np.array(OVERFIT_WINDOWS)


def make_clip(root: Path, clip: str = "Syn_1", n: int = 480, seed: int = 0, jpeg: bool = True,
              path: str = "v1") -> dict[str, Any]:
    """Escribe en `root/b03/cache/<clip>/` un clip de `n` fotogramas 1280×720 (pelota blanca de 10 px de diámetro en
    píxeles originales, con rebotes, sobre un fondo con ruido y una mancha oscura móvil; trayectorias de `_scene`) y
    devuelve `{gt, index, points}`. Con `v1`, un 20 % de los fotogramas sin pelota. El fondo mediano es el fondo
    estático."""
    import cv2

    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(70, 150, (45, 80), dtype=np.uint8), CACHE, interpolation=cv2.INTER_CUBIC)
    d = root / "b03" / "cache" / clip
    (d / "frames").mkdir(parents=True, exist_ok=True)
    pts = clip_points(n, seed, path)
    yy, xx = np.mgrid[0:CACHE[1], 0:CACHE[0]]
    for i in range(n):
        (x, y), has, (bx, by) = _scene(i, seed, path)
        img = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
        img[np.hypot(xx - bx, yy - by) < 38] *= 0.45  # mancha oscura móvil (distractor)
        if has:
            disc = np.clip(1.0 - (np.hypot(xx - x, yy - y) - 3.5), 0.0, 1.0)[..., None]
            img = img * (1.0 - disc) + 245.0 * disc
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        p = d / "frames" / f"{i:06d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95]) if jpeg else cv2.imwrite(str(p.with_suffix(".png")), img)
    bg = np.repeat(base[..., None], 3, axis=2).astype(np.uint8)
    cv2.imwrite(str(d / "bg.png"), bg)
    images = [{"id": i + 7, "file_name": f"{clip}_{i:06d}.jpg", "width": SRC[0], "height": SRC[1]} for i in range(n)]
    anns = [{"id": k + 1, "image_id": f + 7, "category_id": 1, "bbox": [p[0] - 5.0, p[1] - 5.0, 10.0, 10.0]}
            for k, (f, p) in enumerate(sorted(pts.items()))]
    gt_path = root / f"{clip}_ball.json"
    gt_path.write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "Ball"}]}))
    from padel.bench import pt100_ball

    gt = pt100_ball.load_ball(gt_path)
    index = {"schema": "padel-b03-cache/v1", "clip": clip, "n_frames": n, "src_size": list(SRC), "cache_size": list(CACHE),
             "cuts": [], "bg": "bg.png", "video_sha256": "ab" * 32, "gt_sha256": gt.sha256}
    (d / "index.json").write_text(json.dumps(index), encoding="utf-8")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"schema": "padel-bench-manifest/v1", "set": "SYN-FM", "version": "v1",
                                    "split_unit": "match", "phash": None,
                                    "clips": [{"id": clip, "unit": "Syn", "split": "train", "video": None,
                                               "frames": [0, n - 1], "labels": []}]}))
    check = {"passed": True, "video_sha256": index["video_sha256"], "gt_sha256": gt.sha256, "n_frames_gt": n}
    return {"gt": gt_path, "index": index, "gt_obj": gt, "manifest": manifest, "check": check}


SMALL = {"wasb": Spec("wasb@96x160", "wasb", 96, 160), "tracknetv2": Spec("tracknetv2@96x160", "tracknetv2", 96, 160),
         "yolo": Spec("yolo11s@160", "yolo", 192, 320),
         "tracknetv2bg": Spec("tracknetv2bg@96x160", "tracknetv2", 96, 160, bg=True)}
GPU4_KINDS = ("wasb", "tracknetv2", "yolo", "tracknetv2bg")
VAL_KW = {"n_blocks": 2, "block": 60, "gap": 20}
DIAGNOSE_STEPS = 2000  # tirada de `--diagnose`, que no cuenta
OVERFIT_N, OVERFIT_SEED = 96, 3  # clip de SC-GPU2
OVERFIT_WINDOWS = tuple(range(1, 65))
TEST_VERSIONS = {"SC-GPU2": "SC-GPU2/v2", "SC-GPU4": "SC-GPU4/v2"}  # va en la sección y en cada fila medida
GPU4_TOL = 1e-6  # no se afloja (T-292 (f))
GPU4_EPOCHS = 4  # las dos tiradas tienen que llegar a la última
# estado de la parada temprana y de la mejor época: igual en los dos `ckpt` (los segundos no se comparan)
GPU4_STOP_KEYS = ("bad", "best_epoch", "best_f1", "val_collapse", "ema_updates")


# --- medidas de una fila de SC-GPU2 (no tocan el entrenamiento) ----------------------------------------------------
def _f1(points: dict, idx, pred: list, tol_px: float) -> float:
    """F1@tol_px de `pred` (una por ventana de `idx`, o `None`) contra los centros `points` en píxeles originales."""
    from padel.bench import b03

    return float(b03.split_counts([points.get(int(t)) for t in idx], pred, SRC[1], tol_px)["all"]["f1"] or 0.0)


def ideal_f1(spec: Spec, points: dict, idx, tol_px: float = 4.0) -> float:
    """F1 del mapa ideal (la diana gaussiana de la verdad) decodificado: lo más que la prueba puede dar. Sólo mapas de calor."""
    from padel.detection import ball_predict as bp

    box = bp.original_box(spec, SRC)
    pred = []
    for t in idx:
        p = points.get(int(t))
        found = [] if p is None else ball_heatmap.decode(
            ball_heatmap.gaussian_target((spec.height, spec.width), box.to_input(np.array([p]))[0], spec.sigma), box)
        pred.append(found[0][:2] if found else None)
    return _f1(points, idx, pred, tol_px)


def offset_errors(pred: list, points: dict, idx) -> dict[str, Any]:
    """Error de cada predicción al centro de `t−1`, `t` y `t+1`. `windows` lleva una fila `[t, u, v, e−1, e0, e+1]` por
    ventana (`None` donde no hay predicción o verdad). Las medianas y las fracciones `closer_*` (ventanas más cerca de ese
    vecino que de `t`) salen de las `offset_windows` que tienen los tres errores (R-a, T-289)."""
    windows, full = [], []
    for t, p in zip(idx, pred, strict=True):
        errs: list[float | None] = []
        for d in (-1, 0, 1):
            q = points.get(int(t) + d)
            errs.append(None if p is None or q is None else round(float(np.hypot(p[0] - q[0], p[1] - q[1])), 4))
        u, v = (None, None) if p is None else (round(float(p[0]), 4), round(float(p[1]), 4))
        windows.append([int(t), u, v, *errs])
        if all(e is not None for e in errs):
            full.append(errs)
    e = np.array(full, dtype=np.float64).reshape(-1, 3)
    out: dict[str, Any] = {"offset_windows": len(full), "windows": windows}
    for i, name in enumerate(("prev", "t", "next")):
        out[f"err_{name}_px"] = float(np.median(e[:, i])) if len(full) else None
    for i, name in ((0, "prev"), (2, "next")):
        out[f"closer_{name}"] = float(np.mean(e[:, i] < e[:, 1])) if len(full) else None
    return out


def error_summary(windows: list) -> dict[str, Any]:
    """`n_pred`, mediana y percentil 90 del error a `t` de las ventanas de `offset_errors` (`None` sin predicciones)."""
    err = [w[4] for w in windows if w[4] is not None]
    return {"n_pred": sum(w[1] is not None for w in windows),
            "median_px": float(np.median(err)) if err else None,
            "p90_px": float(np.percentile(err, 90)) if err else None}


def _predict(spec: Spec, net, cache, idx, device, batch: int, bn_train: bool = False) -> tuple[list, float]:
    """(predicción por ventana de `idx`, mayor `score` visto) con selección cruda y umbral 0,3 (heatmaps) o 0,25 (YOLO)."""
    from padel.detection import ball_predict as bp

    cands = bp.infer_indices(spec, net, cache, idx, batch=batch, device=device, workers=0, amp=False, bn_train=bn_train)
    thr = 0.25 if spec.kind == "yolo" else 0.3
    pred = []
    for t in idx:
        ok = [c for c in cands[int(t)] if c[2] >= thr]
        pred.append(None if not ok else max(ok, key=lambda c: c[2])[:2])
    return pred, max((c[2] for t in idx for c in cands[int(t)]), default=0.0)


# --- escenarios -----------------------------------------------------------------------------------------------------
def sc_gpu1(device) -> dict[str, Any]:
    """Forward de cada modelo de heatmap con 9 y 12 canales a las dos resoluciones: forma `(B, 3, H, W)`; WASB ±10 % de 1,5 M."""
    import torch

    from padel.detection.ball_models import WASB_PARAMS_REF, build_model

    rows, ok = [], True
    for kind in ("wasb", "tracknetv2"):
        for ch in (9, 12):
            net = build_model(kind, ch).to(device).eval()
            for h, w in ((288, 512), (576, 1024)):
                with torch.no_grad():
                    y = net(torch.zeros(1, ch, h, w, device=device))
                good = tuple(y.shape) == (1, 3, h, w)
                ok &= good
                rows.append({"model": kind, "channels": ch, "input": [h, w], "shape": list(y.shape), "ok": good,
                             "params": n_params(net)})
            if kind == "wasb":
                near = abs(n_params(net) - WASB_PARAMS_REF) <= 0.10 * WASB_PARAMS_REF
                ok &= near
                rows[-1]["params_within_10pct_of_1.5M"] = near
            del net
    return {"ok": bool(ok), "rows": rows}


def sc_gpu3(device, tmp: Path) -> dict[str, Any]:
    """Exportación `st_io` → `load_weights` → forward frente al modelo en memoria (FP32): diferencia máxima ≤ 1e-6."""
    import torch

    from padel.detection import ball_predict as bp

    rows, ok = [], True
    for key in GPU4_KINDS:  # también el modelo con fondo (12 canales)
        spec = SMALL[key]
        torch.manual_seed(1)
        net = build_net(spec).to(device).eval()
        path = tmp / f"w_{key}.safetensors"
        st_io.export_weights(path, bp.state_to_numpy(net), name=spec.name, training_commit="selftest")
        net2 = build_net(spec).to(device).eval()
        bp.load_weights_into(net2, path)
        x = torch.rand(2, spec.in_channels, spec.height, spec.width, device=device)
        with torch.no_grad():
            a, b = net(x), net2(x)
            a = a[0] if isinstance(a, (list, tuple)) else a
            b = b[0] if isinstance(b, (list, tuple)) else b
        diff = float((a - b).abs().max())
        card = json.loads(path.with_name(path.name + ".card.json").read_text())
        good = diff <= 1e-6 and card["usage"] == "research_only"
        ok &= good
        rows.append({"model": spec.name, "max_abs_diff": diff, "usage": card["usage"], "ok": good})
    return {"ok": bool(ok), "rows": rows}


def _overfit_row(device, tmp: Path, name: str, steps: int, diagnose: bool, real: bool,
                 make_ema: Callable) -> dict[str, Any]:
    """Fila de SC-GPU2 del candidato `name`: la tirada que cuenta (≤ `steps` pasos), sus medidas y, con `diagnose`, una
    segunda de 2 000 pasos que no cuenta."""
    import torch

    from padel.bench import b03, pt100_ball
    from padel.detection import ball_predict as bp
    from padel.detection import ball_train as bt

    spec = SPECS[name] if real else SMALL["tracknetv2bg" if SPECS[name].bg else SPECS[name].kind]
    idx = overfit_windows("v2")  # antes de gastar nada: falla si el clip mezcla tramos
    if not (tmp / "b03" / "cache" / "Ov_2" / "index.json").is_file():  # otra carpeta que v1: nunca lee su caché
        make_clip(tmp, "Ov_2", n=OVERFIT_N, seed=OVERFIT_SEED, path="v2")
    cache = bp.Cache.load(tmp, "Ov_2")
    gt = pt100_ball.load_ball(tmp / "Ov_2_ball.json")
    lst, _ = gt.to_list(cache.n_frames)
    points = {i: p for i, p in enumerate(lst) if p is not None}
    batch = 8
    micro = 2 if spec.kind != "yolo" and spec.height >= 576 else batch  # a 576×1024 el lote 8 no cabe de una vez en 10 GB

    def fit(n_steps: int):
        torch.manual_seed(0)
        net = build_net(spec).to(device).train()
        ema = make_ema(spec.kind, net)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
        amp = device.type == "cuda"  # como en el entrenamiento real (AMP FP16)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        ds = bt.TrainSet(str(cache.dir), cache.index, idx, spec, gt.points, gt.sizes, augment=False)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0,
                                         collate_fn=bt.collate_yolo if spec.kind == "yolo" else None,
                                         generator=torch.Generator().manual_seed(0))
        step, f1, hist = 0, 0.0, []
        t0 = time.monotonic()
        while True:
            for item in dl:
                if spec.kind == "yolo":
                    y = {k: v.to(device) for k, v in item.items()}
                    x = y["img"]
                else:
                    x, y = item[0].to(device), item[1].to(device)
                for g in opt.param_groups:  # calentamiento de 20 pasos y coseno hasta 0 (sólo para sobreajustar)
                    g["lr"] = 2e-3 * min(1.0, (step + 1) / 20) * 0.5 * (1.0 + np.cos(np.pi * step / n_steps))
                lr = opt.param_groups[0]["lr"]
                loss = bt._step(spec, net, opt, scaler, x, y, amp, ema, micro=micro)
                net.train()
                step += 1
                if step % 50 == 0 or step >= n_steps:
                    model = ema.ema if ema else net
                    pred, top = _predict(spec, model, cache, idx, device, micro)
                    f1 = _f1(points, idx, pred, 4.0)
                    net.train()
                    summary = error_summary(offset_errors(pred, points, idx)["windows"])
                    hist.append((step, round(f1, 3), round(loss, 4), round(top, 3), summary, lr))
                    if f1 >= b03.OVERFIT_F1 or step >= n_steps:
                        out = {"steps": step, "f1_4px": f1, "history": hist, "seconds": round(time.monotonic() - t0, 1)}
                        return out, model, pred

    run1, model, pred = fit(steps)
    row = {"model": name, "spec": spec.name, "test_version": TEST_VERSIONS["SC-GPU2"], "batch": batch,
           "micro_batch": micro, **run1,
           "ok": run1["f1_4px"] >= b03.OVERFIT_F1 and run1["steps"] <= steps}
    try:  # las medidas explican un suspenso: si una falla, la nota de la tirada no se pierde
        row.update(offset_errors(pred, points, idx))  # primero: un `desfase` medido manda sobre un fallo posterior
        row.update(f1_8px=_f1(points, idx, pred, 8.0), f1_15px=_f1(points, idx, pred, 15.0),
                   n_pred=sum(p is not None for p in pred), n_windows=len(idx))
        row["f1_4px_ideal"] = None if spec.kind == "yolo" else ideal_f1(spec, points, idx)
        # la última: en modo entrenamiento BatchNorm cambia sus estadísticos acumulados
        row["f1_4px_bn_train"] = _f1(points, idx, _predict(spec, model, cache, idx, device, micro, bn_train=True)[0], 4.0)
    except Exception as e:  # noqa: BLE001
        row["measures_error"] = f"{type(e).__name__}: {e}"[:300]
    if diagnose:
        try:
            run2, _model, pred2 = fit(DIAGNOSE_STEPS)
            row["diagnose"] = {**run2, "windows": offset_errors(pred2, points, idx)["windows"], "counts": False}
        except Exception as e:  # noqa: BLE001
            row["diagnose"] = {"error": f"{type(e).__name__}: {e}"[:300], "counts": False}
    if not row["ok"]:
        row["cause"] = b03.overfit_verdict(row)
    return row


def _rows(names, one: Callable[[str], dict], on_row: Callable | None) -> list[dict[str, Any]]:
    """Una fila por nombre; la que lanza una excepción queda con su error y `ok` falso. `on_row` recibe las hechas."""
    rows: list[dict[str, Any]] = []
    for name in names:
        try:
            rows.append(one(name))
        except Exception as e:  # noqa: BLE001  (el fallo se mide y se escribe: nada se oculta)
            rows.append({"model": name, "ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
        if on_row:
            on_row(rows)
    return rows


def sc_gpu2(device, tmp: Path, steps: int = 500, models: list[str] | None = None, real: bool | None = None,
            diagnose: bool = False, on_row: Callable | None = None) -> dict[str, Any]:
    """Sobreajuste de cada candidato a 64 ventanas del clip sintético: `f1@4px` ≥ 0,95 en ≤ 500 pasos.

    En GPU con las resoluciones reales de `SPECS`; en CPU con tamaños pequeños (la pelota mide menos de 1 px a 96×160:
    sólo comprueba que el bucle corre, no el umbral)."""
    real = (device.type == "cuda") if real is None else real

    def make_ema(kind: str, net):
        if not ball_loop.uses_ema(kind):
            return None
        from ultralytics.utils.torch_utils import ModelEMA

        return ModelEMA(net)

    rows = _rows(models or list(SPECS),
                 lambda name: _overfit_row(device, tmp, name, steps, diagnose, real, make_ema), on_row)
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "test_version": TEST_VERSIONS["SC-GPU2"]}


# --- SC-GPU4: comparar el estado final --------------------------------------------------------------------------------
def _compare_tensors(a: dict[str, np.ndarray], b: dict[str, np.ndarray], *, dtypes: bool = True) -> dict[str, Any]:
    """Mismas claves, formas (y tipos, con `dtypes`), enteros iguales, coma flotante ≤ `GPU4_TOL` y ningún valor no
    finito en ninguno de los dos. `max_abs_diff`: máximo en coma flotante de lo comparable; `None` si hay un no finito.
    `n_tensors`: tensores presentes en los dos; sin ninguno no pasa (no hay nada comparado)."""
    mismatch = sorted(set(a) ^ set(b))
    common = sorted(set(a) & set(b))
    worst, finite = 0.0, all(bool(np.isfinite(v).all()) for t in (a, b) for v in t.values() if v.dtype.kind == "f")
    for k in common:
        x, y = a[k], b[k]
        if x.shape != y.shape or (dtypes and x.dtype != y.dtype):
            mismatch.append(k)
        elif x.dtype.kind != "f":
            if not np.array_equal(x, y):
                mismatch.append(k)
        elif finite and x.size:
            worst = max(worst, float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))
    return {"ok": bool(common) and finite and not mismatch and worst <= GPU4_TOL,
            "max_abs_diff": worst if finite else None, "mismatch": mismatch[:10], "n_tensors": len(common)}


def compare_checkpoints(a: bytes, b: bytes, *, need_scaler: bool, epochs: int | None = None) -> dict[str, Any]:
    """Estado final de dos `ckpt.safetensors` (sus bytes; `st_io`, sin torch): modelo (`m.*` y `ema.*`: parámetros y
    BatchNorm), optimizador (`opt.*` y `param_groups`), escalador, época, paso y `GPU4_STOP_KEYS`. Sin ningún `m.*` o
    `opt.*` en común no pasa. Con `epochs`, los dos tienen que haber llegado a esa época. Con `need_scaler` (CUDA) un
    escalador nulo es fallo. `rng.torch` se apunta (`rng_equal`) y no decide: todo el azar del entrenamiento es función
    de semilla, época y fotograma."""
    (ta, ma), (tb, mb) = st_io.parse(a), st_io.parse(b)
    sa, sb = json.loads(ma["state"]), json.loads(mb["state"])

    def part(t: dict, prefixes: tuple[str, ...]) -> dict:
        return {k: v for k, v in t.items() if k.startswith(prefixes)}

    model = _compare_tensors(part(ta, ("m.", "ema.")), part(tb, ("m.", "ema.")))
    model["ok"] = model["ok"] and bool(part(ta, ("m.",)))  # unos `ema.*` sueltos no son el modelo
    opt = _compare_tensors(part(ta, ("opt.",)), part(tb, ("opt.",)), dtypes=False)
    opt["param_groups_equal"] = sa.get("param_groups") == sb.get("param_groups")
    opt["ok"] = opt["ok"] and opt["param_groups_equal"]
    present = [s.get("scaler") is not None for s in (sa, sb)]
    scaler = {"ok": sa.get("scaler") == sb.get("scaler") and (all(present) or not need_scaler), "present": present}
    progress = {k: [sa.get(k), sb.get(k)] for k in ("epoch", "step", *GPU4_STOP_KEYS)}
    progress["ok"] = (all(x is not None and x == y for x, y in (progress["epoch"], progress["step"]))
                      and (epochs is None or sa.get("epoch") == epochs)
                      and all((k in sa) == (k in sb) and sa.get(k) == sb.get(k) for k in GPU4_STOP_KEYS))
    finite = all(bool(np.isfinite(v).all()) for t in (ta, tb) for v in t.values() if v.dtype.kind == "f")
    parts = {"model": model, "optimizer": opt, "scaler": scaler, "progress": progress}
    return {"ok": finite and all(p["ok"] for p in parts.values()), **parts, "finite": finite,
            "rng_equal": bool(np.array_equal(ta.get("rng.torch"), tb.get("rng.torch")))}


def _compare_runs(da: Path, db: Path, *, need_scaler: bool, epochs: int) -> dict[str, Any]:
    """`compare_checkpoints` de las carpetas de modelo de dos tiradas más sus pesos exportados, con la misma regla."""
    from padel.detection import ball_train as bt

    res = compare_checkpoints((da / bt.CKPT).read_bytes(), (db / bt.CKPT).read_bytes(), need_scaler=need_scaler,
                              epochs=epochs)
    res["weights"] = _compare_tensors(*(st_io.parse((d / bt.WEIGHTS).read_bytes())[0] for d in (da, db)))
    res["ok"] = res["ok"] and res["weights"]["ok"]
    return res


def _max_diff(values) -> float | None:
    values = list(values)
    return None if not values or None in values else max(values)


def _sc_gpu4_one(device, tmp: Path, kind: str) -> dict[str, Any]:
    """Entrenamiento cortado tras la época 2 **y a mitad de la 3** (con `mid.safetensors` real) y reanudado hasta la 4 frente
    a 4 épocas seguidas (modo determinista): el estado final del `ckpt` (modelo, optimizador, escalador, avance, parada
    temprana y mejor época) y los pesos exportados, iguales a 1e-6; las dos reanudaciones cargan de verdad `ckpt` y luego
    `mid` (`resumed_from`: empezar de cero llega, por determinista, al mismo final); ningún `.pt` descargado ni leído;
    pesos `st_io` y su ficha existen. Con CUDA, otras dos tiradas seguidas comparadas entre sí (`repeat`) dicen cuánto
    varía la GPU sin cortes; no deciden `ok`."""
    from padel.detection import ball_train as bt

    spec = SMALL[kind]
    clip = make_clip(tmp, "Rs_1", n=240, seed=5)
    batch = 2 if spec.bg else 4  # con fondo se acumula (2 de 4), como su semilla 1 (8 de 16)
    kw = {"gt_path": clip["gt"], "gt_check": clip["check"], "manifest_path": clip["manifest"], "clip": "Rs_1",
          "val_kw": VAL_KW, "max_epochs": GPU4_EPOCHS, "patience": 99, "device": device, "workers": 0, "batch": batch,
          "effective_batch": 4,
          "use_mlflow": importlib.util.find_spec("mlflow") is not None, "deterministic": True}
    runs, chosen = {}, {}
    need_scaler = device.type == "cuda"
    for name in ("seguido", "cortado", *(("repeat_b", "repeat_c") if need_scaler else ())):
        d, out = tmp / kind / name, tmp / kind / f"out_{name}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp / "b03" / "cache", d / "b03" / "cache")
        if name != "cortado":
            bt.run_train(spec, data=d, out=out, fold="FM", **kw)
        else:
            first = bt.run_train(spec, data=d, out=out, fold="FM", stop_after_epoch=2, **kw)
            assert first["status"] == "partial" and first["epochs_done"] == 2, first["status"]
            # 12f: segundo corte a mitad de la época 3 (tras 3 lotes), con `mid` real; la reanudación sigue de ahí
            second = bt.run_train(spec, data=d, out=out, fold="FM", resume=True, stop_at=(2, 3), **kw)
            mid = bt.read_state(bt.model_dir(d, "FM", spec, 0) / bt.MID)
            assert second["status"] == "partial" and second["epochs_done"] == 2, second["status"]
            assert mid is not None and mid["epoch"] == 2 and mid["mid"]["batch_in_epoch"] == 3, mid
            third = bt.run_train(spec, data=d, out=out, fold="FM", resume=True, **kw)
            resumed_from = [second.get("resumed_from"), third.get("resumed_from")]
        runs[name] = bt.model_dir(d, "FM", spec, 0)
        status = json.loads((out / "train_status.json").read_text(encoding="utf-8"))
        chosen[name] = status["epoch_chosen"]
    compare = _compare_runs(runs["seguido"], runs["cortado"], need_scaler=need_scaler, epochs=GPU4_EPOCHS)
    repeat = (_compare_runs(runs["repeat_b"], runs["repeat_c"], need_scaler=True, epochs=GPU4_EPOCHS)
              if need_scaler else None)
    diffs = {f"{c}_max_abs_diff": compare[c]["max_abs_diff"] for c in ("weights", "model", "optimizer")}
    pts = [p for p in (tmp / kind).rglob("*.pt")]
    card = (runs["cortado"] / (bt.WEIGHTS + ".card.json")).is_file()
    run_id = json.loads((tmp / kind / "out_cortado" / "train_status.json").read_text())["mlflow_run_id"]
    ml_ok = (run_id is not None) == bool(kw["use_mlflow"])  # con MLflow, el tramo reanudado continúa el mismo run
    good = compare["ok"] and resumed_from == [bt.CKPT, bt.MID] and not pts and card and ml_ok
    return {"resumed_from": resumed_from,
            "ok": bool(good), "test_version": TEST_VERSIONS["SC-GPU4"], "max_abs_diff": _max_diff(diffs.values()),
            **diffs, "compare": compare, "repeat": repeat, "epoch_chosen": chosen, "pt_files": [p.name for p in pts],
            "card": card, "model": spec.name, "batch": batch, "effective_batch": kw["effective_batch"],
            "mlflow": bool(kw["use_mlflow"]), "mlflow_run_id": run_id}


def sc_gpu4(device, tmp: Path, kinds: tuple[str, ...] = ("wasb",), on_row: Callable | None = None) -> dict[str, Any]:
    """SC-GPU4 de cada modelo de `kinds` (la orden `selftest` pasa los de `GPU4_KINDS`). `max_abs_diff` y `pt_files` de
    la raíz resumen las filas que terminaron."""
    rows = _rows(kinds, lambda k: _sc_gpu4_one(device, tmp, k), on_row)
    return _sc_gpu4_summary(rows, len(kinds))


def _sc_gpu4_summary(rows: list[dict[str, Any]], total: int) -> dict[str, Any]:
    done = [r for r in rows if "max_abs_diff" in r]
    # B–C de los `total` modelos pedidos: falso si alguno varía; `None` si no se midió en todos (a medias, sin CUDA o
    # fila con error)
    repeats = [(r.get("repeat") or {}).get("ok") for r in rows]
    repeat_ok = False if False in repeats else (True if repeats and len(rows) == total and None not in repeats else None)
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "test_version": TEST_VERSIONS["SC-GPU4"],
            "repeat_ok": repeat_ok,
            "max_abs_diff": _max_diff(r["max_abs_diff"] for r in done),
            "pt_files": sorted({f for r in done for f in r["pt_files"]}), "model": [r["model"] for r in rows]}


def cmd_selftest(a) -> int:
    from padel.bench.b03_cli import OUTPUT_ENV, resolve_out

    out = resolve_out(a.out)
    if out is None:
        raise ValueError(f"falta --out y no hay {OUTPUT_ENV}")  # la CLI lo convierte en código 2, sin ejecutar nada
    return run(out, a.data, a.device, a.only, tuple(a.kind) if a.kind else KINDS, models=a.model, diagnose=a.diagnose)


def _environment(device) -> dict[str, Any]:
    """Commit, GPU y versión de torch con los que se midió (se citan con el JSON)."""
    from padel.detection import ball_train as bt

    env: dict[str, Any] = {"device": str(device), "commit": bt.git_commit(), "gpu": None, "torch": None}
    if importlib.util.find_spec("torch") is not None:
        import torch

        env["torch"] = torch.__version__
        if device.type == "cuda":
            env["gpu"] = torch.cuda.get_device_name(0)
    return env


def run(out: str | Path, data: str | Path | None = None, device: str | None = None, only: list[str] | None = None,
        kinds: tuple[str, ...] = KINDS, models: list[str] | None = None, diagnose: bool = False) -> int:
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from padel.detection.ball_predict import pick_device

    dev = pick_device(device)
    base = Path(data) / "b03" if data else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="selftest-", dir=base))
    res = _environment(dev)
    models = models or [n for n, s in SPECS.items() if s.kind in kinds]
    gpu4 = tuple(k for k in GPU4_KINDS if (SMALL[k].kind in kinds))

    def write() -> None:
        st_io.write_atomic(Path(out) / "selftest.json", (json.dumps(res, indent=1, sort_keys=True) + "\n").encode("utf-8"))

    def version(name: str) -> dict[str, str]:
        return {"test_version": TEST_VERSIONS[name]} if name in TEST_VERSIONS else {}

    def partial(name: str, summary: Callable) -> Callable:
        def on_row(rows: list) -> None:
            res[name] = {**summary(rows), **version(name), "ok": False, "complete": False}  # a medias nunca cuenta como bien
            write()
        return on_row

    scenarios = (
        ("SC-GPU1", lambda: sc_gpu1(dev)),
        ("SC-GPU3", lambda: sc_gpu3(dev, tmp)),
        ("SC-GPU2", lambda: sc_gpu2(dev, tmp, models=models, diagnose=diagnose,
                                    on_row=partial("SC-GPU2", lambda rows: {"rows": rows}))),
        ("SC-GPU4", lambda: sc_gpu4(dev, tmp, kinds=gpu4,
                                    on_row=partial("SC-GPU4", lambda rows: _sc_gpu4_summary(rows, len(gpu4))))),
    )
    try:
        warnings.simplefilter("ignore")
        for name, fn in scenarios:
            if only and name not in only:
                continue
            try:
                res[name] = {**fn(), "complete": True}
            except Exception as e:  # noqa: BLE001  (el fallo se mide y se escribe: nada se oculta)
                res[name] = {**version(name), "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            write()
            repeat = f" (repeat_ok={json.dumps(res[name]['repeat_ok'])})" if "repeat_ok" in res[name] else ""
            print(f"selftest {name}: {'OK' if res[name]['ok'] else 'FALLA'}{repeat}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write()
    return 0 if all(v["ok"] for k, v in res.items() if k.startswith("SC-")) else 1
