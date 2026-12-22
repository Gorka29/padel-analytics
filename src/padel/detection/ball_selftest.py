"""`padel bench b03 selftest`: los escenarios SC-GPU1–4 de T-140 sin `pytest` (el runner de `pc3080` sólo ejecuta `padel
bench|detect …` y el extra instalado no incluye `pytest`). Escribe `{out}/selftest.json` con los números medidos.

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
from pathlib import Path
from typing import Any

import numpy as np

from padel.detection import ball_loop, st_io
from padel.detection.ball_models import Spec, build_net, n_params

SRC = (1920, 1080)
CACHE = (1280, 720)
K = SRC[0] / CACHE[0]  # 1,5: de la caché a los píxeles originales


# --- clip sintético -------------------------------------------------------------------------------------------------
def make_clip(root: Path, clip: str = "Syn_1", n: int = 480, seed: int = 0, jpeg: bool = True) -> dict[str, Any]:
    """Escribe en `root/b03/cache/<clip>/` un clip de `n` fotogramas 1280×720 (pelota blanca de 10 px de diámetro en
    píxeles originales, con rebotes, sobre un fondo con ruido y una mancha oscura móvil) y devuelve `{gt, index, points}`.
    Un 20 % de los fotogramas sin pelota. El fondo mediano es el fondo estático."""
    import cv2

    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(70, 150, (45, 80), dtype=np.uint8), CACHE, interpolation=cv2.INTER_CUBIC)
    d = root / "b03" / "cache" / clip
    (d / "frames").mkdir(parents=True, exist_ok=True)
    pts: dict[int, tuple[float, float]] = {}
    yy, xx = np.mgrid[0:CACHE[1], 0:CACHE[0]]
    for i in range(n):
        seg, ph = divmod(i, 30)
        r2 = np.random.default_rng([seed, seg])
        x0, x1 = r2.uniform(150, 1100), r2.uniform(150, 1100)
        y0 = r2.uniform(200, 560)
        x = x0 + (x1 - x0) * ph / 29.0
        y = y0 - 140.0 * (1.0 - (2.0 * ph / 29.0 - 1.0) ** 2) + 40.0 * np.sin(seg)
        has = (seg % 5) != 4
        img = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
        bx = 300.0 + 12.0 * i % 600.0  # mancha oscura móvil (distractor)
        img[np.hypot(xx - bx, yy - 450.0) < 38] *= 0.45
        if has:
            disc = np.clip(1.0 - (np.hypot(xx - x, yy - y) - 3.5), 0.0, 1.0)[..., None]
            img = img * (1.0 - disc) + 245.0 * disc
            pts[i] = (x * K, y * K)  # el píxel de centro (j, i) está en (j, i): el disco está centrado en (x, y)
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
         "yolo": Spec("yolo11s@160", "yolo", 192, 320)}
VAL_KW = {"n_blocks": 2, "block": 60, "gap": 20}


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
    for key, spec in SMALL.items():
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


def _f1_at(spec: Spec, net, cache, gt, idx, device, tol_px: float = 4.0) -> tuple[float, float]:
    """(F1@tol_px, mayor `score` visto) sobre las ventanas `idx` con selección cruda y umbral 0,3 (heatmaps) o 0,25 (YOLO)."""
    from padel.bench import b03
    from padel.detection import ball_predict as bp

    cands = bp.infer_indices(spec, net, cache, idx, batch=8, device=device, workers=0, amp=False)
    lst, _ = gt.to_list(cache.n_frames)
    thr = 0.25 if spec.kind == "yolo" else 0.3
    pred = []
    for t in idx:
        ok = [c for c in cands[int(t)] if c[2] >= thr]
        pred.append(None if not ok else max(ok, key=lambda c: c[2])[:2])
    f1 = float(b03.split_counts([lst[int(t)] for t in idx], pred, cache.src_size[1], tol_px)["all"]["f1"] or 0.0)
    err = [float(np.hypot(p[0] - lst[int(t)][0], p[1] - lst[int(t)][1])) for t, p in zip(idx, pred, strict=True)
           if p is not None and lst[int(t)] is not None]
    _f1_at.last_error = {"n_pred": len(err), "median_px": float(np.median(err)) if err else None,
                         "p90_px": float(np.percentile(err, 90)) if err else None}
    return f1, max((c[2] for t in idx for c in cands[int(t)]), default=0.0)


def sc_gpu2(device, tmp: Path, steps: int = 500, kinds=("wasb", "tracknetv2", "yolo"),
            real: bool | None = None) -> dict[str, Any]:
    """Sobreajuste de cada modelo a 64 ventanas del clip sintético: `f1@4px` ≥ 0,95 en ≤ 500 pasos.

    En GPU con las resoluciones reales de la tabla (288×512, 1280); en CPU con tamaños pequeños (la pelota mide menos
    de 1 px a 96×160: sólo comprueba que el bucle corre, no el umbral)."""
    import torch

    from padel.detection import ball_predict as bp
    from padel.detection import ball_train as bt
    from padel.detection.ball_models import SPECS

    real = (device.type == "cuda") if real is None else real
    table = {"wasb": SPECS["wasb@288x512"], "tracknetv2": SPECS["tracknetv2@288x512"], "yolo": SPECS["yolo11s@1280"]}

    clip = make_clip(tmp, "Ov_1", n=96, seed=3)
    cache = bp.Cache.load(tmp, "Ov_1")
    gt = clip["gt_obj"]
    idx = np.arange(1, 65)
    rows, ok_all = [], True
    for kind in kinds:
        spec = table[kind] if real else SMALL[kind]
        torch.manual_seed(0)
        net = build_net(spec).to(device).train()
        ema = None
        if ball_loop.uses_ema(kind):
            from ultralytics.utils.torch_utils import ModelEMA

            ema = ModelEMA(net)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
        amp = device.type == "cuda"  # como en el entrenamiento real (AMP FP16)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        ds = bt.TrainSet(str(cache.dir), cache.index, idx, spec, gt.points, gt.sizes, augment=False)
        dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, num_workers=0,
                                         collate_fn=bt.collate_yolo if kind == "yolo" else None,
                                         generator=torch.Generator().manual_seed(0))
        step, f1, hist = 0, 0.0, []
        t0 = time.monotonic()
        stop = False
        while not stop:
            for item in dl:
                if kind == "yolo":
                    y = {k: v.to(device) for k, v in item.items()}
                    x = y["img"]
                else:
                    x, y = item[0].to(device), item[1].to(device)
                for g in opt.param_groups:  # calentamiento de 20 pasos y coseno hasta 0 (sólo para sobreajustar)
                    g["lr"] = 2e-3 * min(1.0, (step + 1) / 20) * 0.5 * (1.0 + np.cos(np.pi * step / steps))
                loss = bt._step(spec, net, opt, scaler, x, y, amp, ema)
                net.train()
                step += 1
                if step % 50 == 0 or step >= steps:
                    f1, top = _f1_at(spec, ema.ema if ema else net, cache, gt, idx, device)
                    net.train()
                    hist.append((step, round(f1, 3), round(loss, 4), round(top, 3), dict(_f1_at.last_error)))
                    if f1 >= 0.95 or step >= steps:
                        stop = True
                        break
        good = f1 >= 0.95 and step <= steps
        ok_all &= good
        rows.append({"model": spec.name, "steps": step, "f1_4px": f1, "history": hist, "ok": good,
                     "seconds": round(time.monotonic() - t0, 1)})
    return {"ok": bool(ok_all), "rows": rows}


def _sc_gpu4_one(device, tmp: Path, kind: str) -> dict[str, Any]:
    """Entrenamiento cortado tras la época 2 **y a mitad de la 3** (con `mid.safetensors` real) y reanudado hasta la 4 frente
    a 4 épocas seguidas (modo determinista): pesos finales iguales a 1e-6; ningún `.pt` descargado ni leído; pesos `st_io`
    y su ficha existen."""
    import torch

    from padel.detection import ball_train as bt

    spec = SMALL[kind]
    clip = make_clip(tmp, "Rs_1", n=240, seed=5)
    kw = {"gt_path": clip["gt"], "gt_check": clip["check"], "manifest_path": clip["manifest"], "clip": "Rs_1",
          "val_kw": VAL_KW, "max_epochs": 4, "patience": 99, "device": device, "workers": 0, "batch": 4, "effective_batch": 4,
          "use_mlflow": importlib.util.find_spec("mlflow") is not None, "deterministic": True}
    runs = {}
    for name in ("seguido", "cortado"):
        d, out = tmp / kind / name, tmp / kind / f"out_{name}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp / "b03" / "cache", d / "b03" / "cache")
        if name == "seguido":
            bt.run_train(spec, data=d, out=out, fold="FM", **kw)
        else:
            first = bt.run_train(spec, data=d, out=out, fold="FM", stop_after_epoch=2, **kw)
            assert first["status"] == "partial" and first["epochs_done"] == 2, first["status"]
            # 12f: segundo corte a mitad de la época 3 (tras 3 lotes), con `mid` real; la reanudación sigue de ahí
            second = bt.run_train(spec, data=d, out=out, fold="FM", resume=True, stop_at=(2, 3), **kw)
            mid = bt.read_state(bt.model_dir(d, "FM", spec, 0) / bt.MID)
            assert second["status"] == "partial" and second["epochs_done"] == 2, second["status"]
            assert mid is not None and mid["epoch"] == 2 and mid["mid"]["batch_in_epoch"] == 3, mid
            bt.run_train(spec, data=d, out=out, fold="FM", resume=True, **kw)
        runs[name] = bt.model_dir(d, "FM", spec, 0)
    ta, _ = st_io.parse((runs["seguido"] / bt.WEIGHTS).read_bytes())
    tb, _ = st_io.parse((runs["cortado"] / bt.WEIGHTS).read_bytes())
    diff = max(float(np.abs(ta[k].astype(np.float64) - tb[k].astype(np.float64)).max()) for k in ta if ta[k].dtype.kind == "f")
    pts = [p for p in (tmp / kind).rglob("*.pt")]
    card = (runs["cortado"] / (bt.WEIGHTS + ".card.json")).is_file()
    run_id = json.loads((tmp / kind / "out_cortado" / "train_status.json").read_text())["mlflow_run_id"]
    ml_ok = (run_id is not None) == bool(kw["use_mlflow"])  # con MLflow, el tramo reanudado continúa el mismo run
    good = diff <= 1e-6 and not pts and card and set(ta) == set(tb) and ml_ok
    del torch
    return {"ok": bool(good), "max_abs_diff": diff, "pt_files": [p.name for p in pts], "card": card,
            "model": spec.name, "mlflow": bool(kw["use_mlflow"]), "mlflow_run_id": run_id}


def sc_gpu4(device, tmp: Path, kinds: tuple[str, ...] = ("wasb",)) -> dict[str, Any]:
    """SC-GPU4 de cada modelo de `kinds` (la orden `selftest` pasa los tres). `max_abs_diff` y `pt_files` de la raíz
    resumen todas las filas."""
    rows = [_sc_gpu4_one(device, tmp, k) for k in kinds]
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "max_abs_diff": max(r["max_abs_diff"] for r in rows),
            "pt_files": sorted({f for r in rows for f in r["pt_files"]}), "model": [r["model"] for r in rows]}


def cmd_selftest(a) -> int:
    from padel.bench.b03_cli import OUTPUT_ENV, resolve_out

    out = resolve_out(a.out)
    if out is None:
        raise ValueError(f"falta --out y no hay {OUTPUT_ENV}")  # la CLI lo convierte en código 2, sin ejecutar nada
    return run(out, a.data, a.device, a.only, tuple(a.kind) if a.kind else ("wasb", "tracknetv2", "yolo"))


def run(out: str | Path, data: str | Path | None = None, device: str | None = None, only: list[str] | None = None,
        kinds: tuple[str, ...] = ("wasb", "tracknetv2", "yolo")) -> int:
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from padel.detection.ball_predict import pick_device

    dev = pick_device(device)
    base = Path(data) / "b03" if data else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="selftest-", dir=base))
    res: dict[str, Any] = {"device": str(dev)}
    try:
        warnings.simplefilter("ignore")
        for name, fn in (("SC-GPU1", lambda: sc_gpu1(dev)), ("SC-GPU3", lambda: sc_gpu3(dev, tmp)),
                         ("SC-GPU2", lambda: sc_gpu2(dev, tmp, kinds=kinds)), ("SC-GPU4", lambda: sc_gpu4(dev, tmp, kinds=kinds))):
            if only and name not in only:
                continue
            try:
                res[name] = fn()
            except Exception as e:  # noqa: BLE001  (el fallo se mide y se escribe: nada se oculta)
                res[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            print(f"selftest {name}: {'OK' if res[name]['ok'] else 'FALLA'}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    (outp / "selftest.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if all(v["ok"] for k, v in res.items() if k.startswith("SC-")) else 1

