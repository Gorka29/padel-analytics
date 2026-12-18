"""Caché, `probe` y entrenamiento por tramos de B-03 (T-140, ADR-036). `torch`, OpenCV, Ultralytics y MLflow son perezosos.

- `cache`: una pasada secuencial con OpenCV por clip → JPEG q95 a 1 280 px de ancho, cortes de plano y fondo mediano.
- `probe`: el mayor lote de {16, 8, 4, 2} que cabe (un paso de entrenamiento hasta el primer OOM).
- `train`: bucle propio (heatmaps y YOLO con `DetectionModel`), AMP, AdamW con coseno, validación por bloques del partido
  de entrenamiento, checkpoint de reanudación por época en `st_io` (sin pickle) y parada por tiempo con código 10.

Toda la aleatoriedad es función de `(semilla, época, fotograma)`: la reanudación no depende de estados de RNG de los
*workers*. El test nunca se mira para elegir nada.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import b03, b03_result, pt100_ball
from padel.bench import manifest as manm
from padel.detection import ball_data, ball_heatmap, st_io
from padel.detection.ball_models import Spec, build_net, get_spec, wbce
from padel.detection.ball_predict import (
    CACHE_H,
    CACHE_W,
    SRC_SIZE,
    Cache,
    best_f1,
    infer_indices,
    input_box,
    load_numpy_state,
    original_box,
    pick_device,
    prep_frame,
    state_to_numpy,
    val_split,
    window_array,
)

EXIT_PARTIAL = 10
JPEG_QUALITY = 95
BG_EVERY = 300  # un fotograma cada 10 s a 30 fps
BYTES_PER_FRAME = 230_000  # estimación para comprobar el espacio libre
BATCHES = (16, 8, 4, 2)
VRAM_FIT = 0.95  # un lote «cabe» si su pico es ≤ 95 % de la VRAM física
MAX_EPOCHS = 30
PATIENCE = 5
MAX_WALL_H = 12.0
LR = {"wasb": 1e-3, "tracknetv2": 1e-3, "yolo": 1e-3}
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 300
CLIP_NORM = 10.0
CKPT, BEST, WEIGHTS = "ckpt.safetensors", "best.safetensors", "weights.safetensors"


def _write_json(path: Path, doc: Any) -> None:
    st_io.write_atomic(path, (json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def model_dir(data: str | Path, fold: str, spec: Spec, seed: int) -> Path:
    """Carpeta persistente (checkpoint, pesos, sonda) de un modelo: `{data}/b03/<pliegue>/<modelo>/s<semilla>/`."""
    return Path(data) / "b03" / fold / spec.dirname / f"s{seed}"


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --- caché ---------------------------------------------------------------------------------------------------------
def cache_clip(
    video: str | Path, clip: str, data: str | Path, *, video_sha256: str, gt_sha256: str,
    deadline: float | None = None, expect: tuple[int, int] = SRC_SIZE, bg_every: int = BG_EVERY,
) -> dict[str, Any]:
    """Decodifica `video` una vez, escribe los JPEG, mide cortes de plano y el fondo mediano. Reanudable por clip:
    el índice se escribe al final; sin índice el clip se rehace (los JPEG ya escritos no se reescriben)."""
    import cv2

    d = Path(data) / "b03" / "cache" / clip
    idx_path = d / "index.json"
    if idx_path.is_file():
        old = json.loads(idx_path.read_text(encoding="utf-8"))
        if old.get("video_sha256") == video_sha256 and old.get("gt_sha256") == gt_sha256:
            return {"status": "already", "index": old}
    (d / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"no se puede abrir el vídeo {Path(video).name}")
    est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    need = est * BYTES_PER_FRAME
    free = shutil.disk_usage(d).free
    already = sum(1 for _ in (d / "frames").glob("*.jpg"))
    if free + already * BYTES_PER_FRAME < need:
        cap.release()
        raise ValueError(f"espacio libre insuficiente para la caché: {free >> 30} GiB < {need >> 30} GiB necesarios")
    small, samples = [], []
    i = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if (fr.shape[1], fr.shape[0]) != tuple(expect):
                raise ValueError(f"fotograma {i} de {fr.shape[1]}×{fr.shape[0]} ≠ {expect[0]}×{expect[1]}")
            small.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA))
            p = d / "frames" / f"{i:06d}.jpg"
            need_img = not p.is_file() or p.stat().st_size == 0
            if need_img or i % bg_every == 0:
                big = cv2.resize(fr, (CACHE_W, CACHE_H), interpolation=cv2.INTER_AREA)
                if need_img:
                    tmp = p.with_name(p.stem + ".tmp.jpg")
                    cv2.imwrite(str(tmp), big, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    os.replace(tmp, p)
                if i % bg_every == 0:
                    samples.append(big)
            i += 1
            if deadline is not None and i % 500 == 0 and time.monotonic() > deadline:
                return {"status": "partial", "frames": i}
    finally:
        cap.release()
    diffs = ball_data.frame_diffs(np.stack(small))
    cuts = ball_data.cuts_from_diffs(diffs)
    bg = np.empty((CACHE_H, CACHE_W, 3), np.uint8)
    stack = np.stack(samples)
    for r in range(0, CACHE_H, 60):  # mediana por trozos de filas (memoria acotada)
        bg[r : r + 60] = np.median(stack[:, r : r + 60], axis=0).astype(np.uint8)
    cv2.imwrite(str(d / "bg.png"), bg)
    index = {
        "schema": "padel-b03-cache/v1", "clip": clip, "n_frames": i, "src_size": list(expect),
        "cache_size": [CACHE_W, CACHE_H], "jpeg_quality": JPEG_QUALITY, "cuts": cuts,
        "diff_median": float(np.median(diffs[1:])) if len(diffs) > 1 else 0.0, "bg": "bg.png",
        "bg_every": bg_every, "bg_samples": len(samples), "video_sha256": video_sha256, "gt_sha256": gt_sha256,
    }
    _write_json(idx_path, index)
    return {"status": "done", "index": index}


# --- conjunto de entrenamiento -------------------------------------------------------------------------------------
class TrainSet:
    """Ventanas de entrenamiento con aumentos (nivel de módulo: `DataLoader` con *spawn*). Devuelve `(x, y)` numpy.

    Heatmaps: `y` = 3 dianas `(3, H, W)`. YOLO: `y` = cajas `(n, 4)` normalizadas `(cx, cy, w, h)` (0 o 1 por fotograma).
    """

    def __init__(self, cache_dir: str, index: dict[str, Any], indices, spec: Spec, points: dict[int, tuple[float, float]],
                 sizes: dict[int, tuple[float, float]], seed: int = 0, epoch: int = 0, augment: bool = True):
        self.cache = Cache(Path(cache_dir), index)
        self.indices = [int(i) for i in indices]
        self.spec, self.points, self.sizes = spec, points, sizes
        self.seed, self.epoch, self.augment = int(seed), int(epoch), augment
        self.lb = input_box(spec)
        self.lbo = original_box(spec, self.cache.src_size)
        bg = self.cache.background() if spec.bg else None
        self.bg = None if bg is None else prep_frame(bg, self.lb)
        if spec.bg and self.bg is None:
            raise ValueError("el modelo usa fondo mediano y la caché no lo tiene")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int):
        spec = self.spec
        t = self.indices[k]
        rng = np.random.default_rng([self.seed, self.epoch, t])
        flip = bool(self.augment and rng.random() < 0.5)
        contrast = 1.0 + (rng.random() - 0.5) * 0.4 if self.augment else 1.0
        bright = (rng.random() - 0.5) * 0.2 if self.augment else 0.0
        if spec.temporal:
            cv = [prep_frame(self.cache.read(i), self.lb) for i in (t - 1, t, t + 1)]
        else:
            cv = [None, prep_frame(self.cache.read(t), self.lb), None]
        x = window_array(cv, self.bg, spec.temporal)
        if self.augment:
            x = np.clip(x * contrast + bright, 0.0, 1.0)
        H, W = spec.height, spec.width
        if spec.temporal:
            y = np.zeros((3, H, W), np.float32)
            for j, dt in enumerate((-1, 0, 1)):
                p = self.points.get(t + dt)
                if p is not None:
                    c = self.lbo.to_input(p)
                    cx = (W - 1) - c[0] if flip else c[0]
                    y[j] = ball_heatmap.gaussian_target((H, W), (cx, c[1]), spec.sigma)
        else:
            p = self.points.get(t)
            if p is None:
                y = np.zeros((0, 4), np.float32)
            else:
                c = self.lbo.to_input(p)
                sx, sy = self.lbo.scales
                bw, bh = self.sizes.get(t, (10.0, 10.0))
                cx_edge = c[0] + 0.5
                cx_edge = W - cx_edge if flip else cx_edge
                y = np.array([[cx_edge / W, (c[1] + 0.5) / H, bw * sx / W, bh * sy / H]], np.float32)
        if flip:
            x = x[..., ::-1]
        return np.ascontiguousarray(x, dtype=np.float32), y


def collate_yolo(items):
    import torch

    img = torch.from_numpy(np.stack([x for x, _ in items]))
    boxes, bidx = [], []
    for i, (_, y) in enumerate(items):
        if len(y):
            boxes.append(y)
            bidx += [i] * len(y)
    bb = torch.from_numpy(np.concatenate(boxes)) if boxes else torch.zeros((0, 4))
    return {"img": img, "batch_idx": torch.tensor(bidx, dtype=torch.float32), "cls": torch.zeros((len(bidx), 1)),
            "bboxes": bb}


def _dataset_indices(spec: Spec, n: int, cuts: list[int]) -> np.ndarray:
    return b03.windows_ok(n, cuts) if spec.temporal else np.ones(n, dtype=bool)


def _sha_idx(idx) -> str:
    return hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


# --- checkpoint ----------------------------------------------------------------------------------------------------
def _opt_arrays(opt) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    sd = opt.state_dict()
    out: dict[str, np.ndarray] = {}
    for k, st in sd["state"].items():
        for name, v in st.items():
            out[f"opt.{k}.{name}"] = np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, np.float32)
    return out, sd["param_groups"]


def save_checkpoint(path: Path, net, ema, opt, scaler, state: dict[str, Any]) -> None:
    import torch

    tensors = {f"m.{k}": v for k, v in state_to_numpy(net).items()}
    if ema is not None:
        tensors.update({f"ema.{k}": v for k, v in state_to_numpy(ema.ema).items()})
    arrs, groups = _opt_arrays(opt)
    tensors.update(arrs)
    tensors["rng.torch"] = torch.get_rng_state().numpy().astype(np.uint8)
    meta = dict(state)
    meta["param_groups"] = groups
    meta["scaler"] = scaler.state_dict() if scaler is not None and scaler.is_enabled() else None
    meta["ema_updates"] = int(ema.updates) if ema is not None else None
    st_io.write_atomic(path, st_io.dump(tensors, {"state": json.dumps(meta, sort_keys=True)}))


def load_checkpoint(path: Path, net, ema, opt, scaler) -> dict[str, Any]:
    import torch

    tensors, meta = st_io.parse(path.read_bytes())
    state = json.loads(meta["state"])
    load_numpy_state(net, {k[2:]: v for k, v in tensors.items() if k.startswith("m.")})
    if ema is not None:
        load_numpy_state(ema.ema, {k[4:]: v for k, v in tensors.items() if k.startswith("ema.")})
        ema.updates = int(state["ema_updates"])
    opt_state: dict[int, dict[str, Any]] = {}
    for k, v in tensors.items():
        if k.startswith("opt."):
            _, idx, name = k.split(".", 2)
            opt_state.setdefault(int(idx), {})[name] = torch.from_numpy(np.array(v))
    opt.load_state_dict({"state": opt_state, "param_groups": state["param_groups"]})
    if scaler is not None and scaler.is_enabled() and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(torch.from_numpy(np.array(tensors["rng.torch"])))
    return state


# --- sonda de lote -------------------------------------------------------------------------------------------------
def _fake_batch(spec: Spec, b: int, device):
    import torch

    x = torch.rand(b, spec.in_channels, spec.height, spec.width, device=device)
    if spec.kind == "yolo":
        return x, {"img": x, "batch_idx": torch.arange(b, dtype=torch.float32, device=device),
                   "cls": torch.zeros((b, 1), device=device),
                   "bboxes": torch.tensor([[0.5, 0.5, 0.01, 0.01]] * b, device=device)}
    return x, torch.zeros(b, 3, spec.height, spec.width, device=device)


def _step(spec: Spec, net, opt, scaler, x, y, amp: bool, ema=None) -> float:
    import torch

    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
        if spec.kind == "yolo":
            loss, _items = net.loss(y)
            loss = loss.sum()
        else:
            loss = wbce(net(x), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP_NORM)
    scaler.step(opt)
    scaler.update()
    if ema is not None:
        ema.update(net)
    return float(loss.detach())


def probe(spec: Spec, data: str | Path, fold: str, out: str | Path, *, seed: int = 0, batches=BATCHES, device=None,
          steps: int = 3) -> dict[str, Any]:
    """El mayor lote que cabe (un paso de entrenamiento con AMP hasta el primer OOM). Escribe `probe.json`."""
    import torch

    device = device or pick_device()
    amp = device.type == "cuda"
    tried = []
    chosen, peak = None, None
    for b in batches:
        net = build_net(spec).to(device).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        if amp:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            x, y = _fake_batch(spec, b, device)
            for _ in range(steps):
                _step(spec, net, opt, scaler, x, y, amp)
            if amp:
                torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**20 if amp else None
            total = torch.cuda.get_device_properties(0).total_memory / 2**20 if amp else None
            if peak is not None and peak > VRAM_FIT * total:
                # Windows (WDDM) deja pasar de la VRAM física usando memoria compartida del sistema: no hay OOM
                # pero el entrenamiento es inviable; se mide el pico y se descarta como si no cupiera
                tried.append({"batch": b, "ok": False, "reason": f"pico {peak:.0f} MB > {VRAM_FIT:.0%} de {total:.0f} MB"})
                continue
            tried.append({"batch": b, "ok": True, "vram_peak_mb": peak})
            chosen = b
            break
        except torch.cuda.OutOfMemoryError:
            tried.append({"batch": b, "ok": False, "reason": "OOM"})
        finally:
            del net, opt
            if amp:
                torch.cuda.empty_cache()
    info = {
        "model": spec.name, "batch": chosen, "vram_peak_mb": peak, "tried": tried,
        "device": torch.cuda.get_device_name(0) if amp else "cpu",
        "vram_total_mb": torch.cuda.get_device_properties(0).total_memory / 2**20 if amp else None,
        "resolution": [spec.height, spec.width], "channels": spec.in_channels,
    }
    _write_json(Path(out) / "probe.json", info)
    _write_json(model_dir(data, fold, spec, seed) / "probe.json", info)
    return info


# --- entrenamiento -------------------------------------------------------------------------------------------------
class _MlflowRun:
    """Registro en MLflow con una base SQLite en `{data}/b03/mlflow.db` (MLflow 3 ya no admite el almacén de ficheros:
    «maintenance mode», medido en `pc3080`). Sin `mlflow` importable falla antes de entrenar."""

    def __init__(self, data: Path, run_id: str | None, name: str, params: dict[str, Any], tags: dict[str, str]):
        import mlflow  # ImportError → `train` no empieza

        self.m = mlflow
        root = (data / "b03").resolve()
        root.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri("sqlite:///" + (root / "mlflow.db").as_posix())
        exp = mlflow.get_experiment_by_name("B-03")
        # artefactos fuera del repo (por defecto irían a `./mlruns` del directorio de trabajo)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(
            "B-03", artifact_location=(root / "mlartifacts").as_uri())
        mlflow.set_experiment(experiment_id=exp_id)
        if run_id:
            run = mlflow.start_run(run_id=run_id)
        else:
            run = mlflow.start_run(run_name=name)
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.set_tags(tags)
        self.run_id = run.info.run_id

    def metrics(self, m: dict[str, float], step: int) -> None:
        self.m.log_metrics({k: float(v) for k, v in m.items() if v is not None}, step=step)

    def end(self, status: str = "FINISHED") -> None:
        self.m.end_run(status)


class _NoMlflow:
    run_id = None

    def metrics(self, *_a, **_k) -> None: ...

    def end(self, *_a, **_k) -> None: ...


def _lr_at(spec: Spec, epoch: int, step: int, max_epochs: int) -> float:
    base = LR[spec.kind]
    cos = 0.5 * (1.0 + np.cos(np.pi * epoch / max(1, max_epochs)))
    return float(base * cos * min(1.0, (step + 1) / WARMUP_STEPS))


def run_train(
    spec: Spec, *, data: str | Path, out: str | Path, fold: str, clip: str, gt_path: str | Path, gt_check: dict[str, Any],
    manifest_path: str | Path, seed: int = 0, resume: bool = False, deadline: float | None = None,
    max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, device=None, workers: int | None = None,
    batch: int | None = None, use_mlflow: bool = True, val_kw: dict[str, int] | None = None,
    deterministic: bool = False, stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Un tramo de entrenamiento; devuelve el `train_status` (`status`: `partial` o `complete`). Ver el diseño T-140."""
    import torch

    t_start = time.monotonic()
    data, out = Path(data), Path(out)
    device = device or pick_device()
    amp = device.type == "cuda"
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    gt = pt100_ball.load_ball(gt_path)
    man = manm.parse_manifest(Path(manifest_path).read_bytes(), str(manifest_path))
    b03.assert_train_clips({c["id"]: c["split"] for c in man["clips"]}, [clip])  # antes de leer ningún dato
    cache = Cache.load(data, clip)
    b03_result.require_gt_check(gt_check, video_sha256=cache.index["video_sha256"], gt_sha256=gt.sha256)
    if cache.index.get("gt_sha256") != gt.sha256:
        raise ValueError("la caché se hizo con otra GT (SHA-256 distinto)")
    n = cache.n_frames
    train_idx_all, val_idx = b03.split_indices(n, **(val_kw or {}))
    blocks = b03.validation_blocks(n, **(val_kw or {}))["val"]
    window = _dataset_indices(spec, n, cache.cuts)
    _, usable = gt.to_list(n)
    points, sizes = gt.points, gt.sizes
    ok3 = usable.copy()
    if spec.temporal:
        ok3[1:-1] &= usable[:-2] & usable[2:]
    train_idx = np.array([t for t in train_idx_all if window[t] and ok3[t]], dtype=np.int64)
    val_windows = np.array([t for t in val_idx if window[t]], dtype=np.int64)
    if len(train_idx) == 0 or len(val_windows) == 0:
        raise ValueError("sin ventanas de entrenamiento o de validación")

    mdir = model_dir(data, fold, spec, seed)
    mdir.mkdir(parents=True, exist_ok=True)
    pj = mdir / "probe.json"
    if batch is None:
        if not pj.is_file():
            raise ValueError(f"no hay sonda de lote en {fold}/{spec.dirname}: ejecuta `b03 probe` antes de `train`")
        batch = json.loads(pj.read_text(encoding="utf-8"))["batch"]
        if not batch:
            raise ValueError("la sonda no encontró ningún lote que quepa en la GPU (fila `incomplete`)")
    probe_info = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else {}
    workers = workers if workers is not None else max(0, min(8, (os.cpu_count() or 2) - 2))

    torch.manual_seed(seed)
    net = build_net(spec).to(device)
    ema = None
    if spec.kind == "yolo":
        from ultralytics.utils.torch_utils import ModelEMA  # perezoso

        ema = ModelEMA(net)
    opt = torch.optim.AdamW(net.parameters(), lr=LR[spec.kind], weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    ck = mdir / CKPT
    state: dict[str, Any] = {"epoch": 0, "best_f1": -1.0, "best_epoch": 0, "bad": 0, "curves": [], "mlflow_run_id": None,
                             "wall_s": 0.0, "step": 0, "vram_peak_mb": 0.0, "done": False}
    if resume and ck.is_file():
        state = load_checkpoint(ck, net, ema, opt, scaler)
    else:
        for f in (ck, mdir / BEST, mdir / WEIGHTS):
            f.unlink(missing_ok=True)
    commit = git_commit()
    params = {"model": spec.name, "fold": fold, "clip": clip, "batch": batch, "seed": seed, "max_epochs": max_epochs,
              "patience": patience, "lr": LR[spec.kind], "weight_decay": WEIGHT_DECAY, "amp": amp,
              "n_train": len(train_idx), "n_val": len(val_windows), "commit": commit}
    ml: Any = _MlflowRun(data, state.get("mlflow_run_id"), f"{fold}-{spec.dirname}-s{seed}", params,
                         {"commit": str(commit), "task": "T-140"}) if use_mlflow else _NoMlflow()
    state["mlflow_run_id"] = ml.run_id

    def status_doc(status: str) -> dict[str, Any]:
        best = mdir / BEST
        wsha = hashlib.sha256((mdir / WEIGHTS).read_bytes()).hexdigest() if (mdir / WEIGHTS).is_file() else None
        return {
            "status": status, "model": spec.name, "fold": fold, "seed": seed, "n_frames_val_clip": n,
            "val_blocks": [list(b) for b in blocks], "val_indices_sha256": _sha_idx(val_idx),
            "train_indices_sha256": _sha_idx(train_idx), "n_train_windows": len(train_idx),
            "n_val_windows": len(val_windows), "train_clips": [{"id": clip, "unit": next(
                c["unit"] for c in man["clips"] if c["id"] == clip), "video_sha256": cache.index["video_sha256"]}],
            "train_manifest": f"{man['set']}@{man['version']}", "weights_sha256": wsha,
            "epochs_done": state["epoch"], "epoch_chosen": state["best_epoch"] if best.is_file() else None,
            "best_val_f1": state["best_f1"] if best.is_file() else None, "curves": state["curves"], "batch": batch,
            "vram_peak_mb": state["vram_peak_mb"], "vram_total_mb": probe_info.get("vram_total_mb"),
            "device": probe_info.get("device"), "cache_sha256": cache.sha256(), "mlflow_run_id": state["mlflow_run_id"],
            "wall_minutes": round(state["wall_s"] / 60.0, 2), "gt_sha256": gt.sha256, "commit": commit,
            "cuts": cache.cuts, "max_epochs": max_epochs, "patience": patience,
            "stop_reason": state.get("stop_reason"),
        }

    def finish(status: str) -> dict[str, Any]:
        state["wall_s"] += time.monotonic() - t_start
        if status == "complete":
            best = mdir / BEST
            if best.is_file():
                tensors, _ = st_io.parse(best.read_bytes())
                st_io.export_weights(mdir / WEIGHTS, tensors, name=spec.name, training_commit=str(commit),
                                     mlflow_run_id=state["mlflow_run_id"],
                                     metadata={"model": spec.name, "fold": fold, "epoch": str(state["best_epoch"])})
            state["done"] = True
            save_checkpoint(ck, net, ema, opt, scaler, state)
        doc = status_doc(status)
        _write_json(out / "train_status.json", doc)
        ml.end("FINISHED" if status == "complete" else "KILLED")
        return doc

    if state.get("done"):
        return finish("complete")

    last_epoch_s = None
    while state["epoch"] < max_epochs:
        if state["wall_s"] + (time.monotonic() - t_start) > MAX_WALL_H * 3600:
            state["stop_reason"] = f"tope de {MAX_WALL_H:g} h de reloj: se queda el mejor de validación"
            return finish("complete")
        if deadline is not None and last_epoch_s is not None and time.monotonic() + 1.1 * last_epoch_s > deadline:
            return finish("partial")
        e = state["epoch"]
        t_ep = time.monotonic()
        ds = TrainSet(str(cache.dir), cache.index, train_idx, spec, points, sizes, seed=seed, epoch=e)
        gen = torch.Generator().manual_seed(seed * 100003 + e)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=batch, shuffle=True, generator=gen, num_workers=workers, drop_last=True,
            persistent_workers=False, pin_memory=amp, collate_fn=collate_yolo if spec.kind == "yolo" else None,
            prefetch_factor=4 if workers else None)
        net.train()
        losses = []
        for item in dl:
            for g in opt.param_groups:
                g["lr"] = _lr_at(spec, e, state["step"], max_epochs)
            if spec.kind == "yolo":
                y = {k: v.to(device, non_blocking=True) for k, v in item.items()}
                x = y["img"]
            else:
                x, y = item[0].to(device, non_blocking=True), item[1].to(device, non_blocking=True)
            if amp and state["step"] == 0:
                torch.cuda.reset_peak_memory_stats()
            losses.append(_step(spec, net, opt, scaler, x, y, amp, ema))
            state["step"] += 1
        if amp:
            state["vram_peak_mb"] = max(state["vram_peak_mb"], torch.cuda.max_memory_allocated() / 2**20)
        eval_net = ema.ema if ema is not None else net
        cands = infer_indices(spec, eval_net, cache, val_windows, batch=max(2, batch), device=device, workers=workers,
                              amp=amp)
        val = best_f1(val_split(gt, cache, cands, blocks, window))
        e_s = time.monotonic() - t_ep
        row = {"epoch": e + 1, "train_loss": float(np.mean(losses)) if losses else None, "val_f1_8px": val["f1"],
               "val_precision": val["precision"], "val_recall": val["recall"], "val_threshold": val["threshold"],
               "seconds": round(e_s, 1)}
        state["curves"].append(row)
        state["epoch"] = e + 1
        f1 = val["f1"] if val["f1"] is not None else -1.0
        if f1 > state["best_f1"]:
            state.update(best_f1=f1, best_epoch=e + 1, bad=0)
            st_io.write_atomic(mdir / BEST, st_io.dump(state_to_numpy(eval_net), {"model": spec.name, "epoch": str(e + 1)}))
        else:
            state["bad"] += 1
        state["wall_s"] += time.monotonic() - t_start
        t_start = time.monotonic()
        save_checkpoint(ck, net, ema, opt, scaler, state)
        ml.metrics({"train_loss": row["train_loss"], "val_f1_8px": val["f1"], "val_precision": val["precision"],
                    "val_recall": val["recall"], "vram_peak_mb": state["vram_peak_mb"]}, step=e + 1)
        last_epoch_s = e_s
        if state["bad"] >= patience:
            state["stop_reason"] = f"parada temprana: {patience} épocas sin mejorar la validación"
            return finish("complete")
        if stop_after_epoch is not None and state["epoch"] >= stop_after_epoch and state["epoch"] < max_epochs:
            return finish("partial")
    state["stop_reason"] = state.get("stop_reason") or f"{max_epochs} épocas"
    return finish("complete")


# --- órdenes -------------------------------------------------------------------------------------------------------
def _deadline(a) -> float | None:
    mm = getattr(a, "max_minutes", None)
    return None if mm is None else time.monotonic() + float(mm) * 60.0


def cmd_cache(a) -> int:
    gt = pt100_ball.load_ball(a.gt)
    video = Path(a.video)
    sha = ball_data.file_sha256(video)
    check = json.loads(Path(a.gt_check).read_text(encoding="utf-8"))
    b03_result.require_gt_check(check, video_sha256=sha, gt_sha256=gt.sha256)
    r = cache_clip(video, a.clip, a.data, video_sha256=sha, gt_sha256=gt.sha256, deadline=_deadline(a))
    if r["status"] == "partial":
        print(f"cache {a.clip}: parcial ({r['frames']} fotogramas); relanza con --resume")
        return EXIT_PARTIAL
    ix = r["index"]
    print(f"cache {a.clip}: {r['status']} ({ix['n_frames']} fotogramas, {len(ix['cuts'])} cortes)")
    if a.out:
        _write_json(Path(a.out) / f"cache_{a.clip}.json", {k: v for k, v in ix.items()})
    return 0


def cmd_probe(a) -> int:
    spec = get_spec(a.model)
    info = probe(spec, a.data, a.fold, a.out, seed=a.seed)
    print(f"probe {spec.name}: lote {info['batch']} (VRAM pico {info['vram_peak_mb']})")
    return 0 if info["batch"] else 1


def cmd_train(a) -> int:
    spec = get_spec(a.model)
    gt = pt100_ball.load_ball(a.gt)
    check = json.loads(Path(a.gt_check).read_text(encoding="utf-8"))
    doc = run_train(spec, data=a.data, out=a.out, fold=a.fold, clip=a.clip, gt_path=a.gt, gt_check=check,
                    manifest_path=a.manifest, seed=a.seed, resume=a.resume, deadline=_deadline(a),
                    max_epochs=a.max_epochs, patience=a.patience, workers=a.workers)
    del gt
    last = doc["curves"][-1] if doc["curves"] else {}
    print(f"train {spec.name}: {doc['status']} épocas {doc['epochs_done']} mejor época {doc['epoch_chosen']} "
          f"val F1@8 {doc['best_val_f1']} (última {last.get('val_f1_8px')})")
    return EXIT_PARTIAL if doc["status"] == "partial" else 0
