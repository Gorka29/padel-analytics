"""Caché, `probe` y entrenamiento por tramos de B-03 (T-140, ADR-039). `torch`, OpenCV, Ultralytics y MLflow son perezosos.

- `cache`: una pasada secuencial con OpenCV por clip → JPEG q95 a 1 280 px de ancho, cortes de plano y fondo mediano.
- `probe` (`probe/v2`): mide memoria reservada y tiempo por ejemplo con micro-lotes de {16, 8, 4, 2} y elige el mayor
  que cabe y no es más lento que 1,10 × el mejor (`b03.choose_batch`).
- `train`: lote efectivo 16 con acumulación de gradientes en micro-lotes del tamaño de la sonda; bucle propio (heatmaps y YOLO con `DetectionModel`), AMP, AdamW con coseno, validación por bloques del partido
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
from padel.detection import ball_data, ball_heatmap, ball_loop, st_io
from padel.detection.ball_models import Spec, build_net, get_spec, wbce
from padel.detection.ball_predict import (
    CACHE_H,
    CACHE_W,
    COPIES,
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
MAX_EPOCHS = 30
PATIENCE = 5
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


# Huella de los índices de validación de FM (la del `train_status.json` de FM, ya entrenado y que no se reentrena).
FM_VAL_INDICES_SHA256 = "d69d351abb287fc01c9daa9ebc582f1aea6d1fd06d96fcdf8816232b65f40f61"


def check_frame_counts(n_cache: int, gt_check: dict[str, Any], val_idx, *, fold: str, default_val: bool) -> None:
    """Falla (`ValueError`, antes de entrenar) si la caché no tiene los fotogramas de la GT aprobada por `check-gt`
    (`n_frames_gt`: p. ej. 45 934 en FinalF_1) o, en el pliegue FM con la validación por defecto, si los índices de
    validación no son los fijos de FM. Un vídeo decodificado con otro recuento daría otra validación sin avisar."""
    want = gt_check.get("n_frames_gt")
    if type(want) is not int:
        raise ValueError("el gt_check no trae `n_frames_gt`")
    if int(n_cache) != want:
        raise ValueError(f"la caché tiene {n_cache} fotogramas y el gt_check aprobó {want}: otro decodificado del vídeo")
    if fold == "FM" and default_val and _sha_idx(val_idx) != FM_VAL_INDICES_SHA256:
        raise ValueError("los índices de validación no son los fijos de FM "
                         f"({_sha_idx(val_idx)[:12]}… y se esperaba {FM_VAL_INDICES_SHA256[:12]}…)")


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


def slice_batch(kind: str, x, y, lo: int, hi: int):
    """Micro-lote `[lo, hi)` de un lote. Sólo operaciones comunes a numpy y torch. YOLO: las cajas del micro-lote, con
    `batch_idx` reenumerado desde 0."""
    if kind == "yolo":
        bi = y["batch_idx"]
        m = (bi >= lo) & (bi < hi)
        return x[lo:hi], {"img": y["img"][lo:hi], "batch_idx": bi[m] - lo, "cls": y["cls"][m], "bboxes": y["bboxes"][m]}
    return x[lo:hi], y[lo:hi]


def accumulated_step(kind: str, x, y, micro: int | None, backward, apply) -> float:
    """Un paso del optimizador sobre un lote efectivo, repartido en micro-lotes de `micro` ejemplos (acumulación de
    gradientes). `backward(x_mb, y_mb, escala)` hace la pasada hacia atrás y devuelve la pérdida ya escalada; `apply()` se
    llama **una** vez. Heatmaps: la pérdida es una media, así que cada micro-lote pesa `len(mb)/n` (la suma es la del lote
    completo). YOLO: su pérdida ya crece con el tamaño del lote, se suma sin dividir. Con `micro ≥ n` hay una sola pasada y
    no se divide: es el paso de siempre."""
    n = len(x)
    micro = n if not micro else max(1, min(int(micro), n))
    total = 0.0
    if micro >= n:
        total = backward(x, y, 1.0)
    else:
        for lo in range(0, n, micro):
            hi = min(n, lo + micro)
            xm, ym = slice_batch(kind, x, y, lo, hi)
            total += backward(xm, ym, 1.0 if kind == "yolo" else (hi - lo) / n)
    apply()
    return total


def _step(spec: Spec, net, opt, scaler, x, y, amp: bool, ema=None, micro: int | None = None) -> float:
    import torch

    opt.zero_grad(set_to_none=True)

    def backward(xm, ym, scale: float) -> float:
        with torch.autocast(device_type=xm.device.type, dtype=torch.float16, enabled=amp):
            if spec.kind == "yolo":
                loss, _items = net.loss(ym)
                loss = loss.sum()
            else:
                loss = wbce(net(xm), ym)
        scaler.scale(loss if scale == 1.0 else loss * scale).backward()
        return float(loss.detach()) * scale

    def apply() -> None:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP_NORM)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update(net)

    return accumulated_step(spec.kind, x, y, micro, backward, apply)


def _time_micro(spec: Spec, b: int, device, eff: int, warmup: int, measure: int, cap_s: float,
                min_measure: int) -> dict[str, Any]:
    """Un micro-lote de la sonda con la red recién creada: pico reservado y asignado, mediana de s/ejemplo, o `oom`."""
    import torch

    amp = device.type == "cuda"
    entry: dict[str, Any] = {"batch": b, "oom": False, "reserved_mb": None, "allocated_mb": None,
                             "sec_per_example": None, "steps_measured": 0}
    try:
        net = build_net(spec).to(device).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        if amp:
            torch.cuda.reset_peak_memory_stats()
        x, y = _fake_batch(spec, eff, device)
        times: list[float] = []

        def one_step() -> float:
            t0 = time.perf_counter()
            _step(spec, net, opt, scaler, x, y, amp, micro=b)
            if amp:
                torch.cuda.synchronize()
            return time.perf_counter() - t0

        for _ in range(warmup):
            one_step()
        t_start = time.monotonic()
        while len(times) < measure and (len(times) < min_measure or time.monotonic() - t_start < cap_s):
            times.append(one_step())
        entry["sec_per_example"] = float(np.median(times)) / eff
        entry["steps_measured"] = len(times)
        if amp:
            entry["reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
            entry["allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    except torch.cuda.OutOfMemoryError:
        entry["oom"] = True
    return entry


def probe(spec: Spec, data: str | Path, fold: str, out: str | Path, *, seed: int = 0, batches=BATCHES, device=None,
          warmup: int = 5, measure: int = 20, cap_s: float = 60.0, min_measure: int = 5) -> dict[str, Any]:
    """Sonda `probe/v2`: para cada micro-lote de {16, 8, 4, 2}, con la red recién creada, `warmup` pasos de calentamiento
    y hasta `measure` medidos (tope `cap_s` s, mínimo `min_measure`). Un paso son siempre 16 ejemplos en micro-lotes del
    tamaño probado. Apunta pico reservado y asignado y la mediana de segundos por ejemplo; la elección es
    `b03.choose_batch`. Escribe `probe.json`."""
    import torch

    device = device or pick_device()
    amp = device.type == "cuda"
    eff = b03.EFFECTIVE_BATCH
    free_mb = None
    if amp:
        torch.cuda.empty_cache()
        free_mb = torch.cuda.mem_get_info()[0] / 2**20  # descuenta lo que ya ocupa el escritorio
    tried = []
    for b in batches:
        tried.append(_time_micro(spec, b, device, eff, warmup, measure, cap_s, min_measure))
        if amp:
            torch.cuda.empty_cache()  # la red y los tensores ya salieron del ámbito de `_time_micro`
    chosen, reason = b03.choose_batch(tried, free_mb)
    pick = next((t for t in tried if t["batch"] == chosen), None)
    info = {
        "rule": b03.PROBE_RULE, "model": spec.name, "batch": chosen, "effective_batch": eff, "reason": reason,
        "vram_peak_mb": pick["allocated_mb"] if pick else None,
        "vram_reserved_mb": pick["reserved_mb"] if pick else None, "tried": tried,
        "vram_free_mb": free_mb, "vram_margin_mb": b03.VRAM_MARGIN_MB, "time_tolerance": b03.TIME_TOLERANCE,
        "warmup_steps": warmup, "measure_max": measure, "measure_cap_s": cap_s,
        "device": torch.cuda.get_device_name(0) if amp else "cpu",
        "vram_total_mb": torch.cuda.get_device_properties(0).total_memory / 2**20 if amp else None,
        "resolution": [spec.height, spec.width], "channels": spec.in_channels,
    }
    _write_json(Path(out) / "probe.json", info)
    _write_json(model_dir(data, fold, spec, seed) / "probe.json", info)
    return info


# --- arranque sin mezclar lotes ------------------------------------------------------------------------------------
MID = "mid.safetensors"


def _discard(mdir: Path, state: dict[str, Any],
             reason: str = "checkpoint anterior a la enmienda del lote (sin `batch`): entrenado con otro lote, no se mezcla"
             ) -> Path:
    """Aparta `ckpt`, `best`, `mid`, `weights` (y su ficha) y las copias de resultados (`COPIES`) de este modelo a
    `descartado-<n>/`. No borra nada."""
    n = 1
    while (mdir / f"descartado-{n}").exists():
        n += 1
    dest = mdir / f"descartado-{n}"
    dest.mkdir()
    moved = []
    for name in (CKPT, BEST, MID, WEIGHTS, WEIGHTS + ".card.json", *COPIES):
        if (mdir / name).is_file():
            os.replace(mdir / name, dest / name)
            moved.append(name)
    _write_json(dest / "descartado.json", {
        "reason": reason,
        "mlflow_run_id": state.get("mlflow_run_id"), "epoch": state.get("epoch"), "moved": moved})
    return dest


def prepare_start(mdir: Path, *, batch: int | None = None, resume: bool = True, gpu: str | None = None) -> dict[str, Any]:
    """Decide el arranque de `train` mirando sólo la carpeta **de este modelo**. Sin `batch` explícito exige un
    `probe.json` con `rule: probe/v2`. Con checkpoint (y `resume`): terminado (`done`) → `done`, se respeta; con `batch`
    igual al de la sonda → `resume`; con otro → `ValueError`, para no tirar horas en silencio; sin `batch` (anterior a la
    enmienda) → se aparta a `descartado-<n>/` y `discarded`. Sin checkpoint → `fresh`. Con `gpu` (nombre de la GPU que va
    a entrenar), si la sonda guardó otra → `ValueError` antes de mover nada: el micro-lote se midió en aquella GPU (RP1)."""
    pj = mdir / "probe.json"
    info: dict[str, Any] = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else {}
    if gpu is not None and info.get("device") and info["device"] != gpu:
        raise ValueError(f"la sonda de {mdir.parent.name} se midió en la GPU {info['device']!r} y esta es {gpu!r}: "
                         "el micro-lote no vale en otra GPU (repite la sonda en la GPU del entrenamiento)")
    if batch is None:
        if not pj.is_file():
            raise ValueError(f"no hay sonda de lote en {mdir.parent.parent.name}/{mdir.parent.name}: ejecuta "
                             "`b03 probe --rule v2` antes de `train`")
        if info.get("rule") != b03.PROBE_RULE:
            raise ValueError(f"la sonda de {mdir.parent.name} no es `{b03.PROBE_RULE}` (regla {info.get('rule')!r}): "
                             "repite `b03 probe --rule v2`")
        batch = info.get("batch")
        if not batch:
            raise ValueError("la sonda no encontró ningún lote que quepa en la GPU (fila `incomplete`)")
    ck = mdir / CKPT
    out = {"batch": int(batch), "probe": info, "action": "fresh", "discarded_to": None}
    if not resume or not ck.is_file():
        return out
    _, meta = st_io.parse(ck.read_bytes())
    state = json.loads(meta["state"])
    if state.get("done"):
        out["action"] = "done"
    elif "batch" not in state:
        out["action"] = "discarded"
        out["discarded_to"] = _discard(mdir, state)
    elif int(state["batch"]) != int(batch):
        raise ValueError(f"el checkpoint de {mdir.parent.name} se entrenó con lote {state['batch']} y la sonda da "
                         f"{batch}: no se mezclan (revisa la carpeta antes de relanzar)")
    else:
        out["action"] = "resume"
    return out


def read_state(path: Path) -> dict[str, Any] | None:
    """Estado (JSON de los metadatos) de un `ckpt` o `mid`; `None` si no existe."""
    if not path.is_file():
        return None
    _, meta = st_io.parse(path.read_bytes())
    return json.loads(meta["state"])


def epoch_state(state: dict[str, Any]) -> dict[str, Any]:
    """Estado de fin de época: el de siempre, sin la sección `mid` (así `ckpt` conserva sus claves y lo leen los dos códigos)."""
    return {k: v for k, v in state.items() if k != "mid"}


def clear_run(mdir: Path) -> None:
    for name in (CKPT, MID, BEST, WEIGHTS, *COPIES):  # un reentrenamiento no hereda predicciones viejas
        (mdir / name).unlink(missing_ok=True)


def export_for_fetch(data: Path, mdir: Path, out: Path) -> list[str]:
    """Con `--host runpod`, al terminar copia a `out` los pesos, su ficha y `mlflow.db` para que `gpuq remote fetch` los
    traiga (RP2). Devuelve los nombres copiados; lo que no exista no se inventa."""
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for src in (mdir / WEIGHTS, mdir / (WEIGHTS + ".card.json"), Path(data) / "b03" / "mlflow.db"):
        if src.is_file():
            shutil.copyfile(src, out / src.name)
            done.append(src.name)
    return done


def resume_source(mdir: Path, *, resume: bool, batch: int, train_fp: str, n_batches: int) -> tuple[str, Path | None]:
    """De dónde arranca `train`: `("fresh", None)`, `("ckpt", ruta)` (fin de época) o `("mid", ruta)` (a mitad de época).
    Sin `resume` se borran los restos sueltos (`mid`, `best`, pesos) pero, si hay `ckpt`, es un error (no se pierden épocas
    pagadas). `ckpt` terminado (`done`) manda y `mid` no se mira. Si no, `mid` se usa
    cuando es de la misma época que `ckpt` (o de la 0 sin `ckpt`): ver `ball_loop.pick_mid` (otro lote u otra huella → error)."""
    if not resume:
        if (mdir / CKPT).exists():  # épocas ya pagadas: no se borran sin que alguien lo pida (L3)
            raise ValueError(f"{mdir.name} ya tiene un checkpoint: relanza con `--resume` o aparta la carpeta a mano "
                             "(sin `--resume` se perderían las épocas ya entrenadas)")
        clear_run(mdir)
        return "fresh", None
    ck_state = read_state(mdir / CKPT)
    if ck_state is None:  # sin `ckpt`, un `best` o unos pesos sueltos son de otro entrenamiento
        for name in (BEST, WEIGHTS, *COPIES):
            (mdir / name).unlink(missing_ok=True)
    elif ck_state.get("done"):
        return "ckpt", mdir / CKPT
    picked = ball_loop.pick_mid(None if ck_state is None else int(ck_state["epoch"]), read_state(mdir / MID),
                                batch=batch, train_fp=train_fp, n_batches=n_batches)
    if picked is not None:
        return "mid", mdir / MID
    return ("ckpt", mdir / CKPT) if ck_state is not None else ("fresh", None)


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

    def tags(self, d: dict[str, str]) -> None:
        self.m.set_tags({k: str(v)[:5000] for k, v in d.items()})

    def end(self, status: str = "FINISHED") -> None:
        self.m.end_run(status)


class _NoMlflow:
    run_id = None

    def metrics(self, *_a, **_k) -> None: ...

    def tags(self, *_a, **_k) -> None: ...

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
    deterministic: bool = False, stop_after_epoch: int | None = None, effective_batch: int = b03.EFFECTIVE_BATCH,
    host: str = b03.DEFAULT_HOST, save_every_s: float = ball_loop.SAVE_EVERY_S, stop_at: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Un tramo de entrenamiento; devuelve el `train_status` (`status`: `partial` o `complete`). Ver el diseño T-140.

    Corta a mitad de época (12f): antes de cada lote mira el plazo y, si no cabe otro, guarda `mid.safetensors` y sale
    `partial`; también guarda cada `save_every_s` y al acabar los lotes. `stop_at=(época, lote)` corta antes de ese lote
    (pruebas); `stop_after_epoch` corta tras esa época."""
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
    check_frame_counts(n, gt_check, val_idx, fold=fold, default_val=not val_kw)  # antes de crear nada ni entrenar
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
    gpu_name = torch.cuda.get_device_name(0) if amp else "cpu"
    # `batch` aquí es el micro-lote de la sonda; la GPU debe ser la de la sonda (RP1)
    start = prepare_start(mdir, batch=batch, resume=resume, gpu=gpu_name)
    batch, probe_info = start["batch"], start["probe"]
    workers = workers if workers is not None else max(0, min(8, (os.cpu_count() or 2) - 2))

    torch.manual_seed(seed)
    net = build_net(spec).to(device)
    ema = None
    if ball_loop.uses_ema(spec.kind):  # T-286: YOLO ya no (ADR-039, enmienda)
        from ultralytics.utils.torch_utils import ModelEMA  # perezoso

        ema = ModelEMA(net)
    opt = torch.optim.AdamW(net.parameters(), lr=LR[spec.kind], weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    ck = mdir / CKPT
    state: dict[str, Any] = {"epoch": 0, "best_f1": -1.0, "best_epoch": 0, "bad": 0, "curves": [], "mlflow_run_id": None,
                             "wall_s": 0.0, "step": 0, "vram_peak_mb": 0.0, "done": False,
                             "val_collapse": None}
    n_batches = len(train_idx) // effective_batch  # drop_last
    train_fp = _sha_idx(train_idx)
    kind, src = resume_source(mdir, resume=resume, batch=batch, train_fp=train_fp, n_batches=n_batches)
    prog: dict[str, Any] | None = None
    resumed_from: str | None = None  # el fichero del que de verdad se cargó el estado (lo exige SC-GPU4)
    if src is not None:
        state = load_checkpoint(src, net, ema, opt, scaler)
        resumed_from = src.name
        mid = state.pop("mid", None)
        if kind == "mid" and mid is not None:
            prog = {k: mid[k] for k in ("batch_in_epoch", "losses", "epoch_s")}
    if not state.get("done"):
        state.update(batch=batch, effective_batch=effective_batch, probe_rule=probe_info.get("rule"))
    commit = git_commit()
    params = {"model": spec.name, "fold": fold, "clip": clip, "host": host, "gpu": gpu_name, "batch": batch, "effective_batch": effective_batch,
              "probe_rule": probe_info.get("rule"), "seed": seed, "max_epochs": max_epochs, "ema": ema is not None,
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
            "best_val_f1": state["best_f1"] if best.is_file() else None, "curves": state["curves"],
            "batch": state.get("batch"), "effective_batch": state.get("effective_batch"),
            "probe_rule": state.get("probe_rule"), "vram_peak_mb": state["vram_peak_mb"], "vram_total_mb": probe_info.get("vram_total_mb"),
            "device": probe_info.get("device") or gpu_name, "host": host, "cache_sha256": cache.sha256(), "mlflow_run_id": state["mlflow_run_id"],
            "wall_minutes": round(state["wall_s"] / 60.0, 2), "gt_sha256": gt.sha256, "commit": commit,
            "cuts": cache.cuts, "max_epochs": max_epochs, "patience": patience,
            "stop_reason": state.get("stop_reason"), "val_collapse": state.get("val_collapse"), "ema": ema is not None,
            **b03.wall_cap_facts(fold, spec.name),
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
            save_checkpoint(ck, net, ema, opt, scaler, epoch_state(state))
            (mdir / MID).unlink(missing_ok=True)
        doc = status_doc(status)
        _write_json(out / "train_status.json", doc)
        _write_json(mdir / "train_status.json", doc)  # 12d: `score` de otra tanda lo lee de aquí
        ml.end("FINISHED" if status == "complete" else "KILLED")
        if status == "complete" and host == "runpod":  # `mlflow.db` ya con el run cerrado
            export_for_fetch(data, mdir, out)
        return {**doc, "resumed_from": resumed_from}  # sólo en lo devuelto: `train_status.json` no cambia

    if state.get("done"):
        return finish("complete")

    # --- piezas de torch para el bucle sin torch de `ball_loop` (cortes a mitad de época, 12f) ---
    n_val_batches = -(-len(val_windows) // max(2, batch))

    def wall_now() -> float:
        return state["wall_s"] + (time.monotonic() - t_start)

    def wall_exceeded() -> str | None:
        return b03.wall_cap_exceeded(wall_now(), fold, spec.name)

    def vram_update() -> None:
        if amp:
            state["vram_peak_mb"] = max(state["vram_peak_mb"], torch.cuda.max_memory_allocated() / 2**20)

    def batches(e: int, skip: int):
        net.train()
        if skip >= n_batches:  # todos los lotes de la época ya estaban hechos: sólo falta validar
            return iter(())
        ds = TrainSet(str(cache.dir), cache.index, train_idx, spec, points, sizes, seed=seed, epoch=e)
        gen = torch.Generator().manual_seed(seed * 100003 + e)
        # mismo orden que `shuffle=True, generator=gen, drop_last=True`; los `skip` primeros lotes no leen imágenes
        bs = ball_loop.SkipFirst(torch.utils.data.BatchSampler(
            torch.utils.data.RandomSampler(ds, generator=gen), effective_batch, drop_last=True), skip)
        dl = torch.utils.data.DataLoader(
            ds, batch_sampler=bs, generator=gen, num_workers=workers, persistent_workers=False, pin_memory=amp,
            collate_fn=collate_yolo if spec.kind == "yolo" else None, prefetch_factor=4 if workers else None)
        return iter(dl)

    def step(e: int, _i: int, item) -> float:
        for g in opt.param_groups:
            g["lr"] = _lr_at(spec, e, state["step"], max_epochs)
        if spec.kind == "yolo":
            y = {k: v.to(device, non_blocking=True) for k, v in item.items()}
            x = y["img"]
        else:
            x, y = item[0].to(device, non_blocking=True), item[1].to(device, non_blocking=True)
        if amp and state["step"] == 0:
            torch.cuda.reset_peak_memory_stats()
        loss = _step(spec, net, opt, scaler, x, y, amp, ema, micro=batch)
        state["step"] += 1
        return loss

    def validate(_e: int) -> dict[str, Any]:
        eval_net = ema.ema if ema is not None else net
        health: dict[str, Any] = {}
        cands = infer_indices(spec, eval_net, cache, val_windows, batch=max(2, batch), device=device, workers=workers,
                              amp=amp, health=health)
        return {**best_f1(val_split(gt, cache, cands, blocks, window)), "health": b03.health_summary(health)}

    def save_mid(st: dict[str, Any], pg: dict[str, Any]) -> None:
        vram_update()
        meta = {**epoch_state(st), "wall_s": wall_now(),
                "mid": {"batch": batch, "effective_batch": effective_batch, "train_fp": train_fp,
                        "batch_in_epoch": pg["batch_in_epoch"], "losses": pg["losses"], "epoch_s": pg["epoch_s"]}}
        save_checkpoint(mdir / MID, net, ema, opt, scaler, meta)

    def end_epoch(st: dict[str, Any], pg: dict[str, Any], val: dict[str, Any], val_s: float) -> str | None:
        nonlocal t_start
        e = st["epoch"]
        vram_update()
        eval_net = ema.ema if ema is not None else net
        losses = pg["losses"]
        h = val.get("health") or {}
        row = {"epoch": e + 1, "train_loss": float(np.mean(losses)) if losses else None, "val_f1_8px": val["f1"],
               "val_precision": val["precision"], "val_recall": val["recall"], "val_threshold": val["threshold"],
               "seconds": round(pg["epoch_s"] + val_s, 1), "val_seconds": round(val_s, 1),
               "val_frames_ge_0_1": h.get("frames_ge_0_1"), "val_max_score": h.get("max_score"),
               "val_nonfinite_values": h.get("nonfinite_values")}
        closed = ball_loop.close_epoch(st, row, patience=patience)
        if closed.improved:
            st_io.write_atomic(mdir / BEST, st_io.dump(state_to_numpy(eval_net), {"model": spec.name, "epoch": str(e + 1)}))
        st["wall_s"] += time.monotonic() - t_start
        t_start = time.monotonic()
        save_checkpoint(ck, net, ema, opt, scaler, epoch_state(st))
        (mdir / MID).unlink(missing_ok=True)  # el `ckpt` ya cubre esta época
        metrics, tags = ball_loop.epoch_log_payload(row, st)
        ml.metrics(metrics, step=e + 1)
        if tags:
            ml.tags(tags)
            print(f"AVISO: {closed.stop_reason}", flush=True)
        return closed.stop_reason

    res = ball_loop.run_loop(
        state, prog, max_epochs=max_epochs, n_batches=n_batches, n_val_batches=n_val_batches, batches=batches,
        step=step, validate=validate, save_mid=save_mid, end_epoch=end_epoch, deadline=deadline,
        wall_exceeded=wall_exceeded, save_every_s=save_every_s, stop_after_epoch=stop_after_epoch, stop_at=stop_at)
    vram_update()
    if res.status == "complete":
        state["stop_reason"] = res.reason or state.get("stop_reason") or f"{max_epochs} épocas"
        return finish("complete")
    return finish("partial")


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
    if getattr(a, "rule", None) != "v2":  # antes de importar torch: la sonda vieja ya no vale
        raise ValueError("`probe` exige `--rule v2` (la regla de la sonda vieja, sólo memoria asignada, no vale)")
    spec = get_spec(a.model)
    b03.check_train_host(a.fold, spec.name, getattr(a, "host", None))  # antes de importar torch ni crear nada
    info = probe(spec, a.data, a.fold, a.out, seed=a.seed)
    print(f"probe {spec.name}: lote {info['batch']} (reservado {info['vram_reserved_mb']}, asignado {info['vram_peak_mb']} "
          f"MB; {info['reason']})")
    expect = getattr(a, "expect", None)
    if info["batch"] and expect is not None and info["batch"] != expect:
        print(f"probe {spec.name}: se esperaba lote {expect} y salió {info['batch']}; probe.json escrito, fin con 1")
        return 1
    return 0 if info["batch"] else 1


def cmd_train(a) -> int:
    spec = get_spec(a.model)
    host = b03.check_train_host(a.fold, spec.name, getattr(a, "host", None))  # antes de leer ningún dato
    gt = pt100_ball.load_ball(a.gt)
    b03.require_full_labels(pt100_ball.labeled_range(gt, gt.hi + 1), a.clip)  # antes de leer caché o pesos
    check = json.loads(Path(a.gt_check).read_text(encoding="utf-8"))
    doc = run_train(spec, data=a.data, out=a.out, fold=a.fold, clip=a.clip, gt_path=a.gt, gt_check=check,
                    manifest_path=a.manifest, seed=a.seed, resume=a.resume, deadline=_deadline(a),
                    max_epochs=a.max_epochs, patience=a.patience, workers=a.workers, host=host)
    del gt
    last = doc["curves"][-1] if doc["curves"] else {}
    print(f"train {spec.name}: {doc['status']} épocas {doc['epochs_done']} mejor época {doc['epoch_chosen']} "
          f"val F1@8 {doc['best_val_f1']} (última {last.get('val_f1_8px')})")
    if doc.get("val_collapse"):
        print(f"train {spec.name}: {doc.get('stop_reason')}")
    return ball_loop.train_exit_code(doc)
