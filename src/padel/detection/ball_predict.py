"""Inferencia de B-03 (T-140): candidatos por fotograma, latencia y VRAM. `torch`, OpenCV y Ultralytics son perezosos.

`predict` (GPU) no elige la pelota: escribe hasta 5 candidatos `(u, v, score)` por fotograma en píxeles originales; el
umbral, el tracker y las métricas son de CPU (`padel.bench.b03_cli score`). Las piezas de datos compartidas con el
entrenamiento (caché, ventanas, entrada de la red) viven aquí: `ball_train` las importa.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import b03, b03_result, pt100_ball
from padel.detection import ball_heatmap, ball_loop, st_io
from padel.detection.ball_heatmap import MAX_CANDIDATES, Letterbox
from padel.detection.ball_models import Spec

CACHE_W, CACHE_H = 1280, 720
PAD = 114  # gris del relleno del letterbox (como Ultralytics)
SRC_SIZE = (1920, 1080)
YOLO_CONF = 0.05
LATENCY_REPS = 3
LATENCY_FRAMES_CUT = b03.LATENCY_FRAMES
LATENCY_MARGIN = 1.25  # las repeticiones de latencia sólo empiezan si caben con este margen
EXIT_PARTIAL = 10
CHUNK = ball_loop.CHUNK  # fotogramas que se cargan a memoria (sin cronometrar) antes de medir la latencia
PART = "candidates_test.part.jsonl.gz"  # avance de `predict` en la carpeta del modelo (12g)
# Lo que `train` y `predict` copian en la carpeta del modelo (12d) y `score` puede leer de ella; `_discard` lo aparta.
COPIES = ("train_status.json", "candidates_val.jsonl.gz", "candidates_test.jsonl.gz", "latency.json", "vram.json", PART)


# --- caché ---------------------------------------------------------------------------------------------------------
@dataclass
class Cache:
    """Fotogramas de un clip reescalados a 1 280 px de ancho (JPEG q95) con su índice (cortes, SHA-256)."""

    dir: Path
    index: dict[str, Any]

    @classmethod
    def load(cls, data: str | Path, clip: str) -> Cache:
        d = Path(data) / "b03" / "cache" / clip
        try:
            index = json.loads((d / "index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"no hay caché completa de {clip!r}: ejecuta `b03 cache` ({e})") from e
        return cls(d, index)

    @property
    def n_frames(self) -> int:
        return int(self.index["n_frames"])

    @property
    def cuts(self) -> list[int]:
        return [int(c) for c in self.index.get("cuts", [])]

    @property
    def src_size(self) -> tuple[int, int]:
        return tuple(self.index.get("src_size", SRC_SIZE))  # type: ignore[return-value]

    def read(self, i: int) -> np.ndarray:
        import cv2

        img = cv2.imread(str(self.dir / "frames" / f"{i:06d}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"falta el fotograma {i} de la caché {self.dir.name}")
        return img

    def background(self) -> np.ndarray | None:
        import cv2

        p = self.dir / self.index["bg"] if self.index.get("bg") else None
        return None if p is None else cv2.imread(str(p), cv2.IMREAD_COLOR)

    def sha256(self) -> str:
        return hashlib.sha256((self.dir / "index.json").read_bytes()).hexdigest()


def input_box(spec: Spec) -> Letterbox:
    """Letterbox de la imagen de la caché (1280×720) a la entrada de la red."""
    return Letterbox(CACHE_W, CACHE_H, spec.width, spec.height)


def original_box(spec: Spec, src: tuple[int, int] = SRC_SIZE) -> Letterbox:
    """Letterbox de la imagen original (coordenadas de la GT y de los candidatos) a la entrada de la red."""
    return Letterbox(src[0], src[1], spec.width, spec.height)


def prep_frame(img_bgr: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Imagen de la caché → lienzo `(H, W, 3)` uint8 BGR de la entrada (reescalado por área + relleno gris)."""
    import cv2

    cw, ch = lb.content
    if (cw, ch) != (img_bgr.shape[1], img_bgr.shape[0]):
        img_bgr = cv2.resize(img_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
    canvas = np.full((lb.dst_h, lb.dst_w, 3), PAD, np.uint8)
    ox, oy = lb.offset
    canvas[oy : oy + ch, ox : ox + cw] = img_bgr
    return canvas


def to_chw(canvas: np.ndarray) -> np.ndarray:
    """Lienzo BGR uint8 → `(3, H, W)` float32 RGB en [0, 1]."""
    return np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0


def window_array(canvases: list[np.ndarray], bg: np.ndarray | None, temporal: bool) -> np.ndarray:
    """Entrada de la red: 3 fotogramas (t−1, t, t+1) + fondo opcional apilados en canales; YOLO sólo el central."""
    if not temporal:
        return to_chw(canvases[1])
    parts = [to_chw(c) for c in canvases]
    if bg is not None:
        parts.append(to_chw(bg))
    return np.concatenate(parts, axis=0)


class InferSet:
    """Ventanas de los fotogramas `indices` (nivel de módulo: `DataLoader` con *spawn* en Windows). Sin etiquetas."""

    def __init__(self, cache_dir: str, index: dict[str, Any], indices, spec: Spec):
        self.cache = Cache(Path(cache_dir), index)
        self.indices = [int(i) for i in indices]
        self.spec = spec
        self.lb = input_box(spec)
        bg = self.cache.background() if spec.bg else None
        self.bg = None if bg is None else prep_frame(bg, self.lb)
        if spec.bg and self.bg is None:
            raise ValueError("el modelo usa fondo mediano y la caché no lo tiene")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int):
        t = self.indices[k]
        if self.spec.temporal:
            cv = [prep_frame(self.cache.read(i), self.lb) for i in (t - 1, t, t + 1)]
        else:
            cv = [None, prep_frame(self.cache.read(t), self.lb), None]
        return t, window_array(cv, self.bg, self.spec.temporal)


# --- salida de la red → candidatos ---------------------------------------------------------------------------------
def decode_output(spec: Spec, out, lb_orig: Letterbox) -> list[list[tuple[float, float, float]]]:
    """Candidatos `(u, v, score)` en píxeles originales por elemento del lote."""
    import torch

    if spec.kind == "yolo":
        try:  # perezoso; en 8.4 la NMS se movió de `ops` a `nms`
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:
            from ultralytics.utils.ops import non_max_suppression

        y = out[0] if isinstance(out, (list, tuple)) else out
        dets = non_max_suppression(y.float(), conf_thres=YOLO_CONF, iou_thres=0.7, max_det=20)
        res: list[list[tuple[float, float, float]]] = []
        for d in dets:
            d = d.detach().cpu().numpy()
            d = d[np.argsort(-d[:, 4], kind="stable")[:MAX_CANDIDATES]]
            if len(d) == 0:
                res.append([])
                continue
            # cajas en coordenadas de borde: el centro del píxel (j, i) es (j, i) (convención única) → −½
            ctr = np.stack([(d[:, 0] + d[:, 2]) / 2 - 0.5, (d[:, 1] + d[:, 3]) / 2 - 0.5], axis=1)
            orig = lb_orig.to_original(ctr)
            res.append([(float(orig[k, 0]), float(orig[k, 1]), float(d[k, 4])) for k in range(len(d))])
        return res
    with torch.no_grad():
        heat = torch.sigmoid(out[:, 1].float()).cpu().numpy()
    return [ball_heatmap.decode(h, lb_orig) for h in heat]


def forward_logits(spec: Spec, net, x, amp: bool):
    import torch

    with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
        return net(x)


# --- pesos ---------------------------------------------------------------------------------------------------------
def state_to_numpy(net) -> dict[str, np.ndarray]:
    out = {}
    for k, v in net.state_dict().items():
        a = v.detach().cpu().numpy()
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        out[k] = a
    return out


def load_numpy_state(net, tensors: dict[str, np.ndarray]) -> None:
    import torch

    ref = net.state_dict()
    sd = {}
    for k, v in tensors.items():
        t = torch.from_numpy(np.array(v))
        if k in ref and ref[k].dtype == torch.bool:
            t = t.to(torch.bool)
        sd[k] = t
    net.load_state_dict(sd, strict=True)


def load_weights_into(net, weights: str | Path) -> str:
    """Carga pesos publicables **sólo** por `model_card.load_weights(modo investigación)` y `st_io` (sin pickle)."""
    from padel import model_card

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", model_card.ModelCardWarning)
        lw = model_card.load_weights(weights, mode="research")
    tensors, _meta = st_io.parse(lw.data)
    load_numpy_state(net, tensors)
    return lw.sha256


# --- inferencia por lotes (validación y bloques) -------------------------------------------------------------------
def pick_device(want: str | None = None):
    import torch

    return torch.device(want or ("cuda" if torch.cuda.is_available() else "cpu"))


def infer_indices(
    spec: Spec, net, cache: Cache, indices, *, batch: int = 8, device=None, workers: int = 0, amp: bool | None = None,
    health: dict[str, Any] | None = None, bn_train: bool = False,
) -> dict[int, list[tuple[float, float, float]]]:
    """Candidatos de los fotogramas `indices` (ventana ya válida) con la red en modo evaluación, por lotes en orden.
    Con `health` (T-286) acumula por ventana los valores no finitos de la salida de la cabeza y su confianza máxima
    (`b03.health_add`), más `frames_with_cand_ge_0_1` (ventanas con algún candidato decodificado de score ≥ 0,1)."""
    import torch

    device = device or pick_device()
    amp = (device.type == "cuda") if amp is None else amp
    ds = InferSet(str(cache.dir), cache.index, indices, spec)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                                     persistent_workers=False, collate_fn=_collate_infer)
    lb_orig = original_box(spec, cache.src_size)
    net.eval()
    if bn_train:  # sólo para la autoprueba: estadísticos del lote en BatchNorm, el resto en evaluación
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.train()
    out: dict[int, list] = {}
    for ts, x in dl:
        raw = forward_logits(spec, net, x.to(device, non_blocking=True), amp)
        res = decode_output(spec, raw, lb_orig)
        if health is not None:
            _accumulate_health(health, spec, raw, res)
        out.update(zip(ts, res, strict=True))
    return out


def head_health(spec: Spec, out) -> list[tuple[int, float | None, int | None]]:
    """Por ventana del lote: `(no finitos en la salida decodificada, confianza máxima sobre finitos o None, no finitos en
    las salidas crudas por nivel o None si el modelo no las devuelve)`. YOLO: canal de clase de `y`; mapas de calor:
    sigmoide del mapa central."""
    import torch

    raw_nf = None
    if spec.kind == "yolo":
        y = out[0] if isinstance(out, (list, tuple)) else out
        if isinstance(out, (list, tuple)) and len(out) > 1 and isinstance(out[1], (list, tuple)):
            raw_nf = sum((~torch.isfinite(t.float())).flatten(1).sum(1) for t in out[1] if hasattr(t, "flatten"))
        score = y.float()[:, 4]
        nf = (~torch.isfinite(y.float())).flatten(1).sum(1)
    else:
        score = torch.sigmoid(out[:, 1].float())
        nf = (~torch.isfinite(out.float())).flatten(1).sum(1)
    fin = torch.isfinite(score)
    top = torch.where(fin, score, torch.full_like(score, float("-inf"))).flatten(1).amax(1)
    anyfin = fin.flatten(1).any(1)
    res = []
    for i in range(len(nf)):
        res.append((int(nf[i]), float(top[i]) if bool(anyfin[i]) else None,
                    None if raw_nf is None else int(raw_nf[i])))
    return res


def _accumulate_health(health: dict[str, Any], spec: Spec, raw, cands) -> None:
    for (nf, top, raw_nf), c in zip(head_health(spec, raw), cands, strict=True):
        b03.health_add(health, nf, top)
        if raw_nf is not None:
            health["nonfinite_raw"] = health.get("nonfinite_raw", 0) + raw_nf
        if any(x[2] >= b03.HEALTH_SCORE for x in c):
            health["frames_with_cand_ge_0_1"] = health.get("frames_with_cand_ge_0_1", 0) + 1


def _collate_infer(items):
    import torch

    return [t for t, _ in items], torch.from_numpy(np.stack([a for _, a in items]))


# --- evaluación de validación (elección del checkpoint) -------------------------------------------------------------
VAL_GRID = tuple(round(0.05 * k, 2) for k in range(2, 20))  # 0,10 … 0,95


def val_split(gt: pt100_ball.BallGT, cache: Cache, cands: dict[int, Any], blocks: list[tuple[int, int]],
              window: np.ndarray) -> b03_result.Split:
    """`Split` de validación: los bloques con la GT del partido de entrenamiento; sin ventana → `None` (cuenta como FN)."""
    lst, usable = gt.to_list(cache.n_frames)
    full = {f: (cands.get(f) if window[f] else None) for a, b in blocks for f in range(a, b)}
    return b03_result.Split(gt=lst, usable=usable, cands=full, segments=list(blocks), height=cache.src_size[1],
                            cuts=cache.cuts)


def best_f1(split: b03_result.Split, grid=VAL_GRID) -> dict[str, Any]:
    """Selección cruda, umbral F1-óptimo en `grid` (criterio de elección del checkpoint, diseño T-140)."""
    def ev(t: float) -> dict[str, Any]:
        picks = b03_result.run_selection(split, "raw", t)
        gt, pred, use = b03_result._vectors(split, picks)
        return b03.split_counts(gt, pred, split.height, 8.0, use)["all"]

    res = b03.choose_thresholds(list(grid), ev)["f1opt"]
    return {"f1": res.get("f1"), "precision": res.get("precision"), "recall": res.get("recall"),
            "threshold": res.get("threshold")}


# --- latencia por fotograma real (paso 1, lote 1) --------------------------------------------------------------------
class PassPartial(Exception):
    """`predict --split test` no acaba en esta tanda: lo hecho queda en `PART` y la orden sale con 10 (12g)."""


def timed_pass(
    spec: Spec, net, cache: Cache, window: np.ndarray, *, device, amp: bool, start: int = 0, limit: int | None = None,
    deadline: float | None = None, on_chunk=None,
) -> tuple[dict[int, list], list[float]]:
    """Recorrido de los fotogramas `[start, limit)` del clip con lote 1 y paso 1. Latencia por fotograma (ms): desde el
    fotograma ya en memoria hasta los candidatos (reescalado del que llega, normalización, forward, sincronización CUDA y
    decodificación); sin disco ni decodificación de vídeo. Los fotogramas sin ventana no se miden."""
    import torch

    n = cache.n_frames if limit is None else min(limit, cache.n_frames)
    lb_in, lb_orig = input_box(spec), original_box(spec, cache.src_size)
    bgc = None
    if spec.bg:
        bg = cache.background()
        bgc = None if bg is None else prep_frame(bg, lb_in)
    cands: dict[int, list] = {}
    lat: list[float] = []
    net.eval()
    t_pass = time.monotonic()
    for c0 in range(start, n, CHUNK):
        c1 = min(n, c0 + CHUNK)
        if on_chunk is not None and c0 > start:
            on_chunk(c0 - start, time.monotonic() - t_pass)  # hechos en esta pasada (el primer trozo da la estimación)
        lo, hi = max(0, c0 - 1), min(cache.n_frames, c1 + 1)
        mem = {i: cache.read(i) for i in range(lo, hi)}  # sin cronometrar
        prepped: dict[int, np.ndarray] = {}
        for t in range(c0, c1):
            if not window[t]:
                cands[t] = None  # type: ignore[assignment]
                continue
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("tiempo agotado durante la pasada de latencia")
            t0 = time.perf_counter()
            for i in ((t - 1, t, t + 1) if spec.temporal else (t,)):
                if i not in prepped:
                    prepped[i] = prep_frame(mem[i], lb_in)
            cv = [prepped.get(t - 1), prepped[t], prepped.get(t + 1)]
            x = torch.from_numpy(window_array(cv, bgc, spec.temporal))[None].to(device)
            res = decode_output(spec, forward_logits(spec, net, x, amp), lb_orig)[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000.0)
            cands[t] = res
            for old in [k for k in prepped if k < t - 1]:
                del prepped[old]
    return cands, lat


def predict_val(spec: Spec, net, cache: Cache, *, batch: int = 16, device=None, workers: int = 0,
                val_kw: dict[str, int] | None = None) -> dict[int, list | None]:
    """Candidatos de los bloques de validación del partido de entrenamiento (sin latencia)."""
    n = cache.n_frames
    window = b03.windows_ok(n, cache.cuts) if spec.temporal else np.ones(n, dtype=bool)
    blocks = b03.validation_blocks(n, **(val_kw or {}))["val"]
    want = [f for a, b in blocks for f in range(a, b)]
    done = infer_indices(spec, net, cache, [f for f in want if window[f]], batch=batch, device=device, workers=workers)
    return {f: (done.get(f) if window[f] else None) for f in want}


def code_sha256(root: Path | None = None) -> str:
    """SHA-256 de los `*.py` del paquete `padel` instalado (ruta relativa y contenido, ordenados por ruta). Cambia con
    cualquier cambio de código, también sin commit, y no con un diario (R-c, T-289)."""
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    h = hashlib.sha256()
    for rel, path in sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*.py")):
        data = path.read_bytes()
        h.update(f"{rel}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


def load_part(part: Path, header: dict[str, Any]) -> dict[int, list | None]:
    """Candidatos guardados por una pasada anterior. Otra cabecera (pesos, vídeo, clip, cortes…) o un fichero ilegible →
    `{}`: se empieza de cero."""
    if not part.is_file():
        return {}
    try:
        head, cands, _sha = b03_result.read_candidates(part)
    except Exception as e:  # noqa: BLE001  (gzip, zlib, JSON o forma: da igual, no se usa)
        print(f"predict: {part.name} ilegible ({type(e).__name__}), se empieza de cero")
        return {}
    want = json.loads(json.dumps(header))
    if head != want:
        absent = object()
        fields = sorted(k for k in set(head) | set(want) if head.get(k, absent) != want.get(k, absent))
        print(f"predict: {part.name} es de otra ejecución (otra cabecera: {', '.join(fields)}), se empieza de cero")
        return {}
    return cands


def part_environment(device) -> dict[str, str | None]:
    """Entorno que va en la cabecera del `.part`: nombre de la GPU (o `cpu`) y versiones de torch y CUDA (`None` si no las
    hay). Con cualquiera distinto, la pasada empieza de cero (T-292)."""
    try:
        import torch
    except ImportError:
        torch = None
    return {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch": None if torch is None else str(torch.__version__),
            "cuda": None if torch is None else torch.version.cuda}


def part_header_of(header: dict[str, Any], cache: Cache, device) -> dict[str, Any]:
    """Cabecera del `.part`: la de los candidatos más las huellas de código y caché y el entorno."""
    return {**header, "code_sha256": code_sha256(), "cache_sha256": cache.sha256(), **part_environment(device)}


def resumable_pass(
    spec: Spec, net, cache: Cache, window: np.ndarray, *, device, amp: bool, part_header: dict[str, Any], part: Path,
    deadline: float | None = None, stop_after: int | None = None, chunk: int = ball_loop.CHUNK,
) -> ball_loop.PassResult:
    """El tramo reanudable de la pasada de test (lote 1, paso 1): sigue desde `part` si su cabecera es `part_header` y va
    guardando ahí. Lo usan `predict_test` y `check-resume`."""
    return ball_loop.run_pass(
        cache.n_frames, load_part(part, part_header),
        infer=lambda fr: timed_pass(spec, net, cache, window, device=device, amp=amp, start=fr[0], limit=fr[-1] + 1)[0],
        save=lambda c: st_io.write_atomic(part, b03_result.dump_candidates(part_header, c)), clock=time.monotonic,
        deadline=deadline, stop_after=stop_after, chunk=chunk)


def predict_test(spec: Spec, net, cache: Cache, *, device, header: dict[str, Any], part: Path,
                 deadline: float | None = None) -> tuple[dict[int, list], dict]:
    """Candidatos del clip de test (lote 1, paso 1), reanudables por trozos desde `part`, y después la latencia: 3
    repeticiones de los primeros 5 400 fotogramas, seguidas y en este proceso, y la VRAM pico. Sin tiempo para acabar
    → `PassPartial` con lo hecho ya guardado.

    La cabecera de `part` es `header` más `code_sha256`, `cache_sha256`, `device`, `torch` y `cuda`: otro código, otra
    caché u otro entorno empiezan de cero, otro commit con el mismo código no (R-c). `info["stamp"]` lleva las huellas de
    código y caché y la de los pesos."""
    part_header = part_header_of(header, cache, device)
    stamp = {k: part_header[k] for k in ("weights_sha256", "code_sha256", "cache_sha256")}
    n = cache.n_frames
    amp = device.type == "cuda"
    window = b03.windows_ok(n, cache.cuts) if spec.temporal else np.ones(n, dtype=bool)
    if amp:
        import torch

        torch.cuda.reset_peak_memory_stats()

    def pass_(**kw):
        return timed_pass(spec, net, cache, window, device=device, amp=amp, **kw)

    res = resumable_pass(spec, net, cache, window, device=device, amp=amp, part_header=part_header, part=part,
                         deadline=deadline)
    if res.status != "complete":
        raise PassPartial(f"pasada de test a medias: {len(res.cands)}/{n} fotogramas guardados; relanza el mismo plan")

    limit = min(n, LATENCY_FRAMES_CUT)
    total = LATENCY_REPS * limit

    def require_fit(elapsed_s: float, done: int, pending: int) -> None:
        remaining = deadline - time.monotonic()
        fits, est = b03.pass_fits(elapsed_s, done, pending, remaining, LATENCY_MARGIN)
        if not fits:
            need = int(np.ceil(est / 60.0)) + 15  # como `M_test` del diseño T-286: +15 min de arranque, caché y score
            raise PassPartial(f"la latencia no cabe: estimada {est / 60:.0f} min, quedan {remaining / 60:.0f} min; "
                              f"candidatos guardados, relanza en una tanda de >= {need} min")

    checked = deadline is None
    if deadline is not None:
        if time.monotonic() >= deadline - ball_loop.RESERVE_S:
            raise PassPartial("sin tiempo para la latencia; candidatos guardados, relanza el mismo plan")
        # con menos de un trozo (la cola del clip al reanudar) el coste fijo domina los s/fotograma: no sirve de medida
        if res.inferred >= ball_loop.CHUNK:  # hay medida de este proceso: se decide antes de empezar
            require_fit(res.seconds, res.inferred, total)
            checked = True

    def first_chunk(done: int, elapsed_s: float) -> None:
        """Si la pasada midió menos de un trozo (venía de `part`), se decide tras el primer trozo de la latencia."""
        nonlocal checked
        if not checked:
            checked = True
            require_fit(elapsed_s, done, total - done)

    ref = {f: c for f, c in res.cands.items() if f < limit}
    reps: list[list[float]] = []
    nondet = 0
    try:
        for _ in range(LATENCY_REPS):
            c_i, l_i = pass_(limit=limit, deadline=deadline, on_chunk=first_chunk)
            reps.append(l_i)
            nondet = max(nondet, _same(ref, c_i))
    except TimeoutError as e:
        raise PassPartial(f"{e}; candidatos guardados, relanza el mismo plan") from e
    peak = None
    if amp:
        peak = torch.cuda.max_memory_allocated() / 2**20
    info = {
        "stamp": stamp,
        "latency": {"repetitions_ms": [[round(x, 4) for x in r] for r in reps], "scope": f"primeros {limit} fotogramas",
                    "unit": "ms por fotograma real, lote 1, paso 1, sin disco ni decodificación de vídeo",
                    "nondeterministic_frames": nondet, "frames_in_pass": len(reps[0])},
        "vram": {"peak_mb": peak, "scope": "inferencia, lote 1", "host": "pc3080" if amp else "cpu"},
    }
    return res.cands, info


def cmd_predict(a) -> int:
    import json as _json

    from padel.bench import b03_result as r
    from padel.detection import ball_train as bt

    spec = bt.get_spec(a.model)
    gt = pt100_ball.load_ball(a.gt)
    if a.split == "val":  # antes de leer caché o pesos
        b03.require_full_labels(pt100_ball.labeled_range(gt, gt.hi + 1), a.clip)
    cache = Cache.load(a.data, a.clip)
    check = _json.loads(Path(a.gt_check).read_text(encoding="utf-8"))
    r.require_gt_check(check, video_sha256=cache.index["video_sha256"], gt_sha256=gt.sha256)
    device = pick_device()
    from padel.detection.ball_models import build_net

    net = build_net(spec)
    mdir = bt.model_dir(a.data, a.fold, spec, a.seed)
    wsha = load_weights_into(net, mdir / bt.WEIGHTS)
    net.to(device).eval()
    deadline = None if a.max_minutes is None else time.monotonic() + float(a.max_minutes) * 60.0
    out = Path(a.out)
    header = {"clip": a.clip, "n_frames": cache.n_frames, "image_size": list(cache.src_size),
              "video_sha256": cache.index["video_sha256"], "cuts": cache.cuts, "split": a.split, "model": spec.name,
              "weights_sha256": wsha}
    if a.split == "val":
        cands = predict_val(spec, net, cache, device=device, workers=a.workers)
        name = "candidates_val.jsonl.gz"
    else:
        try:
            cands, info = predict_test(spec, net, cache, device=device, header=header, part=mdir / PART,
                                       deadline=deadline)
        except PassPartial as e:
            print(f"predict test {spec.name}: {e}")
            return EXIT_PARTIAL
        name = "candidates_test.jsonl.gz"
    data = r.dump_candidates(header, cands)
    if a.split == "test":  # `latency.json` y `vram.json` quedan atados a estos candidatos: `score` lo comprueba
        stamp = {**info["stamp"], "candidates_sha256": hashlib.sha256(data).hexdigest()}
        for folder in (out, mdir):
            bt._write_json(folder / "latency.json", {**info["latency"], **stamp})
            bt._write_json(folder / "vram.json", {**info["vram"], **stamp})
    for folder in (out, mdir):  # `candidates_test`, el último: su presencia en la carpeta del modelo cierra la copia
        st_io.write_atomic(folder / name, data)
    if a.split == "test":
        (mdir / PART).unlink(missing_ok=True)
    print(f"predict {a.split} {spec.name}: {len(cands)} fotogramas → {name}")
    return 0


def _same(a: dict[int, list], b: dict[int, list], tol: float = 1e-3) -> int:
    """Fotogramas cuyos candidatos difieren entre dos pasadas (> `tol` px, un valor no finito o de otro número)."""
    bad = 0
    for f, ca in a.items():
        cb = b.get(f)
        if (ca is None) != (cb is None) or (ca is not None and len(ca) != len(cb)):
            bad += 1
            continue
        if ca is not None and any(not abs(x - y) <= tol  # así NaN también cuenta
                                  for p, q in zip(ca, cb, strict=True) for x, y in zip(p, q, strict=True)):
            bad += 1
    return bad
