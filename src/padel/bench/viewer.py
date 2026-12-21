"""Visor local de benchmark de detección (T-273, ADR-037): generador del JSON que lee `web/bench_viewer/`.

Dos piezas. Esta (Python, CPU, stdlib + numpy) lee la GT de pelota y la predicción de un resultado de
`bench run`, **clasifica cada fotograma** con la regla de `padel.bench.ball` (distancia normalizada a 1080p y
`d ≤ τ`) y escribe **un JSON** de coordenadas, clases, lista de fallos y recuentos. Nunca abre el vídeo ni escribe
píxeles. La otra (`web/bench_viewer/`) sólo presenta ese JSON sobre el vídeo: no clasifica ni calcula distancias.

Clases por fotograma evaluado (las de `ball_counts`): `missed` («no vista», GT sin predicción), `false_positive`
(predicción sin GT), `large_error` (las dos, a más de τ), `tp` (acierto, `d ≤ τ`) y `tn` (sin pelota). A cada τ,
`missed + large_error = Σ FN` y `false_positive + large_error = Σ FP` de `ball_counts`, exactos.

Uso, con un resultado de `bench run --keep-work DIR` (`pred.jsonl`/`gt.jsonl` del clip) o con la GT de PT100:

    python -m padel.bench.viewer --gt DIR/gt.jsonl --pred DIR/pred.jsonl --out runs/viewer/clip.json
    python -m padel.bench.viewer --gt t1_ball.json --pred pred.jsonl.gz --out runs/viewer/m.json \\
        --range 0:21473          # M: sólo el tramo etiquetado (labeled-range/v1 de T-140)

`bench run --keep-work` numera los fotogramas desde 0 dentro de cada clip: para verlo contra el vídeo del clip se pasa
como desplazamiento el primer fotograma del clip (`--gt-offset`, `--pred-offset`; fotograma del vídeo = fichero +
desplazamiento). La salida se escribe fuera del árbol versionado o en una ruta ignorada por git (`runs/viewer/…`).
Después se abre `web/bench_viewer/index.html` desde `file://` y se eligen el JSON y el vídeo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import ball as ballm
from padel.bench import pt100
from padel.detections_io import DetectionsHeader, iter_detections
from padel.types import FrameDetections

SCHEMA = "padel-bench-viewer/v1"
GT_FORMATS = ("detections", "pt100-ball")
GT_STATES = ("point", "empty", "ambiguous", "unlabeled", "absent")
FAILURE_KINDS = ("missed", "false_positive", "large_error")
CODES = ("tp", "tn", "missed", "false_positive", "large_error", "not_evaluated")
CLASS_LABELS = {"missed": "no vista", "false_positive": "falso positivo", "large_error": "error grande"}
CODE_LABELS = {"tp": "acierto", "tn": "sin pelota", "missed": "no vista", "false_positive": "falso positivo",
               "large_error": "error grande", "not_evaluated": "no evaluado"}
NAME_MAX = 128
DEFAULT_TAU = 8.0


# ------------------------------------------------------------------------------------------ regla


def classify(gt: Sequence, pred: Sequence, image_height: int, tau: float) -> tuple[list[str], np.ndarray]:
    """Clase de cada fotograma (códigos de `CODES` sin `not_evaluated`) y distancia normalizada a 1080p.

    `gt`/`pred`: listas de `(u, v)` o `None` como en `ball_counts`; la regla es la suya (`d ≤ τ` es acierto).
    """
    has_gt, has_pr, d = ballm.ball_distances(gt, pred, image_height)
    codes: list[str] = []
    for k in range(len(has_gt)):
        if has_gt[k] and has_pr[k]:
            codes.append("tp" if d[k] <= tau else "large_error")
        elif has_gt[k]:
            codes.append("missed")
        elif has_pr[k]:
            codes.append("false_positive")
        else:
            codes.append("tn")
    return codes, d


# --------------------------------------------------------------------------------------- lectores


@dataclass
class GtFrame:
    state: str  # point | empty | ambiguous | unlabeled
    ball: tuple[float, float] | None
    boxes: list[list[float]] = field(default_factory=list)


@dataclass
class GtData:
    fmt: str
    frames: dict[int, GtFrame]  # número de fotograma del fichero
    fps: float | None  # None: la GT no lo trae (pt100-ball)
    image_size: tuple[int, int]

    @classmethod
    def from_detections(cls, header: DetectionsHeader, frames: Sequence[FrameDetections]) -> GtData:
        out = {}
        for f in frames:
            if f.frame in out:
                raise ValueError(f"la GT repite el fotograma {f.frame}")
            out[f.frame] = GtFrame("point" if f.ball is not None else "empty",
                                   (f.ball.u, f.ball.v) if f.ball is not None else None,
                                   [list(p.bbox) for p in f.players])
        return cls("detections", out, header.fps, tuple(header.image_size))


def _finite(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _check_finite(name: str, fd: FrameDetections) -> None:
    fields: list[tuple[str, Any]] = []
    if fd.ball is not None:
        fields += [("ball.u", fd.ball.u), ("ball.v", fd.ball.v)]
    for j, p in enumerate(fd.players):
        fields += [(f"players[{j}].bbox[{k}]", x) for k, x in enumerate(p.bbox)]
    for fname, v in fields:
        if not _finite(v):
            raise ValueError(f"{name}, fotograma {fd.frame}: {fname} no finito ({v!r}); un hueco es `ball: null`")


def _read_detections_file(path: Path) -> tuple[DetectionsHeader, list[FrameDetections]]:
    header, stream = iter_detections(path)
    with stream:
        frames = list(stream)
    for fd in frames:
        _check_finite(path.name, fd)
    return header, frames


def load_pred(path: str | Path) -> tuple[DetectionsHeader, list[FrameDetections]]:
    """Predicción: `detections.jsonl[.gz]` (contrato de `bench run`), con coordenadas finitas."""
    return _read_detections_file(Path(path))


def _read_pt100_ball(path: Path) -> GtData:
    """Lector provisional de `*_ball.json`; un campo ausente o de tipo erróneo es `ValueError` con el fichero."""
    try:
        return _parse_pt100_ball(path)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{path.name}: COCO incompleto o mal formado ({type(e).__name__}: {e})") from e
    except ValueError as e:
        if path.name in str(e):
            raise
        raise ValueError(f"{path.name}: COCO mal formado ({e})") from e


def _parse_pt100_ball(path: Path) -> GtData:
    """Lector de `*_ball.json` (COCO de PT100). Provisional: se sustituye por `pt100_ball.load_ball` al mergear
    T-140 (ADR-037); las reglas son las de ese lector."""
    name = path.name
    try:
        with open(path, encoding="utf-8") as fh:
            coco = json.load(fh)
    except json.JSONDecodeError as e:
        raise ValueError(f"{name}: no es JSON ({e})") from e
    try:
        cats = {int(c["id"]): str(c["name"]) for c in coco["categories"]}
        images = coco["images"]
        anns = coco["annotations"]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{name}: no es un COCO válido ({e!r})") from e
    ball_ids = {i for i, n in cats.items() if n.casefold() == "ball"}
    if not ball_ids:
        raise ValueError(f"{name}: sin categoría `ball` (hay {sorted(cats.values())})")
    idx_of: dict[int, int] = {}
    seen: dict[int, int] = {}
    for im in images:
        size = (int(im["width"]), int(im["height"]))
        if size != pt100.EXPECTED_IMAGE_SIZE:
            raise ValueError(f"{name}: image_size {size} ≠ {pt100.EXPECTED_IMAGE_SIZE} (imagen {im['id']})")
        iid = int(im["id"])
        k = pt100.frame_index(str(im.get("file_name", "")), iid)
        if k in seen:
            raise ValueError(f"{name}: dos imágenes con el mismo índice de fotograma {k} (ids {seen[k]} y {iid})")
        seen[k] = iid
        idx_of[iid] = k
    boxes: dict[int, list[tuple[float, float, float, float]]] = {k: [] for k in idx_of.values()}
    for a in anns:
        if int(a["category_id"]) not in ball_ids:
            raise ValueError(f"{name}: anotación {a.get('id')} de otra categoría ({a['category_id']})")
        iid = int(a["image_id"])
        if iid not in idx_of:
            raise ValueError(f"{name}: anotación {a.get('id')} de una imagen inexistente ({iid})")
        x, y, w, h = (float(v) for v in a["bbox"])
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"{name}: anotación {a.get('id')} con caja no finita")
        b = (x, y, w, h)
        if b not in boxes[idx_of[iid]]:
            boxes[idx_of[iid]].append(b)
    frames: dict[int, GtFrame] = {}
    for k, bs in boxes.items():
        if not bs:
            frames[k] = GtFrame("empty", None)
        elif len(bs) == 1:
            x, y, w, h = bs[0]
            frames[k] = GtFrame("point", (x + w / 2, y + h / 2))
        else:
            frames[k] = GtFrame("ambiguous", None)
    if frames:
        for k in range(min(frames), max(frames) + 1):
            frames.setdefault(k, GtFrame("unlabeled", None))
    return GtData("pt100-ball", dict(sorted(frames.items())), None, pt100.EXPECTED_IMAGE_SIZE)


def guess_gt_format(path: str | Path) -> str:
    n = Path(path).name
    if n.endswith((".jsonl", ".jsonl.gz")):
        return "detections"
    if n.endswith("_ball.json"):
        return "pt100-ball"
    raise ValueError(f"{n}: formato de GT no reconocido por el nombre; usa --gt-format {{{'|'.join(GT_FORMATS)}}}")


def load_gt(path: str | Path, fmt: str | None = None) -> GtData:
    """GT de pelota (y de jugadores si el formato las trae). `fmt`: `detections` o `pt100-ball` (por el nombre)."""
    path = Path(path)
    fmt = fmt or guess_gt_format(path)
    if fmt == "detections":
        header, frames = _read_detections_file(path)
        return GtData.from_detections(header, frames)
    if fmt == "pt100-ball":
        return _read_pt100_ball(path)
    raise ValueError(f"formato de GT desconocido: {fmt!r}")


# ------------------------------------------------------------------------------------------ build


def _tau_key(tau: float) -> str:
    return f"{tau:g}"


def _r3(x: float) -> float:
    return round(float(x), 3)


def parse_range(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+):(\d+)", text.strip())
    if not m:
        raise ValueError(f"--range debe ser A:B con enteros ≥ 0, no {text!r}")
    a, b = int(m.group(1)), int(m.group(2))
    if b <= a:
        raise ValueError(f"--range {text}: vacío (B debe ser > A)")
    return a, b


def build(gt: GtData, pred_header: DetectionsHeader, pred_frames: Sequence[FrameDetections], *,
          sources: dict[str, dict[str, str]], taus: Sequence[float] = ballm.TOLERANCES_PX,
          default_tau: float = DEFAULT_TAU, gt_offset: int = 0, pred_offset: int = 0,
          frame_range: tuple[int, int] | None = None) -> dict[str, Any]:
    """Documento `padel-bench-viewer/v1` (puro, sin E/S)."""
    taus = sorted(float(t) for t in taus)
    if not taus or not all(_finite(t) and t > 0 for t in taus):
        raise ValueError(f"las τ deben ser finitas y > 0: {taus}")
    if any(float(_tau_key(t)) != t for t in taus):
        raise ValueError(f"τ con más de 6 cifras significativas (la clave `{{τ:g}}` no la representa): {taus}")
    if len({_tau_key(t) for t in taus}) != len(taus):
        raise ValueError(f"τ repetidas: {taus}")
    default_tau = float(default_tau)
    if default_tau not in taus:
        raise ValueError(f"--default-tau {default_tau:g} no está entre las τ generadas {[_tau_key(t) for t in taus]}")
    if frame_range is not None:
        a, b = frame_range
        if a < 0 or b <= a:
            raise ValueError(f"--range {a}:{b} vacío o negativo")
    # coherencia GT/predicción (los mismos textos que `score.score`)
    if tuple(pred_header.image_size) != tuple(gt.image_size):
        raise ValueError(f"image_size de la predicción {tuple(pred_header.image_size)} ≠ GT {tuple(gt.image_size)}: "
                         "reescala las coordenadas en el adaptador antes de verlas")
    if gt.fps is not None and abs(pred_header.fps - gt.fps) > 1e-6 * gt.fps:
        raise ValueError(f"fps de la predicción ({pred_header.fps}) ≠ GT ({gt.fps}): fotogramas desalineados")
    fps = float(pred_header.fps)
    width, height = (int(pred_header.image_size[0]), int(pred_header.image_size[1]))

    g_map = {k + gt_offset: v for k, v in gt.frames.items()}
    if len({f.frame for f in pred_frames}) != len(pred_frames):
        raise ValueError("la predicción repite un número de fotograma")
    p_map = {f.frame + pred_offset: f for f in pred_frames}
    for what, m in (("GT", g_map), ("predicción", p_map)):
        if m and min(m) < 0:
            raise ValueError(f"el desplazamiento deja el fotograma {min(m)} < 0 en la {what}")
    union = sorted(set(g_map) | set(p_map))
    if frame_range is not None:
        a, b = frame_range
        kept = [k for k in union if a <= k < b]
    else:
        kept = union
    outside = len(union) - len(kept)

    ne = {"gt_ambiguous": 0, "gt_unlabeled": 0, "pred_without_gt": 0, "outside_range": outside}
    states: list[str] = []
    gts: list[Any] = []
    prs: list[Any] = []
    gboxes: list[Any] = []
    pboxes: list[Any] = []
    for k in kept:
        g = g_map.get(k)
        p = p_map.get(k)
        if g is None:
            states.append("absent")
            ne["pred_without_gt"] += 1
            gts.append(None)
            gboxes.append([])
        else:
            states.append(g.state)
            if g.state == "ambiguous":
                ne["gt_ambiguous"] += 1
            elif g.state == "unlabeled":
                ne["gt_unlabeled"] += 1
            gts.append([float(g.ball[0]), float(g.ball[1])] if g.ball is not None else None)
            gboxes.append([[float(v) for v in b] for b in g.boxes])
        prs.append([float(p.ball.u), float(p.ball.v)] if p is not None and p.ball is not None else None)
        pboxes.append([[float(v) for v in pl.bbox] for pl in p.players] if p is not None else [])

    ev = [i for i, s in enumerate(states) if s in ("point", "empty")]
    ev_gt = [gts[i] for i in ev]
    ev_pr = [prs[i] for i in ev]
    n = len(kept)
    d_px: list[float | None] = [None] * n
    classes: dict[str, list[str]] = {}
    failures: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for tau in taus:
        key = _tau_key(tau)
        codes, d = classify(ev_gt, ev_pr, height, tau)
        col = ["not_evaluated"] * n
        fails = []
        for j, i in enumerate(ev):
            col[i] = codes[j]
            if codes[j] in FAILURE_KINDS:
                dist = _r3(d[j]) if codes[j] == "large_error" else None
                fails.append({"frame": kept[i], "t_s": kept[i] / fps, "kind": codes[j], "d_px": dist})
        classes[key] = col
        failures[key] = fails
        c = {k: codes.count(k) for k in ("tp", "missed", "false_positive", "large_error")}
        counts[key] = {"tp": c["tp"], "fn": c["missed"] + c["large_error"],
                       "fp": c["false_positive"] + c["large_error"], "missed": c["missed"],
                       "false_positive": c["false_positive"], "large_error": c["large_error"]}
    _, _, d_ev = ballm.ball_distances(ev_gt, ev_pr, height)
    for j, i in enumerate(ev):
        if np.isfinite(d_ev[j]):
            d_px[i] = _r3(d_ev[j])

    doc = {
        "schema": SCHEMA, "fps": fps, "image_size": [width, height], "reference_height": ballm.REFERENCE_HEIGHT,
        "taus_px": taus, "default_tau_px": default_tau, "sources": sources,
        "offsets": {"gt": int(gt_offset), "pred": int(pred_offset)},
        "range": list(frame_range) if frame_range is not None else None,
        "frames": {"frame": kept, "gt": gts, "pred": prs, "gt_state": states, "gt_boxes": gboxes,
                   "pred_boxes": pboxes, "d_px": d_px},
        "classes": classes, "failures": failures, "counts": counts, "not_evaluated": ne,
    }
    validate_viewer(doc)
    return doc


# ------------------------------------------------------------------------------------ validación


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _keys(obj: Any, keys: Sequence[str], where: str) -> None:
    if not isinstance(obj, dict) or set(obj) != set(keys):
        extra = sorted(set(obj) ^ set(keys)) if isinstance(obj, dict) else "no es un objeto"
        raise ValueError(f"viewer: {where}: claves distintas de las del esquema ({extra})")


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"viewer: {msg}")


def _point(p: Any, where: str) -> None:
    _need(p is None or (isinstance(p, list) and len(p) == 2 and all(_finite(x) for x in p)), f"{where} no es [u, v] o null")


def _str(s: Any, where: str) -> None:
    _need(isinstance(s, str) and len(s) <= NAME_MAX and "data:" not in s.casefold(), f"{where} no es una cadena válida")


def validate_viewer(doc: Any) -> None:
    """Valida el esquema **cerrado** (claves exactas, tipos, longitudes iguales); `ValueError` si algo no cabe."""
    _keys(doc, ("schema", "fps", "image_size", "reference_height", "taus_px", "default_tau_px", "sources",
                "offsets", "range", "frames", "classes", "failures", "counts", "not_evaluated"), "raíz")
    _need(doc["schema"] == SCHEMA, f"schema distinto de {SCHEMA}")
    _need(_finite(doc["fps"]) and doc["fps"] > 0, "fps no válido")
    sz = doc["image_size"]
    _need(isinstance(sz, list) and len(sz) == 2 and all(_int(x) and x > 0 for x in sz), "image_size no válido")
    _need(doc["reference_height"] == ballm.REFERENCE_HEIGHT and _int(doc["reference_height"]), "reference_height")
    taus = doc["taus_px"]
    _need(isinstance(taus, list) and taus and all(_finite(t) and t > 0 for t in taus), "taus_px no válido")
    _need(taus == sorted(set(taus)), "taus_px no está ordenado y sin repetir")
    _need(all(float(f"{t:g}") == t for t in taus), "taus_px con más de 6 cifras significativas")
    _need(_finite(doc["default_tau_px"]) and doc["default_tau_px"] in taus, "default_tau_px fuera de taus_px")
    _keys(doc["sources"], ("gt", "pred"), "sources")
    for who, formats in (("gt", GT_FORMATS), ("pred", ("detections",))):
        s = doc["sources"][who]
        _keys(s, ("format", "name", "sha256"), f"sources.{who}")
        _need(s["format"] in formats, f"sources.{who}.format")
        _str(s["name"], f"sources.{who}.name")
        _need("/" not in s["name"] and "\\" not in s["name"], f"sources.{who}.name con separador de ruta")
        _need(isinstance(s["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) is not None,
              f"sources.{who}.sha256")
    _keys(doc["offsets"], ("gt", "pred"), "offsets")
    _need(_int(doc["offsets"]["gt"]) and _int(doc["offsets"]["pred"]), "offsets no enteros")
    r = doc["range"]
    _need(r is None or (isinstance(r, list) and len(r) == 2 and all(_int(x) for x in r) and 0 <= r[0] < r[1]),
          "range no válido")
    fr = doc["frames"]
    _keys(fr, ("frame", "gt", "pred", "gt_state", "gt_boxes", "pred_boxes", "d_px"), "frames")
    n = len(fr["frame"]) if isinstance(fr["frame"], list) else -1
    _need(n >= 0 and all(isinstance(fr[k], list) and len(fr[k]) == n for k in fr), "columnas de frames de distinta longitud")
    _need(all(_int(x) and x >= 0 for x in fr["frame"]) and all(a < b for a, b in zip(fr["frame"], fr["frame"][1:])),
          "frame no es entero creciente")
    for i in range(n):
        _point(fr["gt"][i], "frames.gt")
        _point(fr["pred"][i], "frames.pred")
        _need(fr["gt_state"][i] in GT_STATES, "gt_state fuera de la lista")
        d = fr["d_px"][i]
        _need(d is None or (_finite(d) and d >= 0), "d_px no válido")
        for col in ("gt_boxes", "pred_boxes"):
            bs = fr[col][i]
            _need(isinstance(bs, list) and all(isinstance(b, list) and len(b) == 4 and all(_finite(x) for x in b)
                                               for b in bs), f"{col} no válido")
    keys = [f"{t:g}" for t in taus]
    for sec in ("classes", "failures", "counts"):
        _keys(doc[sec], keys, sec)
    for key in keys:
        col = doc["classes"][key]
        _need(isinstance(col, list) and len(col) == n and all(c in CODES for c in col), f"classes[{key}]")
        for f in doc["failures"][key]:
            _keys(f, ("frame", "t_s", "kind", "d_px"), f"failures[{key}]")
            _need(_int(f["frame"]) and _finite(f["t_s"]) and f["kind"] in FAILURE_KINDS, f"failures[{key}] entrada")
            _need(f["d_px"] is None or (_finite(f["d_px"]) and f["d_px"] >= 0), f"failures[{key}].d_px")
        c = doc["counts"][key]
        _keys(c, ("tp", "fn", "fp", "missed", "false_positive", "large_error"), f"counts[{key}]")
        _need(all(_int(v) and v >= 0 for v in c.values()), f"counts[{key}] no entero")
    _keys(doc["not_evaluated"], ("gt_ambiguous", "gt_unlabeled", "pred_without_gt", "outside_range"), "not_evaluated")
    _need(all(_int(v) and v >= 0 for v in doc["not_evaluated"].values()), "not_evaluated no entero")


def dumps(doc: dict[str, Any]) -> str:
    """Serialización determinista: misma entrada, mismos bytes."""
    return json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))


# ------------------------------------------------------------------------------------- salida


_GIT_LOCATION_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY",
                     "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_PREFIX")


class OutputRejected(ValueError):
    """La ruta de salida cae dentro de un repo git y no está ignorada (o no se puede comprobar)."""


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    # sin las variables que fijan el repo: git debe decidir por la ruta, no por el entorno
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_ENV}
    env.update({"LC_ALL": "C", "LANG": "C"})
    try:
        return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=env, check=False)
    except FileNotFoundError as e:
        raise OutputRejected("sin git: no se puede comprobar si la ruta está ignorada; se rechaza la salida") from e


def check_output_path(path: str | Path) -> Path:
    """Ruta resuelta si es segura (fuera de todo repo, o ignorada por git); `OutputRejected` si no (falla cerrado)."""
    out = Path(path).resolve()
    near = out.parent
    while not near.exists():
        near = near.parent
    top = _git(["rev-parse", "--show-toplevel"], near)
    if top.returncode != 0:
        if "not a git repository" in top.stderr:
            return out
        raise OutputRejected(f"{out}: git no pudo situarla ({top.stderr.strip() or top.returncode}); se rechaza")
    root = Path(top.stdout.strip()).resolve()
    try:
        rel = out.relative_to(root)
    except ValueError as e:
        raise OutputRejected(f"{out}: fuera del árbol que devuelve git ({root}); se rechaza") from e
    if rel.parts and rel.parts[0] == ".git":
        raise OutputRejected(f"{out}: dentro de .git; se rechaza")
    r = _git(["check-ignore", "-q", "--", rel.as_posix()], root)
    if r.returncode == 0:
        return out
    if r.returncode == 1:
        raise OutputRejected(f"{out}: dentro del repo y no ignorada por git (usa runs/viewer/… o una carpeta fuera "
                             "del repo): el visor no escribe en el árbol versionado")
    raise OutputRejected(f"{out}: git check-ignore falló ({r.stderr.strip() or r.returncode}); se rechaza")


def write_viewer(doc: dict[str, Any], path: str | Path) -> Path:
    """Valida, comprueba la ruta y escribe de forma atómica (temporal en el mismo directorio + `os.replace`)."""
    validate_viewer(doc)
    text = dumps(doc)
    out = check_output_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out


# ---------------------------------------------------------------------------------------- CLI


def _source(path: Path, fmt: str) -> dict[str, str]:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {"format": fmt, "name": path.name, "sha256": h.hexdigest()}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m padel.bench.viewer",
        description="Genera el JSON del visor de benchmark de detección (web/bench_viewer/). Sugerencia: --out "
                    "runs/viewer/<nombre>.json (ignorado por git) o una carpeta fuera del repo. Con PT100-M usa "
                    "--range 0:21473 (tramo etiquetado).")
    ap.add_argument("--gt", required=True, help="GT: detections.jsonl[.gz] o *_ball.json de PT100")
    ap.add_argument("--pred", required=True, help="predicción: detections.jsonl[.gz] (pred.jsonl de bench run)")
    ap.add_argument("--out", required=True, help="JSON de salida (fuera del árbol versionado o ignorado)")
    ap.add_argument("--gt-format", choices=GT_FORMATS, default=None, help="por defecto, por el nombre del fichero")
    ap.add_argument("--tau", type=float, action="append", default=None,
                    help="τ en px de 1080p (repetible; por defecto 4, 8 y 15)")
    ap.add_argument("--default-tau", type=float, default=DEFAULT_TAU, help="τ de partida (por defecto 8)")
    ap.add_argument("--gt-offset", type=int, default=0, help="fotograma del vídeo = fotograma de la GT + desplazamiento")
    ap.add_argument("--pred-offset", type=int, default=0, help="ídem para la predicción")
    ap.add_argument("--range", dest="frame_range", default=None, help="A:B (fotogramas de vídeo, [A, B)) a evaluar")
    args = ap.parse_args(argv)
    try:
        gt_path, pred_path = Path(args.gt), Path(args.pred)
        fmt = args.gt_format or guess_gt_format(gt_path)
        gt = load_gt(gt_path, fmt)
        header, frames = load_pred(pred_path)
        rng = parse_range(args.frame_range) if args.frame_range else None
        doc = build(gt, header, frames,
                    sources={"gt": _source(gt_path, fmt), "pred": _source(pred_path, "detections")},
                    taus=tuple(args.tau) if args.tau else ballm.TOLERANCES_PX, default_tau=args.default_tau,
                    gt_offset=args.gt_offset, pred_offset=args.pred_offset, frame_range=rng)
        out = write_viewer(doc, args.out)
    except (ValueError, OSError) as e:  # DetectionsFormatError es ValueError; OutputRejected también
        print(f"error: {e}", file=sys.stderr)
        return 2
    for key, c in doc["counts"].items():
        print(f"τ={key} px: acierto {c['tp']}, no vista {c['missed']}, falso positivo {c['false_positive']}, "
              f"error grande {c['large_error']}")
    print(f"escrito {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
