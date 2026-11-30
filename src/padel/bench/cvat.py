"""Conversor exportación de CVAT («CVAT for video 1.1», XML o ZIP) → GT de `padel bench score` (T-121).

Produce lo que `bench.score` espera de un GT:
  * `detections.jsonl`: pelota con `conf = 1` (sólo si está `visible`; ocluida o fuera → `null`),
    jugadores con `track_id` 1–4 (P1–P4) y `meta.rallies = [[inicio, fin], …]`;
  * JSON de eventos `{"events": [{"frame", "kind", "xy": null, "uv": [u, v]}, …]}`.

Reglas (la especificación de etiquetado está en `docs/research/CVAT_LABELING_SPEC.md`):
  * No se interpola nada: un fotograma que una *track* no lista equivale a `outside="1"`.
  * Se escribe un fotograma por cada índice `0…size-1`, también los vacíos.
  * Coordenadas de imagen (u, v) tal cual las da CVAT (origen arriba a la izquierda, sin desplazar).
  * `t = frame / fps`, con `fps` obligatorio (el XML no lo guarda).
  * Todo se valida antes de escribir: una entrada mal formada no deja ficheros a medias.

Sólo biblioteca estándar. Antes de parsear se rechaza `<!DOCTYPE`/`<!ENTITY` (expansión de entidades).
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from padel.detections_io import DetectionsHeader, write_detections
from padel.types import PLAYER_IDS, BallDetection, FrameDetections, PlayerDetection

CVAT_FORMAT = "CVAT for video 1.1"
EVENT_LABELS = ("hit", "bounce", "wall", "net")
POINT_LABELS = ("point_start", "point_end")
KNOWN_LABELS = ("ball", "player", *EVENT_LABELS, *POINT_LABELS)
VISIBILITIES = ("visible", "occluded", "out")
MAX_XML_BYTES = 500 * 1024 * 1024


class CvatFormatError(ValueError):
    """Exportación de CVAT mal formada. El mensaje cita `track id=…` y/o `frame=…`."""


@dataclass
class Shape:
    track_id: int
    label: str
    frame: int
    outside: bool
    occluded: bool
    kind: str  # "points" | "box"
    points: list[tuple[float, float]] = field(default_factory=list)
    box: tuple[float, float, float, float] | None = None
    rotation: float = 0.0
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class CvatTask:
    name: str
    size: int
    width: int
    height: int
    shapes: list[Shape]
    sha256: str


# --------------------------------------------------------------------------- lectura


def _read_xml_bytes(path: Path) -> bytes:
    if path.suffix.lower() == ".zip" or zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as z:
                names = [i for i in z.infolist() if Path(i.filename).name == "annotations.xml"]
                if len(names) != 1:
                    raise CvatFormatError(
                        f"el ZIP debe contener un único annotations.xml (hay {len(names)})")
                if names[0].file_size > MAX_XML_BYTES:
                    raise CvatFormatError("annotations.xml demasiado grande")
                return z.read(names[0])
        except zipfile.BadZipFile as e:
            raise CvatFormatError(f"ZIP no válido: {e}") from e
    if path.stat().st_size > MAX_XML_BYTES:
        raise CvatFormatError("annotations.xml demasiado grande")
    return path.read_bytes()


def _int(s: str | None, what: str) -> int:
    try:
        return int(str(s).strip())
    except (TypeError, ValueError) as e:
        raise CvatFormatError(f"{what}: no es un entero: {s!r}") from e


def _float(s: str | None, what: str) -> float:
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError) as e:
        raise CvatFormatError(f"{what}: no es un número: {s!r}") from e
    if not math.isfinite(v):
        raise CvatFormatError(f"{what}: no es finito: {s!r}")
    return v


def _parse_meta(root: ET.Element) -> tuple[str, int, int, int]:
    meta = root.find("meta")
    if meta is None:
        raise CvatFormatError("falta <meta>: no es una exportación «CVAT for video 1.1»")
    if meta.find("project") is not None or len(meta.findall("task")) > 1:
        raise CvatFormatError("exportación de proyecto o de varias tareas: exporta una tarea (un clip) cada vez")
    t = meta.find("task")
    if t is None:
        t = meta.find("job")
    if t is None:
        raise CvatFormatError("falta <meta><task> (o <job>)")
    size = _int(t.findtext("size"), "meta/size")
    if size <= 0:
        raise CvatFormatError(f"meta/size debe ser positivo: {size}")
    if _int(t.findtext("start_frame", "0"), "meta/start_frame") != 0:
        raise CvatFormatError("start_frame ≠ 0: la tarea debe ser un clip ya cortado que empiece en el fotograma 0")
    stop = t.findtext("stop_frame")
    if stop is not None and _int(stop, "meta/stop_frame") != size - 1:
        raise CvatFormatError(f"stop_frame={stop.strip()} ≠ size-1={size - 1}: la tarea debe ser contigua")
    if (t.findtext("frame_filter") or "").strip():
        raise CvatFormatError("frame_filter no vacío: la tarea debe usar todos los fotogramas (paso 1)")
    osz = t.find("original_size")
    if osz is None:
        raise CvatFormatError("falta meta/original_size")
    w = _int(osz.findtext("width"), "original_size/width")
    h = _int(osz.findtext("height"), "original_size/height")
    if w <= 0 or h <= 0:
        raise CvatFormatError(f"original_size no válido: {w}x{h}")
    return (t.findtext("name") or "").strip(), size, w, h


def _flag(el: ET.Element, name: str, tid: int, default: str = "0") -> bool:
    v = el.get(name, default)
    if v not in ("0", "1"):
        raise CvatFormatError(f"track id={tid} frame={el.get('frame')}: {name}={v!r} (se espera 0 o 1)")
    return v == "1"


def _parse_shape(tid: int, label: str, el: ET.Element) -> Shape:
    frame = _int(el.get("frame"), f"track id={tid}: frame")
    where = f"track id={tid} frame={frame}"
    attrs = {a.get("name", ""): (a.text or "").strip() for a in el.findall("attribute")}
    outside = _flag(el, "outside", tid)
    occluded = _flag(el, "occluded", tid)
    if label == "player":
        if el.tag != "box":
            raise CvatFormatError(f"{where}: la etiqueta player debe ser un rectángulo (<box>), no <{el.tag}>")
        x1, y1, x2, y2 = (_float(el.get(k), f"{where}: {k}") for k in ("xtl", "ytl", "xbr", "ybr"))
        if not (x2 > x1 and y2 > y1):
            raise CvatFormatError(f"{where}: caja vacía o invertida ({x1},{y1},{x2},{y2})")
        rot = _float(el.get("rotation", "0"), f"{where}: rotation")
        return Shape(tid, label, frame, outside, occluded, "box", box=(x1, y1, x2, y2),
                     rotation=rot, attrs=attrs)
    if el.tag != "points":
        raise CvatFormatError(f"{where}: la etiqueta {label} debe ser un punto (<points>), no <{el.tag}>")
    pts = []
    for p in (el.get("points") or "").split(";"):
        uv = p.split(",")
        if len(uv) != 2:
            raise CvatFormatError(f"{where}: points mal formado: {el.get('points')!r}")
        pts.append((_float(uv[0], f"{where}: u"), _float(uv[1], f"{where}: v")))
    if len(pts) != 1:
        raise CvatFormatError(f"{where}: se esperaba 1 punto y hay {len(pts)}")
    return Shape(tid, label, frame, outside, occluded, "points", points=pts, attrs=attrs)


def parse_cvat(path: str | Path) -> CvatTask:
    """Lee la exportación (ZIP con `annotations.xml` o XML suelto) sin interpretar la semántica."""
    raw = _read_xml_bytes(Path(path))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise CvatFormatError(f"el XML no es UTF-8: {e}") from e
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise CvatFormatError("el XML contiene <!DOCTYPE o <!ENTITY: no se admite")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise CvatFormatError(f"XML no válido: {e}") from e
    if root.tag != "annotations":
        raise CvatFormatError(f"raíz <{root.tag}>: se esperaba <annotations>")
    if root.find("image") is not None:
        raise CvatFormatError("hay elementos <image>: se espera «CVAT for video 1.1» (tracks), no «for images»")
    name, size, w, h = _parse_meta(root)
    shapes: list[Shape] = []
    for tr in root.findall("track"):
        tid = _int(tr.get("id"), "track id")
        label = tr.get("label", "")
        if label not in KNOWN_LABELS:
            raise CvatFormatError(f"track id={tid}: etiqueta desconocida {label!r} "
                                  f"(válidas: {', '.join(KNOWN_LABELS)})")
        for el in tr:
            if el.tag in ("box", "points", "polygon", "polyline", "ellipse", "cuboid", "skeleton", "mask"):
                shapes.append(_parse_shape(tid, label, el))
    return CvatTask(name=name, size=size, width=w, height=h, shapes=shapes,
                    sha256=hashlib.sha256(raw).hexdigest())


# --------------------------------------------------------------------------- conversión


def _event_points(task: CvatTask) -> dict[int, Shape]:
    """Una forma visible por *track* de evento o de punto (comprobada)."""
    seen: dict[int, list[Shape]] = {}
    labels: dict[int, str] = {}
    for s in task.shapes:
        if s.label in EVENT_LABELS or s.label in POINT_LABELS:
            labels[s.track_id] = s.label
            seen.setdefault(s.track_id, [])
            if not s.outside:
                seen[s.track_id].append(s)
    out = {}
    for tid, lst in seen.items():
        if len(lst) != 1:
            raise CvatFormatError(
                f"track id={tid} ({labels[tid]}): debe tener exactamente un fotograma visible "
                f"(outside=0) y tiene {len(lst)}"
                + (f": frames {[s.frame for s in lst]}" if lst else ""))
        out[tid] = lst[0]
    return out


def to_ground_truth(
    task: CvatTask, fps: float
) -> tuple[DetectionsHeader, list[FrameDetections], list[dict[str, Any]]]:
    """Convierte la tarea leída en (cabecera, fotogramas, eventos). No escribe nada."""
    if not isinstance(fps, int | float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps debe ser positivo y finito: {fps!r}")
    for s in task.shapes:
        if not 0 <= s.frame < task.size:
            raise CvatFormatError(
                f"track id={s.track_id} ({s.label}) frame={s.frame}: fuera del rango de "
                f"fotogramas [0, {task.size - 1}]")

    balls: dict[int, list[tuple[int, float, float]]] = {}
    players: dict[int, dict[int, PlayerDetection]] = {}
    for s in task.shapes:
        if s.outside:
            continue
        where = f"track id={s.track_id} frame={s.frame}"
        if s.label == "ball":
            vis = s.attrs.get("visibility")
            if vis not in VISIBILITIES:
                raise CvatFormatError(f"{where}: ball sin atributo visibility válido ({vis!r}; "
                                      f"{'/'.join(VISIBILITIES)})")
            if s.occluded or vis != "visible":
                continue
            u, v = s.points[0]
            if not (0 <= u <= task.width and 0 <= v <= task.height):
                raise CvatFormatError(
                    f"{where}: pelota visible fuera de la imagen ({u},{v}) en {task.width}x{task.height}")
            balls.setdefault(s.frame, []).append((s.track_id, u, v))
        elif s.label == "player":
            pid = s.attrs.get("id")
            if pid not in PLAYER_IDS:
                raise CvatFormatError(f"{where}: id de jugador {pid!r} fuera de {'/'.join(PLAYER_IDS)}")
            if s.rotation != 0:
                raise CvatFormatError(f"{where}: caja con rotation={s.rotation} no admitida")
            assert s.box is not None
            fr = players.setdefault(s.frame, {})
            n = PLAYER_IDS.index(pid) + 1
            if n in fr:
                raise CvatFormatError(f"{where}: el id {pid} está repetido en el fotograma")
            fr[n] = PlayerDetection(bbox=s.box, conf=1.0, track_id=n)

    for f, lst in balls.items():
        if len(lst) > 1:
            raise CvatFormatError(
                f"frame={f}: hay {len(lst)} pelotas visibles (track id={', '.join(str(t) for t, _, _ in lst)}); "
                "sólo puede haber una")

    events: list[dict[str, Any]] = []
    marks: list[tuple[int, int, int, str]] = []  # (frame, orden, track id, start|end)
    for tid, s in _event_points(task).items():
        if s.label in EVENT_LABELS:
            u, v = s.points[0]
            events.append({"frame": s.frame, "kind": s.label, "xy": None, "uv": [u, v]})
        else:
            kind = "start" if s.label == "point_start" else "end"
            marks.append((s.frame, 0 if kind == "start" else 1, tid, kind))
    events.sort(key=lambda e: (e["frame"], e["kind"]))

    marks.sort()
    rallies: list[list[int]] = []
    open_start: tuple[int, int] | None = None
    for f, _, tid, kind in marks:
        if kind == "start":
            if open_start is not None:
                raise CvatFormatError(
                    f"track id={tid} frame={f}: point_start sin cerrar el del frame={open_start[0]} "
                    f"(track id={open_start[1]})")
            open_start = (f, tid)
        else:
            if open_start is None:
                raise CvatFormatError(f"track id={tid} frame={f}: point_end sin point_start")
            rallies.append([open_start[0], f])
            open_start = None
    if open_start is not None:
        raise CvatFormatError(
            f"track id={open_start[1]} frame={open_start[0]}: point_start sin point_end")

    frames = []
    for k in range(task.size):
        ball = None
        if k in balls:
            _, u, v = balls[k][0]
            ball = BallDetection(u, v, 1.0)
        pl = [players[k][n] for n in sorted(players[k])] if k in players else []
        frames.append(FrameDetections(frame=k, t=k / fps, players=pl, ball=ball))
    header = DetectionsHeader(
        fps=float(fps), image_size=(task.width, task.height),
        meta={"source": "cvat", "cvat_format": CVAT_FORMAT, "cvat_task": task.name,
              "labels_sha256": task.sha256, "rallies": rallies})
    return header, frames, events


def convert(src: str | Path, fps: float, gt_path: str | Path, events_path: str | Path
            ) -> tuple[Path, Path]:
    """Exportación de CVAT → `gt_path` (detections.jsonl) y `events_path` (JSON de eventos)."""
    task = parse_cvat(src)
    header, frames, events = to_ground_truth(task, fps)  # valida todo antes de escribir
    gt_path, events_path = Path(gt_path), Path(events_path)
    write_detections(gt_path, header, frames)
    events_path.write_text(json.dumps({"events": events}, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    return gt_path, events_path


__all__ = ["CvatFormatError", "CvatTask", "Shape", "convert", "parse_cvat", "to_ground_truth"]
