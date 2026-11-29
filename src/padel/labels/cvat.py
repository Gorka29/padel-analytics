"""Conversión de una exportación de CVAT («CVAT for video 1.1», XML) al GT del proyecto (T-121).

Esquema de etiquetas y guía de etiquetado: `docs/data/CVAT_LABELING.md`; etiquetas para pegar en
CVAT: `docs/data/cvat_labels.json`.

Salidas:
  * `detections.jsonl` de GT (formato de `padel.detections_io`): pelota con conf = 1, jugadores con
    conf = 1 y `track_id` = 1–4 (P1–P4), y en `meta`: rallies (`meta.rallies`, lo que usa `padel
    bench`), fotogramas con la pelota ocluida y procedencia (tarea de CVAT, vídeo).
  * eventos (`{"events": [...], "rallies": [...]}`), el formato de `padel bench score --events-gt`:
    golpe (con jugador), bote (con posición en pista si hay calibración), pared (con cuál), red.
  * un informe de control de calidad: errores (el fichero no es utilizable) y avisos.

Numeración de fotogramas: CVAT numera los fotogramas de la tarea (0…size-1) después de aplicar
`start_frame` y `frame_filter` (`step=N`); aquí se devuelven al número de fotograma del vídeo
original (start_frame + i·step), que es el que usan `detect` y los benchmarks. Comprobarlo con la
primera exportación real (T-121 deja la conversión probada sólo con XML sintético).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from padel.court import CourtCalibration, in_court
from padel.detections_io import DetectionsHeader
from padel.types import BallDetection, FrameDetections, PlayerDetection

BALL, PLAYER = "ball", "player"
POINT_EVENTS = {"bounce", "wall"}  # eventos con posición en la imagen (un punto en un fotograma)
TAG_EVENTS = {"hit", "net"}  # eventos sin posición (etiqueta de fotograma)
RALLY_START, RALLY_END = "rally_start", "rally_end"
PIDS = ("P1", "P2", "P3", "P4")
WALLS = ("back_near", "back_far", "left", "right")
BOUNCE_MARGIN_M = 0.3  # un bote fuera de la pista más de esto es casi seguro un error de etiquetado


@dataclass
class CvatTask:
    name: str
    source: str
    size: int
    start_frame: int
    step: int
    image_size: tuple[int, int]
    tracks: list[ET.Element]
    tags: list[ET.Element]

    def video_frame(self, f: int) -> int:
        return self.start_frame + f * self.step


@dataclass
class ConversionReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class Conversion:
    header: DetectionsHeader
    frames: list[FrameDetections]
    events: dict[str, Any]
    report: ConversionReport


def _attrs(el: ET.Element) -> dict[str, str]:
    return {a.get("name"): (a.text or "").strip() for a in el.findall("attribute")}


def read_cvat_video_xml(path: str | Path) -> CvatTask:
    """Lee el XML de «CVAT for video 1.1» de UNA tarea."""
    root = ET.parse(path).getroot()
    if root.tag != "annotations":
        raise ValueError(f"{path}: no es una exportación de CVAT (raíz <{root.tag}>)")
    version = (root.findtext("version") or "").strip()
    if version != "1.1":
        raise ValueError(f"{path}: versión de formato {version!r}; se espera «CVAT for video 1.1»")
    task = root.find("meta/task")
    if task is None:
        task = root.find("meta/job")  # exportación de un job suelto
    if task is None:
        raise ValueError(f"{path}: falta <meta><task>")
    m = re.fullmatch(r"\s*step\s*=\s*(\d+)\s*", task.findtext("frame_filter") or "")
    width = int(task.findtext("original_size/width") or 0)
    height = int(task.findtext("original_size/height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}: falta original_size")
    return CvatTask(
        name=(task.findtext("name") or "").strip(),
        source=(root.findtext("meta/source") or task.findtext("source") or "").strip(),
        size=int(task.findtext("size")),
        start_frame=int(task.findtext("start_frame") or 0),
        step=int(m.group(1)) if m else 1,
        image_size=(width, height),
        tracks=root.findall("track"),
        tags=root.findall("tag"),
    )


def _shapes(track: ET.Element):
    """(fotograma de la tarea, elemento) de cada forma visible de una pista (outside = 0)."""
    for sh in track:
        if sh.tag in ("box", "points") and sh.get("outside", "0") != "1":
            yield int(sh.get("frame")), sh


def _point(sh: ET.Element) -> tuple[float, float]:
    pts = sh.get("points", "").split(";")
    if len(pts) != 1:
        raise ValueError(f"se esperaba un único punto en el fotograma {sh.get('frame')}, hay {len(pts)}")
    u, v = pts[0].split(",")
    return float(u), float(v)


def convert(task: CvatTask, fps: float, calib: CourtCalibration | None = None) -> Conversion:
    """Convierte una tarea de CVAT al GT del proyecto, con control de calidad."""
    rep = ConversionReport()
    ball: dict[int, tuple[float, float]] = {}
    ball_occluded: set[int] = set()
    players: dict[int, list[PlayerDetection]] = {}
    events: list[dict[str, Any]] = []
    starts, ends = [], []
    known = {BALL, PLAYER, *POINT_EVENTS, *TAG_EVENTS, RALLY_START, RALLY_END}

    for tr in task.tracks:
        label = tr.get("label")
        if label not in known:
            rep.warnings.append(f"pista {tr.get('id')}: etiqueta desconocida {label!r}, ignorada")
            continue
        for f, sh in _shapes(tr):
            vf = task.video_frame(f)
            if label == BALL:
                if sh.tag != "points":
                    rep.errors.append(f"fotograma {vf}: la pelota debe ser un punto, no {sh.tag}")
                    continue
                if vf in ball:
                    rep.errors.append(f"fotograma {vf}: más de una pelota etiquetada")
                    continue
                ball[vf] = _point(sh)
                if sh.get("occluded", "0") == "1":
                    ball_occluded.add(vf)
            elif label == PLAYER:
                pid = _attrs(sh).get("pid") or _attrs(tr).get("pid")
                if pid not in PIDS:
                    rep.errors.append(f"fotograma {vf}: jugador sin pid válido ({pid!r})")
                    continue
                if any(p.track_id == int(pid[1]) for p in players.get(vf, [])):
                    rep.errors.append(f"fotograma {vf}: {pid} aparece dos veces")
                    continue
                bbox = tuple(float(sh.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                players.setdefault(vf, []).append(PlayerDetection(bbox, 1.0, track_id=int(pid[1])))
            elif sh.get("keyframe", "1") == "1":  # evento con posición: sólo los fotogramas marcados
                uv = _point(sh)
                ev: dict[str, Any] = {"frame": vf, "kind": label, "uv": [round(uv[0], 2), round(uv[1], 2)]}
                if label == "wall":
                    wall = _attrs(sh).get("wall")
                    if wall not in WALLS:
                        rep.errors.append(f"fotograma {vf}: pared sin valor válido ({wall!r})")
                        continue
                    ev["wall"] = wall
                elif calib is not None:  # bote: está en el suelo, la homografía da su posición exacta
                    xy = calib.to_court(uv)[0]
                    ev["xy"] = [round(float(xy[0]), 3), round(float(xy[1]), 3)]
                    if not in_court(xy, margin=BOUNCE_MARGIN_M):
                        rep.warnings.append(f"fotograma {vf}: bote fuera de la pista ({xy[0]:.2f}, {xy[1]:.2f}) m")
                events.append(ev)

    for tg in task.tags:
        label, vf = tg.get("label"), task.video_frame(int(tg.get("frame")))
        at = _attrs(tg)
        if label == RALLY_START:
            starts.append(vf)
        elif label == RALLY_END:
            ends.append((vf, at.get("winner", "unknown"), at.get("reason", "unknown")))
        elif label in TAG_EVENTS:
            ev = {"frame": vf, "kind": label}
            if label == "hit":
                if at.get("player") not in PIDS:
                    rep.errors.append(f"fotograma {vf}: golpe sin jugador válido ({at.get('player')!r})")
                    continue
                ev["player"] = at["player"]
            events.append(ev)
        else:
            rep.warnings.append(f"fotograma {vf}: etiqueta de fotograma desconocida {label!r}, ignorada")

    rallies = _pair_rallies(sorted(starts), sorted(ends), rep)
    task_frames = [task.video_frame(i) for i in range(task.size)]
    if rallies:
        # sólo fotogramas de la tarea (con step > 1 no todos los del vídeo están etiquetados)
        frames_idx = [f for f in task_frames if any(r["start"] <= f <= r["end"] for r in rallies)]
        for ev in events:
            if not any(r["start"] <= ev["frame"] <= r["end"] for r in rallies):
                rep.warnings.append(f"fotograma {ev['frame']}: evento {ev['kind']} fuera de todo rally")
    else:
        rep.warnings.append("sin rallies marcados: se exporta toda la tarea como un solo tramo")
        frames_idx = task_frames

    _check_players(frames_idx, players, rep)
    frames = [FrameDetections(frame=f, t=f / fps, players=sorted(players.get(f, []), key=lambda p: p.track_id),
                              ball=BallDetection(*ball[f], 1.0) if f in ball else None) for f in frames_idx]
    meta = {
        "kind": "ground_truth",
        "source": {"tool": "cvat", "format": "CVAT for video 1.1", "task": task.name, "video": task.source},
        "rallies": [[r["start"], r["end"]] for r in rallies],
        "ball_occluded_frames": sorted(ball_occluded & set(frames_idx)),
        "calibrated_events": calib is not None,
    }
    header = DetectionsHeader(fps=fps, image_size=task.image_size, meta=meta)
    events.sort(key=lambda e: (e["frame"], e["kind"]))
    return Conversion(header, frames, {"events": events, "rallies": rallies}, rep)


def _pair_rallies(starts: list[int], ends: list[tuple[int, str, str]], rep: ConversionReport) -> list[dict]:
    """Empareja inicio y fin de rally en orden; cualquier desorden es un error (no se adivina)."""
    rallies = []
    if len(starts) != len(ends):
        rep.errors.append(f"{len(starts)} inicios de rally y {len(ends)} finales")
        return rallies
    prev_end = -1
    for s, (e, winner, reason) in zip(starts, ends, strict=True):
        if not prev_end < s <= e:
            rep.errors.append(f"rally mal delimitado: inicio {s}, fin {e} (anterior acaba en {prev_end})")
            continue
        rallies.append({"start": s, "end": e, "winner": winner, "reason": reason})
        prev_end = e
    return rallies


def _check_players(frames: list[int], players: dict[int, list[PlayerDetection]], rep: ConversionReport) -> None:
    missing = [f for f in frames if len(players.get(f, [])) < 4]
    if missing:
        rep.warnings.append(
            f"{len(missing)} de {len(frames)} fotogramas con menos de 4 jugadores etiquetados "
            f"(primero: {missing[0]}); correcto sólo si alguno está fuera de la imagen")
