"""Marcadores de actividad (T-217): una subida en curso cuenta como actividad para la parada por inactividad.

Fichero `<cola>/activity/<id>.json` = `{"started_at": <hora del pod>}`, escrito de forma atómica. Sólo stdlib.

Todo lo dudoso cuenta como AUSENTE (ilegible, sin `started_at` numérico finito, hora futura, más de 4 KiB,
enlace, directorio, FIFO, nombre que no casa): es inofensivo porque la escritura es atómica. La caducidad la
pone quien lee, nunca el contenido del marcador: uno con hora futura empieza a contar al llegar esa hora y
dura a lo sumo la caducidad. No guarda estado en memoria.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
from pathlib import Path

from .spec import write_json

DIR_NAME = "activity"
MAX_BYTES = 4096
_ID_RE = re.compile(r"[0-9]{8}T[0-9]{6}-[0-9a-f]{8}")  # mismo formato que UPLOAD_ID_RE de retention


def valid_id(marker_id: object) -> bool:
    return isinstance(marker_id, str) and _ID_RE.fullmatch(marker_id) is not None


def _dir(root: Path) -> Path:
    return Path(root) / DIR_NAME


def start(root: Path, marker_id: str, now: float) -> Path:
    if not valid_id(marker_id):
        raise ValueError(f"id de actividad inválido: {marker_id!r}")
    d = _dir(root)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{marker_id}.json"
    write_json(path, {"started_at": now})
    return path


def end(root: Path, marker_id: str) -> None:
    """Idempotente: no falla si ya no existe."""
    if not valid_id(marker_id):
        raise ValueError(f"id de actividad inválido: {marker_id!r}")
    try:
        (_dir(root) / f"{marker_id}.json").unlink()
    except FileNotFoundError:
        pass


def _started_at(path: Path) -> float | None:
    st = os.lstat(path)  # lstat antes de abrir: un FIFO o un enlace no se abren
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_BYTES:
        return None
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        raw = os.read(fd, MAX_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_BYTES:
        return None
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        return None
    val = data.get("started_at")
    if isinstance(val, bool) or not isinstance(val, int | float):
        return None
    f = float(val)  # un entero enorme lanza OverflowError: lo recoge quien llama
    return f if math.isfinite(f) else None


def active(root: Path, now: float, ttl_s: float) -> bool:
    """¿Hay algún marcador vigente (`0 <= now - started_at < ttl_s`)? Sólo lee; nunca lanza."""
    try:
        names = [p for p in os.listdir(_dir(root))]
    except OSError:
        return False
    for name in names:
        if not name.endswith(".json") or not valid_id(name[:-5]):
            continue
        try:
            started = _started_at(_dir(root) / name)
        except (OSError, ValueError, OverflowError, RecursionError):  # dudoso = ausente
            continue
        if started is not None and 0 <= now - started < ttl_s:
            return True
    return False
