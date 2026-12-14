"""Formato `detections.jsonl`: la frontera entre la etapa DETECT (GPU) y ANALYZE (CPU) (ADR-001).

Fichero JSON Lines (comprimido con gzip si termina en `.gz`):

  línea 1   cabecera  {"format": "padel-detections", "version": 1, "fps": 30.0,
                       "image_size": [1280, 720], "meta": {...}}
  línea 2…  un fotograma por línea, en orden estrictamente creciente de `frame`:
            {"frame": 0, "t": 0.0,
             "players": [{"bbox": [x1, y1, x2, y2], "conf": 0.9,
                          "keypoints": [[u, v, c], ...17] | null, "embedding": [...] | null,
                          "track_id": 3}],   ← opcional (GT o tracker externo; T-130)
             "ball": {"u": 640.0, "v": 360.0, "conf": 0.8} | null}

Precisión:
  * coordenadas de imagen redondeadas a 0,001 px (el ruido de los detectores es ~1 px);
  * confianzas SIN redondear (hay umbrales sobre ellas: tobillos fiables con c ≥ 0,5, y
    0,4996 → 0,5 cambiaría el punto de apoyo); si un valor es exactamente float32 (salida de
    las redes) se escribe con su representación float32 más corta, que es exacta;
  * embedding redondeado a 5 decimales.

`meta` es libre (detector, pesos, commit, vídeo...) pero debe ser JSON. Una versión mayor que
la soportada se rechaza; los campos desconocidos se ignoran (compatibilidad hacia delante).

Trabajos interrumpidos: el escritor vacía el búfer (y en `.gz` hace un *sync flush*) cada
`flush_every` fotogramas, así que un fichero cortado conserva casi todo lo procesado. Al leer,
`allow_truncated=True` descarta el final cortado (última línea a medias o gzip sin cerrar) y
lo indica en `stream.truncated` y con un aviso; una línea corrupta en medio siempre es error.
Para un partido entero conviene `iter_detections` (perezoso): `read_detections` carga todo
en memoria (~2 GB de objetos Python para 90 min con 4 jugadores y 17 keypoints).
"""

from __future__ import annotations

import gzip
import io
import json
import math
import warnings
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, TextIO

import numpy as np

from padel.types import BallDetection, FrameDetections, PlayerDetection

FORMAT = "padel-detections"
VERSION = 1
DECIMALS = 3


class DetectionsFormatError(ValueError):
    """El fichero no es un `detections.jsonl` válido (con el número de línea)."""


@dataclass
class DetectionsHeader:
    fps: float
    image_size: tuple[int, int]
    meta: dict[str, Any] = field(default_factory=dict)
    version: int = VERSION

    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "version": self.version, "fps": self.fps,
                "image_size": list(self.image_size), "meta": self.meta}

    @staticmethod
    def from_dict(d: Any) -> DetectionsHeader:
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise DetectionsFormatError(f"línea 1: no es una cabecera de {FORMAT!r}: {str(d)[:80]}")
        version = d.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise DetectionsFormatError(f"línea 1: versión no válida: {version!r}")
        if version > VERSION:
            raise DetectionsFormatError(
                f"línea 1: versión {version} no soportada (este código lee hasta la {VERSION})")
        try:
            fps = float(d["fps"])
            size = list(d["image_size"])
        except (KeyError, TypeError, ValueError) as e:
            raise DetectionsFormatError(f"línea 1: cabecera incompleta: {e}") from e
        if len(size) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in size):
            raise DetectionsFormatError(f"línea 1: image_size debe ser [ancho, alto] enteros: {size!r}")
        if not math.isfinite(fps) or fps <= 0 or size[0] <= 0 or size[1] <= 0:
            raise DetectionsFormatError("línea 1: fps e image_size deben ser positivos y finitos")
        meta = d.get("meta") or {}
        if not isinstance(meta, dict):
            raise DetectionsFormatError("línea 1: meta debe ser un objeto")
        return DetectionsHeader(fps=fps, image_size=(size[0], size[1]), meta=dict(meta), version=version)


def _r(x: float) -> float:
    return round(float(x), DECIMALS)


def _conf(c: float) -> float:
    """Confianza sin perder precisión; un float32 exacto se escribe con su forma más corta."""
    c = float(c)
    f32 = np.float32(c)
    if math.isfinite(c) and float(f32) == c:
        return float(np.format_float_positional(f32, unique=True, trim="-"))
    return c


def _player_to_dict(p: PlayerDetection) -> dict[str, Any]:
    d = {
        "bbox": [_r(v) for v in p.bbox],
        "conf": _conf(p.conf),
        "keypoints": ([[_r(u), _r(v), _conf(c)] for u, v, c in p.keypoints]
                      if p.keypoints is not None else None),
        "embedding": [round(float(e), 5) for e in p.embedding] if p.embedding is not None else None,
    }
    if p.track_id is not None:  # opcional: sólo GT y adaptadores de trackers externos (T-130)
        d["track_id"] = int(p.track_id)
    return d


def frame_to_dict(fd: FrameDetections) -> dict[str, Any]:
    return {
        "frame": int(fd.frame),
        "t": round(float(fd.t), 6),
        "players": [_player_to_dict(p) for p in fd.players],
        "ball": ({"u": _r(fd.ball.u), "v": _r(fd.ball.v), "conf": _conf(fd.ball.conf)}
                 if fd.ball is not None else None),
    }


def _track_id(x: Any) -> int | None:
    if x is None:
        return None
    if not isinstance(x, int) or isinstance(x, bool):
        raise TypeError(f"track_id debe ser entero: {x!r}")
    return x


def frame_from_dict(d: Any) -> FrameDetections:
    if not isinstance(d, dict):
        raise TypeError(f"se esperaba un objeto, no {type(d).__name__}")
    players = []
    for p in d.get("players") or []:
        bbox = tuple(float(v) for v in p["bbox"])
        if len(bbox) != 4:
            raise ValueError("bbox debe tener 4 valores")
        kps = p.get("keypoints")
        players.append(PlayerDetection(
            bbox=bbox,
            conf=float(p["conf"]),
            keypoints=[(float(u), float(v), float(c)) for u, v, c in kps] if kps is not None else None,
            embedding=[float(e) for e in p["embedding"]] if p.get("embedding") is not None else None,
            track_id=_track_id(p.get("track_id")),
        ))
    b = d.get("ball")
    ball = BallDetection(float(b["u"]), float(b["v"]), float(b["conf"])) if b is not None else None
    t = float(d["t"])
    if not math.isfinite(t):
        raise ValueError("t no es finito")
    return FrameDetections(frame=int(d["frame"]), t=t, players=players, ball=ball)


class DetectionsWriter:
    """Escritura en streaming (la etapa DETECT escribe según procesa el vídeo).

    with DetectionsWriter(path, DetectionsHeader(fps=30, image_size=(1280, 720))) as w:
        for fd in frames:
            w.write(fd)
    """

    def __init__(self, path: str | Path, header: DetectionsHeader, flush_every: int = 300):
        self.path = Path(path)
        self.header = header
        self.flush_every = flush_every
        self._f: TextIO | None = None
        self._gz: gzip.GzipFile | None = None
        self._last_frame: int | None = None
        self.count = 0

    def __enter__(self) -> Self:
        # se serializa antes de abrir: un `meta` no JSON no deja un fichero vacío abierto
        head = json.dumps(self.header.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        if self.path.suffix == ".gz":
            self._gz = gzip.open(self.path, "wb")
            self._f = io.TextIOWrapper(self._gz, encoding="utf-8")
        else:
            self._f = open(self.path, "w", encoding="utf-8")
        self._f.write(head)
        return self

    def write(self, fd: FrameDetections) -> None:
        if self._f is None:
            raise RuntimeError("DetectionsWriter debe usarse con `with`")
        if self._last_frame is not None and fd.frame <= self._last_frame:
            raise ValueError(f"fotogramas fuera de orden: {fd.frame} tras {self._last_frame}")
        self._f.write(json.dumps(frame_to_dict(fd), separators=(",", ":")) + "\n")
        self._last_frame = fd.frame
        self.count += 1
        if self.flush_every and self.count % self.flush_every == 0:
            self.flush()

    def flush(self) -> None:
        """Lleva a disco lo escrito (en gzip, con un bloque completo y descomprimible)."""
        if self._f is not None:
            self._f.flush()
            if self._gz is not None:
                self._gz.flush(zlib.Z_SYNC_FLUSH)

    def __exit__(self, *exc) -> None:
        if self._f is not None:
            self._f.close()
            self._f = self._gz = None


def write_detections(path: str | Path, header: DetectionsHeader, frames: Iterable[FrameDetections]) -> int:
    """Escribe todos los fotogramas; devuelve cuántos."""
    with DetectionsWriter(path, header) as w:
        for fd in frames:
            w.write(fd)
    return w.count


_TRUNCATION_ERRORS = (EOFError, zlib.error, gzip.BadGzipFile)


def _interpret_frame(d: Any) -> tuple[int, FrameDetections]:
    fd = frame_from_dict(d)
    return fd.frame, fd


class DetectionsStream:
    """Iterador perezoso de fotogramas. Úsese con `with` para cerrar el fichero aunque no se
    consuma entero. Tras recorrerlo, `truncated` indica si se descartó un final cortado."""

    def __init__(self, f: TextIO, allow_truncated: bool,
                 interpret: Callable[[Any], tuple[int, Any]] | None = None):
        # `interpret(dict) -> (número de fotograma, elemento a ceder)`: el bucle de líneas es único
        # y lo comparten el lector de filas y el columnar (los dos fallan en las mismas líneas).
        self._interpret = interpret or _interpret_frame
        self._f = f
        self.allow_truncated = allow_truncated
        self.truncated = False
        self.count = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._f.close()

    def _truncated(self, lineno: int, why: str) -> None:
        self.truncated = True
        warnings.warn(f"detections truncado en la línea {lineno} ({why}): se leyeron {self.count} fotogramas",
                      stacklevel=3)

    def __iter__(self) -> Iterator[Any]:
        last = None
        lineno = 1
        try:
            it = iter(self._f)
            while True:
                try:
                    line = next(it)
                except StopIteration:
                    return
                except _TRUNCATION_ERRORS as e:  # gzip sin cerrar (trabajo interrumpido)
                    if self.allow_truncated:
                        self._truncated(lineno + 1, f"gzip incompleto: {e}")
                        return
                    raise DetectionsFormatError(f"línea {lineno + 1}: fichero cortado ({e})") from e
                except UnicodeDecodeError as e:
                    raise DetectionsFormatError(f"línea {lineno + 1}: no es texto UTF-8 ({e})") from e
                lineno += 1
                if not line.strip():
                    continue
                try:
                    frame, item = self._interpret(json.loads(line))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as e:
                    # sin salto de línea final = es la última línea y quedó a medias
                    if self.allow_truncated and not line.endswith("\n"):
                        self._truncated(lineno, "última línea incompleta")
                        return
                    raise DetectionsFormatError(f"línea {lineno}: fotograma no válido: {e}") from e
                if last is not None and frame <= last:
                    raise DetectionsFormatError(f"línea {lineno}: fotograma {frame} tras {last} (orden)")
                last = frame
                self.count += 1
                yield item
        finally:
            self.close()


def iter_detections(path: str | Path, allow_truncated: bool = False,
                    _interpret: Callable[[Any], tuple[int, Any]] | None = None
                    ) -> tuple[DetectionsHeader, DetectionsStream]:
    """Lee la cabecera y devuelve un iterador perezoso de fotogramas (no carga el partido).

        header, stream = iter_detections(path)
        with stream:
            for fd in stream: ...
    """
    path = Path(path)
    # el fichero queda abierto a propósito: lo cierra el DetectionsStream
    if path.suffix == ".gz":
        f: TextIO = io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")  # noqa: SIM115
    else:
        f = open(path, encoding="utf-8")  # noqa: SIM115
    try:
        first = f.readline()
        if not first.strip():
            raise DetectionsFormatError("línea 1: fichero vacío o sin cabecera")
        header = DetectionsHeader.from_dict(json.loads(first))
    except json.JSONDecodeError as e:
        f.close()
        raise DetectionsFormatError(f"línea 1: cabecera no es JSON: {e}") from e
    except (UnicodeDecodeError, *_TRUNCATION_ERRORS) as e:
        f.close()
        raise DetectionsFormatError(f"línea 1: no se puede leer la cabecera ({e})") from e
    except BaseException:
        f.close()
        raise
    return header, DetectionsStream(f, allow_truncated, _interpret)


def read_detections(path: str | Path, allow_truncated: bool = False
                    ) -> tuple[DetectionsHeader, list[FrameDetections]]:
    """Carga todos los fotogramas en memoria (para ficheros pequeños y tests)."""
    header, stream = iter_detections(path, allow_truncated)
    with stream:
        return header, list(stream)
