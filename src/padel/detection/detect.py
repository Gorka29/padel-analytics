"""Paso detect: de fotogramas a `FrameDetections` con detectores inyectables (T-030, ADR-006).

Sólo biblioteca estándar y lo que ya usa el núcleo: ni torch ni OpenCV. Los modelos reales entran
como adaptadores que cumplen `PlayerDetector` y `BallDetector` (protocolos estructurales: no se
hereda de nada).

Contrato de un detector:

- Un resultado por elemento pedido, en el mismo orden. Cada fotograma se pide una sola vez, en
  orden creciente, en lotes de `batch` (el último puede ser menor); el resultado no puede depender
  de cómo se agrupan los lotes, salvo redondeo de la inferencia.
- `pixel_format` (`rgb24` o `bgr24`) es el orden de canales de las imágenes que recibe.
- La pelota recibe una ventana de `window` fotogramas (impar), en orden temporal y centrada: el
  resultado es del elemento `window // 2`. En los bordes del vídeo se repite el fotograma más
  cercano (con `window = 3`: `(0, 0, 1)` y `(n-2, n-1, n-1)`); el `index` repetido lo delata y,
  si el modelo no sirve ahí, el adaptador devuelve `None`.
- Coordenadas en píxeles del fotograma recibido, `(u, v)`, con el centro del píxel en `(j, i)`:
  pelota, keypoints y los cuatro bordes de `bbox`. Un modelo que da cajas en coordenadas de borde
  (`[0, ancho]`) resta 0,5, como ya hace `ball_predict`. En los keypoints, que haya que restarlo o
  no depende de la convención con que se entrenó el modelo, y lo comprueba el adaptador. El
  adaptador deshace también su reescalado.
- Un keypoint que no se ve lleva confianza 0 y coordenadas finitas; keypoints, descriptor y
  `track_id` son opcionales. Un valor no finito es un error, nunca un registro.
- Forma constante en cada pasada: todos los `keypoints` no nulos tienen el mismo número K y todos
  los `embedding` no nulos el mismo tamaño D (los fija el primero), y `track_id` cabe en int64.
  «Sin keypoints» es `None`, no `[]`.
- Un detector puede guardar estado entre llamadas y servir para varios vídeos: lo reinicia cuando
  el centro recibido no es el siguiente al último que recibió. El paso no llama a ningún método
  de reinicio.
- Las imágenes son de sólo lectura (los detectores y las ventanas vecinas las comparten): quien
  quiera escribir, copia.
"""

from __future__ import annotations

import functools
import math
import numbers
import os
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from padel.detection.clothing import ClothingDetector
from padel.detections_io import DetectionsHeader, DetectionsWriter
from padel.types import BallDetection, FrameDetections, PlayerDetection
from padel.video import Frame, VideoError, VideoReader

PixelFormat = Literal["rgb24", "bgr24"]
_PIXEL_FORMATS = ("rgb24", "bgr24")


class PlayerDetector(Protocol):
    """Personas de cada fotograma."""

    pixel_format: PixelFormat

    def detect(self, frames: Sequence[Frame]) -> Sequence[Sequence[PlayerDetection]]: ...


class BallDetector(Protocol):
    """Pelota del fotograma central de cada ventana (`None`: no se ve)."""

    pixel_format: PixelFormat
    window: int  # impar >= 1; 1 = sólo el fotograma

    def detect(self, windows: Sequence[tuple[Frame, ...]]) -> Sequence[BallDetection | None]: ...


class DetectError(RuntimeError):
    """Un detector falló o devolvió algo que no cumple el contrato."""


# ------------------------------------------------------------------------------------------ configuración

def _is_positive_int(x: object) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool) and x >= 1


def _validate(players: PlayerDetector, ball: BallDetector | None, batch: int,
              source_format: str) -> None:
    if not _is_positive_int(batch):
        raise ValueError(f"batch debe ser un entero >= 1: {batch!r}")
    formats = [("source_format", source_format), ("jugadores", players.pixel_format)]
    if ball is not None:
        if not _is_positive_int(ball.window) or ball.window % 2 == 0:
            raise ValueError(f"window debe ser un entero impar >= 1: {ball.window!r}")
        formats.append(("pelota", ball.pixel_format))
    for name, value in formats:
        if value not in _PIXEL_FORMATS:
            raise ValueError(f"pixel_format de {name} no soportado: {value!r} ({_PIXEL_FORMATS})")


# ------------------------------------------------------------------------------------------ validación

def _finite(values: Iterable[object]) -> bool:
    return all(isinstance(x, numbers.Real) and math.isfinite(x) for x in values)


def _check_player(p: object, shape: dict[str, int]) -> str | None:
    """`shape` lleva K (`keypoints`) y D (`embedding`) de la pasada: los fija el primero."""
    if not isinstance(p, PlayerDetection):
        return f"se esperaba PlayerDetection, no {type(p).__name__}"
    if len(p.bbox) != 4 or not _finite(p.bbox) or not _finite((p.conf,)):
        return "bbox o conf con un valor no finito o de tipo equivocado"
    # `Sized` antes de recorrer: un generador se agotaría al validarlo y se escribiría vacío
    if p.keypoints is not None and not (
            isinstance(p.keypoints, Sized)
            and all(len(k) == 3 and _finite(k) for k in p.keypoints)):
        return "keypoints con un valor no finito o de tipo equivocado"
    if p.embedding is not None and not (isinstance(p.embedding, Sized) and _finite(p.embedding)):
        return "embedding con un valor no finito o de tipo equivocado"
    if p.track_id is not None:
        if not isinstance(p.track_id, numbers.Integral):
            return f"track_id no entero: {p.track_id!r}"
        if not -2**63 <= int(p.track_id) < 2**63:
            return f"track_id fuera de int64: {p.track_id}"
    # lo que exige `read_detection_columns`: un fichero que no puede leer tiraría la pasada entera
    if p.keypoints is not None:
        k = shape.setdefault("keypoints", len(p.keypoints))
        if len(p.keypoints) != k:
            return f"{len(p.keypoints)} keypoints y los anteriores de la pasada eran {k}"
    if p.embedding is not None:
        d = shape.setdefault("embedding", len(p.embedding))
        if len(p.embedding) != d:
            return f"descriptor de {len(p.embedding)} valores y los anteriores de la pasada eran {d}"
    return None


def _check_players(item: object, shape: dict[str, int]) -> str | None:
    if not isinstance(item, list):
        return f"se esperaba una secuencia de PlayerDetection, no {type(item).__name__}"
    return next((msg for msg in (_check_player(p, shape) for p in item) if msg), None)


def _check_ball(item: object) -> str | None:
    if item is None:
        return None
    if not isinstance(item, BallDetection):
        return f"se esperaba BallDetection o None, no {type(item).__name__}"
    if not _finite((item.u, item.v, item.conf)):
        return "pelota con un valor no finito o de tipo equivocado"
    return None


def _call(detector, role: str, inputs: list, indices: list[int],
          check: Callable[[object], str | None]) -> list:
    """Llama al detector y valida el resultado; todo fallo es un `DetectError` con su sitio."""
    who = f"detector de {role} ({type(detector).__name__})"
    span = f"fotogramas {indices[0]}-{indices[-1]}"
    problem = None
    try:
        results = list(detector.detect(inputs))
        if len(results) != len(inputs):
            problem = f"{span}: devolvió {len(results)} resultados para {len(inputs)}"
        else:
            if role == "jugadores":  # cada elemento puede ser un generador
                results = [list(r) if isinstance(r, Iterable) else r for r in results]
            for index, item in zip(indices, results, strict=True):
                try:
                    message = check(item)
                except (TypeError, ValueError) as e:  # p. ej. `bbox=None`
                    message = f"valor de tipo equivocado: {e}"
                if message:
                    problem = f"fotograma {index}: {message}"
                    break
    except Exception as e:
        raise DetectError(f"{who}, {span}: {type(e).__name__}: {e}") from e
    if problem:
        raise DetectError(f"{who}, {problem}")
    return results


# ------------------------------------------------------------------------------------------ paso

def _convert(frame: Frame, target: str, source_format: str) -> Frame:
    if target == source_format:
        return frame
    image = np.ascontiguousarray(frame.image[..., ::-1])
    image.flags.writeable = False
    return Frame(frame.index, frame.timestamp, image)


def _run_batch(buffer: deque, base: int, start: int, end: int, n_read: int,
               players: PlayerDetector, ball: BallDetector | None,
               shape: dict[str, int]) -> list[FrameDetections]:
    """Detecta los centros `[start, end)`. Va aparte para que las ventanas no sobrevivan al lote."""
    centers = [buffer[k - base][0] for k in range(start, end)]
    indices = [f.index for f in centers]
    people = _call(players, "jugadores", centers, indices,
                   functools.partial(_check_players, shape=shape))
    balls = [None] * len(centers)
    if ball is not None:
        h = ball.window // 2
        windows = [
            tuple(buffer[min(max(k + j, 0), n_read - 1) - base][1] for j in range(-h, h + 1))
            for k in range(start, end)
        ]
        balls = _call(ball, "pelota", windows, indices, _check_ball)
    return [FrameDetections(frame=f.index, t=f.timestamp, players=p, ball=b)
            for f, p, b in zip(centers, people, balls, strict=True)]


def _detect(frames: Iterable[Frame], players: PlayerDetector, ball: BallDetector | None,
            batch: int, source_format: str) -> Iterator[FrameDetections]:
    h = ball.window // 2 if ball is not None else 0
    player_format = players.pixel_format
    ball_format = ball.pixel_format if ball is not None else player_format
    # (fotograma para jugadores, fotograma para pelota) de las posiciones `base` en adelante
    buffer: deque[tuple[Frame, Frame]] = deque()
    base = start = n_read = 0
    shape: dict[str, int] = {}  # K y D de esta pasada
    it = iter(frames)
    done = False
    while True:
        while not done and n_read < start + batch + h:
            frame = next(it, None)
            if frame is None:
                done = True
                break
            frame.image.flags.writeable = False
            for_players = _convert(frame, player_format, source_format)
            for_ball = (for_players if ball_format == player_format
                        else _convert(frame, ball_format, source_format))
            buffer.append((for_players, for_ball))
            n_read += 1
            frame = for_players = for_ball = None  # no retener lo que salga del búfer
        end = min(start + batch, n_read)
        if end <= start:
            return
        yield from _run_batch(buffer, base, start, end, n_read, players, ball, shape)
        start = end
        while buffer and base < start - h:
            buffer.popleft()
            base += 1


def detect_frames(frames: Iterable[Frame], players: PlayerDetector, ball: BallDetector | None = None,
                  *, batch: int = 8, source_format: PixelFormat = "rgb24") -> Iterator[FrameDetections]:
    """Un `FrameDetections` por fotograma de `frames` (cuyos canales van en `source_format`).

    El iterador nunca se lee más de `batch + window // 2` fotogramas por delante del último
    entregado, y el búfer guarda como mucho `batch + window - 1` (el doble de imágenes si algún
    detector pide otro orden de canales).
    """
    _validate(players, ball, batch, source_format)
    return _detect(frames, players, ball, batch, source_format)


def detect_video(source: str | Path, out: str | Path, players: PlayerDetector,
                 ball: BallDetector | None = None, *, batch: int = 8,
                 meta: Mapping[str, Any] | None = None, clothing: bool = False) -> int:
    """Vídeo -> `detections.jsonl[.gz]` en una sola decodificación; devuelve los fotogramas escritos.

    Sólo admite ficheros cuyo final se puede comprobar (`VideoReader.end_checkable`: MP4/MOV,
    Matroska y AVI cerrado); el resto (MPEG-TS, FLV, RTSP) es un `VideoError` antes de llamar a
    ningún detector. Tampoco se detecta un fichero de tamaño completo dañado por dentro (zonas a
    cero): pueden salir menos registros y, tras el hueco, `frame` y `t` quedan adelantados.

    La salida es atómica: se escribe en un temporal del mismo directorio y sólo al final se
    renombra a `out`. Ante cualquier fallo (`DetectError`, `VideoError` de un vídeo cortado o sin
    fotogramas, `OSError`, una interrupción) `out` no se crea ni se toca. Si `out` existe tiene
    que ser un fichero normal (`ValueError`); si es un enlace simbólico se sustituye el enlace y
    su destino no se toca. `meta` va tal cual a la cabecera: el paso no añade nada.

    `clothing=True` (T-307; apagada por defecto) rellena `embedding` con el color de la ropa
    (`padel.detection.clothing`).
    """
    out = Path(out)
    if clothing:
        players = ClothingDetector(players)
    _validate(players, ball, batch, players.pixel_format)
    if out.exists() and os.path.exists(source) and os.path.samefile(source, out):
        raise ValueError(f"la salida es el propio vídeo de origen: {out}")
    if out.exists() and not out.is_file():
        raise ValueError(f"la salida existe y no es un fichero normal: {out}")
    with VideoReader(source, pixel_format=players.pixel_format) as reader:
        info = reader.info
        if not reader.end_checkable:  # antes de gastar GPU
            raise VideoError(f"no se puede comprobar si el vídeo está completo ({info.source}): se "
                             f"admiten MP4/MOV, Matroska y AVI con el índice cerrado")
        if info.avg_fps is not None and info.avg_fps != info.fps:
            warnings.warn(f"fps medio {float(info.avg_fps):.3f} distinto de {float(info.fps):.3f} "
                          f"({info.source}): el tiempo es nominal", stacklevel=2)
        header = DetectionsHeader(float(info.fps), (info.width, info.height), dict(meta or {}))
        # el sufijo se conserva: el escritor decide gzip por `.gz`. Sin `mkstemp` (dejaría 0600)
        tmp = out.with_name(f".tmp-{os.getpid()}-{out.name}")
        try:
            with DetectionsWriter(tmp, header) as writer:
                for record in detect_frames(reader, players, ball, batch=batch,
                                            source_format=players.pixel_format):
                    writer.write(record)
            cause = f": {reader.truncated_reason}" if reader.truncated else ""
            if not writer.count:
                raise VideoError(f"el vídeo no tiene fotogramas ({info.source}){cause}")
            if reader.truncated:
                raise VideoError(
                    f"vídeo cortado tras el fotograma {writer.count - 1} ({info.source}){cause}")
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return writer.count
