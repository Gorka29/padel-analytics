"""Formato `detections.jsonl` versionado: contrato entre detect (GPU) y analyze (CPU) (ADR-001).

Estructura del fichero (UTF-8, una línea JSON por registro; `.jsonl.gz` se comprime con gzip):

    línea 1   cabecera  {"schema": "padel-detections", "schema_version": 1, "fps": 30.0,
                         "image_size": [1280, 720], "source": "...", "producer": {...},
                         "created_at": "...", "extra": {...}}
    línea 2…  fotograma {"frame": 0, "t": 0.0,
                         "players": [{"bbox": [x1, y1, x2, y2], "conf": 0.9,
                                      "keypoints": [[u, v, c] × 17], "embedding": [...],
                                      "track_id": 3}],
                         "ball": {"u": 640.0, "v": 360.0, "conf": 0.8} | null}
    última    cierre    {"end": true, "n_frames": N}

`keypoints`, `embedding` y `track_id` son opcionales (se omiten si no hay). `track_id` lo rellenan
los adaptadores de trackers de terceros para evaluarlos (T-130); nuestro tracker asigna P1–P4 en
la etapa analyze y no lo necesita.

El registro de cierre es obligatorio: un fichero copiado a medias desde la GPU remota (scp/rsync
cortado) que termine justo en un salto de línea se detecta como truncado en vez de leerse como un
partido más corto.

Reglas (las comprueban el lector y el escritor, así que no se puede escribir un fichero inválido):
- `frame` entero ≥ 0 y estrictamente creciente; `t` finito, ≥ 0 y no decreciente.
- Todos los números finitos, también en `producer`/`extra`: "no hay pelota" es `ball: null`.
- `conf` ∈ [0, 1]; bbox con x2 ≥ x1 e y2 ≥ y1; 17 keypoints (COCO-17) de 3 valores.
- Claves desconocidas = error: un cambio de formato exige subir `schema_version`.
- El escritor no convierte tipos en silencio: `frame=1.7` o `track_id=3.9` son error, no 1 y 3.

Versionado: un fichero con `schema_version` mayor que `SCHEMA_VERSION` se rechaza (actualiza el
código); uno menor se migra registro a registro con `_UPGRADERS` (vacío mientras sólo exista v1).
El registro de cierre no depende de la versión.

El contrato es este módulo: `FrameDetections.to_dict/from_dict` no validan y no deben usarse para
leer o escribir ficheros entre etapas.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import numbers
import operator
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, TextIO

from padel.types import BallDetection, FrameDetections, PlayerDetection

SCHEMA = "padel-detections"
SCHEMA_VERSION = 1
N_KEYPOINTS = 17

# Migraciones: versión de origen N → función(registro, kind) que lo pasa de vN a vN+1, con
# kind = "header" | "frame". Vacío mientras sólo exista la v1.
_UPGRADERS: dict[int, Callable[[dict[str, Any], str], dict[str, Any]]] = {}

_HEADER_KEYS = {"schema", "schema_version", "fps", "image_size", "source", "producer", "created_at",
                "extra"}
_FRAME_KEYS = {"frame", "t", "players", "ball"}
_PLAYER_KEYS = {"bbox", "conf", "keypoints", "embedding", "track_id"}
_BALL_KEYS = {"u", "v", "conf"}
_END_KEYS = {"end", "n_frames"}
_GZIP_MAGIC = b"\x1f\x8b"


class DetectionsFormatError(ValueError):
    """Fichero o registro que no cumple el esquema. Incluye la línea cuando se conoce."""


@dataclass
class DetectionsHeader:
    """Metadatos de un fichero de detecciones (primera línea)."""

    fps: float | None = None
    image_size: tuple[int, int] | None = None  # (ancho, alto) en píxeles
    source: str | None = None  # vídeo o URL RTSP de origen
    producer: dict[str, Any] = field(default_factory=dict)  # modelo, pesos (sha256), commit…
    created_at: str | None = None  # ISO 8601
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION  # versión del fichero leído (al escribir, la actual)

    def __post_init__(self) -> None:
        # None y {} son lo mismo: así la ida y vuelta de la cabecera es exacta
        self.producer = {} if self.producer is None else self.producer
        self.extra = {} if self.extra is None else self.extra

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "fps": self.fps,
            "image_size": list(self.image_size) if self.image_size is not None else None,
            "source": self.source,
            "producer": self.producer,
            "created_at": self.created_at,
            "extra": self.extra,
        }


# --------------------------------------------------------------------------- validación


def _err(msg: str, where: str) -> DetectionsFormatError:
    return DetectionsFormatError(f"{where}: {msg}")


def _num(x: Any, name: str, where: str) -> float:
    # bool es subclase de int: se rechaza explícitamente
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise _err(f"`{name}` debe ser numérico (es {type(x).__name__})", where)
    x = float(x)
    if not math.isfinite(x):
        raise _err(f"`{name}` no es finito ({x})", where)
    return x


def _conf(x: Any, name: str, where: str) -> float:
    c = _num(x, name, where)
    if not 0.0 <= c <= 1.0:
        raise _err(f"`{name}` fuera de [0, 1] ({c})", where)
    return c


def _int(x: Any, name: str, where: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise _err(f"`{name}` debe ser entero (es {type(x).__name__})", where)
    return x


def _keys(d: Any, allowed: set[str], required: set[str], what: str, where: str) -> dict:
    if not isinstance(d, dict):
        raise _err(f"{what} debe ser un objeto JSON", where)
    unknown = set(d) - allowed
    if unknown:
        raise _err(f"claves desconocidas en {what}: {sorted(unknown)}", where)
    missing = required - set(d)
    if missing:
        raise _err(f"faltan claves en {what}: {sorted(missing)}", where)
    return d


def _parse_header(d: Any, where: str) -> DetectionsHeader:
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise _err(f"la primera línea no es una cabecera `{SCHEMA}`", where)
    version = _int(d.get("schema_version"), "schema_version", where)
    if version > SCHEMA_VERSION:
        raise _err(
            f"schema_version {version} es más nueva que la soportada ({SCHEMA_VERSION}); "
            "actualiza padel-analytics",
            where,
        )
    if version < 1:
        raise _err(f"schema_version inválida ({version})", where)
    d = _upgrade(d, version, "header", where)
    _keys(d, _HEADER_KEYS, {"schema", "schema_version"}, "la cabecera", where)
    fps = d.get("fps")
    if fps is not None:
        fps = _num(fps, "fps", where)
        if fps <= 0:
            raise _err(f"`fps` debe ser > 0 ({fps})", where)
    size = d.get("image_size")
    if size is not None:
        if not isinstance(size, list) or len(size) != 2:
            raise _err("`image_size` debe ser [ancho, alto]", where)
        size = tuple(_int(s, "image_size", where) for s in size)
        if min(size) <= 0:
            raise _err(f"`image_size` debe ser positivo ({size})", where)
    for name in ("source", "created_at"):
        if d.get(name) is not None and not isinstance(d[name], str):
            raise _err(f"`{name}` debe ser texto", where)
    for name in ("producer", "extra"):
        if d.get(name) is not None and not isinstance(d[name], dict):
            raise _err(f"`{name}` debe ser un objeto JSON", where)
    return DetectionsHeader(
        fps=fps,
        image_size=size,
        source=d.get("source"),
        producer=d.get("producer") or {},
        created_at=d.get("created_at"),
        extra=d.get("extra") or {},
        schema_version=version,
    )


def _parse_player(d: Any, where: str) -> PlayerDetection:
    _keys(d, _PLAYER_KEYS, {"bbox", "conf"}, "un jugador", where)
    bbox = d["bbox"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise _err("`bbox` debe ser [x1, y1, x2, y2]", where)
    x1, y1, x2, y2 = (_num(b, "bbox", where) for b in bbox)
    if x2 < x1 or y2 < y1:
        raise _err(f"`bbox` invertida ({[x1, y1, x2, y2]})", where)
    kps = d.get("keypoints")
    if kps is not None:
        if not isinstance(kps, list) or len(kps) != N_KEYPOINTS:
            raise _err(f"`keypoints` debe tener {N_KEYPOINTS} puntos (COCO-17)", where)
        parsed = []
        for k in kps:
            if not isinstance(k, list) or len(k) != 3:
                raise _err("cada keypoint debe ser [u, v, conf]", where)
            parsed.append(
                (_num(k[0], "keypoint.u", where), _num(k[1], "keypoint.v", where),
                 _conf(k[2], "keypoint.conf", where))
            )
        kps = parsed
    emb = d.get("embedding")
    if emb is not None:
        if not isinstance(emb, list) or not emb:
            raise _err("`embedding` debe ser una lista no vacía", where)
        emb = [_num(e, "embedding", where) for e in emb]
    tid = d.get("track_id")
    if tid is not None:
        tid = _int(tid, "track_id", where)
    return PlayerDetection(
        bbox=(x1, y1, x2, y2), conf=_conf(d["conf"], "conf", where), keypoints=kps,
        embedding=emb, track_id=tid,
    )


def _parse_frame(d: Any, where: str) -> FrameDetections:
    _keys(d, _FRAME_KEYS, {"frame", "t"}, "el fotograma", where)
    frame = _int(d["frame"], "frame", where)
    if frame < 0:
        raise _err(f"`frame` negativo ({frame})", where)
    t = _num(d["t"], "t", where)
    if t < 0:
        raise _err(f"`t` negativo ({t})", where)
    players_raw = d.get("players", [])
    if not isinstance(players_raw, list):
        raise _err("`players` debe ser una lista", where)
    players = [_parse_player(p, where) for p in players_raw]
    ball = d.get("ball")
    if ball is not None:
        _keys(ball, _BALL_KEYS, _BALL_KEYS, "la pelota", where)
        ball = BallDetection(
            u=_num(ball["u"], "ball.u", where), v=_num(ball["v"], "ball.v", where),
            conf=_conf(ball["conf"], "ball.conf", where),
        )
    return FrameDetections(frame=frame, t=t, players=players, ball=ball)


def _upgrade(d: Any, version: int, kind: str, where: str) -> Any:
    while version < SCHEMA_VERSION:
        up = _UPGRADERS.get(version)
        if up is None:
            raise _err(f"no hay migración de schema_version {version} a {version + 1}", where)
        if not isinstance(d, dict):
            raise _err("el registro debe ser un objeto JSON", where)
        try:
            d = up(d, kind)
        except DetectionsFormatError:
            raise
        except Exception as e:  # cualquier fallo del upgrader con un registro inesperado
            raise _err(f"no se pudo migrar de v{version} a v{version + 1}: {e!r}", where) from e
        version += 1
    return d


class _Order:
    """Comprueba que `frame` crece estrictamente y `t` no decrece."""

    def __init__(self) -> None:
        self.frame: int | None = None
        self.t: float | None = None

    def check(self, fd: FrameDetections, where: str) -> None:
        if self.frame is not None and fd.frame <= self.frame:
            raise _err(f"`frame` no creciente ({self.frame} → {fd.frame})", where)
        if self.t is not None and fd.t < self.t:
            raise _err(f"`t` decreciente ({self.t} → {fd.t})", where)
        self.frame, self.t = fd.frame, fd.t


# --------------------------------------------------------------------------- serialización


def _w_int(x: Any, name: str, where: str) -> int:
    """Entero estricto al escribir: acepta int y enteros numpy; rechaza bool y floats."""
    if isinstance(x, bool):
        raise _err(f"`{name}` debe ser entero (es bool)", where)
    try:
        return operator.index(x)
    except TypeError:
        raise _err(f"`{name}` debe ser entero (es {type(x).__name__}: {x!r})", where) from None


def _w_num(x: Any, name: str, where: str) -> float:
    """Número al escribir: float/int y escalares numpy; rechaza bool y no numéricos."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise _err(f"`{name}` debe ser numérico (es {type(x).__name__})", where)
    return float(x)


def _frame_to_json(fd: FrameDetections, where: str) -> dict[str, Any]:
    players = []
    for p in fd.players:
        bbox = list(p.bbox)
        if len(bbox) != 4:
            raise _err("`bbox` debe ser [x1, y1, x2, y2]", where)
        rec: dict[str, Any] = {
            "bbox": [_w_num(b, "bbox", where) for b in bbox],
            "conf": _w_num(p.conf, "conf", where),
        }
        if p.keypoints is not None:
            kps = []
            for k in p.keypoints:
                k = list(k)
                if len(k) != 3:
                    raise _err("cada keypoint debe ser (u, v, conf)", where)
                kps.append([_w_num(c, "keypoint", where) for c in k])
            rec["keypoints"] = kps
        if p.embedding is not None:
            rec["embedding"] = [_w_num(e, "embedding", where) for e in p.embedding]
        if p.track_id is not None:
            rec["track_id"] = _w_int(p.track_id, "track_id", where)
        players.append(rec)
    ball = None
    if fd.ball is not None:
        ball = {
            "u": _w_num(fd.ball.u, "ball.u", where),
            "v": _w_num(fd.ball.v, "ball.v", where),
            "conf": _w_num(fd.ball.conf, "ball.conf", where),
        }
    return {
        "frame": _w_int(fd.frame, "frame", where),
        "t": _w_num(fd.t, "t", where),
        "players": players,
        "ball": ball,
    }


def _dumps(d: dict[str, Any], where: str) -> str:
    # allow_nan=False: un NaN que escape a la validación (p. ej. dentro de `producer`) no llega
    # nunca al fichero; tipos no serializables (numpy dentro de `extra`) también son error de formato
    try:
        return json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as e:
        raise _err(f"registro no serializable: {e}", where) from e


def _reject_constant(name: str) -> Any:
    raise ValueError(f"constante no permitida: {name}")


def _loads(line: str, where: str) -> Any:
    try:
        return json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as e:
        raise _err(f"JSON inválido (¿fichero truncado?): {e.msg}", where) from e
    except ValueError as e:  # NaN / Infinity en cualquier parte, también anidado
        raise _err(f"número no finito: {e}", where) from e


def _is_gz_name(path: Path) -> bool:
    return path.suffix.lower() == ".gz"


def _open_read(path: Path) -> TextIO:
    """Abre para leer; gzip según los bytes mágicos, no según el nombre."""
    with open(path, "rb") as fh:
        gz = fh.read(2) == _GZIP_MAGIC
    if gz:
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="\n")
    return open(path, encoding="utf-8", newline="\n")


class DetectionsWriter:
    """Escritor en streaming, atómico: escribe en un temporal único y renombra al cerrar sin error.

    Así un trabajo GPU que se interrumpe nunca deja un `detections.jsonl` truncado que la etapa
    analyze pueda consumir como si estuviera completo (y si ya existía uno, queda intacto).
    Cada instancia se usa en un solo `with`.

        with DetectionsWriter(path, DetectionsHeader(fps=30)) as w:
            for fd in frames:
                w.write(fd)
    """

    def __init__(self, path: str | os.PathLike, header: DetectionsHeader | None = None):
        self.path = Path(path)
        self.header = header or DetectionsHeader()
        self._tmp: Path | None = None
        self._fh: TextIO | None = None
        self._used = False
        self._order = _Order()
        self.n_frames = 0

    def __enter__(self) -> Self:
        if self._used:
            raise RuntimeError("DetectionsWriter no es reutilizable: crea uno nuevo")
        self._used = True
        # serializa y valida la cabecera ANTES de crear nada en disco
        line = _dumps(self.header.to_dict(), "cabecera")
        _parse_header(_loads(line, "cabecera"), "cabecera")
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        self._tmp = Path(tmp)
        raw = os.fdopen(fd, "wb")
        try:
            # la compresión la decide la ruta final, no la del temporal
            binary = gzip.GzipFile(fileobj=raw, mode="wb") if _is_gz_name(self.path) else raw
            self._raw = raw
            self._fh = io.TextIOWrapper(binary, encoding="utf-8", newline="\n")
            self._fh.write(line + "\n")
        except BaseException:
            raw.close()
            self._tmp.unlink(missing_ok=True)
            raise
        return self

    def write(self, fd: FrameDetections) -> None:
        if self._fh is None:
            raise RuntimeError("DetectionsWriter no está abierto (usa `with`)")
        where = f"fotograma {getattr(fd, 'frame', '?')}"
        line = _dumps(_frame_to_json(fd, where), where)
        self._order.check(_parse_frame(_loads(line, where), where), where)
        self._fh.write(line + "\n")
        self.n_frames += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self._fh is not None and self._tmp is not None
        fh, self._fh = self._fh, None
        ok = False
        try:
            if exc_type is None:
                fh.write(_dumps({"end": True, "n_frames": self.n_frames}, "cierre") + "\n")
            fh.flush()
            binary = fh.detach()  # separa el texto sin cerrar `raw`
            if binary is not self._raw:
                binary.close()  # GzipFile escribe su cola en `raw` y no lo cierra
            if exc_type is None:
                self._raw.flush()
                # mkstemp crea con 0600 sin aplicar el umask: se restaura el modo de un open normal
                umask = os.umask(0)
                os.umask(umask)
                os.fchmod(self._raw.fileno(), 0o666 & ~umask)
                os.fsync(self._raw.fileno())
            self._raw.close()
            if exc_type is None:
                os.replace(self._tmp, self.path)
                ok = True
        finally:
            if not self._raw.closed:
                self._raw.close()
            if not ok:
                self._tmp.unlink(missing_ok=True)


def write_detections(
    path: str | os.PathLike,
    frames: Iterable[FrameDetections],
    header: DetectionsHeader | None = None,
) -> int:
    """Escribe todos los fotogramas. Devuelve cuántos se escribieron."""
    with DetectionsWriter(path, header) as w:
        for fd in frames:
            w.write(fd)
    return w.n_frames


def _read_header(fh: TextIO, path: Path) -> tuple[DetectionsHeader, int]:
    for lineno, line in enumerate(fh, start=1):
        if not line.strip():
            continue
        where = f"{path.name}:{lineno}"
        return _parse_header(_loads(line, where), where), lineno
    raise DetectionsFormatError(f"{path.name}: fichero vacío (falta la cabecera)")


def iter_detections(
    path: str | os.PathLike,
) -> tuple[DetectionsHeader, Iterator[FrameDetections]]:
    """Lee la cabecera ya y devuelve un iterador perezoso de fotogramas validados.

    El fichero de los fotogramas sólo se abre al empezar a iterar y se cierra al agotarse (o al
    cerrar/descartar el generador). El error de fichero truncado (sin registro de cierre) salta
    al llegar al final.
    """
    path = Path(path)
    try:
        with _open_read(path) as fh:
            header, header_line = _read_header(fh, path)
    except (EOFError, OSError, UnicodeDecodeError) as e:
        if isinstance(e, FileNotFoundError):
            raise
        raise DetectionsFormatError(f"{path.name}: no se puede leer: {e!r}") from e

    def frames() -> Iterator[FrameDetections]:
        order = _Order()
        n = 0
        ended = False
        lineno = header_line
        try:
            with _open_read(path) as fh:
                for lineno, line in enumerate(fh, start=1):
                    if lineno <= header_line or not line.strip():
                        continue
                    where = f"{path.name}:{lineno}"
                    if ended:
                        raise _err("hay registros después del cierre", where)
                    d = _loads(line, where)
                    if isinstance(d, dict) and "end" in d:
                        _keys(d, _END_KEYS, _END_KEYS, "el cierre", where)
                        if d["end"] is not True or _int(d["n_frames"], "n_frames", where) != n:
                            raise _err(
                                f"cierre incoherente ({d}) tras {n} fotogramas", where
                            )
                        ended = True
                        continue
                    if header.schema_version < SCHEMA_VERSION:
                        d = _upgrade(d, header.schema_version, "frame", where)
                    fd = _parse_frame(d, where)
                    order.check(fd, where)
                    n += 1
                    yield fd
        except (EOFError, OSError, UnicodeDecodeError) as e:
            raise DetectionsFormatError(
                f"{path.name}: error de lectura tras la línea {lineno} (¿fichero truncado o "
                f"corrupto?): {e!r}"
            ) from e
        if not ended:
            raise DetectionsFormatError(
                f"{path.name}: falta el registro de cierre tras {n} fotogramas (fichero truncado)"
            )

    return header, frames()


def read_detections(path: str | os.PathLike) -> tuple[DetectionsHeader, list[FrameDetections]]:
    """Lee y valida el fichero completo."""
    header, it = iter_detections(path)
    return header, list(it)
