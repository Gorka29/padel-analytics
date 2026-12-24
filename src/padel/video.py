"""Lector de vídeo por subprocess de FFmpeg (T-032, ADR-014).

Sólo biblioteca estándar + numpy: ni OpenCV ni torch. `ffprobe` da fps (exacto, como
`Fraction`) y tamaño; `ffmpeg` decodifica a `rawvideo` por una tubería.

Supuestos y límites:

- Vídeo de fps constante: `timestamp = index / fps` con el fps real. En vídeo de fps variable
  (móviles) o en RTSP con fotogramas descartados el tiempo es nominal; `VideoInfo` conserva
  `avg_fps` para que quien llame avise si difiere de `fps`.
- Se lee sólo el primer stream de vídeo; no se reconecta (lo decide el llamador).
- Orden de canales por defecto `rgb24`. Ultralytics trata un `ndarray` como BGR: el adaptador
  debe pedir `pixel_format="bgr24"` o invertir los canales.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, Self
from urllib.parse import urlparse

import numpy as np

_MAX_FPS = 240
_PIXEL_FORMATS = ("rgb24", "bgr24")
_STREAM_SCHEMES = {"rtsp", "rtsps"}
# ffmpeg acaba con código 0 ante un fichero cortado y sólo a veces lo dice en la salida de error;
# por eso se mira además la estructura del contenedor (`_container_end`, T-030)
_TRUNCATED_MESSAGES = ("partial file", "File ended prematurely")  # MP4/MOV, Matroska
_STDERR_SCAN_BYTES = 64 * 1024
# tipos de la primera caja por los que se reconoce un MP4/MOV (nunca por la extensión)
_MP4_BOXES = frozenset(
    (b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot", b"moof", b"mfra", b"sidx",
     b"styp", b"uuid", b"udta", b"meta", b"emsg", b"prft"))
_MATROSKA_MAGIC = b"\x1a\x45\xdf\xa3"


class VideoError(RuntimeError):
    """Fallo al abrir o decodificar un vídeo (el mensaje lleva la causa)."""


@dataclass(frozen=True)
class VideoInfo:
    """Metadatos del primer stream de vídeo."""

    width: int
    height: int
    fps: Fraction  # fotogramas/s exactos (p. ej. 30000/1001)
    source: str
    is_stream: bool = False
    avg_fps: Fraction | None = None


@dataclass(frozen=True)
class Frame:
    """Un fotograma decodificado."""

    index: int  # 0, 1, 2… en orden de decodificación
    timestamp: float  # s; index / fps
    image: np.ndarray  # uint8 (H, W, 3), C-contiguo, canales según `pixel_format`


def _fraction(text: object) -> Fraction | None:
    try:
        f = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return f if 0 < f <= _MAX_FPS else None


def _is_stream(source: str | Path) -> bool:
    """True para RTSP; lanza `VideoError` ante cualquier otro esquema de red."""
    scheme = urlparse(str(source)).scheme
    if scheme in _STREAM_SCHEMES:
        return True
    if len(scheme) > 1:  # una letra = unidad de Windows
        raise VideoError(f"esquema no soportado: {scheme!r} ({source})")
    return False


def _source_arg(source: str | Path, is_stream: bool) -> str:
    """URL tal cual, o ruta local resuelta (no se interpreta como opción)."""
    return str(source) if is_stream else str(Path(source).resolve())


def _input_options(is_stream: bool, rtsp_transport: str, io_timeout: float) -> list[str]:
    if not is_stream:
        return []
    return ["-rtsp_transport", rtsp_transport, "-timeout", str(int(io_timeout * 1e6))]


def probe(
    source: str | Path,
    *,
    ffprobe: str = "ffprobe",
    timeout: float = 15.0,
    rtsp_transport: str = "tcp",
    io_timeout: float = 10.0,
) -> VideoInfo:
    """Sondea tamaño y fps con ffprobe. Lanza `VideoError` con la causa si falla."""
    src = str(source)
    stream = _is_stream(src)
    if not stream and not Path(src).exists():
        raise VideoError(f"No such file: {src}")
    cmd = [
        ffprobe, "-v", "error", *_input_options(stream, rtsp_transport, io_timeout),
        "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,codec_name", "-of", "json",
        "-i", _source_arg(src, stream),
    ]
    try:
        res = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as e:
        raise VideoError(f"no se pudo ejecutar {ffprobe}: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise VideoError(f"ffprobe excedió {timeout}s sondeando {src}") from e
    if res.returncode != 0:
        raise VideoError(f"ffprobe falló con {src}: {res.stderr.strip()}")
    try:
        streams = json.loads(res.stdout).get("streams") or []
    except json.JSONDecodeError as e:
        raise VideoError(f"salida de ffprobe ilegible para {src}: {e}") from e
    if not streams:
        raise VideoError(f"sin stream de vídeo en {src}: {res.stderr.strip()}")
    s = streams[0]
    avg = _fraction(s.get("avg_frame_rate"))
    fps = _fraction(s.get("r_frame_rate")) or avg
    if fps is None:
        raise VideoError(f"fps no válido en {src}: {s.get('r_frame_rate')!r}")
    try:
        w, h = int(s["width"]), int(s["height"])
    except (KeyError, TypeError, ValueError) as e:
        raise VideoError(f"tamaño no disponible en {src}") from e
    return VideoInfo(w, h, fps, src, stream, avg)


def count_frames(source: str | Path, *, ffprobe: str = "ffprobe", timeout: float = 60.0) -> int:
    """Número de fotogramas del primer stream de vídeo (`ffprobe -count_packets`, sin decodificar).

    Supone fps constante y un paquete por fotograma (H.264/H.265 progresivo en MP4/MKV).
    Lanza `VideoError` con la causa si falla. Sólo ficheros locales."""
    src = str(source)
    if _is_stream(src):
        raise VideoError(f"no se pueden contar los fotogramas de un stream: {src}")
    if not Path(src).exists():
        raise VideoError(f"No such file: {src}")
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
        "stream=nb_read_packets", "-of", "json", "-i", _source_arg(src, False),
    ]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise VideoError(f"no se pudo ejecutar {ffprobe}: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise VideoError(f"ffprobe excedió {timeout}s contando fotogramas de {src}") from e
    if res.returncode != 0:
        raise VideoError(f"ffprobe falló con {src}: {res.stderr.strip()}")
    try:
        streams = json.loads(res.stdout).get("streams") or []
        n = int(streams[0]["nb_read_packets"])
    except (json.JSONDecodeError, IndexError, KeyError, TypeError, ValueError) as e:
        raise VideoError(f"recuento de fotogramas ilegible para {src}: {e}") from e
    if n < 0:
        raise VideoError(f"recuento de fotogramas no válido para {src}: {n}")
    return n


def _mp4_end(f: BinaryIO, total: int) -> tuple[str, str]:
    """Salta de caja en caja de primer nivel sin leer sus datos."""
    pos = 0
    while pos < total:
        f.seek(pos)
        head = f.read(16)
        if len(head) < 8:
            return "cut", f"cabecera de caja a medias en el byte {pos}"
        kind = head[4:8]
        # la primera la reconoció `_container_end`; después, un tipo fuera de la lista sólo se salta
        # si parece una caja (tipo imprimible, tamaño válido y cabe entera): si no, es basura al final
        known = kind in _MP4_BOXES
        if not known and not all(0x20 <= c <= 0x7E for c in kind):
            break
        size, minimum = int.from_bytes(head[:4], "big"), 8
        if size == 0:  # la caja llega hasta el final del fichero
            break
        if size == 1:  # tamaño de 64 bits
            if len(head) < 16:
                if not known:
                    break
                return "cut", f"cabecera de caja a medias en el byte {pos}"
            size, minimum = int.from_bytes(head[8:16], "big"), 16
        if size < minimum:
            break  # tamaño imposible: basura al final
        if pos + size > total:
            if not known:
                break
            name = kind.decode("ascii", "replace")
            return "cut", f"la caja {name!r} del byte {pos} termina más allá del fichero"
        pos += size
    return "ok", ""


def _avi_end(f: BinaryIO, total: int) -> tuple[str, str]:
    """Salta de `RIFF` en `RIFF` (un AVI de más de 1 GB tiene varios)."""
    pos = 0
    while pos < total:
        f.seek(pos)
        head = f.read(8)
        if head[:4] != b"RIFF"[: len(head)]:
            break  # basura al final
        if len(head) < 8:
            return "cut", f"cabecera RIFF a medias en el byte {pos}"
        size = int.from_bytes(head[4:8], "little")
        if size in (0, 0xFFFFFFFF):  # escrito por tubería o grabación sin cerrar
            return "unknown", f"AVI sin cerrar: RIFF sin tamaño en el byte {pos}"
        if pos + 8 + size > total:
            return "cut", f"el RIFF del byte {pos} termina más allá del fichero"
        pos += 8 + size + (size & 1)  # los bloques se alinean a 2 bytes
    return "ok", ""


def _container_end(path: str | Path) -> tuple[str, str]:
    """¿Está entero el contenedor? Devuelve (`ok`, `cut` o `unknown`; motivo si no es `ok`).

    Sólo lee cabeceras. `ok` en Matroska no comprueba nada: ahí lo delata ffmpeg. No ve un corte
    exacto entre fragmentos de MP4 o entre dos `RIFF` de un AVI: queda un fichero bien formado.
    """
    path = Path(path)
    try:
        if not path.is_file():  # una tubería con nombre se consumiría al leerla
            return "unknown", "no es un fichero normal"
        with path.open("rb") as f:
            magic = f.read(12)
            total = f.seek(0, 2)
            if magic[4:8] in _MP4_BOXES:
                return _mp4_end(f, total)
            if magic[:4] == b"RIFF" and magic[8:12] == b"AVI ":
                return _avi_end(f, total)
    except OSError as e:
        return "unknown", f"no se pudo leer: {e}"
    if magic[:4] == _MATROSKA_MAGIC:
        return "ok", ""
    return "unknown", "contenedor no reconocido"


class VideoReader:
    """Iterable de `Frame` y gestor de contexto sobre un proceso `ffmpeg`.

    Los errores de apertura (`probe`) se lanzan en el constructor; el proceso de
    decodificación arranca al iterar. `close()` es idempotente y nunca deja procesos.

    `end_checkable` (desde el constructor) dice si se puede saber que el fichero está completo:
    MP4/MOV, Matroska y AVI cerrado, reconocidos por sus primeros bytes. Es False en el resto
    (MPEG-TS, FLV, AVI escrito por tubería) y en un stream, donde un corte pasaría en silencio.

    Tras leerlo entero, `truncated` es True si al fichero le falta el final: porque la estructura
    de cajas MP4/MOV o `RIFF` de AVI acaba antes de tiempo, o porque ffmpeg lo avisa (MP4/MOV y
    Matroska). El lector no lanza: decide quien llama. Límite: un corte exacto entre fragmentos de
    un MP4 fragmentado, entre `RIFF` de un AVI o entre clusters de un MKV sin tamaño de segmento
    deja un fichero bien formado y no se detecta. Tampoco se detecta un fichero de tamaño completo
    dañado por dentro (zonas a cero): pueden salir menos fotogramas y, tras el hueco, `index` y
    `timestamp` quedan adelantados.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        pixel_format: str = "rgb24",
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        rtsp_transport: str = "tcp",
        io_timeout: float = 10.0,
    ) -> None:
        if pixel_format not in _PIXEL_FORMATS:
            raise VideoError(f"pixel_format {pixel_format!r} no soportado: {_PIXEL_FORMATS}")
        self.pixel_format = pixel_format
        self._ffmpeg = ffmpeg
        self._proc: subprocess.Popen | None = None
        self._stderr = None
        self._iterated = False
        self.truncated = False
        self.truncated_reason = ""  # la línea de ffmpeg o, si no la hay, el motivo de la estructura
        self.info = probe(
            source, ffprobe=ffprobe, rtsp_transport=rtsp_transport, io_timeout=io_timeout
        )
        self._source = _source_arg(source, self.info.is_stream)
        self._end_state, self._end_reason = (
            ("unknown", "un stream no tiene un final con el que comparar")
            if self.info.is_stream else _container_end(self._source))
        self.end_checkable = self._end_state != "unknown"
        self._input_opts = _input_options(self.info.is_stream, rtsp_transport, io_timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _command(self) -> list[str]:
        return [
            self._ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-noautorotate",
            *self._input_opts, "-i", self._source, "-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", self.pixel_format, "-",
        ]

    def _stderr_tail(self, lines: int = 5) -> str:
        if self._stderr is None:
            return ""
        try:
            self._stderr.flush()
            self._stderr.seek(0)
            text = self._stderr.read().decode("utf-8", "replace")
        except (OSError, ValueError):
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])

    def _scan_truncation(self) -> None:
        """Marca `truncated` si el final de la salida de error dice que falta vídeo."""
        if self._stderr is None:
            return
        try:
            end = self._stderr.seek(0, 2)
            self._stderr.seek(max(0, end - _STDERR_SCAN_BYTES))
            text = self._stderr.read().decode("utf-8", "replace")
        except (OSError, ValueError):
            return
        for line in text.splitlines():
            if any(m in line for m in _TRUNCATED_MESSAGES):
                self.truncated = True
                self.truncated_reason = line.strip()
                return

    def _fail(self, msg: str) -> VideoError:
        tail = self._stderr_tail()
        self.close()
        return VideoError(f"{msg} ({self.info.source})" + (f": {tail}" if tail else ""))

    def __iter__(self) -> Iterator[Frame]:
        if self._iterated:
            raise VideoError("el lector ya se ha iterado")
        self._iterated = True
        return self._frames()

    def _frames(self) -> Iterator[Frame]:
        info = self.info
        size = info.width * info.height * 3
        try:
            self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 (se cierra en close)
            try:
                self._proc = subprocess.Popen(
                    self._command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=self._stderr, bufsize=0,
                )
            except OSError as e:
                raise self._fail(f"no se pudo ejecutar {self._ffmpeg}: {e}") from e
            out = self._proc.stdout
            index = 0
            while True:
                buf = np.empty(size, dtype=np.uint8)
                view = memoryview(buf)
                got = 0
                while got < size:
                    n = out.readinto(view[got:])
                    if not n:
                        break
                    got += n
                if got == 0:
                    break
                if got < size:
                    raise self._fail(f"fin de datos a mitad del fotograma {index}")
                yield Frame(index, float(Fraction(index) / info.fps),
                            buf.reshape(info.height, info.width, 3))
                index += 1
            try:
                code = self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                code = None
            if code:
                raise self._fail(f"ffmpeg terminó con código {code}")
            self._scan_truncation()
            if not self.truncated and self._end_state == "cut":
                self.truncated, self.truncated_reason = True, self._end_reason
        finally:
            self.close()

    def close(self) -> None:
        """Cierra la tubería, recoge el proceso y borra el temporal (idempotente)."""
        proc = self._proc
        if proc is not None and proc.returncode is None:
            if proc.stdout is not None:
                proc.stdout.close()
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        elif proc is not None and proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
