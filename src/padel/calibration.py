"""Herramienta de calibración sin pantalla (T-034): fotograma → plantilla de puntos → `calib.json`.

Flujo: `padel calib frame` saca un fotograma PNG y una plantilla JSON con los nombres de
`REFERENCE_POINTS`; el usuario anota los píxeles `(u, v)` (u hacia la derecha, v hacia abajo) y
`padel calib fit` ajusta la homografía (`CourtCalibration.from_points`), escribe `calib.json` y una
imagen de control con las líneas de la pista reproyectadas. Sólo stdlib + numpy + `padel.video`.
"""

from __future__ import annotations

import json
import math
import struct
import warnings
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np

from padel.court import (
    COURT_LINES,
    HEIGHT_POINTS,
    REFERENCE_POINTS,
    CourtCalibration,
    distort_points,
)
from padel.video import VideoReader

GREEN = (0, 255, 0)
RED = (255, 0, 0)
MAGENTA = (255, 0, 255)
LINE_STEP_M = 0.005
HELP = ("rellena [u, v] en píxeles (u hacia la derecha, v hacia abajo) de los puntos que veas; "
        "deja null los que no; izquierda/derecha vistas desde la cámara; near = fondo más cercano a la cámara")
HELP_HEIGHT = (
    "opcional: [u, v] de puntos de altura conocida, para ajustar el punto principal y la focal de la cámara. "
    "*_top del fondo = parte alta de la pared (4 m); step_* = escalón lateral a 2 m del fondo (3 y 4 m); "
    "net_post_* = parte alta del poste (0,92 m). Las alturas y posiciones son nominales, no verificadas contra el "
    "reglamento: comprueba en tu pista antes de anotarlas")


class CalibrationInputError(ValueError):
    """Entrada inválida de la herramienta (el mensaje lleva la causa)."""


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Escribe un PNG RGB de 8 bits (filtro 0, sin entrelazado) con zlib de la stdlib."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"se espera un array uint8 (H, W, 3), no {arr.dtype} {arr.shape}")
    h, w, _ = arr.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = np.concatenate([np.zeros((h, 1), np.uint8), arr.reshape(h, w * 3)], axis=1)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def read_frame_png(path: str | Path) -> np.ndarray:
    """Primer fotograma de un PNG (cualquier variante) como `uint8 (H, W, 3)` RGB, vía `VideoReader`."""
    with VideoReader(path) as reader:
        for frame in reader:
            return frame.image.copy()
    raise CalibrationInputError(f"no se pudo decodificar ningún fotograma de {path}")


def extract_frame(video: str | Path, t: float) -> tuple[int, float, np.ndarray]:
    """Fotograma `k = round(t·fps)` (fps exacto) de `video`: devuelve `(k, timestamp, imagen RGB)`."""
    if isinstance(t, bool) or not math.isfinite(t) or t < 0:
        raise CalibrationInputError(f"t={t} s no válido: debe ser un número finito ≥ 0")
    with VideoReader(video) as reader:
        fps = reader.info.fps
        k = math.floor(Fraction(repr(float(t))) * fps + Fraction(1, 2))
        n = 0
        for frame in reader:
            if frame.index == k:
                return k, frame.timestamp, frame.image.copy()
            n = frame.index + 1
    raise CalibrationInputError(
        f"t={t} s fuera del vídeo: tiene {n} fotogramas a {float(fps):g} fps (se pedía el {k})")


def points_template(frame_name: str, image_size: tuple[int, int]) -> dict:
    """Plantilla JSON con todos los puntos de referencia a `null`, en el orden de `REFERENCE_POINTS`, y los de
    altura (opcionales, `HEIGHT_POINTS`) en una clave aparte."""
    return {"_help": HELP, "frame": frame_name, "image_size": [int(image_size[0]), int(image_size[1])],
            "points": dict.fromkeys(REFERENCE_POINTS), "_help_height": HELP_HEIGHT,
            "height_points": dict.fromkeys(HEIGHT_POINTS)}


def _read_points_json(path: str | Path, image_size: tuple[int, int]) -> dict:
    """JSON de puntos ya comprobado como objeto y contra el tamaño del fotograma."""
    w, h = image_size
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CalibrationInputError(f"no se pudo leer {path}: {e}") from e
    if not isinstance(data, dict):
        raise CalibrationInputError(f"{path} no tiene un objeto 'points'")
    declared = data.get("image_size")
    if declared is not None and (not isinstance(declared, list) or list(declared) != [w, h]):
        raise CalibrationInputError(
            f"image_size de los puntos {declared} distinto del fotograma [{w}, {h}]: "
            "¿puntos tomados sobre otra resolución?")
    return data


def load_points(path: str | Path, image_size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """Lee y valida los puntos de un JSON (ver módulo). Descarta los `null`. Lanza `CalibrationInputError`."""
    data = _read_points_json(path, image_size)
    if not isinstance(data.get("points"), dict):
        raise CalibrationInputError(f"{path} no tiene un objeto 'points'")
    points = _validate_points(data["points"], REFERENCE_POINTS, image_size)
    if len(points) < 4:
        raise CalibrationInputError(f"se necesitan ≥ 4 puntos, hay {len(points)}: {sorted(points)}")
    return points


def load_height_points(path: str | Path, image_size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """Puntos de altura (`height_points`, T-047) del mismo JSON, validados como los del suelo y sin mínimo. Sin la
    clave o con todo a `null`, `{}`."""
    data = _read_points_json(path, image_size)
    raw = data.get("height_points", {})
    if not isinstance(raw, dict):
        raise CalibrationInputError(f"{path}: 'height_points' debe ser un objeto")
    return _validate_points(raw, HEIGHT_POINTS, image_size)


def _is_finite_number(c) -> bool:
    if isinstance(c, bool) or not isinstance(c, (int, float)):
        return False
    try:
        return math.isfinite(c)
    except OverflowError:  # un entero que no cabe en un float
        return False


def _validate_points(raw: dict, names: dict, image_size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """Nombres de `names` y `[u, v]` finitos dentro de la imagen; descarta los `null`."""
    w, h = image_size
    unknown = sorted(set(raw) - set(names))
    if unknown:
        raise CalibrationInputError(
            f"puntos desconocidos: {unknown}; válidos: {list(names)}")
    points: dict[str, tuple[float, float]] = {}
    for name, val in raw.items():
        if val is None:
            continue
        ok = isinstance(val, list) and len(val) == 2 and all(_is_finite_number(c) for c in val)
        if not ok:
            raise CalibrationInputError(f"punto {name!r}: se espera [u, v] con 2 números finitos, no {val!r}")
        u, v = float(val[0]), float(val[1])
        if not (0 <= u <= w and 0 <= v <= h):
            raise CalibrationInputError(
                f"punto {name!r} = [{u:g}, {v:g}] fuera de la imagen {w}x{h} "
                "(¿(v, u) cambiado o resolución equivocada?)")
        points[name] = (u, v)
    return points


def fit_points(points: dict[str, tuple[float, float]], image_size: tuple[int, int], distortion: bool = False,
               height_points: dict[str, tuple[float, float]] | None = None
               ) -> tuple[CourtCalibration, list[str]]:
    """`CourtCalibration.from_points` capturando los avisos. `ValueError` → `CalibrationInputError`.
    Con `distortion=True` ajusta también el coeficiente radial `k1` (T-269); con `height_points` (T-047), la
    cámara. Las dos cosas a la vez son un error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            calib = CourtCalibration.from_points(points, image_size=image_size, distortion=distortion,
                                                 height_points=height_points)
        except ValueError as e:
            raise CalibrationInputError(str(e)) from e
    check_orientation(calib, points)
    return calib, [str(w.message) for w in caught]


def check_orientation(calib: CourtCalibration, points: dict[str, tuple[float, float]]) -> None:
    """Rechaza homografías reflejadas (izquierda/derecha o cerca/lejos cambiados).

    Una cámara sobre el suelo con v hacia abajo da `det(H)·sign(w) < 0` (jacobiano imagen/pista) y `w` de un
    solo signo en toda la pista; una reflexión da `> 0` y un cuadrilátero cruzado cambia el signo de `w`.
    """
    H = calib.H_court2img
    corners = np.array([REFERENCE_POINTS[n] for n in ("near_left", "near_right", "far_left", "far_right")])
    used = np.array([REFERENCE_POINTS[n] for n in points], dtype=float)
    w = _project(H, np.vstack([corners, used]))[1]
    mixed = not (np.all(w > 0) or np.all(w < 0))
    if mixed or np.linalg.det(H) * np.sign(w[0]) >= 0:
        raise CalibrationInputError(
            "orientación invertida: ¿izquierda/derecha o cerca/lejos cambiados? "
            "izquierda/derecha se ven desde la cámara; near = fondo más cercano a la cámara")


def _project(H: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Proyección homogénea: devuelve `(uv, w)`."""
    p = np.c_[xy, np.ones(len(xy))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:3], p[:, 2]


def control_corners(calib: CourtCalibration) -> dict[str, tuple[float, float]]:
    """Proyección de las 4 esquinas tal como las dibuja `render_control` (extremos exactos de las líneas)."""
    names = ("near_left", "near_right", "far_left", "far_right")
    xy = np.array([REFERENCE_POINTS[n] for n in names], dtype=float)
    uv, _ = _project(calib.H_court2img, xy)
    uv = distort_points(uv, calib.k1, calib.image_size)
    return {n: (float(u), float(v)) for n, (u, v) in zip(names, uv, strict=True)}


def _stamp(img: np.ndarray, uv: np.ndarray, half: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    uv = uv[np.isfinite(uv).all(axis=1)]
    uv = np.round(uv).astype(int)
    for u, v in uv[(uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)]:
        img[max(v - half, 0):min(v + half + 1, h), max(u - half, 0):min(u + half + 1, w)] = color


def render_control(image: np.ndarray, calib: CourtCalibration,
                   points: dict[str, tuple[float, float]]) -> np.ndarray:
    """Copia de `image` con los clics (verde 7×7), su reproyección (rojo 3×3) y las líneas (magenta)."""
    out = np.array(image, dtype=np.uint8, copy=True)
    h, w, _ = out.shape
    H = calib.H_court2img
    names = list(points)
    _stamp(out, np.array([points[n] for n in names], dtype=float), 3, GREEN)
    court = np.array([REFERENCE_POINTS[n] for n in names], dtype=float)
    _stamp(out, calib.to_image(court), 1, RED)
    ref_sign = np.sign(_project(H, court.mean(axis=0, keepdims=True))[1][0])
    for a, b in COURT_LINES:
        a_, b_ = np.array(a, dtype=float), np.array(b, dtype=float)
        n = max(math.ceil(np.linalg.norm(b_ - a_) / LINE_STEP_M), 1)
        s = np.linspace(0.0, 1.0, n + 1)[:, None]
        uv, wv = _project(H, a_ + s * (b_ - a_))
        keep = (np.sign(wv) == ref_sign) & np.isfinite(uv).all(axis=1)
        uv = distort_points(uv[keep], calib.k1, calib.image_size)  # k1 = 0: atajo, sin tocar nada
        keep = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        _stamp(out, uv[keep], 1, MAGENTA)
    return out
