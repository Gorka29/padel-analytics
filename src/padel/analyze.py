"""Cadena de `padel analyze` (T-033): `detections.jsonl` + `calib.json` → informe JSON, Markdown y parámetros.

Une piezas que ya están en `main` sin tocarlas (diseño `docs/designs/T-033.md`, «Cadena declarada»):

1. `read_detection_columns(allow_truncated=False, embeddings=False)` (T-029) y `CourtCalibration.load`;
2. `prepare` (T-270, ADR-033): comprueba la resolución y, con `k1 ≠ 0`, quita la distorsión UNA sola vez; desde
   ahí todo usa la vista y los fotogramas preparados;
3. `track_players` → `smooth_tracks` → (si hay alguna pelota) `track_ball` → `sides_from_track` → `match_report`.

Los parámetros de cada módulo son sus defaults, leídos por introspección (`default_params`): un parámetro nuevo de
un módulo entra solo en la cadena y en `analyze_params.json`. El esquema del informe no cambia; lo que éste no
admite (tracker, suavizado, limpieza de pelota, eventos, calibración usada) va a `analyze_params.json`: claves
ordenadas, sin hora, host ni rutas (sólo nombres base) y sin leer `header.meta` (puede traer la verdad de la
simulación). Misma entrada, mismos bytes. Este módulo no escribe nada: `analyze_files` devuelve los tres textos.

Con `play_marks` (T-305, `--play-marks`), las marcas del usuario (`padel.bench.serve_marks.read_marks`, tiempos sobre
el `t` de las detecciones; sólo `inicio` y `fin`) definen el tiempo de juego del mapa del informe y nada más: ni
`points` ni los winners cambian, y `analyze_params.json` sólo guarda la fuente y el SHA-256 del fichero.

Con `clothing` (T-307, `--clothing`; apagada por defecto) se leen los descriptores, se enciende `team_fix` y
`review_clothing` revisa la salida del tracker antes del suavizado; `analyze_params.json` gana `clothing` (constantes
y decisiones). Apagada no hay ni una clave nueva. El análisis nunca abre el vídeo.

Sólo importa núcleo ligero: nunca `padel.video`, `padel.sim`, `padel.detection`, `padel.calibration`,
`padel.clips` ni `padel.audio`, ni OpenCV ni torch (separación detect / analyze).
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from padel.analytics.play_map import PlayPoints
from padel.analytics.report import check_player_names, match_report, report_json
from padel.analytics.report_md import report_markdown
from padel.analytics.serve_points import ServePointParams, ServePointsResult, points_from_serves
from padel.analytics.serves import (
    ServeParams,
    ServeResult,
    feet_from_frames,
    player_tracks,
    serves_from_tracks,
)
from padel.bench.serve_marks import MarksError, read_marks
from padel.court import CourtCalibration
from padel.detections_io import DetectionColumns, read_detection_columns
from padel.tracking.ball import BallEvent, track_ball
from padel.tracking.ball_events import EventParams
from padel.tracking.clothing import CONSTANTS as CLOTHING_CONSTANTS
from padel.tracking.clothing import DESCRIPTOR_SIZE, ClothingDecision, review_clothing
from padel.tracking.lens_input import LensLosses, prepare
from padel.tracking.players import PlayerTrack, PlayerTracker, track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks, smooth_trajectory
from padel.types import PLAYER_IDS

PARAMS_KIND = "padel.analyze_params"
PARAMS_FORMAT_VERSION = 1
_BALL_PARAMS = ("max_gap", "max_jump_px", "workers")
POINTS_FROM = ("rallies", "serves")


class AnalyzeError(Exception):
    """Error de entrada o de análisis con los ficheros culpables: `error: <ficheros>: <causa>`."""

    def __init__(self, files: tuple[str, ...], cause: str):
        super().__init__(f"{' y '.join(files)}: {cause}")
        self.files = files
        self.cause = cause


class InputMismatchError(ValueError):
    """La resolución de la calibración no es la de las detecciones (de `prepare`)."""


# --------------------------------------------------------------------------------------------------------------
# Parámetros de la cadena
# --------------------------------------------------------------------------------------------------------------

def _defaults(fn, skip: tuple[str, ...], only: tuple[str, ...] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, p in inspect.signature(fn).parameters.items():
        if name in skip or name == "self" or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            continue
        if only is not None and name not in only:
            continue
        if p.default is inspect.Parameter.empty:
            raise TypeError(f"{fn.__qualname__}: el parámetro {name!r} no tiene valor por defecto")
        out[name] = p.default
    return out


def _json_value(v: Any) -> Any:
    """Valor de parámetro como JSON (las tuplas salen como listas)."""
    if isinstance(v, tuple):
        return [_json_value(x) for x in v]
    return v


def default_params() -> dict[str, dict[str, Any]]:
    """Parámetros de la cadena (los defaults de cada módulo, por introspección), como JSON puro."""
    events = {f.name: _json_value(getattr(EventParams(), f.name)) for f in dataclasses.fields(EventParams)}
    return {
        "tracker": {k: _json_value(v) for k, v in _defaults(PlayerTracker.__init__, ("calib",)).items()},
        "smoothing": {k: _json_value(v)
                      for k, v in _defaults(smooth_trajectory, ("t", "xy", "calib")).items()},
        "ball": _defaults(track_ball, (), _BALL_PARAMS),
        "events": events,
    }


def _event_params(d: Mapping[str, Any]) -> EventParams:
    """`EventParams` desde su JSON: los campos cuyo default es una tupla vuelven a tupla."""
    kw = dict(d)
    base = EventParams()
    for f in dataclasses.fields(EventParams):
        if f.name in kw and isinstance(getattr(base, f.name), tuple) and isinstance(kw[f.name], list):
            kw[f.name] = tuple(kw[f.name])
    return EventParams(**kw)


def params_from_json(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Parámetros de la cadena desde `analyze_params.json` (o desde `default_params()`).

    Devuelve las cuatro secciones; en `events` los campos de tipo tupla vuelven a tupla."""
    out = {k: dict(doc[k]) for k in ("tracker", "smoothing", "ball", "events")}
    base = EventParams()
    for f in dataclasses.fields(EventParams):
        v = out["events"].get(f.name)
        if isinstance(getattr(base, f.name), tuple) and isinstance(v, list):
            out["events"][f.name] = tuple(v)
    return out


# --------------------------------------------------------------------------------------------------------------
# Cadena
# --------------------------------------------------------------------------------------------------------------

def sides_from_track(track: PlayerTrack) -> list[tuple[float, str]] | None:
    """Qué pareja ocupa la mitad cercana desde cuándo, a partir de los cambios de lado del tracker.

    `None` si ningún fotograma tiene posición de ningún jugador (el tracker no se inicializó). Si no, empieza con
    `(t del primer fotograma con posición, "T1")` (el tracker pone T1 en la mitad cercana al inicializar) y añade,
    en orden de `(t, frame, team)`, una entrada por cada cambio que mude la pareja cercana."""
    finite = np.zeros(len(track.times), bool)
    for xy in track.positions.values():
        finite |= np.isfinite(np.asarray(xy, float)).all(axis=1)
    if not finite.any():
        return None
    k0 = int(np.flatnonzero(finite)[0])
    out: list[tuple[float, str]] = [(float(track.times[k0]), "T1")]
    for sc in sorted(track.side_changes, key=lambda s: (s.t, s.frame, s.team)):
        near = sc.team if sc.new_side == "near" else ("T2" if sc.team == "T1" else "T1")
        if near != out[-1][1]:
            out.append((float(sc.t), near))
    return out


@dataclass(frozen=True)
class PointsParams:
    """Parámetros de `--points-from serves` (los de simulación salvo que `--points-params` diga otra cosa)."""

    serves: ServeParams = dataclasses.field(default_factory=ServeParams)
    serve_points: ServePointParams = dataclasses.field(default_factory=ServePointParams)


def _points_value(key: str, value: Any, default: Any) -> Any:
    """`value` con el tipo del parámetro por defecto, o `ValueError`."""
    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    if isinstance(default, tuple):
        if isinstance(value, list) and len(value) == len(default) and all(number(v) for v in value):
            return tuple(value)
    elif isinstance(default, int):
        if number(value) and isinstance(value, int):
            return value
    elif number(value):
        return float(value)
    raise ValueError(f"{key}: valor no válido")


# rangos de `--points-params`: lo no listado es >= 0 (distancias, tiempos, velocidades y fracciones)
_ANY_SIGN = ("break_delay_s",)  # la rejilla de T-300 tiene un retardo negativo
_POSITIVE = ("still_s", "calm_half_s", "return_s", "stop_s")
_AT_LEAST_ONE = ("server_still_scale", "receiver_still_scale")  # T-303: 1,0 = apagada
_FRACTIONS = ("form_frac", "hit_form_frac", "seen_min", "break_onset_frac")
_INT_RANGES = {"break_min_players": (1, 4), "far_hit_veto": (1, math.inf), "rest_min_hits": (1, math.inf)}


def _check_points_range(key: str, name: str, value: Any) -> None:
    """`ValueError` si `value` (ya con su tipo) está fuera del rango del parámetro `name`."""
    if name in _ANY_SIGN:
        ok = True
    elif name in _INT_RANGES:
        lo, hi = _INT_RANGES[name]
        ok = lo <= value <= hi
    elif name == "bounce_before_s":
        ok = 0 <= value[0] <= value[1]
    elif name == "known_frac":
        ok = value == ServePointParams().known_frac  # fijo (D3): no se ajusta
    elif name in _POSITIVE:
        ok = value > 0
    elif name in _AT_LEAST_ONE:
        ok = value >= 1
    elif name in _FRACTIONS:
        ok = 0 <= value <= 1
    else:
        ok = value >= 0
    if not ok:
        raise ValueError(f"{key}: fuera de rango")


def points_params_from_json(doc: Any) -> PointsParams:
    """`{"serve_params": {...}, "serve_point_params": {...}}` (las dos opcionales). Una clave desconocida, un tipo
    que no es el del parámetro o un valor fuera de rango es error."""
    sections = {"serve_params": ServeParams(), "serve_point_params": ServePointParams()}
    if not isinstance(doc, Mapping):
        raise TypeError("se esperaba un objeto JSON")
    unknown = sorted(set(doc) - set(sections))
    if unknown:
        raise ValueError(f"clave desconocida: {', '.join(unknown)}")
    built = []
    for name, base in sections.items():
        values = doc.get(name, {})
        if not isinstance(values, Mapping):
            raise TypeError(f"{name}: se esperaba un objeto")
        known = {f.name for f in dataclasses.fields(base)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"{name}: clave desconocida: {', '.join(unknown)}")
        given = {k: _points_value(f"{name}.{k}", v, getattr(base, k)) for k, v in values.items()}
        for k, v in given.items():
            _check_points_range(f"{name}.{k}", k, v)
        built.append(dataclasses.replace(base, **given))
    return PointsParams(*built)


@dataclass
class ChainResult:
    report: dict
    track: PlayerTrack
    sm: SmoothedTrack
    events: list[BallEvent] | None
    sides: list[tuple[float, str]] | None
    losses: LensLosses
    n_ball_frames: int
    serves: ServeResult | None = None  # sólo con `points_from="serves"`
    serve_points: ServePointsResult | None = None
    clothing: list[ClothingDecision] | None = None  # sólo con `clothing=True`


def run_chain(cols: DetectionColumns, calib: CourtCalibration, params: Mapping[str, Any],
              points_from: str = "rallies", points_params: PointsParams | None = None,
              play_marks: Sequence[tuple[float, float]] | None = None,
              names: Mapping[str, str] | None = None, clothing: bool = False) -> ChainResult:
    """La cadena declarada (pasos 3–8 del diseño) con los parámetros `params` (ver `default_params`).

    Con `points_from="serves"` (T-301) los puntos del informe salen de los saques (`points_from_serves`) y no de
    T-026; todo lo demás es igual. `play_marks` (T-305) son los intervalos `(inicio, fin)` de las marcas del usuario:
    mandan sólo en el tiempo de juego del mapa. `names` (T-308, P-id -> nombre) va sólo al informe. `clothing` (T-307)
    enciende `team_fix` y revisa la salida del tracker con los descriptores de `cols` (hay que leerlos).

    No captura excepciones: `ValueError` con la causa si hay < 2 fotogramas, `t` no creciente, un módulo rechaza el
    dato o no hay datos de saques; `InputMismatchError` si la resolución de la calibración no es la de las
    detecciones."""
    if points_from not in POINTS_FROM:
        raise ValueError(f"points_from debe ser uno de {POINTS_FROM}, no {points_from!r}")
    params = params_from_json(params)
    n = len(cols)
    if n < 2:
        raise ValueError(f"se necesitan al menos 2 fotogramas (hay {n})")
    t = np.asarray(cols.t, float)
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("el tiempo de los fotogramas debe ser finito y estrictamente creciente")
    try:
        prep = prepare(cols.to_frames(), calib, cols.header.image_size)
    except ValueError as e:
        raise InputMismatchError(str(e)) from e
    frames = list(prep.frames)
    view = prep.calib
    if clothing:
        params["tracker"]["team_fix"] = True
    track = track_players(view, frames, **params["tracker"])
    decisions = None
    if clothing:
        track, decisions = review_clothing(track, frames, params["tracker"]["side_change_min_s"])
    sm = smooth_tracks(track, view, **params["smoothing"])
    uv = np.array([(fd.ball.u, fd.ball.v) if fd.ball is not None else (np.nan, np.nan) for fd in frames],
                  dtype=float).reshape(-1, 2)
    seen = ~np.isnan(uv[:, 0])
    events: list[BallEvent] | None
    if seen.any():
        events = track_ball(track.times, uv, view, track.bboxes, sm.positions, **params["ball"],
                            params=_event_params(params["events"])).events
        ball_seen: np.ndarray | None = seen
    else:
        events, ball_seen = None, None
    sides = sides_from_track(track)
    serves = serve_points = None
    points = play = None
    if points_from == "serves":
        pp = points_params or PointsParams()
        if t[-1] - t[0] < pp.serves.still_s - 1e-9:
            raise ValueError("sin datos de saques (too_short)")
        tracks = player_tracks(t, feet_from_frames(frames, view), pp.serves)
        serves = serves_from_tracks(t, tracks, events, ball_seen, pp.serves, np.asarray(cols.frames, np.int64))
        if serves.status != "ok":
            raise ValueError(f"sin datos de saques ({serves.reason})")
        serve_points = points_from_serves(serves, t, tracks, events, ball_seen, sides, pp.serve_points)
        points = [p.point for p in serve_points.points]
        play = PlayPoints("serves", tuple((p.start, p.end) for p in points))
    if play_marks is not None:
        play = PlayPoints("marks", tuple(play_marks))
    report = match_report(sm, events=events, ball_seen=ball_seen, sides=sides, points=points, play=play, names=names)
    return ChainResult(report=report, track=track, sm=sm, events=events, sides=sides, losses=prep.losses,
                       n_ball_frames=int(seen.sum()), serves=serves, serve_points=serve_points, clothing=decisions)


# --------------------------------------------------------------------------------------------------------------
# analyze_params.json
# --------------------------------------------------------------------------------------------------------------

def _padel_version() -> str | None:
    try:
        return metadata.version("padel-analytics")
    except metadata.PackageNotFoundError:
        return None


def params_document(
    *, detections: Mapping[str, Any], calib_file: Mapping[str, Any], calib: CourtCalibration,
    params: Mapping[str, Any], result: ChainResult, points_params: PointsParams | None = None,
    play_marks_sha256: str | None = None,
) -> dict[str, Any]:
    """Documento de `analyze_params.json`. `detections` = `{name, sha256, fps, image_size, n_frames}` y
    `calib_file` = `{name, sha256}`; `calib` es la calibración CARGADA (no la vista). Con `points_params` (sólo con
    `--points-from serves`) gana `points_from`, `serves` y `serve_points`; con `play_marks_sha256` (sólo con
    `--play-marks`), `play` (fuente y huella: sin nombre, ruta ni tiempos); con `--clothing`, `clothing`."""
    p = params_from_json(params)
    loss = result.losses
    extra: dict[str, Any] = {}
    if points_params is not None:
        extra = {"points_from": "serves",
                 "serves": {k: _json_value(v) for k, v in dataclasses.asdict(points_params.serves).items()},
                 "serve_points": dataclasses.asdict(points_params.serve_points)}
    if play_marks_sha256 is not None:
        extra["play"] = {"source": "marks", "sha256": play_marks_sha256}
    if result.clothing is not None:
        extra["clothing"] = {"constants": dict(CLOTHING_CONSTANTS),
                             "decisions": [dataclasses.asdict(d) for d in result.clothing]}
    return {
        **extra,
        "kind": PARAMS_KIND,
        "format_version": PARAMS_FORMAT_VERSION,
        "padel_version": _padel_version(),
        "inputs": {"detections": dict(detections), "calib": dict(calib_file)},
        "read": {"allow_truncated": False, "embeddings": result.clothing is not None},
        "calibration": {
            "H_img2court": np.asarray(calib.H_img2court, float).tolist(),
            "image_size": [int(v) for v in calib.image_size],
            "k1": float(calib.k1),
            "reprojection_error_m": float(calib.reprojection_error_m),
            "ground_error_1px_m": None if calib.ground_error_1px_m is None else float(calib.ground_error_1px_m),
        },
        "tracker": {k: _json_value(v) for k, v in p["tracker"].items()},
        "smoothing": {k: _json_value(v) for k, v in p["smoothing"].items()},
        "ball": dict(p["ball"]),
        "events": {k: _json_value(v) for k, v in p["events"].items()},
        "derived": {
            "sides": None if result.sides is None else [[float(t), team] for t, team in result.sides],
            "lens_losses": {"balls": loss.balls, "keypoints": loss.keypoints, "players": loss.players},
            "n_ball_frames": result.n_ball_frames,
        },
    }


def params_text(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


# --------------------------------------------------------------------------------------------------------------
# De ficheros a textos
# --------------------------------------------------------------------------------------------------------------

@dataclass
class AnalyzeOutput:
    report_json: str
    report_md: str
    params_json: str
    n_frames: int
    n_ball_frames: int
    warnings: list[str]
    result: ChainResult
    serve_points_json: str | None = None  # sólo con `--points-from serves`


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _os_cause(e: OSError) -> str:
    return e.strerror or str(e)


def _check_calibration(calib: CourtCalibration) -> None:
    """`analyze` exige `image_size` (resolución y cámara de `track_ball`), `H` finita y errores finitos."""
    size = calib.image_size
    if size is None or len(size) != 2 or not all(
            isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v > 0 for v in size):
        raise ValueError("la calibración no trae image_size [ancho, alto] (enteros > 0): no se puede comprobar la "
                         "resolución ni recuperar la cámara (`padel calib fit` siempre la escribe)")
    H = np.asarray(calib.H_img2court, float)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("H_img2court debe ser una matriz 3×3 finita")
    if not math.isfinite(float(calib.reprojection_error_m)):
        raise ValueError("reprojection_error_m debe ser finito")
    g = calib.ground_error_1px_m
    if g is not None and not math.isfinite(float(g)):
        raise ValueError("ground_error_1px_m debe ser finito o null")


def _load_points_params(path: str | Path) -> PointsParams:
    try:
        return points_params_from_json(json.loads(Path(path).read_text(encoding="utf-8")))
    except OSError as e:
        raise AnalyzeError((str(path),), f"no se puede leer: {_os_cause(e)}") from e
    except (TypeError, ValueError) as e:
        raise AnalyzeError((str(path),), f"parámetros de puntos no válidos: {e}") from e


def _load_play_marks(path: str | Path, t: np.ndarray) -> tuple[list[tuple[float, float]], str, int]:
    """`(intervalos, SHA-256, marcas sin ningún fotograma del vídeo)`. `AnalyzeError` si el fichero no se puede leer,
    no es válido o ninguna marca tiene un fotograma en `t`. Los mensajes no llevan tiempos ni valores de celda."""
    try:
        sha = _sha256(path)
        marks = read_marks(path)
    except OSError as e:
        raise AnalyzeError((str(path),), f"no se puede leer: {_os_cause(e)}") from e
    except MarksError as e:
        raise AnalyzeError((str(path),), str(e)) from e
    intervals = [(m.inicio, m.fin) for m in marks]
    outside = sum(np.searchsorted(t, b, side="right") <= np.searchsorted(t, a, side="left") for a, b in intervals)
    if outside == len(intervals):
        raise AnalyzeError((str(path),), "marcas: ninguna tiene un fotograma dentro del vídeo")
    return intervals, sha, int(outside)


def analyze_files(det_path: str | Path, calib_path: str | Path, params: Mapping[str, Any] | None = None,
                  points_from: str = "rallies", points_params: str | Path | None = None,
                  play_marks: str | Path | None = None, names: Sequence[str] | None = None,
                  clothing: bool = False) -> AnalyzeOutput:
    """Lee los dos ficheros, encadena y devuelve los textos (no escribe): los tres de siempre y, con
    `points_from="serves"`, `serve_points.json`. `points_params` es la ruta del JSON de `--points-params` y
    `play_marks` la del fichero de `--play-marks`. `names` son los cuatro nombres de `--names`, en orden P1–P4: se
    comprueban antes de leer nada, van a `report.json` y `report.md` y no a `analyze_params.json`.
    `AnalyzeError` con el fichero culpable y la causa en cualquier fallo de entrada o de análisis."""
    det_name, calib_name = str(det_path), str(calib_path)
    who = None
    if names is not None:
        try:
            who = check_player_names(dict(zip(PLAYER_IDS, names, strict=True)))
        except ValueError as e:
            # `check_player_names` ya empieza por «nombres: »: aquí el prefijo es la opción
            raise AnalyzeError(("--names",), str(e).removeprefix("nombres: ")) from e
    pp = None
    if points_from == "serves":
        pp = PointsParams() if points_params is None else _load_points_params(points_params)
    elif points_params is not None:
        raise AnalyzeError((str(points_params),), "--points-params sólo se admite con --points-from serves")
    try:
        det_sha = _sha256(det_path)
        cols = read_detection_columns(det_path, allow_truncated=False, embeddings=clothing)
    except OSError as e:
        raise AnalyzeError((det_name,), f"no se puede leer: {_os_cause(e)}") from e
    except ValueError as e:  # DetectionsFormatError incluida
        raise AnalyzeError((det_name,), str(e)) from e
    try:
        calib_sha = _sha256(calib_path)
        calib = CourtCalibration.load(calib_path)
        _check_calibration(calib)
    except OSError as e:
        raise AnalyzeError((calib_name,), f"no se puede leer: {_os_cause(e)}") from e
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        cause = f"falta la clave {e}" if isinstance(e, KeyError) else str(e)
        raise AnalyzeError((calib_name,), f"calibración no válida: {cause}") from e
    p = params_from_json(params if params is not None else default_params())
    dim = cols.embedding.shape[1]
    if clothing:
        if dim not in (0, DESCRIPTOR_SIZE):
            raise AnalyzeError((det_name,), f"--clothing necesita descriptores de {DESCRIPTOR_SIZE} valores (los del "
                                            f"fichero tienen {dim})")
        p["tracker"]["team_fix"] = True
    intervals, marks_sha, marks_outside = None, None, 0
    if play_marks is not None:
        intervals, marks_sha, marks_outside = _load_play_marks(play_marks, np.asarray(cols.t, float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = run_chain(cols, calib, p, points_from, pp, intervals, who, clothing)
        except InputMismatchError as e:
            raise AnalyzeError((det_name, calib_name), str(e)) from e
        except ValueError as e:
            raise AnalyzeError((det_name,), f"el análisis falla: {e}") from e
    msgs: list[str] = []
    for w in caught:
        m = str(w.message)
        if m not in msgs:
            msgs.append(m)
    loss = result.losses
    if loss.balls or loss.keypoints or loss.players:
        msgs.append(f"la lente (k1={calib.k1!r}) dejó fuera del dominio {loss.balls} pelotas, "
                    f"{loss.keypoints} puntos clave y {loss.players} jugadores")
    if clothing and dim == 0:
        msgs.append("--clothing: las detecciones van sin descriptores de ropa; queda la salida de team_fix (padel "
                    "clothing los añade con el vídeo)")
    if marks_outside:
        msgs.append(f"{marks_outside} de {len(intervals)} marcas de juego no tienen ningún fotograma dentro del vídeo")
    header = cols.header
    doc = params_document(
        detections={"name": Path(det_name).name, "sha256": det_sha, "fps": float(header.fps),
                    "image_size": [int(v) for v in header.image_size], "n_frames": len(cols)},
        calib_file={"name": Path(calib_name).name, "sha256": calib_sha},
        calib=calib, params=p, result=result, points_params=pp, play_marks_sha256=marks_sha)
    try:
        text_params = params_text(doc)
        text_json = report_json(result.report)
        text_md = report_markdown(result.report)
        text_points = None if result.serve_points is None else params_text(
            {"serves": result.serves.to_dict(), "serve_points": result.serve_points.to_dict()})
    except ValueError as e:
        raise AnalyzeError((det_name,), f"el análisis falla: {e}") from e
    return AnalyzeOutput(report_json=text_json, report_md=text_md, params_json=text_params, n_frames=len(cols),
                         n_ball_frames=result.n_ball_frames, warnings=msgs, result=result,
                         serve_points_json=text_points)
