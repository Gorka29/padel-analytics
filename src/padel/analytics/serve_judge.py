"""Juez de línea del saque (T-263): «dentro», «fuera» o «dudoso» para el bote del saque respecto al cuadro.

La única llamada de línea con sentido es el primer bote del saque respecto al cuadro de saque diagonal: la línea de
saque (`SERVICE_Y_NEAR`/`SERVICE_Y_FAR`) y la línea central (x = 5). El borde exterior del cuadro es la pared lateral
(sin llamada) y la red no tiene llamada: un bote en la mitad del sacador sale «red» (el saque no pasa la red).

Entrada: la serie `(t, uv)` de la pelota (detecciones con NaN donde no hay), la calibración (`CourtCalibration` con
`image_size`), el instante del golpe de saque `t_hit` (en producción, el primer golpe del rally, T-026/T-021) y la
posición del sacador (o el cuadro explícito). No importa `padel.sim` ni lee la verdad del simulador.

**De dónde sale el bote.** `track_ball` se ejecuta sobre la ventana `[t_hit + delta_s, t_hit + delta_s + window_s]`
(segundos sobre `t` real) y se toma **el primer contacto** de la cadena balística sólo si es un `bounce`; si el primero
es una pared, un golpe, un contacto libre (`other`) o no hay ninguno, «sin datos» (`no_bounce`). Nunca se salta al
bote siguiente ni se juzga el bote previo del sacador (la ventana empieza `delta_s` después del golpe). La posición en
la pista sale del píxel del bote con la homografía de la calibración.

**Bandas.** `ServeBands` (m, por mitad del receptor y línea) son el p99 del error de posición del bote medido en
simulación (`scripts/experiments/serve_judge_eval.py calibrate`, semillas 1000-1199, distintas de las de evaluación
0-199; cámara `Camera.default()`, 30 fps, `EventParams()`). Con otra cámara, otro fps o el detector real hay que volver
a medirlas. «Dudoso» ⇔ el rectángulo `[x ± banda_central] × [y ± banda_saque]` corta el borde del cuadro. Las líneas
tienen ancho 0 (la línea es dentro); el ancho real de 5 cm y el radio de la pelota quedan fuera (sesgo hacia «fuera»).

**Límites.** El juez no enciende el arrastre del aire (`params` se pasa tal cual a `track_ball`; con arrastre real y
`EventParams()` hay saques «sin datos»); un saque que toca la red (let) no se distingue; con el sacador a menos del
error del tracker de la central, el cuadro puede salir el contrario (usa `box=`).

El localizador puede poner un bote falso cuando la pelota se aleja casi a lo largo del eje óptico en el fondo lejano
(poca paralaje, `v` casi constante alrededor del bote): `track_ball` parte el arco antes del bote real y la posición
sale con un error de decenas de cm que ninguna banda p99 cubre, y la llamada puede salir firme y equivocada. Caso
medido: semilla 173 con `noise_px` 2 (bote 1,6 fotogramas antes, Δt −0,054 s, 21,7 cm en x junto a la central
lejana). Corregirlo es trabajo del localizador (tarea aparte si el PO la abre), no de las bandas.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from padel.court import LENS_INPUT_MSG, CourtCalibration, ServiceBox, side_of
from padel.tracking.ball import BallEvent, track_ball
from padel.tracking.ball_events import EventParams

SCHEMA_VERSION = "1.0"
DECISIONS = ("in", "out", "doubtful", "net", "no_data")
REASONS = ("no_calibration", "no_hit", "no_bounce")
LABELS_ES = {"in": "dentro", "out": "fuera", "doubtful": "dudoso", "net": "red", "no_data": "sin datos"}
DELTA_S = 0.1  # s tras el golpe en que empieza la ventana (deja fuera el golpe y el bote previo)
WINDOW_S = 2.5  # s de ventana
TIE_M = 1e-6  # m: |d_service − d_center| menor que esto es empate (→ `service`)


@dataclass(frozen=True)
class ServeBands:
    """Banda de duda (m) por mitad del receptor y línea: p99 de |error| de la posición del bote medido en
    simulación (Δx para la central, Δy para la línea de saque)."""

    near_center_m: float
    near_service_m: float
    far_center_m: float
    far_service_m: float

    def for_half(self, half: str) -> tuple[float, float]:
        """`(banda_central, banda_saque)` en m de la mitad `half` del receptor."""
        if half == "near":
            return self.near_center_m, self.near_service_m
        if half == "far":
            return self.far_center_m, self.far_service_m
        raise ValueError(f"mitad desconocida: {half!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"near": {"center_cm": 100.0 * self.near_center_m, "service_cm": 100.0 * self.near_service_m},
                "far": {"center_cm": 100.0 * self.far_center_m, "service_cm": 100.0 * self.far_service_m}}


# Medidas con `serve_judge_eval.py calibrate` (semillas 1000-1199, `Camera.default()`, 30 fps, `EventParams()`),
# p99 de |error| (`np.percentile`, interpolación lineal) por mitad del receptor y eje, redondeadas hacia arriba al milímetro. Ver docs/progress/T-263.md.
SERVE_BANDS_NOISE1 = ServeBands(near_center_m=0.019, near_service_m=0.065, far_center_m=0.030, far_service_m=0.094)
SERVE_BANDS_NOISE2 = ServeBands(near_center_m=0.040, near_service_m=0.129, far_center_m=0.074, far_service_m=0.170)


@dataclass
class ServeCall:
    """Llamada de línea de un saque. `decision` ∈ `DECISIONS`; `reason` sólo en `no_data` (`REASONS`)."""

    decision: str
    reason: str | None = None
    t_bounce: float | None = None
    bounce_uv: tuple[float, float] | None = None  # píxeles del espacio de análisis (sin distorsión, T-270)
    bounce_xy: tuple[float, float] | None = None
    box: ServiceBox | None = None
    line: str | None = None  # "service" | "center": la línea decisiva (la más cercana, o la más violada si fuera)
    signed_distance_m: float | None = None  # a `line`, positiva dentro
    band_m: float | None = None  # banda de `line`

    def to_dict(self) -> dict[str, Any]:
        def pair(p):
            return None if p is None else [float(p[0]), float(p[1])]

        b = self.box
        return {
            "decision": self.decision, "label": LABELS_ES[self.decision], "reason": self.reason,
            "t_bounce": None if self.t_bounce is None else float(self.t_bounce),
            "bounce_uv": pair(self.bounce_uv), "bounce_xy": pair(self.bounce_xy),
            "box": None if b is None else {"half": b.half, "x0": b.x0, "x1": b.x1, "y0": b.y0, "y1": b.y1},
            "line": self.line,
            "signed_distance_cm": None if self.signed_distance_m is None else 100.0 * self.signed_distance_m,
            "band_cm": None if self.band_m is None else 100.0 * self.band_m,
        }


def _no_data(reason: str, box: ServiceBox | None = None) -> ServeCall:
    return ServeCall("no_data", reason=reason, box=box)


def judge_bounce(bounce_uv, calib: CourtCalibration | None, box: ServiceBox, bands: ServeBands) -> ServeCall:
    """Juzga un bote dado por su píxel: homografía → distancias firmadas al cuadro → decisión.

    «Dentro» ⇔ `d_service ≥ 0` y `d_center ≥ 0` (la línea es dentro). «Dudoso» ⇔ el rectángulo de error corta el
    borde: dentro con algún `d_i ≤ b_i`, o fuera con todos los `d_i ≥ −b_i`. Un bote en la mitad del sacador es
    «red». Sin calibración o con un píxel no finito, «sin datos».
    """
    if calib is None:
        return _no_data("no_calibration", box)
    if calib.k1 != 0.0:  # `bounce_uv` está en el espacio de análisis (T-270): falta `prepare`, no es «sin datos»
        raise ValueError(LENS_INPUT_MSG)
    uv = np.asarray(bounce_uv, float).reshape(-1)
    if uv.shape != (2,) or not np.isfinite(uv).all():
        return _no_data("no_bounce", box)
    x, y = (float(c) for c in calib.to_court(uv)[0])
    if not (math.isfinite(x) and math.isfinite(y)):
        return _no_data("no_bounce", box)
    base = {"bounce_uv": (float(uv[0]), float(uv[1])), "bounce_xy": (x, y), "box": box}
    if side_of(y) != box.half:
        return ServeCall("net", **base)
    ds, dc = box.distances((x, y))
    b_center, b_service = bands.for_half(box.half)
    if ds <= dc + TIE_M:
        line, sd, band = "service", ds, b_service
    else:
        line, sd, band = "center", dc, b_center
    if ds >= 0 and dc >= 0:
        decision = "doubtful" if (ds <= b_service or dc <= b_center) else "in"
    else:
        decision = "doubtful" if (ds >= -b_service and dc >= -b_center) else "out"
    return ServeCall(decision, line=line, signed_distance_m=sd, band_m=band, **base)


def locate_serve_bounce(t, uv, calib: CourtCalibration | None, t_hit: float | None, *,
                        delta_s: float = DELTA_S, window_s: float = WINDOW_S,
                        params: EventParams | None = None) -> tuple[BallEvent | None, str | None]:
    """Primer contacto de la ventana `[t_hit + delta_s, t_hit + delta_s + window_s]` si es un bote.

    Devuelve `(evento, None)` o `(None, motivo)` con el motivo de `REASONS`. Pasa `params` tal cual a `track_ball`.
    """
    if calib is None or calib.image_size is None:
        return None, "no_calibration"
    if calib.k1 != 0.0:  # `uv` está en el espacio de análisis (T-270): falta `prepare`
        raise ValueError(LENS_INPUT_MSG)
    if t_hit is None or not math.isfinite(t_hit):
        return None, "no_hit"
    t = np.asarray(t, float)
    uv = np.asarray(uv, float).reshape(-1, 2)
    t0 = float(t_hit) + delta_s
    m = (t >= t0) & (t <= t0 + window_s) & np.isfinite(uv).all(axis=1)
    if int(m.sum()) < 5:
        return None, "no_bounce"
    # Se conservan los fotogramas sin pelota de la ventana (NaN) para que `track_ball` vea los huecos.
    w = (t >= t0) & (t <= t0 + window_s)
    events = track_ball(t[w], uv[w], calib, params=params).events
    if not events or events[0].kind != "bounce" or events[0].court_xy is None:
        return None, "no_bounce"
    return events[0], None


def judge_serve(t, uv, calib: CourtCalibration | None, t_hit: float | None, server_xy=None, *,
                bands: ServeBands = SERVE_BANDS_NOISE1, box: ServiceBox | None = None,
                delta_s: float = DELTA_S, window_s: float = WINDOW_S,
                params: EventParams | None = None) -> ServeCall:
    """Llamada de línea de un saque: localiza el bote (`locate_serve_bounce`) y lo juzga (`judge_bounce`).

    `box` explícito (p. ej. desde el marcador) manda sobre `server_xy`; si faltan los dos, `ValueError` (es un error
    de programación, no un dato ausente). Sin calibración, sin golpe o sin bote: `no_data` con motivo.
    """
    if box is None:
        if server_xy is None:
            raise ValueError("judge_serve necesita `box` o `server_xy`")
        box = ServiceBox.for_server(server_xy)
    ev, reason = locate_serve_bounce(t, uv, calib, t_hit, delta_s=delta_s, window_s=window_s, params=params)
    if ev is None:
        return _no_data(reason, box)
    call = judge_bounce(ev.uv, calib, box, bands)
    if call.decision != "no_data":
        call.t_bounce = float(ev.t)
    return call


def serve_report(calls: Sequence[ServeCall], bands: ServeBands = SERVE_BANDS_NOISE1, *,
                 delta_s: float = DELTA_S, window_s: float = WINDOW_S) -> dict[str, Any]:
    """Informe JSON de los saques juzgados (serializable con `allow_nan=False`): parámetros declarados y, por
    saque, la decisión, la línea decisiva y su distancia firmada en cm (campos sin dato a `None`)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "params": {"bands": bands.to_dict(), "delta_s": float(delta_s), "window_s": float(window_s)},
        "serves": [c.to_dict() for c in calls],
    }
