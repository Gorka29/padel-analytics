"""Informe JSON por partido (T-015): agrega lo que calculan T-011-T-014 y, si hay eventos de pelota, T-021 y T-026.

**Agrega, no recalcula.** `match_report` llama una vez para el partido entero a cada módulo (`player_movement`,
`player_occupancy`, `partner_stats`, `pair_positioning`, `shot_stats`, `segment_rallies`) con los parámetros dados;
desde 1.3 y si el juego es calculable, llama además a `player_movement`, `partner_stats` y `pair_positioning` con la
máscara de juego, y siempre una vez a `reliability`. Copia sus
`to_dict()` (o `asdict` de `MovementStats`) tal cual en su sitio: mismas claves, mismos floats, mismo orden de
listas, sin redondear. Los parámetros que cada módulo declara en su salida van a `meta.params`. La **única cifra
derivada** es el % de tiempo en red / transición / fondo: `players.P.zone_pct` (presentación de `zones_s` de T-012) y,
desde 1.3, `players.P.play.zone_pct` (la misma sobre `play.map.zones_s`).

`occupied_s` (T-012), `time_s` (T-011) y `total_s` (T-014) son magnitudes distintas que el informe no mezcla.

**Versión 1.1 (T-267).** Con `events`, `ball_seen` y `sides`, una sola llamada a `detect_points` (T-022) y a
`attribute_points` (T-267) añade la sección `points` (un registro por punto con su atribución y los recuentos),
`players.P.winners_errors`, `teams.T.winners_errors` (suma de sus dos jugadores) y `meta.params.points`. Sin `sides`:
`null` con motivo `no_sides`. `validate_report` acepta `SUPPORTED_SCHEMA_VERSIONS` (cada informe contra el esquema de
su versión); `match_report` siempre escribe la última.

**Versión 1.2 (T-305).** Mapa de juego (`padel.analytics.play_map`): `play` (fuente de los puntos, cuántos y segundos de
vídeo dentro y fuera), `players.P.play` (segundos con posición dentro y fuera y el mapa plegado en una mitad, sólo del
tiempo de los puntos) y `meta.params.play`. Sin `play=` los puntos son los de la sección `points` (fuente `rallies`);
con `play=` (`serves` o `marks`) mandan sus intervalos, haya o no pelota y `sides`, y nada más cambia. Sin puntos no hay
mapa: `null` con motivo, nunca ceros ni el del partido entero.

**Versión 1.3 (T-308).** `names` (los cuatro nombres o `null`), las cifras de sólo juego
(`players.P.play.movement` y `zone_pct`, `teams.T.play`: los mismos módulos con la máscara de `play_map.play_frames`; las
del partido entero no cambian), `reliability` (tiempo sin posición y con las parejas mezcladas, en el partido y en el
juego) y `meta.params.reliability`. Los informes 1.0, 1.1 y 1.2 siguen validando.

**Versión 1.4 (T-321).** La táctica (`padel.analytics.tactics`): `players.P.tactics` (regiones respecto a la red) y
`teams.T.tactics` (cuerda y desplazamientos conjuntos, sin `mode`, que es `positioning`) del partido entero, sus copias de
sólo juego en `players.P.play.tactics` y `teams.T.play.tactics` (con la misma máscara) y `meta.params.tactics`. Los
límites son los de T-025: `match_report` no gana opciones. Los informes 1.3 siguen validando.

**Datos que faltan** (docs/INVARIANTS.md, «Informe de partido»):

- *Jugador ausente todo el partido* = sin ningún fotograma dentro de `sm.segments[pid]`, o `pid` fuera de
  `sm.positions`. Sus secciones de jugador son `null` (no ceros) y también las de su pareja (la cobertura del
  casco de un solo compañero no es cobertura de pareja). Quien se ve sólo una parte no es ausente.
- *Sin eventos de pelota* = `events=None`: las secciones de golpes y rallies son `null`. `events=[]` es «se pasaron y
  no hay ninguno»: las secciones existen con 0 golpes y 0 rallies.
- Todo `null` del informe, salvo dentro de los registros de golpe (`/ball/shots/shots/*`, que conservan la semántica
  de T-021: `player = null` = sin asignar, `speed_ms = null` con su `next_kind`/`dt_s`), tiene una entrada
  `{"path", "reason"}` en `missing` (`path` = JSON Pointer RFC 6901; `reason` ∈ `REASONS`, lista cerrada).

**Fallo cerrado.** Un NaN o infinito de un módulo, o un `None` en un sitio que no tiene motivo, es `ValueError`;
nunca se convierte en `null` ni en un número. Sin hora de reloj, rutas ni host: misma entrada, mismos bytes.

El esquema (`SCHEMA`) es un subconjunto de JSON Schema escrito como `dict` y validado por `validate_report`.
Documentación humana: `docs/architecture/match_report.md`. Sólo `numpy`, `json`, `math` y los módulos de padel.
"""

from __future__ import annotations

import dataclasses
import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from padel.analytics.heatmap import SIDES, player_occupancy
from padel.analytics.movement import MovementStats, player_movement
from padel.analytics.pairs import AREA_BIAS, partner_stats
from padel.analytics.play_map import CELL_M as PLAY_CELL_M
from padel.analytics.play_map import NX as PLAY_NX
from padel.analytics.play_map import NY as PLAY_NY
from padel.analytics.play_map import PLAY_SOURCES, PlayPoints, play_frames, play_occupancy
from padel.analytics.points import _EVIDENCE as _POINT_RULES
from padel.analytics.points import Point, PointRules, Sides, detect_points, points_to_dict
from padel.analytics.positioning import MIN_DWELL_S, STATES, pair_positioning
from padel.analytics.rallies import RallyRules, rallies_to_dict, segment_rallies
from padel.analytics.reliability import params as reliability_params
from padel.analytics.reliability import reliability
from padel.analytics.shots import LATERALS, SPEED_KIND, shot_stats
from padel.analytics.tactics import REGIONS, ROPE_STATES, tactical_stats
from padel.analytics.winners import KINDS, UNATTRIBUTED_REASONS, attribute_points
from padel.court import ZONES
from padel.tracking.ball import BallEvent
from padel.tracking.smoothing import SmoothedTrack
from padel.types import PLAYER_IDS, TEAMS, team_of

SCHEMA_VERSION = "1.4"
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1", "1.2", "1.3", "1.4")  # cada informe se valida contra el esquema de su versión
REPORT_KIND = "padel.match_report"

REASONS: dict[str, str] = {
    "player_absent": "el jugador (o un compañero de la pareja) no tiene ningún fotograma con posición en el partido",
    "no_ball_events": "no se pasaron eventos de pelota",
    "no_ball_presence": "se pasaron eventos de pelota pero no la presencia de pelota por fotograma",
    "no_time": "sin tiempo con posición: la cifra se calcula sobre un tiempo igual a 0",
    "no_moving_samples": "ningún fotograma en movimiento con ventana completa (jugador parado o tramos cortos)",
    "no_common_frames": "ningún fotograma con posición de los dos compañeros",
    "no_pair_data": "ningún instante con posición de los dos compañeros (sin tiempo con dato)",
    "no_shot_speed": "ningún golpe del jugador con velocidad estimable",
    "no_sides": "no se pasó qué pareja ocupa la mitad cercana (`sides`): sin puntos ni winners/errores",
    "no_points": "no hay ningún punto: sin tiempo de juego que dibujar",
    "no_play_position": "el jugador no tiene ningún fotograma con posición dentro de los puntos",
    "no_names": "no se pasaron los nombres de los jugadores",
    "no_four_players": "nunca están los cuatro jugadores localizados a la vez: no se puede comprobar la mezcla",
    "no_pair_velocity": "ningún fotograma con velocidad lateral de los dos compañeros",
}
_REASONS_1_3 = tuple(k for k in REASONS if k != "no_pair_velocity")  # listas de cada versión
_REASONS_1_2 = tuple(k for k in _REASONS_1_3 if k not in ("no_names", "no_four_players"))
_REASONS_1_1 = tuple(k for k in _REASONS_1_2 if k not in ("no_points", "no_play_position"))
_REASONS_1_0 = tuple(k for k in _REASONS_1_1 if k != "no_sides")

_ALLOWED_KEYWORDS = frozenset({"type", "description", "properties", "additionalProperties", "items", "enum", "const"})
_TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")
# registros de golpe (T-021) y de punto (T-022/T-267): la semántica de sus null es la de su módulo
_FREE_PREFIXES = ("/ball/shots/shots/", "/points/points/")


# --------------------------------------------------------------------------------------------------------------
# Esquema
# --------------------------------------------------------------------------------------------------------------


def _t(kind: str, null: bool):
    return [kind, "null"] if null else kind


def _num(desc: str, null: bool = False) -> dict:
    return {"type": _t("number", null), "description": desc}


def _int(desc: str) -> dict:
    return {"type": "integer", "description": desc}


def _str(desc: str, enum: Sequence[str] | None = None, null: bool = False, const: str | None = None) -> dict:
    d: dict[str, Any] = {"type": _t("string", null), "description": desc}
    if enum is not None:
        d["enum"] = list(enum)
    if const is not None:
        d["const"] = const
    return d


def _bool(desc: str) -> dict:
    return {"type": "boolean", "description": desc}


def _arr(desc: str, items: dict, null: bool = False) -> dict:
    return {"type": _t("array", null), "description": desc, "items": items}


def _obj(desc: str, props: dict, null: bool = False) -> dict:
    return {
        "type": _t("object", null),
        "description": desc,
        "properties": props,
        "additionalProperties": False,
    }


def _by(keys: Sequence[str], make, desc: str, null: bool = False) -> dict:
    return _obj(desc, {k: make(k) for k in keys}, null)


def _schema(version: str = SCHEMA_VERSION) -> dict:
    v11 = version != "1.0"  # 1.1 añade `points`, `winners_errors` y `meta.params.points` (T-267)
    v12 = version not in ("1.0", "1.1")  # 1.2 añade `play`, `players.P.play` y `meta.params.play` (T-305)
    v13 = version not in ("1.0", "1.1", "1.2")  # 1.3 añade nombres, cifras de juego y fiabilidad (T-308)
    v14 = version not in ("1.0", "1.1", "1.2", "1.3")  # 1.4 añade la táctica (T-321)
    reasons = (tuple(REASONS) if v14 else _REASONS_1_3 if v13 else _REASONS_1_2 if v12
               else _REASONS_1_1 if v11 else _REASONS_1_0)
    tactics_time = {
        "data_s": _num("Tiempo con posición, s."),
        "no_data_s": _num("Tiempo sin posición, s."),
        "no_data_frames": _int("Fotogramas sin posición."),
        "total_s": _num("Tiempo del ámbito, s (= data_s + no_data_s)."),
    }
    player_tactics = _obj(
        "Tiempo del jugador según su distancia a la red (T-025, `PlayerRegions.to_dict()`).",
        {
            "time_s": _by(REGIONS, lambda r: _num(f"Segundos en la región {r}."), "Segundos por región."),
            "pct": _by(REGIONS, lambda r: _num(f"% del tiempo con posición en la región {r}.", True), "% sobre data_s."),
            **tactics_time,
        },
        True,
    )
    rope = _obj(
        "La cuerda: separación a lo ancho de la pista.",
        {
            "mean_sep_m": _num("Separación a lo ancho, media en m.", True),
            "time_s": _by(ROPE_STATES, lambda s: _num(f"Segundos en el estado {s}."), "Segundos por estado."),
            "pct": _by(ROPE_STATES, lambda s: _num(f"% del tiempo con dato en el estado {s}.", True), "% sobre data_s."),
        },
    )
    joint = _obj(
        "Desplazamientos conjuntos: los dos hacia el mismo lado.",
        {
            "joint_s": _num("Segundos moviéndose a la vez al mismo lado."),
            "pct": _num("% del tiempo con velocidad de los dos.", True),
            "data_s": _num("Tiempo con velocidad lateral de los dos, s."),
            "no_velocity_frames": _int("Fotogramas con posición de los dos y sin alguna velocidad."),
        },
    )
    team_tactics = _obj(
        "Cuerda y desplazamientos conjuntos de la pareja (T-025, `PairTactics.to_dict()` sin `mode`).",
        {
            "players": _arr("Los dos compañeros.", _str("Jugador.", enum=PLAYER_IDS)),
            "rope": rope,
            "joint": joint,
            **tactics_time,
        },
        True,
    )
    movement = _obj(
        "Movimiento del jugador (T-011, `asdict(MovementStats)`). Velocidades horizontales en el suelo, en m/s.",
        {
            "distance_m": _num("Distancia recorrida en m (con puerta de parada)."),
            "time_s": _num("Suma de t_fin - t_ini por tramo, en s (denominador de la velocidad media)."),
            "mean_speed": _num("Velocidad media en m/s = distance_m / time_s.", True),
            "max_speed": _num("Velocidad máxima en m/s (fotogramas en movimiento con ventana completa).", True),
            "p95_speed": _num("Percentil 95 de la velocidad en m/s (mismas muestras que la máxima).", True),
            "n_speed_samples": _int("Fotogramas que cuentan para máx. y p95."),
            "n_segments": _int("Tramos de trayectoria del jugador."),
            "n_interpolated": _int("Fotogramas rellenados por interpolación."),
        },
        True,
    )
    occupancy = _obj(
        "Ocupación del jugador (T-012, `Occupancy.to_dict()`): tiempo en s por celda de la rejilla y por zona.",
        {
            "grid_s": _arr(
                "Filas = y (fila 0 junto a la cámara), columnas = x; segundos por celda.",
                _arr("Fila de la rejilla.", _num("Segundos en la celda.")),
            ),
            "zones_s": _by(
                SIDES,
                lambda s: _by(ZONES, lambda z: _num(f"Segundos en la zona {z}, mitad {s}."), f"Zonas de la mitad {s}."),
                "Segundos por mitad (near/far) y zona (net/transition/defense).",
            ),
            "occupied_s": _num("Tiempo con posición en s (regla del punto medio): suma de la rejilla."),
            "interpolated_s": _num("Segundos de fotogramas interpolados."),
            "clipped_s": _num("Segundos con la posición fuera de la pista (recortada a la celda de borde)."),
        },
        True,
    )
    zone_pct = _by(
        ZONES,
        lambda z: _num(f"% del tiempo con posición en la zona {z} (ambas mitades).", True),
        "Única cifra derivada: 100 * (zones_s.near[z] + zones_s.far[z]) / occupied_s.",
        True,
    )
    cells = _by(
        SIDES,
        lambda s: _by(
            ZONES,
            lambda z: _by(LATERALS, lambda la: _int(f"Golpes en ({s}, {z}, {la})."), f"Lateral de {z}, {s}."),
            f"Zonas de la mitad {s}.",
        ),
        "Golpes por celda (mitad, zona, lateral); las 12 claves.",
    )
    pshots = _obj(
        "Golpes asignados al jugador (T-021, `PlayerShotStats.to_dict()`).",
        {
            "n_shots": _int("Golpes asignados."),
            "n_with_speed": _int("Golpes con velocidad horizontal media estimada."),
            "mean_speed_ms": _num("Media de la velocidad horizontal media estimada, m/s.", True),
            "max_speed_ms": _num("Máxima velocidad horizontal media estimada, m/s.", True),
            "mean_speed_kmh": _num("Media de la velocidad horizontal media estimada, km/h.", True),
            "max_speed_kmh": _num("Máxima velocidad horizontal media estimada, km/h.", True),
            "cells": cells,
        },
        True,
    )
    winners_errors = _obj(
        "Winners y errores (T-267): sólo puntos atribuidos; los sin atribuir no suman a nadie.",
        {"winners": _int("Puntos ganados con su último golpe."), "errors": _int("Puntos perdidos con su último golpe.")},
        True,
    )
    play_map = _obj(
        "Mapa de juego plegado en una mitad (T-305): sólo tiempo de los puntos; la lejana va girada 180°.",
        {
            "grid_s": _arr(
                "Filas = y (fila 0 = fondo, la última = red), columnas = x; segundos por celda.",
                _arr("Fila de la rejilla.", _num("Segundos en la celda.")),
            ),
            "zones_s": _by(ZONES, lambda z: _num(f"Segundos de juego en la zona {z}."), "Segundos de juego por zona."),
        },
        True,
    )
    play_zone_pct = _by(
        ZONES,
        lambda z: _num(f"% del tiempo de juego con posición en la zona {z}.", True),
        "Sólo juego (T-308): 100 * play.map.zones_s[z] / play.inside_s.",
        True,
    )
    player_play = _obj(
        "Tiempo de juego del jugador (T-305, `PlayerPlay.to_dict()`).",
        {
            "inside_s": _num("Segundos con posición dentro de los puntos."),
            "outside_s": _num("Segundos con posición fuera de los puntos."),
            "map": play_map,
            **({"movement": movement, "zone_pct": play_zone_pct} if v13 else {}),
            **({"tactics": player_tactics} if v14 else {}),
        },
        True,
    )
    play_sec = _obj(
        "Puntos que definen el tiempo de juego (T-305).",
        {
            "source": _str("De dónde salen los puntos.", enum=PLAY_SOURCES),
            "n_points": {"type": ["integer", "null"], "description": "Puntos con al menos un fotograma."},
            "inside_s": _num("Segundos de vídeo dentro de los puntos.", True),
            "outside_s": _num("Segundos de vídeo fuera de los puntos.", True),
        },
    )
    player = lambda pid: _obj(
        f"Sección del jugador {pid}.",
        {
            "team": _str("Pareja del jugador.", enum=tuple(TEAMS)),
            "presence": _obj(
                "Presencia del jugador.", {"n_frames": _int("Fotogramas dentro de sus tramos (observados o interpolados).")}
            ),
            "movement": movement,
            "occupancy": occupancy,
            "zone_pct": zone_pct,
            "shots": pshots,
            **({"winners_errors": winners_errors} if v11 else {}),
            **({"play": player_play} if v12 else {}),
            **({"tactics": player_tactics} if v14 else {}),
        },
    )
    sep = _obj(
        "Distancia entre compañeros en los fotogramas con los dos (T-013).",
        {
            "mean_m": _num("Media en m.", True),
            "median_m": _num("Mediana en m.", True),
            "min_m": _num("Mínima en m.", True),
            "max_m": _num("Máxima en m.", True),
            "n_frames": _int("Fotogramas con posición de los dos."),
            "n_interpolated": _int("De ellos, con al menos uno interpolado."),
        },
    )
    partners = _obj(
        "Separación y cobertura aproximada de la pareja (T-013, `PairStats.to_dict()`).",
        {
            "players": _arr("Los dos compañeros.", _str("Jugador.", enum=PLAYER_IDS)),
            "separation": sep,
            "area_m2": _num("Cobertura aproximada en m² (casco convexo; con ruido se sobrestima)."),
            "area_by_side_m2": _by(SIDES, lambda s: _num(f"Área del casco en la mitad {s}, m²."), "Área por mitad."),
            "n_points": _int("Puntos que entran en el casco."),
        },
        True,
    )
    transition = _obj(
        "Cambio de estado de la pareja que dura al menos min_dwell_s.",
        {
            "t_s": _num("Instante del primer fotograma del estado nuevo, s."),
            "frame": _int("Fotograma de ese instante."),
            "from_state": _str("Estado anterior.", enum=STATES),
            "to_state": _str("Estado nuevo.", enum=STATES),
        },
    )
    positioning = _obj(
        "Posicionamiento de la pareja (T-014, `PairPositioning.to_dict()`).",
        {
            "players": _arr("Los dos compañeros.", _str("Jugador.", enum=PLAYER_IDS)),
            "time_s": _by(STATES, lambda s: _num(f"Segundos en el estado {s}."), "Segundos por estado."),
            "pct": _by(
                STATES, lambda s: _num(f"% del tiempo con dato en el estado {s}.", True), "% sobre data_s."
            ),
            "data_s": _num("Tiempo con dato de los dos, s."),
            "no_data_s": _num("Tiempo sin dato de algún compañero, s."),
            "no_data_frames": _int("Fotogramas sin dato."),
            "total_s": _num("Periodo completo, s (= data_s + no_data_s)."),
            "transitions": _arr("Transiciones en orden de tiempo.", transition),
        },
        True,
    )
    team_play = _obj(
        "Cifras de sólo juego de la pareja (T-308): T-013 y T-014 con la máscara de juego.",
        {"partners": partners, "positioning": positioning, **({"tactics": team_tactics} if v14 else {})},
        True,
    )
    team = lambda tid: _obj(
        f"Sección de la pareja {tid}.",
        {
            "players": _arr("Jugadores de la pareja.", _str("Jugador.", enum=PLAYER_IDS)),
            "partners": partners,
            "positioning": positioning,
            **({"winners_errors": winners_errors} if v11 else {}),
            **({"play": team_play} if v13 else {}),
            **({"tactics": team_tactics} if v14 else {}),
        },
    )
    names_sec = _by(
        PLAYER_IDS, lambda pid: _str(f"Nombre de {pid}."), "Nombres de los cuatro jugadores; null = no se pasaron.", True
    )
    player_reliability = lambda pid: _obj(
        f"Fiabilidad de {pid}.",
        {
            "no_position_s": _num("Tiempo del ámbito sin posición, s."),
            "no_position_pct": _num("% del ámbito sin posición."),
            "low": _bool("Pasa el límite de tiempo sin posición."),
        },
    )
    scope_reliability = lambda desc, null: _obj(
        desc,
        {
            "total_s": _num("Tiempo del ámbito, s."),
            "checked_s": _num("Tiempo del ámbito con los cuatro localizados, s."),
            "mixed_s": _num("De él, tiempo con las parejas mezcladas de forma sostenida, s."),
            "mixed_pct": _num("100 * mixed_s / checked_s.", True),
            "mixed": _bool("Pasa el límite de parejas mezcladas."),
            "players": _by(PLAYER_IDS, player_reliability, "Tiempo sin posición por jugador."),
        },
        null,
    )
    reliability_sec = _obj(
        "Cuánto se puede fiar uno de las cifras de jugador (T-308).",
        {
            "match": scope_reliability("Partido entero.", False),
            "play": scope_reliability("Sólo juego; null = sin puntos.", True),
        },
    )
    halves = ("near", "far")
    point = _obj(
        "Un punto (T-022, `Point.to_dict()`); los null conservan la semántica de T-022.",
        {
            "start": _num("Saque, s."),
            "end": _num("Fin reconstruido, s."),
            "closed_at": _num("Instante en que saltó la regla de cierre, s."),
            "cause": _str("Causa del fin.", enum=("double_bounce", "net", "out", "direct_wall", "unknown")),
            "loser_half": _str("Mitad que pierde; null = desconocida.", enum=halves, null=True),
            "winner": _str("Pareja ganadora.", enum=(*TEAMS, "unknown")),
            "rule": _str("Regla que decidió.", enum=tuple(_POINT_RULES)),
            "evidence": _str("Evidencia del fin.", enum=("observed", "extrapolated", "inferred", "none")),
            "last_hit_t": _num("Instante del último golpe si es detectado y válido; null = inferido.", True),
            "last_hit_half": _str("Mitad del último golpe; null = desconocida.", enum=halves, null=True),
        },
    )
    attribution = _obj(
        "Atribución de un punto (T-267, `PointAttribution.to_dict()`): `reason` null ⇔ `player` y `kind` no lo son.",
        {
            "point": point,
            "player": _str("Jugador del último golpe; null = sin atribuir.", enum=PLAYER_IDS, null=True),
            "kind": _str("winner o error del jugador; null = sin atribuir.", enum=KINDS, null=True),
            "reason": _str("Motivo de no atribuir; null = atribuido.", enum=tuple(UNATTRIBUTED_REASONS), null=True),
        },
    )
    points_sec = _obj(
        "Puntos y su atribución (T-022 + T-267, `WinnersErrors.to_dict()`).",
        {
            "points": _arr("Un registro por punto, en orden.", attribution),
            "n_points": _int("Puntos detectados."),
            "n_attributed": _int("Puntos atribuidos a un jugador."),
            "unattributed": _by(
                tuple(UNATTRIBUTED_REASONS), lambda k: _int(f"Puntos sin atribuir por {k}."),
                "Puntos sin atribuir por motivo (n_points = n_attributed + suma).",
            ),
        },
        True,
    )
    point_rules = _obj(
        "Supuestos y umbrales de la detección de puntos usados (`PointRules`).",
        {
            f.name: (_int("Umbral entero.") if isinstance(f.default, int) else _num("Umbral (s, m o razón)."))
            for f in dataclasses.fields(PointRules)
        },
    )
    xy = lambda d: _arr(d, _num("Coordenada en m."), True)
    shot = _obj(
        "Un golpe (T-021, `ShotRecord.to_dict()`); los null conservan la semántica de T-021.",
        {
            "t": _num("Instante del golpe, s."),
            "player": _str("Jugador asignado; null = sin asignar.", enum=PLAYER_IDS, null=True),
            "event_xy": xy("Posición del evento en la pista, m."),
            "player_xy": xy("Posición del jugador al golpear, m."),
            "distance_m": _num("Distancia jugador-evento, m.", True),
            "cell": _arr(
                "Celda (mitad, zona, lateral) de la posición del jugador.",
                _str("Componente de la celda.", enum=(*SIDES, *ZONES, *LATERALS)),
                True,
            ),
            "next_kind": _str("Tipo del evento siguiente.", enum=("hit", "bounce", "wall", "other"), null=True),
            "dt_s": _num("Tiempo hasta el evento siguiente, s.", True),
            "speed_ms": _num("Velocidad horizontal media estimada, m/s.", True),
            "speed_kmh": _num("Velocidad horizontal media estimada, km/h.", True),
        },
    )
    bshots = _obj(
        "Golpes de la pelota (T-021 `shot_stats`): conteos y registros.",
        {
            "n_hits": _int("Golpes en los eventos."),
            "n_unassigned": _int("Golpes sin jugador asignado."),
            "shots": _arr("Registros de golpe en orden de t.", shot),
        },
        True,
    )
    rally = _obj(
        "Un rally segmentado (T-026, `RallySegment.to_dict()`).",
        {
            "start": _num("Instante del golpe que abre, s."),
            "end": _num("Fin estimado, s."),
            "closed_at": _num("Instante en que saltó la regla, s."),
            "rule": _str("Regla que cerró.", enum=("no_hit_no_ball", "no_hit_long", "end_of_data")),
            "end_evidence": _str(
                "Evidencia del fin.",
                enum=("second_bounce", "wall_before_bounce", "bounce_hitter_side", "after_last_hit"),
            ),
            "n_hits": _int("Golpes válidos (saque incluido)."),
            "n_inferred_hits": _int("Golpes inferidos (no cuentan en n_hits)."),
        },
    )
    rules = _obj(
        "Umbrales de la segmentación usados (`RallyRules`).",
        {
            f.name: (_bool("Regla booleana.") if isinstance(f.default, bool) else _num("Umbral (s o fracción)."))
            for f in dataclasses.fields(RallyRules)
        },
    )
    params = _obj(
        "Parámetros usados, tal como los declara cada módulo.",
        {
            "movement": _obj(
                "player_movement (T-011).",
                {
                    "window_s": _num("Ventana de ajuste, s."),
                    "speed_order": _int("Orden del polinomio de velocidad."),
                    "gate_speed": _num("Puerta de parada, m/s."),
                },
            ),
            "occupancy": _obj(
                "player_occupancy (T-012).",
                {"cell_m": _num("Lado de celda, m."), "nx": _int("Columnas."), "ny": _int("Filas.")},
            ),
            "partners": _obj("partner_stats (T-013).", {"area_bias": _str("Sesgo de la cobertura.", enum=(AREA_BIAS,))}),
            "positioning": _obj("pair_positioning (T-014).", {"min_dwell_s": _num("Permanencia mínima, s.")}),
            "shots": _obj(
                "shot_stats (T-021).",
                {
                    "speed_kind": _str("Naturaleza de la velocidad.", enum=(SPEED_KIND,)),
                    "radius_m": _num("Radio máximo de asignación, m."),
                    "min_dt_s": _num("Tiempo mínimo para estimar velocidad, s."),
                    "lateral_split_x": _num("x que separa izquierda y derecha, m."),
                },
                True,
            ),
            "rallies": _obj("segment_rallies (T-026).", {"rules": rules}, True),
            **({"points": _obj("detect_points (T-022).", {"rules": point_rules}, True)} if v11 else {}),
            **({"play": _obj(
                "Rejilla del mapa de juego (T-305).",
                {"cell_m": _num("Lado de celda, m."), "nx": _int("Columnas."), "ny": _int("Filas.")},
            )} if v12 else {}),
            **({"reliability": _obj(
                "Límites de la fiabilidad (T-308).",
                {
                    "mixed_run_s": _num("Duración mínima de una mezcla para contar, s."),
                    "mixed_pct": _num("% de mezcla por encima del cual se avisa."),
                    "no_position_pct": _num("% sin posición por encima del cual se avisa."),
                },
            )} if v13 else {}),
            **({"tactics": _obj(
                "Límites de la táctica (T-025); `min_dwell_s` es el de `positioning`.",
                {
                    "near_m": _num("Demasiado cerca: a menos de esta distancia de la red, m."),
                    "far_m": _num("Lejos de la red: a más de esta distancia, m."),
                    "rope_min_m": _num("Demasiado juntos: a menos de esta separación a lo ancho, m."),
                    "rope_max_m": _num("Demasiado separados: a más de esta separación a lo ancho, m."),
                    "joint_speed": _num("Velocidad lateral mínima de un desplazamiento conjunto, m/s."),
                    "vel_window_s": _num("Ventana de la velocidad lateral, s."),
                },
            )} if v14 else {}),
        },
    )
    meta = _obj(
        "Metadatos del partido y parámetros.",
        {
            "n_frames": _int("Fotogramas de sm.times."),
            "frame_first": _int("Primer número de fotograma."),
            "frame_last": _int("Último número de fotograma."),
            "t_start_s": _num("Primer instante, s."),
            "t_end_s": _num("Último instante, s."),
            "period_s": _num("Mediana de diff(t), s."),
            "fps": _num("1 / period_s (derivado de t)."),
            "duration_s": _num("t_end_s - t_start_s + period_s."),
            "params": params,
        },
    )
    missing = _arr(
        "Todo null del informe (salvo registros de golpe) con su motivo, ordenada por path.",
        _obj(
            "Entrada de datos que faltan.",
            {
                "path": _str("JSON Pointer (RFC 6901) del valor null."),
                "reason": _str("Código de REASONS.", enum=reasons),
            },
        ),
    )
    return _obj(
        "Informe de partido (padel.match_report) v" + version + ".",
        {
            "schema_version": _str("Versión MAYOR.MENOR del esquema.", const=version),
            "kind": _str("Tipo de documento.", const=REPORT_KIND),
            "meta": meta,
            "players": _by(PLAYER_IDS, player, "Secciones por jugador, siempre P1-P4."),
            "teams": _by(tuple(TEAMS), team, "Secciones por pareja, siempre T1-T2."),
            "ball": _obj(
                "Secciones de pelota.",
                {
                    "shots": bshots,
                    "rallies": _obj(
                        "Rallies segmentados.", {"rallies": _arr("Rallies en orden de inicio.", rally)}, True
                    ),
                },
            ),
            **({"points": points_sec} if v11 else {}),
            **({"play": play_sec} if v12 else {}),
            **({"names": names_sec, "reliability": reliability_sec} if v13 else {}),
            "missing": missing,
        },
    )


_SCHEMAS: dict[str, dict] = {v: _schema(v) for v in SUPPORTED_SCHEMA_VERSIONS}
SCHEMA: dict = _SCHEMAS[SCHEMA_VERSION]


def check_schema(schema: Mapping[str, Any] = SCHEMA, ptr: str = "") -> None:
    """Comprueba que `schema` sólo usa las palabras clave soportadas y documenta cada nodo (`description`)."""
    for k in schema:
        if k not in _ALLOWED_KEYWORDS:
            raise ValueError(f"{ptr or '/'}: palabra clave de esquema no soportada {k!r}")
    desc = schema.get("description")
    if not isinstance(desc, str) or not desc.strip():
        raise ValueError(f"{ptr or '/'}: falta description")
    types = _types(schema, ptr)
    if "object" in types:
        if schema.get("additionalProperties") is not False or not isinstance(schema.get("properties"), dict):
            raise ValueError(f"{ptr or '/'}: un objeto necesita properties y additionalProperties=false")
        for k, sub in schema["properties"].items():
            check_schema(sub, f"{ptr}/{_esc(k)}")
    if "array" in types:
        if not isinstance(schema.get("items"), dict):
            raise ValueError(f"{ptr or '/'}: un array necesita items")
        check_schema(schema["items"], f"{ptr}/*")


# --------------------------------------------------------------------------------------------------------------
# Validador
# --------------------------------------------------------------------------------------------------------------


def _esc(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _fail(ptr: str, msg: str) -> ValueError:
    return ValueError(f"{ptr or '/'}: {msg}")


def _types(schema: Mapping[str, Any], ptr: str) -> list[str]:
    t = schema.get("type")
    types = [t] if isinstance(t, str) else list(t or [])
    if not types or any(x not in _TYPES for x in types):
        raise _fail(ptr, f"tipo de esquema no soportado {t!r}")
    return types


def _is(v: Any, t: str) -> bool:
    """Semántica propia: `number` = float de Python finito (no int, no bool); `integer` = int que no es bool."""
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return type(v) is bool
    if t == "integer":
        return type(v) is int
    if t == "number":
        return type(v) is float and math.isfinite(v)
    return v is None


def _walk(v: Any, schema: Mapping[str, Any], ptr: str, nulls: list[str]) -> None:
    for k in schema:
        if k not in _ALLOWED_KEYWORDS:
            raise _fail(ptr, f"palabra clave de esquema no soportada {k!r}")
    types = _types(schema, ptr)
    if v is None:
        if "null" not in types:
            raise _fail(ptr, "null no permitido")
        if not ptr.startswith(_FREE_PREFIXES):
            nulls.append(ptr)
        return
    if not any(_is(v, t) for t in types):
        if type(v) is float and "number" in types:
            raise _fail(ptr, f"número no finito ({v!r})")
        raise _fail(ptr, f"tipo {type(v).__name__} no válido, se esperaba {'|'.join(types)}")
    if "enum" in schema and v not in schema["enum"]:
        raise _fail(ptr, f"valor {v!r} fuera de {schema['enum']!r}")
    if "const" in schema and v != schema["const"]:
        raise _fail(ptr, f"valor {v!r} distinto de {schema['const']!r}")
    if isinstance(v, dict) and "object" in types:
        props = schema.get("properties", {})
        for k in props:
            if k not in v:
                raise _fail(f"{ptr}/{_esc(k)}", "clave que falta")
        for k in v:
            if k not in props:
                raise _fail(f"{ptr}/{_esc(str(k))}", "clave no permitida")
        for k, sub in props.items():
            _walk(v[k], sub, f"{ptr}/{_esc(k)}", nulls)
    elif isinstance(v, list) and "array" in types:
        for i, x in enumerate(v):
            _walk(x, schema["items"], f"{ptr}/{i}", nulls)


def unsafe_text(s: str) -> bool:
    """`|` o carácter de control: rompería una tabla o crearía secciones falsas en el Markdown."""
    return "|" in s or any(unicodedata.category(c) == "Cc" for c in s)


def check_player_names(players: Mapping[str, str], where: str = "nombres") -> dict[str, str]:
    """Los cuatro nombres en orden P1–P4 (T-265, T-308): completos, sin repetidos, sin corregir ni normalizar.
    `ValueError` que empieza por `where`. Es la única copia de las reglas: la usan el perfil, `match_report` y
    `validate_report`."""
    if not isinstance(players, Mapping):
        raise ValueError(f"{where}: la correspondencia debe ser un objeto P-id -> nombre")  # noqa: TRY004
    for pid in PLAYER_IDS:
        if pid not in players:
            raise ValueError(f"{where}: {pid} sin correspondencia")
    for pid in players:
        if pid not in PLAYER_IDS:
            raise ValueError(f"{where}: id {pid!r} desconocido (sólo {', '.join(PLAYER_IDS)})")
    seen: dict[str, str] = {}
    for pid in PLAYER_IDS:
        name = players[pid]
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: nombre de {pid} vacío o no es texto ({name!r})")
        if any(unicodedata.category(c) == "Cs" for c in name):  # UTF-8 no lo puede escribir
            raise ValueError(f"{where}: nombre de {pid} con un sustituto Unicode suelto ({name!r})")
        # U+FEFF no es espacio para Python, pero `trim()` de la página sí lo recorta: misma regla en los dos
        if name != name.strip() or name != name.strip("\ufeff"):
            raise ValueError(f"{where}: nombre de {pid} con espacios al principio o al final ({name!r})")
        if unsafe_text(name):
            raise ValueError(f"{where}: nombre de {pid} con '|' o caracteres de control ({name!r})")
        if name in seen:
            raise ValueError(f"{where}: nombre {name!r} repetido ({seen[name]} y {pid})")
        seen[name] = pid
    return {pid: players[pid] for pid in PLAYER_IDS}


def validate_report(report: dict) -> None:
    """Valida `report` contra el esquema de **su** versión (`SUPPORTED_SCHEMA_VERSIONS`) y las reglas de `missing`;
    `ValueError("<puntero>: <qué falla>")`. Una versión no soportada se valida contra el esquema vigente y falla en
    `/schema_version`.

    Reglas que el esquema no expresa: `missing` ordenada por `path` y sin repetidos, y el conjunto de punteros a
    `null` del informe (fuera de `/ball/shots/shots/` y `/points/points/`) es exactamente el conjunto de `path` de
    `missing`."""
    nulls: list[str] = []
    version = report.get("schema_version") if isinstance(report, dict) else None
    _walk(report, _SCHEMAS.get(version, SCHEMA) if isinstance(version, str) else SCHEMA, "", nulls)
    paths = [e["path"] for e in report["missing"]]
    for i in range(1, len(paths)):
        if paths[i] <= paths[i - 1]:
            kind = "repetida" if paths[i] == paths[i - 1] else "fuera de orden"
            raise _fail(f"/missing/{i}", f"entrada {kind} (debe estar ordenada por path y sin repetidos)")
    have = set(paths)
    for p in sorted(nulls):
        if p not in have:
            raise _fail(p, "null sin entrada en missing")
    nullset = set(nulls)
    for i, p in enumerate(paths):
        if p not in nullset:
            raise _fail(f"/missing/{i}/path", f"{p!r} no apunta a un null del informe")
    if report.get("names") is not None:
        check_player_names(report["names"], "/names")


def report_json(report: dict) -> str:
    """JSON canónico del informe (validado): claves ordenadas, sin NaN, UTF-8 sin escapar, `\\n` final."""
    validate_report(report)
    return json.dumps(report, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


# --------------------------------------------------------------------------------------------------------------
# Construcción
# --------------------------------------------------------------------------------------------------------------

# patrón (con `*` en el id de jugador/pareja) -> motivo, para los `None` de campo dentro de secciones presentes
_FIELD_REASONS: dict[str, str] = {
    "/players/*/movement/mean_speed": "no_time",
    "/players/*/movement/max_speed": "no_moving_samples",
    "/players/*/movement/p95_speed": "no_moving_samples",
    **{f"/players/*/zone_pct/{z}": "no_time" for z in ZONES},
    **{f"/teams/*/partners/separation/{k}": "no_common_frames" for k in ("mean_m", "median_m", "min_m", "max_m")},
    **{f"/teams/*/positioning/pct/{s}": "no_pair_data" for s in STATES},
    **{f"/players/*/shots/{k}": "no_shot_speed" for k in
       ("mean_speed_ms", "max_speed_ms", "mean_speed_kmh", "max_speed_kmh")},
    "/players/*/play/movement/mean_speed": "no_time",
    "/players/*/play/movement/max_speed": "no_moving_samples",
    "/players/*/play/movement/p95_speed": "no_moving_samples",
    **{f"/teams/*/play/partners/separation/{k}": "no_common_frames" for k in ("mean_m", "median_m", "min_m", "max_m")},
    **{f"/teams/*/play/positioning/pct/{s}": "no_pair_data" for s in STATES},
    **{f"/reliability/{s}/mixed_pct": "no_four_players" for s in ("match", "play")},
    **{f"/players/*{s}/tactics/pct/{r}": "no_time" for s in ("", "/play") for r in REGIONS},
    **{f"/teams/*{s}/tactics/rope/mean_sep_m": "no_common_frames" for s in ("", "/play")},
    **{f"/teams/*{s}/tactics/rope/pct/{r}": "no_pair_data" for s in ("", "/play") for r in ROPE_STATES},
    **{f"/teams/*{s}/tactics/joint/pct": "no_pair_velocity" for s in ("", "/play")},
}

_MOVEMENT_FIELDS = (
    ("distance_m", float), ("time_s", float), ("mean_speed", float), ("max_speed", float), ("p95_speed", float),
    ("n_speed_samples", int), ("n_segments", int), ("n_interpolated", int),
)  # fmt: skip


def _movement_dict(m: MovementStats) -> dict:
    out: dict[str, Any] = {}
    for name, cast in _MOVEMENT_FIELDS:
        v = getattr(m, name)
        out[name] = None if v is None else cast(v)
    return out


def _pattern(ptr: str) -> str:
    parts = ptr.split("/")  # ['', 'players', 'P1', ...]
    if len(parts) > 2 and parts[1] in ("players", "teams"):
        parts[2] = "*"
    return "/".join(parts)


def _scan_nulls(node: Any, ptr: str, missing: dict[str, str]) -> None:
    if ptr.startswith(_FREE_PREFIXES):
        return
    if node is None:
        if ptr not in missing:
            reason = _FIELD_REASONS.get(_pattern(ptr))
            if reason is None:
                raise _fail(ptr, "null sin motivo (el informe no lo conoce): error de programación o dato inválido")
            missing[ptr] = reason
    elif isinstance(node, dict):
        for k, x in node.items():
            _scan_nulls(x, f"{ptr}/{_esc(k)}", missing)
    elif isinstance(node, list):
        for i, x in enumerate(node):
            _scan_nulls(x, f"{ptr}/{i}", missing)


def match_report(
    sm: SmoothedTrack,
    *,
    events: Sequence[BallEvent] | None = None,
    ball_seen: np.ndarray | None = None,
    movement_kw: Mapping[str, Any] | None = None,
    min_dwell_s: float = MIN_DWELL_S,
    shot_kw: Mapping[str, Any] | None = None,
    rally_rules: RallyRules | None = None,
    sides: Sides | None = None,
    point_rules: PointRules | None = None,
    points: Sequence[Point] | None = None,
    play: PlayPoints | None = None,
    names: Mapping[str, str] | None = None,
) -> dict:
    """Informe del partido (dict de tipos JSON puros, ya validado). Ver el docstring del módulo.

    `events`: eventos de pelota ordenados por `t` (`None` = no se pasaron). `ball_seen`: `(N,)` bool, presencia de
    pelota en `sm.times[k]` (requiere `events`). `sides`: qué pareja ocupa la mitad cercana desde cuándo (el de
    `detect_points`; `None` = no se pasó: sin puntos ni winners/errores, motivo `no_sides`). `points` (T-301): puntos
    ya detectados de los mismos eventos; sustituyen sólo a la llamada a `detect_points` (sin eventos, pelota o `sides`
    la sección sigue nula con su motivo).

    `play` (T-305): de dónde sale el tiempo de juego del mapa y sus intervalos (`serves` o `marks`); `None` = fuente
    `rallies`, con los puntos de la sección `points` (si no se puede calcular, sus motivos valen para el mapa). No cambia
    nada más del informe. `points` sin `play` es `ValueError`: el informe no puede declarar una fuente que no sabe.

    `names` (T-308): P-id -> nombre, los cuatro o ninguno (`check_player_names`). Con puntos, las cifras de sólo juego
    salen de los mismos módulos con la máscara de `play_frames`.
    `ValueError` si `sm` tiene menos de 2 fotogramas, una clave de `sm.positions` fuera de `PLAYER_IDS`, `ball_seen` sin `events` o que no
    es bool de forma `(N,)`; los errores de los módulos (eventos desordenados, NaN dentro de un tramo) se
    propagan."""
    times = np.asarray(sm.times, dtype=float)
    n = len(times)
    if n < 2:
        raise ValueError("se necesitan al menos 2 fotogramas (sin periodo no hay fps ni duración)")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("sm.times debe ser finito y estrictamente creciente")
    for pid in sm.positions:
        if pid not in PLAYER_IDS:
            raise ValueError(f"sm.positions tiene el jugador desconocido {pid!r} (válidos: {PLAYER_IDS})")
    if play is None:
        if points is not None:
            raise ValueError("points requiere play: el informe declara de dónde salen los puntos")
    elif play.source not in ("serves", "marks"):
        raise ValueError(f"play.source debe ser 'serves' o 'marks', no {play.source!r}")
    seen = None
    if ball_seen is not None:
        if events is None:
            raise ValueError("ball_seen requiere events")
        seen = np.asarray(ball_seen)
        if seen.dtype != np.bool_ or seen.shape != (n,):
            raise ValueError(f"ball_seen debe ser bool de forma ({n},), no {seen.dtype} {seen.shape}")

    names_d = None if names is None else check_player_names(names)
    mv = player_movement(sm, **dict(movement_kw or {}))
    oc = player_occupancy(sm)
    pa = partner_stats(sm)
    po = pair_positioning(sm, min_dwell_s)
    sh = shot_stats(events, sm, **dict(shot_kw or {})) if events is not None else None
    rules = rally_rules or RallyRules()
    rl = segment_rallies(events, times, seen, rules) if events is not None and seen is not None else None
    pr = point_rules or PointRules()
    no_ev = None if events is not None else "no_ball_events"
    no_seen = no_ev or (None if seen is not None else "no_ball_presence")
    pts_reason = no_seen or (None if sides is not None else "no_sides")
    we = pts = None
    if pts_reason is None:
        pts = list(points) if points is not None else detect_points(rl, events, times, seen, sides, pr, rules)  # type: ignore[arg-type]
        we = attribute_points(pts, sh)  # type: ignore[arg-type]
    we_d = we.to_dict() if we is not None else None

    if play is not None:
        source, intervals, play_reason = play.source, play.intervals, None
    else:
        source, play_reason = "rallies", pts_reason
        intervals = () if pts is None else tuple((p.start, p.end) for p in pts)
    pm = play_occupancy(sm, intervals) if play_reason is None else None
    mask = play_frames(times, intervals) if play_reason is None else None
    rel = reliability(sm, mask).to_dict()
    mv_play = pa_play = po_play = None
    if mask is not None:
        mv_play = player_movement(sm, mask=mask, **dict(movement_kw or {})).players
        pa_play = partner_stats(sm, mask=mask).to_dict()["teams"]
        po_play = pair_positioning(sm, min_dwell_s, mask=mask).to_dict()["teams"]
    tc = tactical_stats(sm, min_dwell_s=min_dwell_s).to_dict()
    tc_play = None if mask is None else tactical_stats(sm, min_dwell_s=min_dwell_s, mask=mask).to_dict()

    def pair_tactics(doc: dict, tid: str) -> dict:  # `mode` es `positioning`, que ya está
        return {k: v for k, v in doc["teams"][tid].items() if k != "mode"}

    n_frames = {
        pid: sum(k1 - k0 + 1 for k0, k1 in sm.segments.get(pid, [])) if pid in sm.positions else 0
        for pid in PLAYER_IDS
    }
    absent = {pid for pid in PLAYER_IDS if n_frames[pid] == 0}
    missing: dict[str, str] = {}

    def section(path: str, value: Any, reason: str | None) -> Any:
        if reason is None:
            return value
        missing[path] = reason
        return None

    oc_d = oc.to_dict()["players"]
    sh_d = sh.to_dict() if sh is not None else None
    players: dict[str, Any] = {}
    for pid in PLAYER_IDS:
        base = f"/players/{pid}"
        gone = "player_absent" if pid in absent else None
        if gone:
            zp = None
            missing[f"{base}/zone_pct"] = gone
        else:
            o = oc_d[pid]
            occ = o["occupied_s"]
            zp = {
                z: (100.0 * (o["zones_s"]["near"][z] + o["zones_s"]["far"][z]) / occ if occ > 0 else None)
                for z in ZONES
            }
        shots_reason = gone or (None if sh is not None else "no_ball_events")
        play_gone = gone or play_reason
        pp = None if play_gone else pm.players[pid].to_dict()
        if pp is None:
            missing[f"{base}/play"] = play_gone
        elif pp["map"] is None:
            reason = "no_points" if pm.n_points == 0 else "no_play_position"
            pp.update(movement=None, zone_pct=None, tactics=None)
            for key in ("map", "movement", "zone_pct", "tactics"):
                missing[f"{base}/play/{key}"] = reason
        else:
            pp["movement"] = _movement_dict(mv_play[pid])
            pp["zone_pct"] = {z: 100.0 * pp["map"]["zones_s"][z] / pp["inside_s"] for z in ZONES}
            pp["tactics"] = tc_play["players"][pid]
        players[pid] = {
            "team": team_of(pid),
            "play": pp,
            "tactics": section(f"{base}/tactics", None if gone else tc["players"][pid], gone),
            "presence": {"n_frames": int(n_frames[pid])},
            "movement": section(f"{base}/movement", None if gone else _movement_dict(mv.players[pid]), gone),
            "occupancy": section(f"{base}/occupancy", None if gone else oc_d[pid], gone),
            "zone_pct": zp,
            "shots": section(f"{base}/shots", None if shots_reason else sh_d["players"][pid], shots_reason),
            "winners_errors": section(
                f"{base}/winners_errors", None if gone or we is None else dict(we.players[pid]), gone or pts_reason
            ),
        }
    pa_d = pa.to_dict()["teams"]
    po_d = po.to_dict()["teams"]
    teams: dict[str, Any] = {}
    for tid, members in TEAMS.items():
        gone = "player_absent" if any(p in absent for p in members) else None
        base = f"/teams/{tid}"
        play_gone = gone or play_reason
        if not play_gone and any(players[p]["play"]["map"] is None for p in members):
            play_gone = "no_points" if pm.n_points == 0 else "no_play_position"
        teams[tid] = {
            "play": section(
                f"{base}/play",
                None if play_gone else {"partners": pa_play[tid], "positioning": po_play[tid],
                                        "tactics": pair_tactics(tc_play, tid)},
                play_gone,
            ),
            "tactics": section(f"{base}/tactics", None if gone else pair_tactics(tc, tid), gone),
            "players": list(members),
            "partners": section(f"{base}/partners", None if gone else pa_d[tid], gone),
            "positioning": section(f"{base}/positioning", None if gone else po_d[tid], gone),
            "winners_errors": section(
                f"{base}/winners_errors", None if gone or we is None else dict(we.teams[tid]), gone or pts_reason
            ),
        }

    rl_d = rallies_to_dict(rl, rules) if rl is not None else None
    ball = {
        "shots": section(
            "/ball/shots",
            None if sh_d is None else {k: sh_d[k] for k in ("n_hits", "n_unassigned", "shots")},
            no_ev,
        ),
        "rallies": section("/ball/rallies", None if rl_d is None else {"rallies": rl_d["rallies"]}, no_seen),
    }

    play_sec: dict[str, Any] = {"source": source}
    for key, value in (("n_points", None if pm is None else int(pm.n_points)),
                       ("inside_s", None if pm is None else float(pm.inside_s)),
                       ("outside_s", None if pm is None else float(pm.outside_s))):
        play_sec[key] = section(f"/play/{key}", value, play_reason)

    period = float(np.median(np.diff(times)))
    meta = {
        "n_frames": int(n),
        "frame_first": int(sm.frames[0]),
        "frame_last": int(sm.frames[-1]),
        "t_start_s": float(times[0]),
        "t_end_s": float(times[-1]),
        "period_s": period,
        "fps": 1.0 / period,
        "duration_s": float(times[-1] - times[0] + period),
        "params": {
            "movement": {
                "window_s": float(mv.window_s),
                "speed_order": int(mv.speed_order),
                "gate_speed": float(mv.gate_speed),
            },
            "occupancy": {"cell_m": float(oc.cell_m), "nx": int(oc.nx), "ny": int(oc.ny)},
            "partners": {"area_bias": str(pa.area_bias)},
            "positioning": {"min_dwell_s": float(po.min_dwell_s)},
            "shots": section(
                "/meta/params/shots",
                None
                if sh_d is None
                else {k: sh_d[k] for k in ("speed_kind", "radius_m", "min_dt_s", "lateral_split_x")},
                no_ev,
            ),
            "rallies": section(
                "/meta/params/rallies", None if rl_d is None else {"rules": rl_d["rules"]}, no_seen
            ),
            "points": section(
                "/meta/params/points",
                None if pts_reason else {"rules": points_to_dict([], pr)["rules"]},
                pts_reason,
            ),
            "play": {"cell_m": float(PLAY_CELL_M), "nx": int(PLAY_NX), "ny": int(PLAY_NY)},
            "reliability": reliability_params(),
            "tactics": {k: v for k, v in tc["params"].items() if k != "min_dwell_s"},
        },
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "meta": meta,
        "players": players,
        "teams": teams,
        "ball": ball,
        "points": section("/points", we_d, pts_reason),
        "play": play_sec,
        "names": section("/names", names_d, None if names_d is not None else "no_names"),
        "reliability": {
            "match": rel["match"],
            "play": section("/reliability/play", rel["play"], None if rel["play"] else play_reason or "no_points"),
        },
    }
    _scan_nulls(report, "", missing)
    report["missing"] = [{"path": p, "reason": missing[p]} for p in sorted(missing)]
    validate_report(report)
    return report
