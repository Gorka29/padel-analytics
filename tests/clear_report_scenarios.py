"""Verdad de las cifras de sólo juego (T-308, diseño `docs/designs/T-308.md`).

Todo se calcula aquí con bucles por fotograma que **no importan** los módulos que prueban, salvo `speed_profile` en la
integral de la distancia (SC2: la comprobación exacta es frente a la integral de T-011).

«Partidos» = 0–9 de `build_match(preserve=True)`, 25 fps, `smoothed_of`; marcas = `play_scenarios.truth_marks`.

Ejecutado como script escribe las dos tablas de distancia del diario (SC2c):

    .venv/bin/python tests/clear_report_scenarios.py
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import numpy as np

if __name__ == "__main__":  # como script no hay `pythonpath` de pytest
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root / "tests")]

from play_scenarios import PIDS, auto_points, sm_of, truth_marks
from report_scenarios import smoothed_of
from serve_detect_scenarios import match

FPS = 25.0
MATCHES = range(10)
OTHER_MATCHES = range(10, 20)  # SC2c: se miran una sola vez, con el código cerrado
PAIRS = {"T1": ("P1", "P2"), "T2": ("P3", "P4")}
STATES = ("attack", "mixed", "defense")
MIN_DWELL_S = 0.5


@cache
def scene(m: int):
    """`(partido, SmoothedTrack de la verdad, marcas de la verdad, máscara de juego escrita aquí)`."""
    mt = match(m)
    marks = tuple(truth_marks(mt))
    return mt, smoothed_of(mt), marks, play_mask(mt.t, marks)


def play_mask(t: np.ndarray, intervals) -> np.ndarray:
    return np.array([any(a <= tk <= b for a, b in intervals) for tk in t.tolist()], bool)


# --------------------------------------------------------------------------------------------------------------
# Fiabilidad (SC6–SC9)
# --------------------------------------------------------------------------------------------------------------

SWAP_PLACES = ("principio", "centro", "final")
LOST_HOWS = ("segunda mitad", "alternos")


def swapped(m: int, where: str):
    """Partido `m` con las posiciones de P1 y P3 cambiadas entre sí en un tramo seguido del 25 % del partido."""
    mt = scene(m)[0]
    n = len(mt.t)
    length = n // 4
    a = {"principio": 0, "centro": (n - length) // 2, "final": n - length}[where]
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    players["P1"][a : a + length] = mt.players_xy["P3"][a : a + length]
    players["P3"][a : a + length] = mt.players_xy["P1"][a : a + length]
    return sm_of(mt.t, players)


def lost_player(m: int) -> str:
    return PIDS[m % 4]


def lost(m: int, how: str):
    """Partido `m` sin posición del jugador `m mod 4` en la segunda mitad, o en fotogramas alternos."""
    mt = scene(m)[0]
    players = {p: mt.players_xy[p].copy() for p in PIDS}
    xy = players[lost_player(m)]
    if how == "segunda mitad":
        xy[len(mt.t) // 2 :] = np.nan
    else:
        xy[1::2] = np.nan
    return sm_of(mt.t, players)


@cache
def auto_intervals(m: int, source: str) -> tuple:
    """Intervalos de los puntos emitidos (`rallies` o `serves`, `rep` 0)."""
    return tuple((p.start, p.end) for p in auto_points(m, 0, source)[2])


def scope_intervals(m: int) -> dict[str, tuple]:
    """Las tres fuentes de tiempo de juego del partido `m`."""
    return {"marks": scene(m)[2], "rallies": auto_intervals(m, "rallies"), "serves": auto_intervals(m, "serves")}


# --------------------------------------------------------------------------------------------------------------
# Distancia (SC2, SC2b)
# --------------------------------------------------------------------------------------------------------------


def half_weights(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Segundos de cada fotograma: la mitad de sus dos intervalos vecinos, sin salir del tramo (racha finita)."""
    ok = np.isfinite(xy).all(axis=1)
    w = np.zeros(len(t))
    for k in range(len(t) - 1):
        if ok[k] and ok[k + 1]:
            half = (t[k + 1] - t[k]) / 2
            w[k] += half
            w[k + 1] += half
    return w


def half_steps(xy: np.ndarray) -> np.ndarray:
    """Metros de cada fotograma: la mitad de sus dos pasos vecinos entre posiciones de la verdad."""
    ok = np.isfinite(xy).all(axis=1)
    out = np.zeros(len(xy))
    for k in range(len(xy) - 1):
        if ok[k] and ok[k + 1]:
            half = float(np.hypot(*(xy[k + 1] - xy[k]))) / 2
            out[k] += half
            out[k + 1] += half
    return out


@cache
def distance_parts(m: int) -> dict[str, dict[str, np.ndarray]]:
    """Por jugador y fotograma: `integral` (m de T-011), `truth` (m del recorrido verdadero) y `seconds`, sólo en los
    fotogramas en movimiento (`speed_profile`); fuera de ellos `integral` y `truth` son 0. La máscara de juego se aplica
    después (`distance_play`)."""
    from padel.analytics.movement import speed_profile

    mt, sm, _, _ = scene(m)
    out = {}
    for pid in PIDS:
        speed, moving, _ = speed_profile(sm, pid)
        xy = mt.players_xy[pid]
        seconds = half_weights(mt.t, xy)
        out[pid] = {
            "integral": np.where(moving, np.nan_to_num(speed), 0.0) * seconds,
            "truth": np.where(moving, half_steps(xy), 0.0),
            "seconds": seconds,
        }
    return out


def distance_play(m: int, pid: str) -> tuple[float, float, float]:
    """`(integral, recorrido verdadero, segundos)` del juego del partido `m`."""
    play = scene(m)[3]
    p = distance_parts(m)[pid]
    return float(p["integral"][play].sum()), float(p["truth"][play].sum()), float(p["seconds"][play].sum())


def distance_errors(matches) -> list[float]:
    """Error relativo (distancia de juego / recorrido verdadero − 1) por partido y jugador, en %."""
    out = []
    for m in matches:
        for pid in PIDS:
            integral, truth, _ = distance_play(m, pid)
            out.append(100.0 * (integral / truth - 1.0))
    return out


# --------------------------------------------------------------------------------------------------------------
# Estados de pareja y separación (SC1)
# --------------------------------------------------------------------------------------------------------------


def _zone(y: float) -> str:
    d = abs(min(max(y, 0.0), 20.0) - 10.0)
    return "net" if d <= 4.0 else "transition" if d <= 7.0 else "defense"


def _state(a, b) -> str | None:
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    za, zb = _zone(float(a[1])), _zone(float(b[1]))
    return "attack" if za == zb == "net" else "defense" if za == zb == "defense" else "mixed"


def truth_states(xy_a: np.ndarray, xy_b: np.ndarray, playing: np.ndarray, fps: float = FPS) -> dict:
    """Segundos por estado, sin dato y transiciones `(fotograma, desde, hasta)` con la histéresis aplicada por separado
    en cada racha de fotogramas de juego."""
    need = MIN_DWELL_S * fps - 1e-6  # fotogramas
    frames = dict.fromkeys(STATES, 0)
    no_data = 0
    transitions: list[tuple[int, str, str]] = []
    k, n = 0, len(playing)
    while k < n:
        if not playing[k]:
            k += 1
            continue
        end = k
        while end < n and playing[end]:
            end += 1
        runs: list[tuple[str, list[int]]] = []
        for j in range(k, end):
            s = _state(xy_a[j], xy_b[j])
            if s is None:
                no_data += 1
            elif runs and runs[-1][0] == s:
                runs[-1][1].append(j)
            else:
                runs.append((s, [j]))
        long = [s for s, js in runs if len(js) >= need]
        current = long[0] if long else None
        for s, js in runs:
            if current is None:
                frames[s] += len(js)
                continue
            if len(js) >= need and s != current:
                transitions.append((js[0], current, s))
                current = s
            frames[current] += len(js)
        k = end
    return {
        "time_s": {s: frames[s] / fps for s in STATES},
        "no_data_s": no_data / fps,
        "transitions": transitions,
    }


def truth_separation(xy_a: np.ndarray, xy_b: np.ndarray, playing: np.ndarray) -> float:
    d = [float(np.hypot(*(a - b))) for a, b, on in zip(xy_a, xy_b, playing, strict=True)
         if on and np.isfinite(a).all() and np.isfinite(b).all()]
    return sum(d) / len(d)


# --------------------------------------------------------------------------------------------------------------
# Todas las cifras de juego, de la verdad y leídas del informe (SC1, SC2, SC5)
# --------------------------------------------------------------------------------------------------------------


@cache
def _speeds(m: int, pid: str) -> np.ndarray:
    """Velocidad de T-011 de las muestras que cuentan para máx. y p95 (NaN en el resto)."""
    from padel.analytics.movement import speed_profile

    speed, _, sample = speed_profile(scene(m)[1], pid)
    return np.where(sample, speed, np.nan)


def truth_figures(m: int, playing: np.ndarray) -> dict[str, float]:
    """Cifras de juego del partido `m` con los fotogramas `playing`, en unidades del informe."""
    from scipy.spatial import ConvexHull

    mt = scene(m)[0]
    out: dict[str, float] = {}
    for pid in PIDS:
        xy = mt.players_xy[pid]
        ok = np.isfinite(xy).all(axis=1) & playing
        zones = dict.fromkeys(("net", "transition", "defense"), 0)
        for y in xy[ok, 1].tolist():
            zones[_zone(y)] += 1
        for z, n in zones.items():
            out[f"{pid}/zone_s/{z}"] = n / FPS
            out[f"{pid}/zone_pct/{z}"] = 100.0 * n / int(ok.sum())
        parts = distance_parts(m)[pid]
        distance, seconds = float(parts["integral"][playing].sum()), float(parts["seconds"][playing].sum())
        out[f"{pid}/distance_m"] = distance
        out[f"{pid}/mean_speed"] = distance / seconds
        out[f"{pid}/max_speed"] = float(np.nanmax(_speeds(m, pid)[playing]))
    for tid, (a, b) in PAIRS.items():
        xa, xb = mt.players_xy[a], mt.players_xy[b]
        states = truth_states(xa, xb, playing)
        total = sum(states["time_s"].values())
        for s in STATES:
            out[f"{tid}/state_pct/{s}"] = 100.0 * states["time_s"][s] / total
        out[f"{tid}/transitions"] = float(len(states["transitions"]))
        out[f"{tid}/separation_m"] = truth_separation(xa, xb, playing)
        pts = np.concatenate([x[np.isfinite(x).all(axis=1) & playing] for x in (xa, xb)])
        out[f"{tid}/area_m2"] = float(ConvexHull(pts).volume)
    return out


def report_figures(rep: dict) -> dict[str, float]:
    """Las mismas cifras leídas de las rutas de juego de un informe 1.3."""
    out: dict[str, float] = {}
    for pid in PIDS:
        play = rep["players"][pid]["play"]
        for z in ("net", "transition", "defense"):
            out[f"{pid}/zone_s/{z}"] = play["map"]["zones_s"][z]
            out[f"{pid}/zone_pct/{z}"] = play["zone_pct"][z]
        for k in ("distance_m", "mean_speed", "max_speed"):
            out[f"{pid}/{k}"] = play["movement"][k]
    for tid in PAIRS:
        play = rep["teams"][tid]["play"]
        for s in STATES:
            out[f"{tid}/state_pct/{s}"] = play["positioning"]["pct"][s]
        out[f"{tid}/transitions"] = float(len(play["positioning"]["transitions"]))
        out[f"{tid}/separation_m"] = play["partners"]["separation"]["mean_m"]
        out[f"{tid}/area_m2"] = play["partners"]["area_m2"]
    return out


def auto_report(m: int, rep_n: int, source: str) -> tuple[dict, tuple]:
    """`(informe con los puntos emitidos de `source`, sus intervalos)`, con los eventos degradados de la `rep`."""
    from rally_scenarios import SIDES_SIM

    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report

    mt, events, points = auto_points(m, rep_n, source)
    intervals = tuple((p.start, p.end) for p in points)
    extra = {} if source == "rallies" else {"points": points, "play": PlayPoints("serves", intervals)}
    rep = match_report(scene(m)[1], events=events, ball_seen=mt.seen, sides=SIDES_SIM, **extra)
    return rep, intervals


def sc5_case(m: int, rep_n: int, source: str) -> tuple[float, dict[str, float]]:
    """`(mayor diferencia con la verdad de los puntos emitidos, cifra del informe − la de los puntos de la verdad)`."""
    rep, intervals = auto_report(m, rep_n, source)
    got = report_figures(rep)
    want = truth_figures(m, play_mask(scene(m)[0].t, intervals))
    marks = truth_figures(m, scene(m)[3])
    return max(abs(got[k] - want[k]) for k in want), {k: got[k] - marks[k] for k in got}


def sc5() -> int:
    """Los 100 casos de SC5 (partidos 0–9 × `rep` 0–4, `rallies` y `serves`) y su diferencia con la verdad."""
    for source in ("rallies", "serves"):
        gap = 0.0
        diffs: dict[str, list[float]] = {}
        for m in MATCHES:
            for rep_n in range(5):
                g, d = sc5_case(m, rep_n, source)
                gap = max(gap, g)
                for key, value in d.items():
                    diffs.setdefault(key.split("/")[1], []).append(value)
        print(f"{source}: 50 casos; mayor diferencia con la verdad de los puntos emitidos {gap:.3g}")
        for name, values in diffs.items():
            v = np.array(values)
            print(f"  {name}: frente a la verdad, media {v.mean():+.2f}, mediana del módulo {np.median(np.abs(v)):.2f}, "
                  f"máximo del módulo {np.abs(v).max():.2f}")
    return 0


# --------------------------------------------------------------------------------------------------------------
# Informes de los presentadores (SC4, SC7, SC9, SC11, SC13, SC16): partido 0, con nombres inventados
# --------------------------------------------------------------------------------------------------------------

NAMES = {"P1": "Ana", "P2": "Bea", "P3": "Carla", "P4": "Dani"}
LONG_NAMES = {  # 30 caracteres cada uno: sin espacios, con tildes, con HTML y con Markdown
    "P1": "Maximiliano-Bartolomé-Etxeberr",
    "P2": "Íñigo Muñoz de la Peña Ágreda ",
    "P3": "<b>Carla</b> & <i>Dani</i> ###",
    "P4": "*x* _y_ [z](w) ~q~ `r` \\s #t ñ",
}
LONG_NAMES = {p: n.strip().ljust(30, "a")[:30] for p, n in LONG_NAMES.items()}

# clave: (tiempo de juego, pelota, posiciones)
VIEW_CASES: dict[str, tuple[str, bool, str]] = {
    "marks": ("marks", True, "ok"),
    "rallies": ("rallies", True, "ok"),
    "serves": ("serves", True, "ok"),
    "sin puntos": ("zero", True, "ok"),
    "marks sin pelota": ("marks", False, "ok"),
    "sin puntos ni pelota": ("none", False, "ok"),
    "mezcla": ("marks", True, "swap"),
    "mezcla sin puntos": ("none", False, "swap"),
    "perdido": ("marks", True, "lost"),
    "perdido sin puntos": ("none", False, "lost"),
}


@cache
def view_report(case: str, named: str = "short") -> str:
    """Texto JSON del informe del caso `case` de `VIEW_CASES`; `named`: `short`, `long` o `none`."""
    from rally_scenarios import SIDES_SIM

    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report, report_json

    source, ball, positions = VIEW_CASES[case]
    names = {"short": NAMES, "long": LONG_NAMES, "none": None}[named]
    mt, sm, marks, _ = scene(0)
    if positions == "swap":
        sm = swapped(0, "centro")
    elif positions == "lost":
        sm = lost(0, "segunda mitad")
    kw: dict = {"names": names}
    if source == "rallies" or source == "serves":
        events = auto_points(0, 0, source)[1]
        kw |= {"events": events, "ball_seen": mt.seen, "sides": SIDES_SIM}
        if source == "serves":
            points = auto_points(0, 0, source)[2]
            kw |= {"points": points, "play": PlayPoints("serves", tuple((p.start, p.end) for p in points))}
    else:
        if ball:
            kw |= {"events": [] if source == "zero" else mt.events, "ball_seen": mt.seen, "sides": SIDES_SIM}
        if source == "marks":
            kw |= {"play": PlayPoints("marks", marks)}
    return report_json(match_report(sm, **kw))


@cache
def marks_report(events: str, sides: bool = True) -> str:
    """Partido 0 con marcas y pelota: `events` `all` o `none` (0 puntos detectados); sin `sides` no hay puntos."""
    from rally_scenarios import SIDES_SIM

    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report, report_json

    mt, sm, marks, _ = scene(0)
    return report_json(match_report(
        sm, events=mt.events if events == "all" else [], ball_seen=mt.seen,
        sides=SIDES_SIM if sides else None, play=PlayPoints("marks", marks), names=NAMES))


@cache
def never_together_report() -> str:
    """750 fotogramas del partido 0, marcas 0–10 s: P1 sin posición en 0–5 s y P2 en 5–10,4 s, así que T1 nunca
    está al completo dentro del punto."""
    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report, report_json

    mt = scene(0)[0]
    t = mt.t[:750]
    players = {p: mt.players_xy[p][:750].copy() for p in PIDS}
    players["P1"][t < 5.0] = np.nan
    players["P2"][(t >= 5.0) & (t <= 10.4)] = np.nan
    return report_json(match_report(sm_of(t, players), play=PlayPoints("marks", ((0.0, 10.0),)), names=NAMES))


# --------------------------------------------------------------------------------------------------------------
# T-310: resumen de dos frases. Informes y verdad escritos aquí, sin llamar a `report_view`
# --------------------------------------------------------------------------------------------------------------


@cache
def match_views(m: int) -> dict[str, str]:
    """Los dos informes del partido `m` (0–9) con nombres: `marks` (marcas de la verdad) y `sin puntos`."""
    from rally_scenarios import SIDES_SIM

    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report, report_json

    mt, sm, marks, _ = scene(m)
    kw = {"ball_seen": mt.seen, "sides": SIDES_SIM, "names": NAMES}
    return {
        "marks": report_json(match_report(sm, events=mt.events, play=PlayPoints("marks", marks), **kw)),
        "sin puntos": report_json(match_report(sm, events=[], **kw)),
    }


def _dec1(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " y " + items[-1]


def summary_truth(rep: dict) -> list[str]:
    """Las frases que debe llevar un informe 1.3 sin avisos de fiabilidad y con todas las cifras, leídas del JSON."""
    play = bool(rep["play"]["n_points"])
    scope = "En los puntos" if play else "En todo el partido, pausas incluidas"
    names = rep["names"] or {p: p for p in PIDS}
    pairs = {t: (f"{names[a]} y {names[b]}" if rep["names"] else t) for t, (a, b) in PAIRS.items()}
    metres = {p: (rep["players"][p]["play"] if play else rep["players"][p])["movement"]["distance_m"] for p in PIDS}
    top = max(metres.values())
    near = [p for p in PIDS if metres[p] >= 0.95 * top - 1e-9]
    if len(near) == 1:
        first = f"{scope}, quien más distancia ha recorrido es {names[near[0]]}: {_dec1(metres[near[0]])} m."
    else:
        items = _listed([f"{names[p]} ({_dec1(metres[p])} m)" for p in near])
        first = (f"{scope}, los cuatro han recorrido una distancia parecida: {items}." if len(near) == 4 else
                 f"{scope}, quienes más distancia han recorrido son {items}, con una distancia parecida.")
    att = {t: (rep["teams"][t]["play"] if play else rep["teams"][t])["positioning"]["pct"]["attack"] for t in PAIRS}
    if att["T1"] - att["T2"] > 5.0 + 1e-9 or att["T2"] - att["T1"] > 5.0 + 1e-9:
        best = "T1" if att["T1"] > att["T2"] else "T2"
        second = f"{scope}, la pareja que más ha atacado es {pairs[best]}: {_dec1(att[best])} % del tiempo."
    else:
        second = (f"{scope}, las dos parejas han atacado parecido: {pairs['T1']}, {_dec1(att['T1'])} % del tiempo, y "
                  f"{pairs['T2']}, {_dec1(att['T2'])} %.")
    return [first, second]


def _figures(doc: dict, metres=(300.0, 300.0, 300.0, 300.0), attack=(20.0, 20.0)) -> dict:
    """Pone a mano la distancia de juego de los cuatro y el ataque de juego de las dos parejas."""
    for pid, v in zip(PIDS, metres, strict=True):
        doc["players"][pid]["play"]["movement"]["distance_m"] = v
    for tid, v in zip(PAIRS, attack, strict=True):
        doc["teams"][tid]["play"]["positioning"]["pct"]["attack"] = v
    return doc


def _null(doc: dict, path: str, reason: str = "no_play_position") -> dict:
    node = doc
    *head, last = path.strip("/").split("/")
    for key in head:
        node = node[key]
    node[last] = None
    doc["missing"] = sorted([*doc["missing"], {"path": path, "reason": reason}], key=lambda e: e["path"])
    return doc


def _low(doc: dict, *pids: str) -> dict:
    for pid in pids:
        doc["reliability"]["play"]["players"][pid]["low"] = True
    return doc


def _mixed(doc: dict) -> dict:
    doc["reliability"]["play"]["mixed"] = True
    doc["reliability"]["play"]["mixed_pct"] = 25.0
    return doc


_P = "En los puntos, "
_DANI = _P + "quien más distancia ha recorrido es Dani: 387,9 m."
_PAIR2 = _P + "la pareja que más ha atacado es Carla y Dani: 23,6 % del tiempo."
_EVEN = _P + "las dos parejas han atacado parecido: Ana y Bea, 20,0 % del tiempo, y Carla y Dani, 20,0 %."
_ALL300 = (_P + "los cuatro han recorrido una distancia parecida: Ana (300,0 m), Bea (300,0 m), Carla (300,0 m) y "
           "Dani (300,0 m).")
_NONE = "No se puede saber quién ha recorrido más distancia ni qué pareja ha atacado más: "
_NO_DIST = "No se puede saber quién ha recorrido más distancia: "
_NO_ATT = "No se puede saber qué pareja ha atacado más: "

# id -> (cambio a mano sobre el informe 1.3 del partido 0 con marcas y nombres, frases exactas)
SUMMARY_CASES = {
    "ganador claro": (lambda d: _figures(d, (300.0, 301.0, 302.0, 387.9), (10.0, 23.6)), [_DANI, _PAIR2]),
    "justo en el margen": (
        lambda d: _figures(d, (380.0, 300.0, 300.0, 400.0), (11.1, 16.1)),
        [_P + "quienes más distancia han recorrido son Ana (380,0 m) y Dani (400,0 m), con una distancia parecida.",
         _P + "las dos parejas han atacado parecido: Ana y Bea, 11,1 % del tiempo, y Carla y Dani, 16,1 %."]),
    "justo por encima": (
        lambda d: _figures(d, (379.9, 300.0, 300.0, 400.0), (16.2, 11.1)),
        [_P + "quien más distancia ha recorrido es Dani: 400,0 m.",
         _P + "la pareja que más ha atacado es Ana y Bea: 16,2 % del tiempo."]),
    "tres parecidos": (
        lambda d: _figures(d, (294.6, 200.0, 303.0, 294.8)),
        [_P + "quienes más distancia han recorrido son Ana (294,6 m), Carla (303,0 m) y Dani (294,8 m), con una "
         "distancia parecida.", _EVEN]),
    "cuatro parecidos": (lambda d: _figures(d), [_ALL300, _EVEN]),
    "todos a cero": (
        lambda d: _figures(d, (0.0,) * 4, (0.0, 0.0)),
        [_P + "los cuatro han recorrido una distancia parecida: Ana (0,0 m), Bea (0,0 m), Carla (0,0 m) y Dani (0,0 m).",
         _P + "las dos parejas han atacado parecido: Ana y Bea, 0,0 % del tiempo, y Carla y Dani, 0,0 %."]),
    "un jugador poco fiable": (lambda d: _low(_figures(d, (1.0, 2.0, 3.0, 387.9), (10.0, 23.6)), "P1"),
                               [_NONE + "los datos de Ana son poco fiables."]),
    "poco fiables de las dos parejas": (lambda d: _low(_figures(d), "P2", "P3"),
                                        [_NONE + "los datos de Bea y Carla son poco fiables."]),
    "un jugador sin cifra": (
        lambda d: _null(_figures(d, (1.0, 2.0, 3.0, 387.9), (10.0, 23.6)), "/players/P2/play/movement"),
        [_NO_DIST + "falta la distancia de Bea.", _PAIR2]),
    "tres sin cifra": (
        lambda d: _null(_null(_null(_figures(d, attack=(10.0, 23.6)), "/players/P1/play/movement"),
                              "/players/P2/play/movement"), "/players/P3/play/movement"),
        [_NO_DIST + "falta la distancia de Ana, Bea y Carla.", _PAIR2]),
    "una pareja nunca junta": (
        lambda d: _null(_figures(d, (300.0, 301.0, 302.0, 387.9)), "/teams/T1/play"),
        [_DANI, _NO_ATT + "falta el dato de ataque de Ana y Bea."]),
    "parejas mezcladas": (lambda d: _mixed(_figures(d, (1.0, 2.0, 3.0, 387.9), (10.0, 23.6))),
                          [_NONE + "las dos parejas salen mezcladas."]),
    "ninguna por falta de datos": (
        lambda d: _null(_null(_figures(d), "/players/P2/play/movement"), "/teams/T1/play"),
        [_NONE + "falta la distancia de Bea; falta el dato de ataque de Ana y Bea."]),
    "falta una y la otra poco fiable": (
        lambda d: _low(_null(_figures(d), "/players/P2/play/movement"), "P1"),
        [_NONE + "falta la distancia de Bea; los datos de Ana y Bea son poco fiables."]),
    # se comparan las cifras del JSON: redondeadas a un decimal (380,0 y 16,1) saldrían como parecidas
    "distancia sin redondear": (
        lambda d: _figures(d, (379.96, 300.0, 300.0, 400.0)),
        [_P + "quien más distancia ha recorrido es Dani: 400,0 m.", _EVEN]),
    "ataque sin redondear": (
        lambda d: _figures(d, attack=(16.14, 11.1)),
        [_ALL300, _P + "la pareja que más ha atacado es Ana y Bea: 16,1 % del tiempo."]),
}
OLD_SUMMARY = [_NONE + "este informe es de una versión anterior y no dice si sus datos son fiables."]


def main(argv: list[str] | None = None) -> int:
    """Sin argumentos, las tablas de distancia (SC2c); `sc5`, los 100 casos de SC5."""
    if (sys.argv[1:] if argv is None else argv) == ["sc5"]:
        return sc5()
    for label, matches in (("0–9", MATCHES), ("10–19", OTHER_MATCHES)):
        errors = distance_errors(matches)
        over = sum(abs(e) > 5.0 for e in errors)
        print(f"partidos {label}: error de la distancia de juego (%): media {np.mean(errors):+.2f}, "
              f"mínimo {min(errors):+.2f}, máximo {max(errors):+.2f}; pasan de ±5 %: {over} de {len(errors)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
