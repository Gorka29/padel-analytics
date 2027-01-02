"""Constructores de escenas compartidos por los tests del informe (T-015) y del reproductor web (T-053).

Movidos sin cambios desde `tests/test_report.py`: cadena del rally (25 fps, ruido en los tobillos, `track_players`
con control de identidad, `smooth_tracks` por defecto) y partidos sintéticos de `rally_scenarios.build_match` con la
pista de la verdad como `SmoothedTrack` a mano (un tramo por racha finita).
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np
from player_scenarios import add_ankle_noise, detections, identity_report, rally
from rally_scenarios import SIDES_SIM, build_match, degrade

from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.players import track_players
from padel.tracking.smoothing import SmoothedTrack, smooth_tracks
from padel.types import PLAYER_IDS, TEAMS

FPS = 25.0
CAM = Camera.default()
CALIB = CourtCalibration.from_points(CAM.reference_image_points(), image_size=(CAM.width, CAM.height))


def scene(truth, t, noise_px: float = 0.0, seed: int = 0):
    frames = detections(CAM, t, truth)
    if noise_px:
        add_ankle_noise(frames, noise_px, seed)
    track = track_players(CALIB, frames)
    rep = identity_report(track, truth, far_m=1.0)
    assert rep["wrong"] == 0 and rep["switches"] == 0, rep
    return track


def _rally_sm(noise_px: float, seed: int) -> SmoothedTrack:
    truth = dict(zip(PLAYER_IDS, rally(6.0, FPS).values(), strict=True))
    t = np.arange(len(truth["P1"])) / FPS
    return smooth_tracks(scene(truth, t, noise_px, seed), CALIB)


rally_sm = cache(_rally_sm)


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    out, k, n = [], 0, len(ok)
    while k < n:
        if not ok[k]:
            k += 1
            continue
        j = k
        while j < n and ok[j]:
            j += 1
        out.append((k, j - 1))
        k = j
    return out


def smoothed_of(mt):
    """`SmoothedTrack` con la pista de la verdad de un `Match` de `build_match` (cualquier fps)."""
    n = len(mt.t)
    pos, interp, segs, noise = {}, {}, {}, {}
    for pid in PLAYER_IDS:
        xy = np.array(mt.players_xy[pid], float)
        pos[pid] = xy
        interp[pid] = np.zeros(n, bool)
        segs[pid] = _runs(np.isfinite(xy).all(axis=1))
        noise[pid] = 0.0
    return SmoothedTrack(times=np.array(mt.t, float), frames=np.arange(n), positions=pos, interpolated=interp,
                         segments=segs, noise_px=noise)


def _match_sm_build(m: int):
    mt = build_match(m)
    return mt, smoothed_of(mt)


match_sm = cache(_match_sm_build)


def with_players(sm: SmoothedTrack, blank=(), drop=()) -> SmoothedTrack:
    """Copia de `sm` con `blank` en NaN (sin tramos) y `drop` sin clave."""
    pos = {p: v.copy() for p, v in sm.positions.items() if p not in drop}
    interp = {p: v.copy() for p, v in sm.interpolated.items() if p not in drop}
    segs = {p: list(v) for p, v in sm.segments.items() if p not in drop}
    noise = {p: v for p, v in sm.noise_px.items() if p not in drop}
    for p in blank:
        pos[p][:] = np.nan
        interp[p][:] = False
        segs[p] = []
    return SmoothedTrack(times=sm.times, frames=sm.frames, positions=pos, interpolated=interp, segments=segs,
                         noise_px=noise)


# --------------------------------------------------------------------------------------------------------------
# Informes de prueba del reproductor web (T-053): R1…R6 como texto JSON (lo que recibe la página)
# --------------------------------------------------------------------------------------------------------------


def _report_text(name: str) -> str:
    from padel.analytics.report import match_report, report_json

    if name == "R2":
        return report_json(match_report(rally_sm(2.0, 0)))
    if name == "R3":
        return report_json(match_report(with_players(rally_sm(2.0, 0), blank=("P2",))))
    if name.startswith("W"):
        return _we_report_text(name)
    if name.startswith("J"):
        return _marks_report_text(name)
    mt, sm = match_sm(0)
    if name == "R1":
        return report_json(match_report(sm, events=mt.events, ball_seen=mt.seen))
    if name == "R4":
        return report_json(match_report(with_players(sm, blank=("P2",)), events=mt.events, ball_seen=mt.seen))
    if name == "R5":
        return report_json(match_report(sm, events=mt.events))
    if name == "R6":
        return report_json(match_report(sm, events=[], ball_seen=mt.seen))
    raise KeyError(name)


report_text = cache(_report_text)
REPORT_NAMES = ("R1", "R2", "R3", "R4", "R5", "R6")


# --------------------------------------------------------------------------------------------------------------
# Ediciones del JSON y informes con `sides` (T-276: winners y errores en Markdown y reproductor)
# --------------------------------------------------------------------------------------------------------------


def recompute_attribution(r: dict) -> None:
    """Recalcula winners/errores, `n_attributed` y `unattributed` de las entradas de `points` editadas."""
    pts = r["points"]
    pts["n_points"] = len(pts["points"])
    for pid in PLAYER_IDS:
        r["players"][pid]["winners_errors"] = {"winners": 0, "errors": 0}
    for t in TEAMS:
        r["teams"][t]["winners_errors"] = {"winners": 0, "errors": 0}
    for k in pts["unattributed"]:
        pts["unattributed"][k] = 0
    n_att = 0
    for p in pts["points"]:
        if p["player"] is None:
            pts["unattributed"][p["reason"]] += 1
            continue
        n_att += 1
        field = "winners" if p["kind"] == "winner" else "errors"
        r["players"][p["player"]]["winners_errors"][field] += 1
        team = r["players"][p["player"]]["team"]
        r["teams"][team]["winners_errors"][field] += 1
    pts["n_attributed"] = n_att


def _is_play_path(path: str) -> bool:
    parts = path.split("/")[1:]
    return parts[0] == "play" or parts[:3] == ["meta", "params", "play"] or (parts[0] == "players" and
                                                                            parts[2] == "play")


def _is_v13_path(path: str) -> bool:
    parts = path.split("/")[1:]
    return (parts[0] in ("names", "reliability")
            or (parts[0] == "teams" and parts[2] == "play")
            or (parts[0] == "players" and parts[2:3] == ["play"] and parts[3:4] in (["movement"], ["zone_pct"])))


def to_v13(r: dict) -> dict:
    """El informe sin lo que añade el esquema 1.4 (T-321), en el sitio."""
    r["schema_version"] = "1.3"
    del r["meta"]["params"]["tactics"]
    for pid in PLAYER_IDS:
        del r["players"][pid]["tactics"]
        play = r["players"][pid]["play"]
        if play is not None:
            del play["tactics"]
    for t in TEAMS:
        del r["teams"][t]["tactics"]
        if r["teams"][t]["play"] is not None:
            del r["teams"][t]["play"]["tactics"]
    r["missing"] = [e for e in r["missing"] if "tactics" not in e["path"].split("/")]
    return r


def to_v12(r: dict) -> dict:
    """El informe sin lo que añaden los esquemas 1.4 (T-321) y 1.3 (T-308), en el sitio."""
    if r["schema_version"] == "1.4":
        to_v13(r)
    r["schema_version"] = "1.2"
    del r["names"], r["reliability"], r["meta"]["params"]["reliability"]
    for pid in PLAYER_IDS:
        play = r["players"][pid]["play"]
        if play is not None:
            del play["movement"], play["zone_pct"]
    for t in TEAMS:
        del r["teams"][t]["play"]
    r["missing"] = [e for e in r["missing"] if not _is_v13_path(e["path"])]
    return r


def to_v11(r: dict) -> dict:
    """El informe sin lo que añaden los esquemas 1.4 (T-321), 1.3 (T-308) y 1.2 (T-305), en el sitio."""
    if r["schema_version"] in ("1.3", "1.4"):
        to_v12(r)
    r["schema_version"] = "1.1"
    del r["play"]
    for pid in PLAYER_IDS:
        del r["players"][pid]["play"]
    del r["meta"]["params"]["play"]
    r["missing"] = [e for e in r["missing"] if not _is_play_path(e["path"])]
    return r


def to_v10(r: dict) -> dict:
    to_v11(r)
    r["schema_version"] = "1.0"
    del r["points"]
    for pid in PLAYER_IDS:
        del r["players"][pid]["winners_errors"]
    for t in TEAMS:
        del r["teams"][t]["winners_errors"]
    del r["meta"]["params"]["points"]
    # sin pelota, `missing` apunta a lo que 1.0 no tiene: puntos, sus parámetros y winners/errores
    r["missing"] = [e for e in r["missing"] if e["path"] != "/meta/params/points"
                    and not {"points", "winners_errors"} & set(e["path"].split("/")[1:])]
    return r


def _we_report_text(name: str) -> str:
    from padel.analytics.report import match_report, report_json

    mt, sm = match_sm(0)
    if name == "W10":
        return report_json(to_v10(json.loads(report_text("W0"))))
    if name == "W11":
        return report_json(to_v11(json.loads(report_text("W0"))))
    if name == "W12":
        return report_json(to_v12(json.loads(report_text("W0"))))
    if name == "W0":
        return report_json(match_report(sm, events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM))
    if name == "W0D":
        evs, _kept = degrade(mt, 3)
        return report_json(match_report(sm, events=evs, ball_seen=mt.seen, sides=SIDES_SIM))
    if name == "W0P2":
        return report_json(match_report(with_players(sm, blank=("P2",)), events=mt.events, ball_seen=mt.seen,
                                        sides=SIDES_SIM))
    if name == "W0E":
        return report_json(match_report(sm, events=[], ball_seen=mt.seen, sides=SIDES_SIM))
    raise KeyError(name)


WE_REPORT_NAMES = ("W0", "W0D", "W0P2", "W0E", "W10")


# --------------------------------------------------------------------------------------------------------------
# T-305: mapa de juego. `J0` = partido 0 con la fase previa al saque y los puntos de la verdad como marcas; `J0P2` =
# lo mismo con P2 visto sólo en las pausas; `W11` = `W0` en esquema 1.1.
# --------------------------------------------------------------------------------------------------------------


def _marks_report_text(name: str) -> str:
    from play_scenarios import in_play, sm_of, truth_marks
    from serve_detect_scenarios import match

    from padel.analytics.play_map import PlayPoints
    from padel.analytics.report import match_report, report_json

    mt = match(0)
    players = {p: mt.players_xy[p].copy() for p in PLAYER_IDS}
    marks = tuple(truth_marks(mt))
    if name == "J0P2":
        players["P2"][np.array(in_play(mt.t, marks))] = np.nan
    elif name != "J0":
        raise KeyError(name)
    return report_json(match_report(sm_of(mt.t, players), events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM,
                                    play=PlayPoints("marks", marks)))


PLAY_REPORT_NAMES = ("W11", "J0", "J0P2")
