"""Estudio de los fallos del detector de saques en vídeo real (T-302, diseño D2–D7).

Por qué se pierde cada saque (FN, una causa de una lista cerrada) y qué dispara cada falso (FP: regla, papel, contexto y
margen), a partir de la traza de `serves_from_tracks`. No cambia ni ajusta nada del detector ni es una re-medida. El
detalle por caso (con instantes) sólo se escribe en `runs/T-302/`; lo que se imprime y el `summary.json` son agregados.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from padel.analytics.serves import (
    _MAX_K_FORMATION,
    PlayerTracks,
    Serve,
    ServeParams,
    ServeTrace,
    TraceAttempt,
    TraceEmit,
    TraceRun,
    _armed,
    _calm,
    _passing,
    _quiet_window,
    _rules_on,
    _still_modes,
    player_tracks,
    serves_from_tracks,
)
from padel.bench import serves_real as sr
from padel.bench.b03_range import sha256_file
from padel.bench.result import git_info
from padel.bench.serve_marks import PointMark
from padel.court import NET_Y
from padel.tracking.ball import BallEvent

SCHEMA = "padel.serves_study/1"
# lista cerrada de causas de un FN y sus detalles
CAUSES: dict[str, tuple[str, ...]] = {
    "pies": ("ninguno", "mas_de_6"),
    "hueco": ("posicion", "quietud"),
    "formacion": ("mitad_cambiada", "sacador", "companero", "restador"),
    "form_frac": (),
    "quietud": ("sacador", "companero", "restador"),
    "calma": (),
    "refractario": ("d4", "d5"),
    "ruptura": ("ninguno", "sigue_armado", "uno", "no_vuelve", "segundo_tarde"),
    "veto": ("golpes", "vista"),
    "d6": ("trio", "otra_marca"),
    "emitido_lejos": (),
    "otra": ("sin_fotogramas", "empate_de_mitades", "inicio_del_video", "emision_cruza_el_corte"),
}
ROLES = {"first": "primero", "first_fault": "primero_fallado", "second": "segundo"}
RULES, CONTEXTS = (1, 2, 3, 4), (1, 2, 3, 4)
# condiciones del margen de un FP, en el orden de la tabla de D6 (desempata)
CONDITIONS = ("sacador", "restador", "companero", "form_frac", "hit_form_frac", "seen_min", "quietud", "calma",
              "desplazamiento", "return_disp", "retraso", "return_to", "hit_dist", "hit_dt", "franja", "sin_jugadores",
              "hueco_golpe", "bote_dist", "bote_tiempo")
# fila → (tramo, con pelota). La fila (i) del tramo de ajuste NO se calcula: sería una cifra nueva (T-300 no la dio)
ROWS = {"i_medir": ("measure", True), "ii_medir": ("measure", False), "ii_ajuste": ("fit", False)}
_REPRODUCED = ("tp", "fp", "fn", "emissions_two_serves")
# recuento por etapa del diario de T-300 (tramo de ajuste, sólo jugadores) y marcas con las que se obtuvo
_T300_MARKS = "63f70fb53cb3090fd77a260b60098e9ad7f73b15ef9a1011b3ced6492ae014f7"
_T300_STAGES = {"pies": 0, "formacion": 0, "quietud": 9, "calma": 0, "ruptura_o_emparejado": 9}
TRACK_CAP_S = 5.0  # un tramo que se cierra más lejos no habla de esa marca
CONTEXT_S = 5.0
FP_NEAR_S = 5.0
_EPS = 1e-9


def _case(cause: str, detail: str | None = None, param: str | None = None, value: float | None = None,
          threshold: float | None = None, **attrs: Any) -> dict[str, Any]:
    return {"cause": cause, "detail": detail, "param": param,
            "value": None if value is None else float(value),
            "threshold": None if threshold is None else float(threshold), "attrs": attrs}


@dataclass
class _Run:
    """Una pasada del detector con su traza y lo que hace falta para clasificar."""

    t: np.ndarray
    p: ServeParams
    tracks: PlayerTracks
    trace: ServeTrace
    armed: np.ndarray
    marks: list[PointMark]  # las que usa la puntuación del tramo
    match: dict[int, int]  # marca → emisión puntuada
    counted: list[int]
    serves: list[Serve]  # los del resultado
    kept: list[TraceEmit]  # registro de la traza de cada saque del resultado
    scored: list[int | None]  # punto → índice de su emisión puntuada (`None`: no puntúa, cruza el corte)
    tol_s: float
    events: list[BallEvent]


# ------------------------------------------------------------------------------------------------------ FN
def _gap_durations(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """(n, 4) duración del hueco de la fila en cada fotograma (0 si tiene posición)."""
    out = np.zeros((len(t), 4))
    for r in range(4):
        bad = np.isnan(xy[:, r, 0])
        edges = np.flatnonzero(np.diff(np.r_[False, bad, False].astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            out[a:b, r] = t[b - 1] - t[a]
    return out


def _window(run: _Run, mark: PointMark, ball: bool) -> np.ndarray:
    """D2: fotogramas que podrían dar una emisión a ≤ `tol_s` de la marca."""
    p, t, tol = run.p, run.t, run.tol_s
    ref = mark.inicio + p.break_delay_s
    spans = [(ref - tol - p.break_reach_s - p.break_window_s, ref + tol + p.break_pre_s)]
    for e in run.events if ball else []:
        if e.kind == "hit" and e.court_xy is not None and np.isfinite(e.court_xy).all() \
                and abs(e.t - mark.inicio) <= tol + _EPS:
            at = e.t + p.break_delay_s
            spans.append((at - p.hit_window_s - p.break_reach_s - p.break_window_s,
                          at + p.hit_window_s + p.break_pre_s))
    out = np.zeros(len(t), bool)
    for lo, hi in spans:  # sin tolerancia, como `loss_stages` (R1)
        out |= (t >= lo) & (t <= hi)
    return out


def _pick(run: _Run, frames: np.ndarray, violation: np.ndarray, ref: float) -> int:
    """El fotograma de menor incumplimiento; empate, el más cercano a `ref`; luego el primero."""
    idx = np.flatnonzero(frames)
    return int(min(idx, key=lambda k: (round(float(violation[k]), 9), round(abs(float(run.t[k]) - ref), 9), k)))


def _formation_failure(run: _Run, frames: np.ndarray, ref: float) -> dict[str, Any]:
    """D3, S3: la mitad que más condiciones seguidas cumple, en el fotograma que más lejos llega."""
    p, s = run.p, run.tracks.s
    cands = []  # (cumplidas, incumplimiento, |t − ref|, k, valor)
    for k in np.flatnonzero(frames):
        y = np.sort(s[k, :, 1])
        near = int((y < NET_Y).sum())
        for half in (0, 1):
            server, partner, receiver = ((NET_Y - y[0], NET_Y - y[1], y[3] - NET_Y) if half == 0
                                         else (y[3] - NET_Y, y[2] - NET_Y, NET_Y - y[0]))
            checks = ((near == 2, float(near), 2.0),
                      (server >= p.server_min_net_m, server, p.server_min_net_m),
                      (partner <= p.partner_max_net_m, partner, p.partner_max_net_m),
                      (receiver >= p.receiver_min_net_m, receiver, p.receiver_min_net_m))
            met = next((i for i, c in enumerate(checks) if not c[0]), 4)
            value, thr = (0.0, 0.0) if met == 4 else (float(checks[met][1]), float(checks[met][2]))
            cands.append((met, abs(value - thr), abs(float(run.t[k]) - ref), int(k), value, thr))
    met, _, _, _, value, thr = min(cands, key=lambda c: (-c[0], round(c[1], 9), round(c[2], 9), c[3]))
    if met == 4:  # las dos mitades cumplen todo y empatan
        return _case("otra", "empate_de_mitades")
    detail, param = (("mitad_cambiada", "jugadores_por_mitad"), ("sacador", "server_min_net_m"),
                     ("companero", "partner_max_net_m"), ("restador", "receiver_min_net_m"))[met]
    return _case("formacion", detail, param, value, thr)


def _stage_failure(run: _Run, window: np.ndarray, ref: float) -> dict[str, Any] | None:
    """D3: causa de la primera etapa S1–S6 que ningún fotograma de la ventana supera; `None` si alguno supera S6."""
    p, t, tr = run.p, run.t, run.tracks
    speed, frac = _quiet_window(t, tr, p)
    calm = _calm(t, tr, p)
    rows = ~np.isnan(tr.xy).any(axis=(1, 2))
    s1 = rows | ((tr.count >= 1) & (tr.count <= _MAX_K_FORMATION))
    s2 = s1 & rows
    s3 = s2 & (tr.half >= 0)
    share = frac[np.arange(len(t)), np.maximum(tr.half, 0)]
    enough = share >= p.form_frac - _EPS
    s4 = s3 & enough & (t - t[0] >= p.still_s - _EPS)
    s5a = s4 & np.isfinite(speed).all(axis=1)
    available, limits = _still_modes(t, tr, p)
    s5b = s5a & _passing(speed, available, limits).any(axis=1)
    if not np.any(s1 & window):
        count = tr.count.astype(float)
        violation = np.where(count < 1, 1.0 - count, count - _MAX_K_FORMATION)
        k = _pick(run, window, violation, ref)
        if count[k] < 1:
            return _case("pies", "ninguno", "pies_min", count[k], 1)
        return _case("pies", "mas_de_6", "pies_max", count[k], _MAX_K_FORMATION)
    if not np.any(s2 & window):
        longest = _gap_durations(t, tr.xy).max(axis=1)
        k = _pick(run, s1 & window, np.abs(longest - p.gap_max_s), ref)
        return _case("hueco", "posicion", "gap_max_s", longest[k], p.gap_max_s)
    if not np.any(s3 & window):
        return _formation_failure(run, s2 & window, ref)
    if not np.any(s4 & window):
        if np.any(s3 & enough & window):  # sólo falla que el vídeo acaba de empezar
            return _case("otra", "inicio_del_video")
        k = _pick(run, s3 & window, p.form_frac - share, ref)
        return _case("form_frac", None, "form_frac", share[k], p.form_frac)
    if not np.any(s5a & window):
        per_frame = _gap_durations(t, tr.xy).max(axis=1)
        start = np.searchsorted(t, t - p.still_s - _EPS)
        longest = np.zeros(len(t))
        for k in np.flatnonzero(s4 & window):
            longest[k] = per_frame[start[k] : k + 1].max()
        k = _pick(run, s4 & window, np.abs(longest - p.gap_max_s), ref)
        return _case("hueco", "quietud", "gap_max_s", longest[k], p.gap_max_s)
    if not np.any(s5b & window):
        # el modo disponible con menor exceso máximo (empate: estricto, sacador, restadores); apagadas las reglas sólo
        # existe el estricto y es lo de T-302
        excess = np.where(available, (speed[:, None, :] - limits).max(axis=2), np.inf)
        mode = excess.argmin(axis=1)
        k = _pick(run, s5a & window, excess[np.arange(len(t)), mode], ref)
        order = np.lexsort((tr.s[k, :, 0], tr.s[k, :, 1]))
        limit = limits[k, mode[k]]
        row = int((speed[k] - limit).argmax())
        partner = int(order[1] if tr.half[k] == 0 else order[2])
        role = "sacador" if row == tr.server_row[k] else "companero" if row == partner else "restador"
        return _case("quietud", role, "still_speed_ms", speed[k, row], limit[row])
    if not np.any(s5b & calm & window):
        top = tr.cache[("calm", p.calm_s)]
        k = _pick(run, s5b & window, top - p.calm_speed_ms, ref)
        return _case("calma", None, "calm_speed_ms", top[k], p.calm_speed_ms)
    return None


def _emitted_outcome(run: _Run, record: TraceEmit, rule: int, mark: PointMark) -> tuple[float, dict[str, Any]]:
    """Niveles 3–5 de un saque que llegó a D6."""
    if record.role is None:
        return 3, _case("d6", "trio", evidencia=rule)
    i = next(i for i, e in enumerate(run.kept) if e is record)
    serve = run.serves[i]
    j = run.scored[serve.point]
    if j is None:
        return 4, _case("otra", "emision_cruza_el_corte")
    other = next((m for m, e in run.match.items() if e == j), None)
    if other is not None:
        times = sorted(s.t for s in run.serves if s.point == serve.point)
        by = min(times, key=lambda x: abs(x - run.marks[other].inicio))
        return 4, _case("d6", "otra_marca", otro_saque=by != serve.t)
    offset = serve.t - mark.inicio
    if abs(offset) <= run.tol_s:  # la misma comparación que `_match` (R2)
        raise sr.RealError("un saque dentro de la tolerancia sin casar con su marca sin casar: emparejado imposible")
    return 5, _case("emitido_lejos", None, "tol_s", offset, run.tol_s)


def _aborted_outcome(run: _Run, r: TraceRun) -> tuple[float, dict[str, Any]]:
    """Niveles 1a–1c de un tramo que no dio candidato."""
    p = run.p
    moved = np.flatnonzero(r.disp > p.break_disp_m)
    if not len(moved):
        return 1.0, _case("ruptura", "ninguno", "break_disp_m", r.disp.max(), p.break_disp_m)
    if len(moved) >= p.break_min_players:
        times = np.sort(r.moved_t[moved])
        return 1.2, _case("ruptura", "segundo_tarde", "break_window_s", times[p.break_min_players - 1] - times[0],
                          p.break_window_s)
    if int(moved[0]) != r.server_row:
        return 1.1, _case("ruptura", "uno", "break_disp_m", np.sort(r.disp)[::-1][p.break_min_players - 1],
                          p.break_disp_m)
    if not r.away_max >= p.return_disp_m:
        return 1.1, _case("ruptura", "no_vuelve", "return_disp_m", r.away_max, p.return_disp_m)
    return 1.1, _case("ruptura", "no_vuelve", "return_to_m", r.closest_after, p.return_to_m)


def _run_outcome(run: _Run, n: int, mark: PointMark) -> tuple[float, float, dict[str, Any]]:
    """(nivel, instante, causa) del tramo armado `n`."""
    p, t, r = run.p, run.t, run.trace.runs[n]
    a = next((a for a, att in enumerate(run.trace.attempts) if att.rule != 2 and att.index == n), None)
    record = next((e for e in run.trace.emitted if a is not None and e.attempt == a), None)
    if a is None:
        instant = float(t[r.i]) - p.break_delay_s
    else:
        instant = record.t if record is not None else run.trace.attempts[a].t
    if abs(instant - mark.inicio) > TRACK_CAP_S + _EPS:
        return 1.0, instant, _case("ruptura", "sigue_armado")
    if a is None:
        level, case = _aborted_outcome(run, r)
        return level, instant, case
    att = run.trace.attempts[a]
    if record is not None:
        level, case = _emitted_outcome(run, record, att.rule, mark)
        return level, instant, case
    return 2, instant, _stopped_at_d5(run, att)


def _stopped_at_d5(run: _Run, att: TraceAttempt) -> dict[str, Any]:
    p = run.p
    if att.stop == "refractario":
        return _case("refractario", "d5", "refractory_s", att.values["taken_dt"], p.refractory_s)
    if att.stop == "golpes":  # D5.2 veta con un solo golpe lejano
        return _case("veto", "golpes", "far_hit_veto", att.values["far_hits"], 1 if att.rule == 2 else p.far_hit_veto)
    return _case("veto", "vista", "seen_min", att.values["seen"], p.seen_min)


def _refractory_d4(run: _Run, armed: np.ndarray) -> dict[str, Any]:
    """Nivel 0: los fotogramas armados de la ventana se saltaron todos por el refractario de un candidato anterior."""
    best = (-np.inf, -1)
    for k in np.flatnonzero(armed):
        n = max((n for n, r in enumerate(run.trace.runs) if r.t_p is not None and r.i < k < r.next_frame),
                default=None)
        if n is not None:
            best = max(best, (float(run.t[k]) - run.trace.runs[n].t_p, n))
    value, n = best
    emitted = any(a.rule != 2 and a.index == n and a.stop == "emitido" for a in run.trace.attempts)
    return _case("refractario", "d4", "refractory_s", value, run.p.refractory_s, bloqueante_emitido=emitted)


_D52_PROGRESS = ("sin_posicion", "franja", "formacion", "distancia", "calma")


def _classify_fn(run: _Run, mark: PointMark, ball: bool) -> dict[str, Any]:
    """D3 y D4: una sola causa, la de la vía que llegó más lejos."""
    p = run.p
    window = _window(run, mark, ball)
    if not window.any():
        return _case("otra", "sin_fotogramas")
    ref = mark.inicio + p.break_delay_s
    found: list[tuple[float, int, float, int, dict]] = []  # (−nivel, vía, |instante − M|, orden, causa)
    stage = _stage_failure(run, window, ref)
    if stage is not None:
        found.append((1.0, 0, 0.0, 0, stage))
    else:
        armed = run.armed & window
        for n, r in enumerate(run.trace.runs):
            if armed[r.i0 : r.i + 1].any():
                level, instant, case = _run_outcome(run, n, mark)
                found.append((-level, 0, abs(instant - mark.inicio), n, case))
        if not found:
            found.append((0.0, 0, 0.0, 0, _refractory_d4(run, armed)))
    stopped: list[str] = []
    for a, att in enumerate(run.trace.attempts):  # D5.2: sólo cuenta como causa si llegó a D5
        if att.rule != 2 or abs(att.t - mark.inicio) > run.tol_s + _EPS:
            continue
        if att.stop in _D52_PROGRESS:
            stopped.append(att.stop)
            continue
        record = next((e for e in run.trace.emitted if e.attempt == a), None)
        level, case = (2, _stopped_at_d5(run, att)) if record is None else _emitted_outcome(run, record, 2, mark)
        found.append((-level, 1, abs(att.t - mark.inicio), a, case))
    for n, record in enumerate(run.trace.emitted):  # D5.4: sólo pelota, si llegó a emitir
        if record.attempt is None and abs(record.t - mark.inicio) <= run.tol_s + _EPS:
            level, case = _emitted_outcome(run, record, 4, mark)
            found.append((-level, 2, abs(record.t - mark.inicio), n, case))
    case = min(found, key=lambda f: f[:4])[4]
    if stopped and not any(f[1] == 1 for f in found):
        case["attrs"]["d52"] = max(stopped, key=_D52_PROGRESS.index)
    return case


# ------------------------------------------------------------------------------------------------------ FP
def _slack(value: float, threshold: float, best: float) -> float:
    """0 = pasó por nada, 1 = no podía pasar mejor."""
    if best == threshold:
        return 1.0
    return float(min(max((value - threshold) / (best - threshold), 0.0), 1.0))


def _cond(name: str, value: float, threshold: float, best: float) -> dict[str, Any]:
    return {"condition": name, "value": float(value), "threshold": float(threshold),
            "slack": _slack(value, threshold, best)}


def _distances(run: _Run, k: int, half: int) -> list[dict[str, Any]]:
    """Formación del fotograma `k` con la mitad `half`: sacador, restador y compañero."""
    p, y = run.p, np.sort(run.tracks.s[k, :, 1])
    server, partner, receiver = ((NET_Y - y[0], NET_Y - y[1], y[3] - NET_Y) if half == 0
                                 else (y[3] - NET_Y, y[2] - NET_Y, NET_Y - y[0]))
    best = NET_Y + p.court_margin_m
    return [_cond("sacador", server, p.server_min_net_m, best), _cond("restador", receiver, p.receiver_min_net_m, best),
            _cond("companero", partner, p.partner_max_net_m, 0.0)]


def _calm_cond(p: ServeParams, speed: float) -> list[dict[str, Any]]:
    return [_cond("calma", speed, p.calm_speed_ms, 0.0)] if p.calm_speed_ms < 99 else []


def _most_comfortable(frames: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """El fotograma cuyo mínimo de holguras es mayor (empate, el primero)."""
    return max(frames, key=lambda f: min(c["slack"] for c in f))


def _arming_conditions(run: _Run, r: TraceRun) -> list[dict[str, Any]]:
    p, t, tr = run.p, run.t, run.tracks
    speed, frac = _quiet_window(t, tr, p)
    _calm(t, tr, p)
    top = tr.cache[("calm", p.calm_s)]
    available, limits = _still_modes(t, tr, p)
    passing = _passing(speed, available, limits)
    frames = []
    for k in r.i0 + np.flatnonzero(run.armed[r.i0 : r.i + 1]):
        frames.append([*_distances(run, k, r.half), _cond("form_frac", frac[k, r.half], p.form_frac, 1.0),
                       _quiet_cond(speed[k], limits[k], passing[k]), *_calm_cond(p, top[k])])
    return _most_comfortable(frames)


def _quiet_cond(speed: np.ndarray, limits: np.ndarray, passing: np.ndarray) -> dict[str, Any]:
    """Margen de quietud de un fotograma armado: en el modo que armó, la fila con menor holgura contra su límite. Si
    armaron los dos relajados (nunca a la vez que el estricto), el de mayor holgura mínima."""
    modes = [0] if passing[0] else np.flatnonzero(passing)
    per_mode = [min((_cond("quietud", speed[r], limits[m, r], 0.0) for r in range(4)), key=lambda c: c["slack"])
                for m in modes]
    return max(per_mode, key=lambda c: c["slack"])


def _armed_mode(run: _Run, r: TraceRun) -> str:
    """Cómo armó el último fotograma del tramo (T-303): `estricto`, `sacador` o `restadores` (con los dos, sacador)."""
    speed = _quiet_window(run.t, run.tracks, run.p)[0]
    passing = _passing(speed, *_still_modes(run.t, run.tracks, run.p))[r.i]
    return ("estricto", "sacador", "restadores")[int(passing.argmax())]


def _break_conditions(run: _Run, r: TraceRun) -> list[dict[str, Any]]:
    p = run.p
    order = np.argsort(r.moved_t, kind="stable")  # NaN al final
    if r.branch == "dos":
        second = order[p.break_min_players - 1]
        delay = r.moved_t[second] - r.moved_t[order[0]]
        return [_cond("desplazamiento", r.disp[second], p.break_disp_m, 2 * p.break_disp_m),
                _cond("retraso", delay, p.break_window_s, 0.0)]
    return [_cond("desplazamiento", r.disp[r.server_row], p.break_disp_m, 2 * p.break_disp_m),
            _cond("return_disp", r.away_max, p.return_disp_m, 2 * p.return_disp_m),
            _cond("return_to", r.closest_after, p.return_to_m, 0.0)]


def _fp_conditions(run: _Run, record: TraceEmit) -> list[dict[str, Any]]:
    """D6: las condiciones que pasó el saque."""
    p = run.p
    court = NET_Y + p.court_margin_m
    if record.attempt is None:  # D5.4
        v = record.values
        out = [_cond("franja", v["band"], p.server_min_net_m, court)]
        if v["without_players"] is not None:
            out.append(_cond("sin_jugadores", v["without_players"], 0.5, 1.0))
        since = 2 * p.ball_no_hit_s if v["since_hit"] is None else v["since_hit"]
        out.append(_cond("hueco_golpe", since, p.ball_no_hit_s, 2 * p.ball_no_hit_s))
        lo, hi = p.bounce_before_s
        mid = (lo + hi) / 2
        out += _most_comfortable([[_cond("bote_dist", dist, p.bounce_max_dist_m, 0.0),
                                   _cond("bote_tiempo", dt, hi if dt >= mid else lo, mid)]
                                  for dt, dist in v["bounces"]])
        return out
    att = run.trace.attempts[record.attempt]
    v = att.values
    seen = [] if v.get("seen") is None else [_cond("seen_min", v["seen"], p.seen_min, 1.0)]
    if att.rule == 2:
        frames = v["a"] + np.flatnonzero(run.tracks.half[v["a"] : v["b"]] == v["half"])
        out = _most_comfortable([_distances(run, k, v["half"]) for k in frames])
        return [*out, _cond("hit_form_frac", v["form_frac"], p.hit_form_frac, 1.0), *seen,
                *_calm_cond(p, v["calm_speed"]), _cond("hit_dist", v["hit_dist"], p.hit_max_dist_m, 0.0),
                _cond("franja", v["band"], p.server_min_net_m, court)]
    r = run.trace.runs[att.index]
    out = [*_arming_conditions(run, r), *seen, *_break_conditions(run, r)]
    if att.rule == 1:
        out += [_cond("hit_dist", v["hit_dist"], p.hit_max_dist_m, 0.0),
                _cond("hit_dt", abs(att.t - v["t_p"]), p.hit_window_s, 0.0)]
    return out


def _rule(run: _Run, record: TraceEmit) -> int:
    return 4 if record.attempt is None else run.trace.attempts[record.attempt].rule


def _context(s: float, marks: list[PointMark]) -> int:
    """El primero que se cumpla: cerca de un inicio, dentro de un punto, en una pausa o fuera de lo marcado."""
    if any(abs(s - m.inicio) <= CONTEXT_S + _EPS for m in marks):
        return 1
    if any(m.inicio - _EPS <= s <= m.fin + _EPS for m in marks):
        return 2
    if marks and min(m.inicio for m in marks) < s < max(m.fin for m in marks):
        return 3
    return 4


def _classify_fp(run: _Run, j: int) -> dict[str, Any]:
    point = next(p for p, scored in enumerate(run.scored) if scored == j)
    idx = [i for i, s in enumerate(run.serves) if s.point == point]
    # representa a la emisión el saque más cercano al inicio de una marca; a igual distancia, el primero
    idx.sort(key=lambda i: min((abs(run.serves[i].t - m.inicio) for m in run.marks), default=0.0))
    serve, record = run.serves[idx[0]], run.kept[idx[0]]
    context = _context(serve.t, run.marks)
    conditions = _fp_conditions(run, record)
    tightest = min(conditions, key=lambda c: (c["slack"], CONDITIONS.index(c["condition"])))
    attrs: dict[str, Any] = {"dos_saques": len(idx) > 1}
    if context == 1:
        near = min(range(len(run.marks)), key=lambda n: abs(serve.t - run.marks[n].inicio))
        attrs["marca_cercana"] = ("otro_tramo" if near not in run.counted
                                  else "tp" if near in run.match else "fn")
    if record.attempt is not None:
        att = run.trace.attempts[record.attempt]
        attrs["golpes_lejanos"] = int(att.values.get("far_hits") or 0)
        if att.rule != 2 and _rules_on(run.p):
            attrs["armado"] = _armed_mode(run, run.trace.runs[att.index])
    if len(idx) > 1:
        attrs["otro_regla"] = _rule(run, run.kept[idx[1]])
        attrs["otro_papel"] = ROLES[run.serves[idx[1]].kind]
    return {"t": serve.t, "rule": _rule(run, record), "role": ROLES[serve.kind], "context": context, **tightest,
            "attrs": attrs}


# ------------------------------------------------------------------------------------------------- clasificación
def classify(data: sr.Inputs, params: ServeParams, marks: list[PointMark], ball: bool, cut_s: float, tol_s: float,
             fp_margin_s: float, tramo: str, tracks: PlayerTracks | None = None) -> dict[str, list[dict[str, Any]]]:
    """Causa de cada FN y disparo de cada FP de una fila, con los FN y FP de `score_points`.

    `ball` = fila con pelota; `tracks` evita repetir `player_tracks` si ya se tienen los de `data` y `params`."""
    if tracks is None:
        tracks = player_tracks(data.t, data.feet, params)
    events = sorted(data.events or [], key=lambda e: e.t) if ball else []
    trace = ServeTrace()
    result = serves_from_tracks(data.t, tracks, data.events if ball else None, data.ball_seen if ball else None,
                                params, data.frame_idx, trace)
    emissions = sr.emissions_of(result)
    used_marks, scored, match, counted, false_pos = sr._split(marks, emissions, cut_s, tol_s, fp_margin_s, tramo)
    position = {id(e): j for j, e in enumerate(scored)}
    run = _Run(
        t=data.t, p=params, tracks=tracks, trace=trace,
        armed=_armed(data.t, tracks, params) if trace.armed is None else trace.armed,
        marks=used_marks, match=match, counted=counted, serves=result.serves,
        kept=[e for e in trace.emitted if e.role is not None], scored=[position.get(id(e)) for e in emissions],
        tol_s=tol_s, events=events)
    fp = [_classify_fp(run, j) for j in false_pos]
    fp_times = [c["t"] for c in fp]
    fn = []
    for i in counted:
        if i in match:
            continue
        mark = used_marks[i]
        case = _classify_fn(run, mark, ball)
        case["attrs"]["fp_a_5s"] = any(abs(x - mark.inicio) <= FP_NEAR_S + _EPS for x in fp_times)
        fn.append({"mark": mark.n, "inicio": mark.inicio, **case})
    return {"fn": fn, "fp": fp}


# ------------------------------------------------------------------------------------------------------ agregados
def _quartiles(values: Sequence[float]) -> dict[str, float]:
    q1, q2, q3 = np.percentile(values, (25, 50, 75))
    return {"q1": float(q1), "median": float(q2), "q3": float(q3)}


def _margins(cases: list[dict[str, Any]], key: str, names: Sequence[str]) -> dict[str, Any]:
    """Por umbral o condición: recuento y, con ≥ 3 casos, cuartiles del margen en unidades y en % del umbral."""
    out = {}
    for name in names:
        group = [c for c in cases if c[key] == name]
        if not group:
            continue
        entry: dict[str, Any] = {"n": len(group)}
        if len(group) >= 3:
            pairs = [(c["value"], c["threshold"]) for c in group if c["value"] is not None]
            entry["sin_margen"] = len(group) - len(pairs)
            if pairs:
                gaps = [abs(abs(v) - u) for v, u in pairs]
                entry["units"] = _quartiles(gaps)
                entry["pct"] = _quartiles([100.0 * g / abs(u) for g, (_, u) in zip(gaps, pairs)])
        out[name] = entry
    return out


def _ratios(counts: Counter, keys: Sequence[Any], den: int) -> dict[str, Any]:
    return {str(k): sr._ratio(counts[k], den) for k in keys}


def summarize(cases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Agregados de una fila: ningún instante ni caso suelto. Comprueba que causas y regla × contexto suman."""
    fn, fp = cases["fn"], cases["fp"]
    causes = Counter(c["cause"] for c in fn)
    details = Counter(f"{c['cause']}/{c['detail']}" for c in fn if c["detail"] is not None)
    cross = Counter((c["rule"], c["context"]) for c in fp)
    if set(causes) - set(CAUSES) or sum(causes.values()) != len(fn) or \
            sum(cross[(r, c)] for r in RULES for c in CONTEXTS) != len(fp):
        raise sr.RealError("las causas o los contextos no suman los FN y los FP")
    attrs = Counter(f"{k}={v}" for c in fn for k, v in c["attrs"].items())
    fp_attrs = Counter(f"{k}={v}" for c in fp for k, v in c["attrs"].items() if not k.startswith("otro_"))
    others = Counter(f"r{c['attrs']['otro_regla']}_{c['attrs']['otro_papel']}" for c in fp if c["attrs"]["dos_saques"])
    params = sorted({c["param"] for c in fn if c["param"] is not None})
    detail_keys = [f"{c}/{d}" for c, ds in CAUSES.items() for d in ds]
    return {
        "fn": len(fn), "fp": len(fp),
        "fn_causes": _ratios(causes, tuple(CAUSES), len(fn)),
        "fn_details": {k: v for k, v in _ratios(details, detail_keys, len(fn)).items() if v["num"]},
        "fn_thresholds": _margins(fn, "param", params),
        "fn_sin_margen": sum(c["value"] is None for c in fn),
        "fn_attrs": dict(sorted(attrs.items())),
        "fp_rule_context": {str(r): {str(c): sr._ratio(cross[(r, c)], len(fp)) for c in CONTEXTS} for r in RULES},
        "fp_rule": _ratios(Counter(c["rule"] for c in fp), RULES, len(fp)),
        "fp_context": _ratios(Counter(c["context"] for c in fp), CONTEXTS, len(fp)),
        "fp_role": _ratios(Counter(c["role"] for c in fp), tuple(ROLES.values()), len(fp)),
        "fp_margins": _margins(fp, "condition", CONDITIONS),
        "fp_attrs": dict(sorted(fp_attrs.items())),
        "fp_two_serves": {"num": sum(others.values()), "other": dict(sorted(others.items()))},
        "unexplained": {"fn_otra": causes["otra"], "fp_context_3": sum(c["context"] == 3 for c in fp)},
    }


def stage_contrast(fn: list[dict[str, Any]], stages: dict[str, int]) -> dict[str, int]:
    """D7.4: las causas de la fila sólo jugadores, plegadas a las etapas de `loss_stages`, deben coincidir."""
    def stage(c: dict[str, Any]) -> str:
        cause, detail = c["cause"], c["detail"]
        if cause == "pies" or (cause, detail) in (("hueco", "posicion"), ("otra", "sin_fotogramas")):
            return "pies"
        if cause == "formacion" or detail == "empate_de_mitades":
            return "formacion"
        if cause in ("form_frac", "quietud") or (cause, detail) in (("hueco", "quietud"), ("otra", "inicio_del_video")):
            return "quietud"
        return "calma" if cause == "calma" else "ruptura_o_emparejado"

    got = dict.fromkeys(_T300_STAGES, 0) | Counter(stage(c) for c in fn)
    want = {k: stages[k] for k in ("pies", "formacion", "quietud", "calma")}
    want["ruptura_o_emparejado"] = stages["ruptura"] + stages["emparejado"]
    if got != want:
        raise sr.RealError(f"contraste con loss_stages: esperado {want}, obtenido {got}")
    return got


# --------------------------------------------------------------------------------------------------- ejecución real
def study(config_path: str | Path, root: str | Path, code_root: str | Path) -> dict[str, Any]:
    """D7: reproduce T-300, clasifica las tres filas y escribe en `<root>/runs/T-302/`. `root` tiene los datos y
    `code_root` el código (su commit, sin cambios sin commit). Devuelve el agregado."""
    cfg, root = sr.load_config(config_path), Path(root)
    git = git_info(code_root)
    if git["sha"] is None or git["dirty"]:
        raise sr.RealError("hay cambios sin commit (o no hay git) en el código")
    out_dir = root / "runs/T-302"
    if (out_dir / "summary.json").exists():
        raise sr.RealError("runs/T-302/summary.json ya existe: el estudio se ejecuta una sola vez")
    profile = cfg.get("profile")
    if not profile:
        raise sr.RealError("la configuración no tiene el perfil ajustado")
    hashes = {name: cfg["inputs"][name]["sha256"] for name in ("detections", "calib", "report")}
    for name in hashes:
        sr.check_input(cfg, root, name)
    for name, path, want in (("marks", cfg["inputs"]["marks"]["path"], profile["marks_sha256"]),
                             ("cache", cfg["cache"], profile["cache_sha256"])):
        if not (root / path).is_file() or sha256_file(root / path) != want:
            raise sr.RealError(f"SHA-256 de {name} distinto del fijado en el perfil (o falta {path})")
        hashes[name] = want
    reference = json.loads(Path(config_path).with_name("t300_measure.json").read_text(encoding="utf-8"))["rows"]
    marks, _ = sr._marks(cfg, root)
    data = sr.load_inputs(root / cfg["cache"])
    params = sr.profile_params(cfg)

    # reproducción antes de clasificar nada
    expected = {"i_medir": reference["i"], "ii_medir": reference["ii"], "ii_ajuste": profile["fit"]}
    scores = {row: sr._score(cfg, marks, sr.emissions_of(sr._detect(data, params, ball)), tramo)
              for row, (tramo, ball) in ROWS.items()}
    want = {row: {k: expected[row][k] for k in _REPRODUCED} for row in ROWS}
    got = {row: {k: scores[row][k] for k in _REPRODUCED} for row in ROWS}
    if got != want:
        raise sr.RealError(f"no se reproduce T-300: esperado {want}, obtenido {got}")

    tracks = player_tracks(data.t, data.feet, params)
    cases, rows = {}, {}
    for row, (tramo, ball) in ROWS.items():
        cases[row] = classify(data, params, marks, ball, cfg["cut_s"], cfg["tol_s"], cfg["fp_margin_s"], tramo, tracks)
        if (len(cases[row]["fn"]), len(cases[row]["fp"])) != (got[row]["fn"], got[row]["fp"]):
            raise sr.RealError(f"los casos clasificados de {row} no son los FN y FP puntuados")
        rows[row] = {"tramo": tramo, "label": f"{cfg['labels']['players']}" + (f"; {cfg['labels']['ball']}" if ball
                                                                               else ""),
                     **got[row], **summarize(cases[row])}
    stages = sr.loss_stages(data, params, marks, cfg["cut_s"], cfg["tol_s"])["counts"]
    contrast = stage_contrast(cases["ii_ajuste"]["fn"], stages)
    if hashes["marks"] == _T300_MARKS and contrast != _T300_STAGES:
        raise sr.RealError(f"etapas distintas de las del diario de T-300: {contrast}")

    doc = {"schema": SCHEMA, "commit": git["sha"], "sha256": hashes, "stage_contrast": contrast, "rows": rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (("cases.json", {"schema": SCHEMA, "commit": git["sha"], "rows": cases}),
                          ("summary.json", doc)):
        text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        (out_dir / name).write_text(text, encoding="utf-8")
    return doc
