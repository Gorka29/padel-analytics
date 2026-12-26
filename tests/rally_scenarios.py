"""Partidos sintéticos de rallies (T-026) para medir la segmentación sin el detector de pelota.

Un partido = 10 rallies de `simulate_rally` (semillas `10m … 10m+9`) separados por pausas de 8–25 s sin golpes
y con la pelota ausente salvo detecciones falsas en el 1 % de los fotogramas de pausa. No toca `padel.sim`
(la verdad de cada semilla queda intacta). No escribe a disco. Lo reutilizan los tests de T-026, el script
`scripts/experiments/rally_segments_eval.py` y, como regresión, T-022.

- `build_match(m, fps, drop, noise_px)`: el flujo entero (`t`, presencia, posiciones de imagen, eventos de la
  verdad como `BallEvent`, verdad por rally).
- `degrade(match, rep)`: eventos como los de un detector real (golpes y botes quitados, desplazados ±2
  fotogramas, un golpe falso en una pausa) y la máscara de los eventos de la verdad que se conservaron.
- `evaluate(match, segments, kept)`: aciertos a ±0,5 s global, de inicio, de fin y del subgrupo que conserva su
  evidencia de fin (opción B1 del PO), por causa, y rallies partidos o fundidos.
- `evaluate_points(match, points, kept)`: `evaluate` sobre el fin de los `Point` de T-022 más fin del subgrupo sin
  evidencia, causa y ganador correctos, matriz causa × causa y reparto por regla.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace

import numpy as np

from padel import sim_serve_phase as phase
from padel.sim import Camera, Rally, simulate_rally
from padel.sim_serve_phase import ServeTruth
from padel.tracking.ball import BallEvent

N_RALLIES = 10
SIDES_SIM = [(0.0, "T1")]  # en `padel.sim` T1 ocupa siempre la mitad cercana (y < 10)
TOL_S = 0.5
P_FALSE_PAUSE = 0.01
P_DROP_HIT = 0.1
P_DROP_OTHER = 0.2
MAX_SHIFT = 2  # fotogramas


@dataclass
class RallyTruth:
    t0: float  # saque
    t_end: float  # evento `end`
    cause: str
    last_hit: int  # índice (en `Match.events`) del último golpe con t <= t_end
    end_ev: int | None  # índice del evento que fecha el fin (None en «fuera»)
    first_ev: int  # índice del saque
    last_ev: int  # último índice de eventos del rally (cola incluida)
    winner: str = ""  # pareja ganadora de la verdad ("T1" | "T2"), T-022


@dataclass
class Match:
    m: int
    fps: float
    cam: Camera
    t: np.ndarray
    seen: np.ndarray  # presencia de pelota por fotograma
    uv: np.ndarray  # (n, 2) posición en imagen de la detección (NaN si no hay)
    players_xy: dict[str, np.ndarray]  # (n, 2), NaN en pausas
    events: list[BallEvent]  # golpe / bote / pared de la verdad (cola incluida)
    truth: list[RallyTruth]
    pauses: list[tuple[int, int]]  # [f0, f1) de cada pausa
    # Sólo con la fase previa al saque (T-300, `preserve=True`):
    serves: list[ServeTruth] = field(default_factory=list)
    distractors: list[tuple[str, float, float]] = field(default_factory=list)  # (D1 | D2 | D3, t0, t1)
    transforms: list[tuple[bool, bool]] = field(default_factory=list)  # (flip_x, flip_y) por rally
    skipped: dict[str, int] = field(default_factory=dict)  # lo que no cupo en su pausa
    serve_events: list[int] = field(default_factory=list)  # índices en `events` de los golpes de saque


@functools.cache
def _rally(seed: int, fps: float, drop: float, noise_px: float) -> Rally:
    return simulate_rally(seed, fps, noise_px=noise_px, drop=drop, detections=True)


def _end_event(r: Rally, kinds: list[tuple[int, object]]) -> int | None:
    """Índice local del evento de la verdad que fecha el fin (None en «fuera»)."""
    if r.end_cause == "out":
        return None
    for i, e in kinds:
        if r.end_cause == "double_bounce" and e.kind == "bounce" and abs(e.t - r.t_end) < 1e-9:
            return i
        if r.end_cause == "direct_wall" and e.kind == "wall" and abs(e.t - r.t_end) < 1e-9:
            return i
        if r.end_cause == "net" and e.kind == "bounce" and e.t > r.t_end:
            return i
    raise AssertionError(f"semilla {r.seed}: sin evento de fin para {r.end_cause}")


def build_match(m: int, fps: float = 25.0, drop: float = 0.1, noise_px: float = 1.0,
                n_rallies: int = N_RALLIES, preserve: bool = False) -> Match:
    """Con `preserve=True` (T-300) las pausas llevan jugadores, saques fallados y distractores y cada rally se
    refleja según el calendario (`padel.sim_serve_phase`); con False no se consume ningún flujo nuevo."""
    rng = np.random.default_rng([26, m])
    rng_uv = np.random.default_rng([26, m, 7])  # posiciones de las detecciones falsas (aparte: no mueve `rng`)
    cam = Camera.default()
    seen_parts: list[np.ndarray] = []
    uv_parts: list[np.ndarray] = []
    pl_parts: list[dict[str, np.ndarray]] = []
    events: list[BallEvent] = []
    truth: list[RallyTruth] = []
    pauses: list[tuple[int, int]] = []
    f0 = 0

    def pause() -> None:
        nonlocal f0
        n = round(float(rng.uniform(8, 25)) * fps)
        s = rng.random(n) < P_FALSE_PAUSE
        uv = np.full((n, 2), np.nan)
        k = int(s.sum())
        uv[s] = np.column_stack([rng_uv.uniform(0, cam.width, k), rng_uv.uniform(0, cam.height, k)])
        seen_parts.append(s)
        uv_parts.append(uv)
        pl_parts.append({p: np.full((n, 2), np.nan) for p in ("P1", "P2", "P3", "P4")})
        pauses.append((f0, f0 + n))
        f0 += n

    pause()
    for j in range(n_rallies):
        r = _rally(10 * m + j, fps, drop, noise_px)
        n = len(r.t)
        seen_parts.append(np.array([f.ball is not None for f in r.frames], bool))
        uv_parts.append(np.array([[f.ball.u, f.ball.v] if f.ball is not None else [np.nan, np.nan]
                                  for f in r.frames], float))
        pl_parts.append(r.players_xy)
        base = f0 / fps
        i0 = len(events)
        local: list[tuple[int, object]] = []
        for e in r.events:
            if e.kind not in ("hit", "bounce", "wall"):
                continue
            t = base + e.t
            local.append((len(events), e))
            events.append(BallEvent(frame_idx=round(t * fps), t=t, kind=e.kind, uv=(float("nan"), float("nan")),
                                    court_xy=(float(e.xyz[0]), float(e.xyz[1])),
                                    player=e.player if e.kind == "hit" else None,
                                    wall=e.wall if e.kind == "wall" else None))
        last_hit = max(i for i, e in local if e.kind == "hit" and e.t <= r.t_end)
        truth.append(RallyTruth(t0=base + local[0][1].t, t_end=base + r.t_end, cause=r.end_cause,
                                last_hit=last_hit, end_ev=_end_event(r, local), first_ev=i0,
                                last_ev=len(events) - 1, winner=r.winner))
        f0 += n
        pause()
    t = np.arange(f0) / fps
    players = {p: np.concatenate([d[p] for d in pl_parts]) for p in ("P1", "P2", "P3", "P4")}
    match = Match(m=m, fps=fps, cam=cam, t=t, seen=np.concatenate(seen_parts), uv=np.concatenate(uv_parts),
                  players_xy=players, events=events, truth=truth, pauses=pauses)
    if preserve:
        rallies = [_rally(10 * m + j, fps, drop, noise_px) for j in range(n_rallies)]
        _add_serve_phase(match, rallies, drop, noise_px)
    return match


_NAMES = ("P1", "P2", "P3", "P4")


def _add_serve_phase(match: Match, rallies: list[Rally], drop: float, noise_px: float) -> None:
    """Refleja cada rally según el calendario y rellena las pausas (en el sitio)."""
    m, fps, cam = match.m, match.fps, match.cam
    slots = phase.calendar(len(rallies), np.random.default_rng([26, m, 299]))
    xy = np.stack([match.players_xy[p] for p in _NAMES], axis=1)
    events: list[BallEvent] = []
    truth: list[RallyTruth] = []
    end_xy: np.ndarray | None = None
    for k, (a, b) in enumerate(match.pauses):
        rng = np.random.default_rng([26, m, 300 + k])
        slot = slots[k] if k < len(rallies) else None
        if slot is not None:
            r, tr = rallies[k], match.truth[k]
            end = match.pauses[k + 1][0]
            first = match.events[tr.first_ev]
            flip_y = ("near" if first.court_xy[1] < 10.0 else "far") != slot.half
            flip_x = ("left" if first.court_xy[0] < 5.0 else "right") != slot.side
            match.transforms.append((flip_x, flip_y))
            if flip_x or flip_y:
                xy[b:end] = phase.reflect_xy(xy[b:end], flip_x, flip_y)
                _reproject(match, r, slice(b, end), flip_x, flip_y)
            p0, server = xy[b].copy(), _NAMES.index(first.player)
        else:
            p0 = server = None
        if end_xy is None:
            start = np.array([phase._random_in(rng, y) for y in p0[:, 1]])
        else:
            start = end_xy if p0 is None else phase.match_ends(end_xy, p0, slot.change)
        fault = slot is not None and rng.random() < phase.P_FAULT
        d1 = slot is not None and rng.random() < phase.P_D1
        d2 = slot is not None and rng.random() < phase.P_D2
        plan = phase.plan_pause(rng, fps, b - a, start, p0, server, fault, d1, d2)
        xy[a:b] = plan.players
        _pause_ball(match, rng, plan, a, drop, noise_px)
        base = a / fps
        for kind in plan.skipped:
            match.skipped[kind] = match.skipped.get(kind, 0) + 1
        match.distractors += [(kind, base + t0, base + t1) for kind, t0, t1 in plan.distractors]
        if slot is not None and slot.change:
            match.distractors.append(("D3", base, b / fps))
        fault_t = None if plan.fault_t is None else base + plan.fault_t
        for t_rel, kind, pxy in sorted(plan.events):
            t_abs = base + t_rel
            if kind == "hit":
                match.serve_events.append(len(events))
            events.append(BallEvent(frame_idx=round(t_abs * fps), t=t_abs, kind=kind, uv=(float("nan"),) * 2,
                                    court_xy=pxy, player=_NAMES[server] if kind == "hit" else None))
        if slot is None:
            break
        offset = len(events) - tr.first_ev
        for e in match.events[tr.first_ev : tr.last_ev + 1]:
            cxy = tuple(float(c) for c in phase.reflect_xy(e.court_xy, flip_x, flip_y))
            events.append(replace(e, court_xy=cxy, wall=phase.reflect_wall(e.wall, flip_x, flip_y)))
        truth.append(replace(tr, last_hit=tr.last_hit + offset, first_ev=tr.first_ev + offset,
                             end_ev=None if tr.end_ev is None else tr.end_ev + offset,
                             last_ev=tr.last_ev + offset))
        server_xy = events[truth[-1].first_ev].court_xy
        side = "left" if server_xy[0] < 5.0 else "right"
        if fault_t is not None:
            match.serves.append(phase.ServeTruth(fault_t, round(fault_t * fps), slot.half, side, "first_fault",
                                                 k, server_xy))
        match.serve_events.append(truth[-1].first_ev)
        match.serves.append(phase.ServeTruth(tr.t0, round(tr.t0 * fps), slot.half, side,
                                             "first" if fault_t is None else "second", k, server_xy))
        end_xy = xy[end - 1].copy()
    match.events, match.truth = events, truth
    match.players_xy = {p: xy[:, i].copy() for i, p in enumerate(_NAMES)}


def _reproject(match: Match, r: Rally, frames: slice, flip_x: bool, flip_y: bool) -> None:
    """Pelota de imagen del rally reflejado: nueva proyección más el mismo residuo de ruido de cada fotograma."""
    old, _ = phase.project_ball(match.cam, r.ball_xyz)
    new, visible = phase.project_ball(match.cam, phase.reflect_xy(r.ball_xyz, flip_x, flip_y))
    uv = new + (match.uv[frames] - old)
    seen = match.seen[frames] & visible
    seen &= (uv[:, 0] >= 0) & (uv[:, 0] < match.cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < match.cam.height)
    match.seen[frames] = seen
    match.uv[frames] = np.where(seen[:, None], uv, np.nan)


def _pause_ball(match: Match, rng: np.random.Generator, plan, a: int, drop: float, noise_px: float) -> None:
    """Pone en `seen`/`uv` la pelota de botes previos y saques fallados de una pausa."""
    if not plan.ball:
        return
    idx = np.array(sorted(plan.ball))
    uv, visible = phase.project_ball(match.cam, np.array([plan.ball[i] for i in idx]))
    uv = uv + rng.normal(0.0, noise_px, uv.shape)
    ok = visible & (rng.random(len(idx)) >= drop)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < match.cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < match.cam.height)
    match.seen[a + idx] = ok
    match.uv[a + idx] = np.where(ok[:, None], uv, np.nan)


def degrade(match: Match, rep: int, drop_serves: bool = False) -> tuple[list[BallEvent], np.ndarray]:
    """Eventos degradados como los de un detector real y máscara (por índice de `match.events`) de los
    conservados. Golpes (salvo el saque) quitados con p = 0,1; botes y paredes con p = 0,2; el resto
    desplazado ±2 fotogramas; un golpe falso por partido en una pausa."""
    rng = np.random.default_rng([26, match.m, 1000 + rep])
    n = len(match.events)
    # con la fase previa al saque (T-300) también los golpes fallados; `drop_serves=True` los quita como a otro golpe
    serves = set() if drop_serves else {tr.first_ev for tr in match.truth} | set(match.serve_events)
    p_drop = np.array([0.0 if i in serves else (P_DROP_HIT if e.kind == "hit" else P_DROP_OTHER)
                       for i, e in enumerate(match.events)])
    kept = rng.random(n) >= p_drop
    shifts = rng.integers(-MAX_SHIFT, MAX_SHIFT + 1, n)
    out: list[BallEvent] = []
    for i, e in enumerate(match.events):
        if kept[i]:
            s = int(shifts[i])
            out.append(BallEvent(frame_idx=e.frame_idx + s, t=e.t + s / match.fps, kind=e.kind, uv=e.uv,
                                 court_xy=e.court_xy, player=e.player, wall=e.wall))
    a, b = match.pauses[int(rng.integers(len(match.pauses)))]
    t_false = float(rng.uniform(a, b)) / match.fps
    out.append(BallEvent(frame_idx=round(t_false * match.fps), t=t_false, kind="hit", uv=(float("nan"),) * 2,
                         court_xy=(float(rng.uniform(0, 10)), float(rng.uniform(0, 20))), player="P1"))
    out.sort(key=lambda e: e.t)
    return out, kept


def evaluate(match: Match, segments, kept: np.ndarray | None = None) -> dict:
    """Aciertos a ±0,5 s (ver el docstring del módulo). Para cada rally verdadero, los segmentos cuyo
    `[start, closed_at]` solapa `[t0, t_end]`; acierto = exactamente uno, que no solapa otro rally verdadero."""
    tr = match.truth

    def overlaps(s, r) -> bool:
        return s.start <= r.t_end and s.closed_at >= r.t0

    res = {"n": len(tr), "ok": 0, "ok_start": 0, "ok_end": 0, "sub_n": 0, "sub_ok": 0, "out_n": 0, "out_ok": 0,
           "by_cause": {}, "n_segments": len(segments), "split": 0, "merged": 0}
    for s in segments:
        if sum(overlaps(s, r) for r in tr) >= 2:
            res["merged"] += 1
    for r in tr:
        segs = [s for s in segments if overlaps(s, r)]
        good = start_ok = end_ok = False
        if len(segs) >= 2:
            res["split"] += 1
        if len(segs) == 1:
            s = segs[0]
            alone = sum(overlaps(s, q) for q in tr) == 1
            start_ok = alone and abs(s.start - r.t0) <= TOL_S
            end_ok = alone and abs(s.end - r.t_end) <= TOL_S
            good = start_ok and end_ok
        res["ok"] += good
        res["ok_start"] += start_ok
        res["ok_end"] += end_ok
        in_sub = kept is None or (bool(kept[r.last_hit]) and (r.end_ev is None or bool(kept[r.end_ev])))
        res["sub_n" if in_sub else "out_n"] += 1
        res["sub_ok" if in_sub else "out_ok"] += good
        c = res["by_cause"].setdefault(r.cause, [0, 0])
        c[0] += 1
        c[1] += good
    return res


def evaluate_points(match: Match, points, kept: np.ndarray | None = None) -> dict:
    """`evaluate` sobre los `Point` de T-022 (mismo acierto, subgrupo y partido/fundido) y, además:
    `out_ok_end` (fin a ±0,5 s del subgrupo sin evidencia), ganador correcto / equivocado / desconocido
    (sólo con un único punto que solapa el rally), causa correcta, matriz causa verdadera → emitida y reparto por
    regla `[n, fin ok, ganador ok]`. Sin punto único que lo case, un rally no cuenta en ninguna de esas columnas."""
    res = evaluate(match, points, kept)
    res.update({"out_ok_end": 0, "winner_ok": 0, "winner_wrong": 0, "winner_unknown": 0, "cause_ok": 0,
                "matrix": {}, "by_rule": {}})
    tr = match.truth

    def overlaps(s, r) -> bool:
        return s.start <= r.t_end and s.closed_at >= r.t0

    for r in tr:
        ps = [p for p in points if overlaps(p, r)]
        if len(ps) != 1:
            continue
        p = ps[0]
        alone = sum(overlaps(p, q) for q in tr) == 1
        end_ok = alone and abs(p.end - r.t_end) <= TOL_S
        in_sub = kept is None or (bool(kept[r.last_hit]) and (r.end_ev is None or bool(kept[r.end_ev])))
        if not in_sub:
            res["out_ok_end"] += end_ok
        w_ok = p.winner == r.winner
        res["winner_ok"] += w_ok
        res["winner_wrong"] += p.winner not in ("unknown", r.winner)
        res["winner_unknown"] += p.winner == "unknown"
        res["cause_ok"] += p.cause == r.cause
        key = f"{r.cause}->{p.cause}"
        res["matrix"][key] = res["matrix"].get(key, 0) + 1
        row = res["by_rule"].setdefault(p.rule, [0, 0, 0])
        row[0] += 1
        row[1] += end_ok
        row[2] += w_ok
    return res


def truth_attribution(match: Match, r: RallyTruth) -> tuple[str, str]:
    """Verdad de un rally para T-267: (jugador del último golpe, "winner" si `double_bounce`, si no "error")."""
    return match.events[r.last_hit].player, "winner" if r.cause == "double_bounce" else "error"


def evaluate_attribution(match: Match, attributions) -> dict:
    """Cifras de T-267 sobre las `PointAttribution` de `attribute_points` (mismas entradas que `evaluate_points`).

    Acertado ⇔ un único punto solapa el rally verdadero (regla de `evaluate_points`) y su atribución es exactamente
    la verdad; «sin atribuir» y «sin punto único» no cuentan. Devuelve `ok`, `wrong` (atribuciones emitidas en un
    punto único de un rally y distintas de la verdad), `n_attributed`, `n_points`, `unattributed` (motivo → n),
    `no_unique` (rallies sin punto único) y `emitted_wrong` = atribuciones emitidas y no correctas, incluidas las de
    puntos sin rally único (`n_attributed − ok`)."""
    pts = [a.point for a in attributions]
    res = {"n_rallies": len(match.truth), "ok": 0, "wrong": 0, "no_unique": 0, "n_points": len(attributions),
           "n_attributed": sum(a.reason is None for a in attributions), "unattributed": {}}
    for a in attributions:
        if a.reason is not None:
            res["unattributed"][a.reason] = res["unattributed"].get(a.reason, 0) + 1
    for r in match.truth:
        idx = [i for i, p in enumerate(pts) if p.start <= r.t_end and p.closed_at >= r.t0]
        if len(idx) != 1:
            res["no_unique"] += 1
            continue
        a = attributions[idx[0]]
        if a.reason is not None:
            continue
        if (a.player, a.kind) == truth_attribution(match, r):
            res["ok"] += 1
        else:
            res["wrong"] += 1
    res["emitted_wrong"] = res["n_attributed"] - res["ok"]
    return res
