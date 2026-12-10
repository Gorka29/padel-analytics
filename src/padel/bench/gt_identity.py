"""Identidad derivada P1–P4 de la GT de PT100 (T-132).

La GT de PT100 no trae identidad de jugador (T-234, PO del sprint 18): las claves de `location_m` son los `id` de las
anotaciones de pose, únicos por anotación. Para medir IDF1/HOTA/IDsw hace falta enlazar fotograma a fotograma. El método
es DISTINTO de nuestro tracker a propósito (sesgo circular): trabaja en el espacio de la imagen, sin modelo de
movimiento ni metros.

- Coste entre una etiqueta (su última observación) y una pose candidata: `(1 − IoU) + (1 − OKS)` con OKS de COCO-17 sobre
  los puntos visibles en las dos (escala = raíz del área media de las cajas); con < 3 puntos comunes, `2·(1 − IoU)`.
- Asignación óptima entre las 4 etiquetas y las poses del fotograma (se enumeran todas: óptima y segunda mejor).
- Corte (se registra fotograma, etiquetas y causa; la identidad sigue con la asignación óptima): `iou` (algún par
  asignado con IoU < 0,3), `margen` (segunda − óptima < 0,1) y `hueco` (el fotograma anterior falta o tenía ≠ 4).
- T-240: `GTIdentity.breaks` = discontinuidades de la GT (`discontinuities`: salto > 1,5 m contra el último fotograma con
  jugadores) y un corte `salto` por cada una. Dentro de un tramo la identidad es la de arriba; entre tramos no hay
  identidad GT continua (las métricas por tramos reetiquetan `(tramo, id)`: `b02.by_segment`).
- Semilla: primer fotograma con 4 jugadores que separa 2 + 2 por la red con ≥ 0,5 m con TODOS los `b_y` dados; cercana
  = T1 (P1 de menor `x`), lejana = T2 (la regla de `PlayerTracker._try_init`). Pasada hacia delante y hacia atrás.
- `method="metric"`: mismo esquema con coste = distancia (m) de `location_m`; es un diagnóstico («acuerdo entre
  identidades derivadas»), no excluye nada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise, permutations
from typing import Any

import numpy as np

from padel.bench import tracking
from padel.bench.pt100 import FPS, Player, to_ours

N_LABELS = 4
IOU_CUT = 0.3
MARGIN_CUT = 0.1
AMBIGUOUS_M = 1.0
WINDOW_FRAMES = 15
DISCONTINUITY_M = 1.5
SEED_NET_MARGIN_M = 0.5
MIN_COMMON_KPS = 3
MAX_ENUM_PLAYERS = 7
NET_Y = 10.0
SIDE_MARGIN_M = 1.0
SIDE_MIN_S = 5.0
COCO_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10
CAUSES = ("iou", "margen", "hueco", "salto")  # `salto` (T-240): discontinuidad de la GT, al final: no reordena las demás
LABEL_NAMES = ("P1", "P2", "P3", "P4")


@dataclass
class Cut:
    frame: int
    labels: tuple[int, ...]
    cause: str


@dataclass
class GTIdentity:
    method: str
    seed: int
    labels: dict[int, dict[int, int]] = field(default_factory=dict)  # fotograma → {ann_id: etiqueta 0..3 | −1}
    cuts: list[Cut] = field(default_factory=list)
    breaks: list[int] = field(default_factory=list)  # T-240: primer fotograma de cada tramo continuo de la GT


class NoSeedError(ValueError):
    """Ningún fotograma con 4 jugadores que separe 2 + 2 por la red con margen."""


def _boxes(players: list[Player]) -> np.ndarray:
    return np.array([p.bbox for p in players], float).reshape(-1, 4)


def _area(b: np.ndarray) -> np.ndarray:
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return tracking.box_iou(a, b)


def image_cost(last: list[Player], cand: list[Player]) -> tuple[np.ndarray, np.ndarray]:
    """(coste (L, C), IoU (L, C)) entre las últimas observaciones y las poses candidatas."""
    ba, bb = _boxes(last), _boxes(cand)
    iou = _iou_matrix(ba, bb)
    ka = np.array([p.kps for p in last], float)  # (L, 17, 3)
    kc = np.array([p.kps for p in cand], float)
    vis = (ka[:, None, :, 2] > 0) & (kc[None, :, :, 2] > 0)  # (L, C, 17)
    s2 = np.maximum(0.5 * (_area(ba)[:, None] + _area(bb)[None, :]), 1e-9)
    d2 = ((ka[:, None, :, :2] - kc[None, :, :, :2]) ** 2).sum(-1)
    e = np.exp(-d2 / (2.0 * s2[:, :, None] * (2.0 * COCO_SIGMAS) ** 2))
    n = vis.sum(-1)
    oks = np.where(n >= MIN_COMMON_KPS, (e * vis).sum(-1) / np.maximum(n, 1), np.nan)
    cost = np.where(np.isnan(oks), 2.0 * (1.0 - iou), (1.0 - iou) + (1.0 - oks))
    return cost, iou


def metric_cost(last: list[Player], cand: list[Player]) -> tuple[np.ndarray, np.ndarray]:
    la = np.array([p.loc for p in last], float)
    lc = np.array([p.loc for p in cand], float)
    return np.linalg.norm(la[:, None, :] - lc[None, :, :], axis=-1), np.ones((len(la), len(lc)))


_PERMS: dict[tuple[int, int], np.ndarray] = {}


def _perms(n: int, k: int) -> np.ndarray:
    key = (n, k)
    if key not in _PERMS:
        _PERMS[key] = np.array(list(permutations(range(n), k)), dtype=int).reshape(-1, k)
    return _PERMS[key]


def assign(cost: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Asignación óptima de las L=4 etiquetas a las C poses (cada una a lo sumo una) y la segunda mejor.

    Devuelve (pose de cada etiqueta, −1 si no tiene; coste óptimo; coste de la segunda mejor, inf si no la hay).
    Con C ≥ 4 se asignan las 4 etiquetas; con C < 4 se asignan todas las poses.
    """
    L, C = cost.shape
    if C > MAX_ENUM_PLAYERS:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        out = np.full(L, -1)
        out[r] = c
        return out, float(cost[r, c].sum()), float("inf")
    if C >= L:
        P = _perms(C, L)  # (m, L): pose de cada etiqueta
        tot = cost[np.arange(L)[None, :], P].sum(1)
    else:
        Q = _perms(L, C)  # (m, C): etiqueta de cada pose
        tot = cost[Q, np.arange(C)[None, :]].sum(1)
    order = np.argsort(tot, kind="stable")
    best = int(order[0])
    second = float(tot[order[1]]) if len(order) > 1 else float("inf")
    out = np.full(L, -1)
    if C >= L:
        out[:] = P[best]
    else:
        out[Q[best]] = np.arange(C)
    return out, float(tot[best]), second


def seed_frame(clip, b_ys: tuple[float, ...] = (20.0,)) -> tuple[int, list[int]]:
    """Primer fotograma con 4 jugadores y 2 + 2 a cada lado de la red (≥ 0,5 m) con todos los `b_y`.

    Devuelve (fotograma, índice de jugador → etiqueta 0..3 con `b_y = b_ys[0]`)."""
    for f in range(clip.lo, clip.hi + 1):
        pl = clip.frames.get(f, [])
        if len(pl) != N_LABELS:
            continue
        ok = True
        for b_y in b_ys:
            y = to_ours(np.array([p.loc for p in pl]), b_y)[:, 1]
            if int((y < NET_Y - SEED_NET_MARGIN_M).sum()) != 2 or int((y > NET_Y + SEED_NET_MARGIN_M).sum()) != 2:
                ok = False
                break
        if not ok:
            continue
        xy = to_ours(np.array([p.loc for p in pl]), b_ys[0])
        near = sorted((i for i in range(N_LABELS) if xy[i, 1] < NET_Y), key=lambda i: xy[i, 0])
        far = sorted((i for i in range(N_LABELS) if xy[i, 1] >= NET_Y), key=lambda i: xy[i, 0])
        lab = [0] * N_LABELS
        for k, i in enumerate(near + far):
            lab[i] = k
        return f, lab
    raise NoSeedError("ningún fotograma con 4 jugadores que separe 2 + 2 por la red con margen")


def link(clip, method: str = "image", b_ys: tuple[float, ...] = (20.0,)) -> GTIdentity:
    """Identidad derivada de todos los fotogramas de `[clip.lo, clip.hi]` (ver el docstring del módulo)."""
    if method not in ("image", "metric"):
        raise ValueError(f"método de enlace desconocido: {method!r}")
    cost_fn = image_cost if method == "image" else metric_cost
    f0, lab = seed_frame(clip, b_ys)
    ident = GTIdentity(method, f0)
    seed_pl = clip.frames[f0]
    ident.labels[f0] = {p.ann_id: lab[i] for i, p in enumerate(seed_pl)}
    start: list[Player | None] = [None] * N_LABELS
    for i, p in enumerate(seed_pl):
        start[lab[i]] = p
    for step, stop in ((1, clip.hi + 1), (-1, clip.lo - 1)):
        last = list(start)
        for t in range(f0 + step, stop, step):
            pl = clip.frames.get(t, [])
            if not pl:
                continue
            prev_n = len(clip.frames.get(t - step, []))
            cost, iou = cost_fn(last, pl)  # type: ignore[arg-type]
            asg, best, second = assign(cost)
            lbl = {pl[j].ann_id: -1 for j in range(len(pl))}
            used: list[int] = []
            for k, j in enumerate(asg):
                if j >= 0:
                    lbl[pl[j].ann_id] = k
                    used.append(k)
            if method == "image" and any(iou[k, j] < IOU_CUT for k, j in enumerate(asg) if j >= 0):
                ident.cuts.append(Cut(t, tuple(used), "iou"))
            if second - best < MARGIN_CUT:
                ident.cuts.append(Cut(t, tuple(used), "margen"))
            if prev_n != N_LABELS:
                ident.cuts.append(Cut(t, tuple(used), "hueco"))
            for k, j in enumerate(asg):
                if j >= 0:
                    last[k] = pl[j]
            ident.labels[t] = lbl
    ident.breaks = discontinuities(clip)
    for b in ident.breaks:  # la identidad dentro de cada tramo es la de arriba; tras un salto no hay identidad continua
        ident.cuts.append(Cut(b, tuple(sorted(v for v in ident.labels.get(b, {}).values() if v >= 0)), "salto"))
    ident.cuts.sort(key=lambda c: (c.frame, CAUSES.index(c.cause)))
    return ident


# ------------------------------------------------------------------------------------------ fotogramas especiales


def count_not4(clip) -> list[int]:
    """Fotogramas de `[lo, hi]` con ≠ 4 jugadores (los ausentes cuentan como 0)."""
    return [f for f in range(clip.lo, clip.hi + 1) if len(clip.frames.get(f, [])) != N_LABELS]


def ambiguous_frames(clip, threshold_m: float = AMBIGUOUS_M) -> list[int]:
    """Fotogramas con algún par de jugadores a < `threshold_m` en `location_m` (la conversión a nuestra
    convención es isométrica, así que la distancia no depende de `b_y`)."""
    out = []
    for f in range(clip.lo, clip.hi + 1):
        pl = clip.frames.get(f, [])
        if len(pl) < 2:
            continue
        loc = np.array([p.loc for p in pl], float)
        d = np.linalg.norm(loc[:, None, :] - loc[None, :, :], axis=-1)
        if float(d[np.triu_indices(len(pl), 1)].min()) < threshold_m:
            out.append(f)
    return out


def discontinuity_pairs(clip, threshold_m: float = DISCONTINUITY_M) -> list[tuple[int, int]]:
    """Pares `(b, a)`: `b` = primer fotograma de un tramo nuevo y `a` = último fotograma anterior CON jugadores.

    Entre `a` y `b` los jugadores se «teletransportan»: el emparejamiento óptimo por distancia (rectangular, sin
    etiquetas) tiene un par a más de `threshold_m`. A 30 fps 1,5 m son 45 m/s: no es movimiento, es un corte de cámara,
    una repetición o un error de etiquetado. T-240: los fotogramas vacíos no ocultan un salto (se compara con el último
    fotograma con jugadores, `b − a ≥ 1`); el umbral es fijo (no se escala con `b − a`: conservador, un hueco largo casi
    siempre parte)."""
    from scipy.optimize import linear_sum_assignment

    out: list[tuple[int, int]] = []
    prev: tuple[int, np.ndarray] | None = None
    for b in range(clip.lo, clip.hi + 1):
        c = clip.frames.get(b, [])
        if not c:
            continue
        B = np.array([p.loc for p in c], float)
        if prev is not None:
            a, A = prev
            d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
            r, k = linear_sum_assignment(d)
            if float(d[r, k].max()) > threshold_m:
                out.append((b, a))
        prev = (b, B)
    return out


def discontinuities(clip, threshold_m: float = DISCONTINUITY_M) -> list[int]:
    """Fotogramas `b` (primero de un tramo nuevo), ordenados; ver `discontinuity_pairs`."""
    return [b for b, _ in discontinuity_pairs(clip, threshold_m)]


def segment_of(frame_idx, breaks) -> np.ndarray:
    """Tramo de cada fotograma: nº de cortes `≤ frame_idx` (un corte `b` es el primer fotograma de su tramo)."""
    idx = np.asarray(frame_idx, dtype=np.int64)
    cut = np.asarray(sorted(set(breaks)), dtype=np.int64)
    return np.searchsorted(cut, idx, side="right") if cut.size else np.zeros(idx.shape, dtype=np.int64)


def segment_lengths(lo: int, hi: int, breaks) -> list[int]:
    """Longitud (en fotogramas de `[lo, hi]`) de cada tramo continuo."""
    edges = [lo, *sorted(b for b in set(breaks) if lo < b <= hi), hi + 1]
    return [b - a for a, b in pairwise(edges)]


def exclusion_mask(lo: int, hi: int, special, radius: int = WINDOW_FRAMES) -> np.ndarray:
    """Máscara (hi − lo + 1,) de los fotogramas a ≤ `radius` de algún fotograma de `special` (bordes incluidos)."""
    n = hi - lo + 1
    mark = np.zeros(n, dtype=np.int64)
    for f in special:
        if lo <= f <= hi:
            mark[f - lo] = 1
    c = np.concatenate([[0], np.cumsum(mark)])
    idx = np.arange(n)
    a = np.clip(idx - radius, 0, n)
    b = np.clip(idx + radius + 1, 0, n)
    return (c[b] - c[a]) > 0


def gt_points(clip, ident: GTIdentity, f: int, b_y: float) -> tuple[list[int], np.ndarray]:
    """(etiquetas, posiciones en nuestra convención) de los jugadores etiquetados del fotograma `f`."""
    lbl = ident.labels.get(f, {})
    sel = [(lbl[p.ann_id], p.loc) for p in clip.frames.get(f, []) if lbl.get(p.ann_id, -1) >= 0]
    if not sel:
        return [], np.zeros((0, 2))
    return [s[0] for s in sel], to_ours(np.array([s[1] for s in sel]), b_y)


def side_changes(clip, ident: GTIdentity, b_y: float, min_s: float = SIDE_MIN_S) -> list[dict[str, Any]]:
    """Cambios de lado con la regla del tracker (`PlayerTracker._check_side_change`): los dos de una pareja en la
    otra mitad, `|media_y − 10| ≥ 1`, durante ≥ `min_s`. Desde la semilla; T1 empieza cerca y T2 lejos."""
    pos: dict[int, float] = {}
    side = {"T1": "near", "T2": "far"}
    pending: dict[str, tuple[str, int]] = {}
    out = []
    for f in range(ident.seed, clip.hi + 1):
        labels, xy = gt_points(clip, ident, f, b_y)
        for k, p in zip(labels, xy, strict=True):
            pos[k] = float(p[1])
        if len(pos) < N_LABELS:
            continue
        for team, (a, b) in (("T1", (0, 1)), ("T2", (2, 3))):
            ya, yb = pos[a], pos[b]
            mean_y = (ya + yb) / 2
            sides = {"near" if y < NET_Y else "far" for y in (ya, yb)}
            if len(sides) != 1 or abs(mean_y - NET_Y) < SIDE_MARGIN_M:
                pending.pop(team, None)
                continue
            s = sides.pop()
            if s == side[team]:
                pending.pop(team, None)
                continue
            if team not in pending:
                pending[team] = (s, f)
            ps, f_start = pending[team]
            if (f - f_start) / FPS >= min_s:
                side[team] = ps
                out.append({"frame": f_start, "team": team, "new_side": ps})
                del pending[team]
    return out


def agreement(clip, a: GTIdentity, b: GTIdentity, b_y: float = 20.0) -> float:
    """IDF1 de una identidad derivada frente a la otra (misma posición ⇒ similitud 1 entre el mismo jugador)."""
    seq = []
    for f in range(clip.lo, clip.hi + 1):
        la, xa = gt_points(clip, a, f, b_y)
        lb, xb = gt_points(clip, b, f, b_y)
        seq.append((la, xa, lb, xb))
    return float(tracking.identity(tracking.from_points(seq))["IDF1"])


def report(clip, ident: GTIdentity, other: GTIdentity | None = None, b_y: float = 20.0) -> dict[str, Any]:
    """Informe por clip de (b): ≠ 4, ambiguos, cortes por causa y fuera de las ventanas, semilla y acuerdo."""
    not4 = count_not4(clip)
    amb = ambiguous_frames(clip)
    excluded = exclusion_mask(clip.lo, clip.hi, set(not4) | set(amb))
    pairs = discontinuity_pairs(clip)
    brk = [b for b, _ in pairs]
    consecutive = sum(1 for b, a in pairs if b - a == 1)
    lens = segment_lengths(clip.lo, clip.hi, brk)
    by_cause = {c: 0 for c in CAUSES}
    outside = {c: 0 for c in CAUSES}
    for c in ident.cuts:
        by_cause[c.cause] += 1
        if not excluded[c.frame - clip.lo]:
            outside[c.cause] += 1
    hist: dict[str, int] = {}
    for f in range(clip.lo, clip.hi + 1):
        k = str(len(clip.frames.get(f, [])))
        hist[k] = hist.get(k, 0) + 1
    unlabeled = sum(1 for lb in ident.labels.values() for v in lb.values() if v < 0)
    return {
        "method": ident.method, "seed_frame": ident.seed, "frames": clip.hi - clip.lo + 1,
        "players_per_frame_hist": dict(sorted(hist.items())),
        "frames_not_4_players": len(not4), "frames_ambiguous_lt_1m": len(amb),
        "ambiguous_threshold_m": AMBIGUOUS_M, "window_frames": WINDOW_FRAMES,
        "frames_excluded_by_windows": int(excluded.sum()),
        "gt_discontinuities": len(brk), "discontinuity_threshold_m": DISCONTINUITY_M,
        "gt_discontinuities_consecutive": consecutive, "gt_discontinuities_across_gaps": len(brk) - consecutive,
        "gt_segments": {"n": len(lens), "min_len": min(lens), "median_len": float(np.median(lens)),
                        "lt_30f": sum(1 for n in lens if n < 30)},
        "discontinuities_first": brk[:10],
        "cuts_outside_windows_at_discontinuity": sum(
            1 for c in ident.cuts if c.cause != "salto" and c.frame in set(brk) and not excluded[c.frame - clip.lo]),
        "cuts_by_cause": by_cause, "cuts_total": len(ident.cuts),
        "cuts_outside_windows_by_cause": outside, "cuts_outside_windows": sum(outside.values()),
        "unlabeled_players": unlabeled,
        "agreement_idf1_vs_metric_link": None if other is None else agreement(clip, ident, other, b_y),
    }
