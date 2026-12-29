"""Quién es quién por la ropa, como paso POSTERIOR al tracker (T-307, ADR-043). Sólo numpy.

`review_clothing` no cambia ninguna asignación del tracker ni lee `TeamFix.sure`: recupera el descriptor de cada
identidad casando su caja con la detección, compara cada tramo limpio posterior con una referencia del principio y,
cuando la ropa lo asegura, intercambia identidades desde el último cierre de hueco. «No se sabe» es una respuesta: la
pareja y cada par de compañeros se deciden por separado.

El descriptor es cualquier vector (el de color de `padel.detection.clothing` o uno simulado): sólo se usan productos
escalares entre medias de bloques.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise, permutations

import numpy as np

from padel.tracking.players import PlayerTrack, _side_change_step
from padel.types import PLAYER_IDS, TEAMS, FrameDetections

GAP_S = 0.3  # s sin verse a partir de los que hay «hueco»
NEAR_M = 1.0  # m: con dos identidades más cerca que esto el fotograma es dudoso
BLOCK_S = 0.5  # s por bloque de evidencia
BLOCK_MIN_OBS = 3  # observaciones para que un bloque cuente
MIN_BLOCKS = 3  # bloques por identidad para que un tramo sea evaluable
Z_MIN = 5.0  # errores típicos que tiene que valer el margen para asegurar
DELTA_MIN = 0.25  # margen mínimo absoluto para asegurar

CONSTANTS = {"gap_s": GAP_S, "near_m": NEAR_M, "block_s": BLOCK_S, "block_min_obs": BLOCK_MIN_OBS,
             "min_blocks": MIN_BLOCKS, "z_min": Z_MIN, "delta_min": DELTA_MIN}
DESCRIPTOR_SIZE = 6  # tamaño del descriptor de color que admite `padel analyze --clothing`

_PERMS = tuple(permutations(range(4)))  # s: la identidad i del tramo es la persona s[i] de la referencia
_TEAM_IDX = {t: tuple(PLAYER_IDS.index(p) for p in pids) for t, pids in TEAMS.items()}


@dataclass
class ClothingDecision:
    """Decisión de un episodio (huecos cerrados entre dos tramos evaluables, o una permutación sin hueco); puede haber
    varias por episodio. `names[i]` es el nombre final, desde `cut_frame`, de lo que la entrada llamaba `PLAYER_IDS[i]`. `pair`/`mates`: lo que la ropa asegura; lo
    no asegurado es «no se sabe». `reason`: `ok` (todo asegurado), `similar` (comparado sin asegurarlo todo) o
    `no_data` (sin tramo evaluable con el que comparar). Con `ref_after_gap`, «asegurado» significa «la misma persona
    que en la referencia», no el nombre del principio del vídeo."""

    start_frame: int
    cut_frame: int
    end_frame: int
    names: tuple[str, str, str, str]
    pair: bool
    mates: dict[str, bool]
    reason: str
    ref_after_gap: bool


def _descriptors(track: PlayerTrack, frames: list[FrameDetections]) -> list[np.ndarray]:
    """Por identidad, `(N, D)` con el descriptor de la detección de su caja (NaN sin él). Caja igual, exacta; dos
    detecciones con la misma caja = sin descriptor. La dimensión la fija el primero válido."""
    bbs = [track.bboxes[p].tolist() for p in PLAYER_IDS]
    found: list[tuple[int, int, np.ndarray]] = []
    dim = None
    for k, fd in enumerate(frames):
        boxes: dict[tuple, object] = {}
        for det in fd.players:
            key = tuple(float(v) for v in det.bbox)
            boxes[key] = None if key in boxes else det
        for i in range(4):
            det = boxes.get(tuple(bbs[i][k]))
            if det is None or det.embedding is None:
                continue
            emb = np.asarray(det.embedding, float)
            if emb.ndim != 1 or not emb.size or not np.isfinite(emb).all() or (dim is not None and emb.size != dim):
                continue
            dim = emb.size
            found.append((k, i, emb))
    out = [np.full((len(frames), dim or 0), np.nan) for _ in range(4)]
    for k, i, emb in found:
        out[i][k] = emb
    return out


def _doubtful(times: np.ndarray, positions: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """`(dudoso (N,), cierres)`: fotogramas en un hueco > `GAP_S` de alguna identidad o con dos a < `NEAR_M`, y los
    índices de reaparición tras un hueco. Antes de la primera observación es dudoso, pero no es un hueco."""
    n = len(times)
    bad = np.zeros(n, bool)
    closures: set[int] = set()
    for xy in positions:
        seen = np.flatnonzero(np.isfinite(xy[:, 0]))
        if not len(seen):
            bad[:] = True
            continue
        bad[:seen[0]] = True
        for a, b in pairwise(seen):
            if times[b] - times[a] > GAP_S + 1e-9:
                bad[a + 1:b] = True
                closures.add(int(b))
        if times[-1] - times[seen[-1]] > GAP_S + 1e-9:
            bad[seen[-1] + 1:] = True
    for i in range(4):
        for j in range(i + 1, 4):
            with np.errstate(invalid="ignore"):
                bad |= np.linalg.norm(positions[i] - positions[j], axis=1) < NEAR_M
    return bad, sorted(closures)


def _segments(bad: np.ndarray, closures: list[int]) -> list[tuple[int, int]]:
    """Intervalos `[a, b]` (inclusive) de fotogramas limpios. Cada cierre de hueco empieza uno: si faltan filas en un
    salto de tiempo, no hay fotogramas dudosos que lo separen."""
    edges = np.flatnonzero(np.diff(np.r_[False, ~bad, False].astype(int)))
    out = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        starts = [int(a), *(c for c in closures if a < c < b), int(b)]
        out += [(x, y - 1) for x, y in pairwise(starts)]
    return out


def _blocks(times: np.ndarray, desc: list[np.ndarray], a: int, b: int) -> list[np.ndarray] | None:
    """Por identidad, las medias de sus bloques de `BLOCK_S` en el tramo, o None si alguna no llega a `MIN_BLOCKS`."""
    if desc[0].shape[1] == 0:
        return None
    ids = np.floor((times[a:b + 1] - times[a]) / BLOCK_S + 1e-9).astype(int)
    out = []
    for d in desc:
        seg = d[a:b + 1]
        ok = np.isfinite(seg[:, 0])
        count = np.bincount(ids[ok])
        total = np.zeros((len(count), seg.shape[1]))
        np.add.at(total, ids[ok], seg[ok])
        keep = count >= BLOCK_MIN_OBS
        if keep.sum() < MIN_BLOCKS:
            return None
        out.append(total[keep] / count[keep, None])
    return out


def _secure(blocks_a: list[np.ndarray], mean_a: np.ndarray, blocks_r: list[np.ndarray], mean_r: np.ndarray,
            s1: tuple[int, ...], s2: tuple[int, ...]) -> bool:
    """¿`s1` gana a `s2` con seguridad? Δ = Σ A_i·(R_s1(i) − R_s2(i)), con su error típico por el método delta sobre
    los bloques de los dos lados."""
    diff = mean_r[list(s1)] - mean_r[list(s2)]
    delta = float(np.sum(mean_a * diff))
    inv1, inv2 = np.argsort(s1), np.argsort(s2)
    grad_r = mean_a[inv1] - mean_a[inv2]
    var = sum(float(np.var(blocks[i] @ g[i], ddof=1)) / len(blocks[i])
              for blocks, g in ((blocks_a, diff), (blocks_r, grad_r)) for i in range(4))
    return delta >= DELTA_MIN and delta >= Z_MIN * float(np.sqrt(var))


def _compare(blocks_a: list[np.ndarray], blocks_r: list[np.ndarray]) -> tuple[tuple[int, ...], bool, dict[str, bool]]:
    """`(mejor asignación, pareja asegurada, compañeros asegurados por pareja de la referencia)`."""
    mean_a = np.array([b.mean(axis=0) for b in blocks_a])
    mean_r = np.array([b.mean(axis=0) for b in blocks_r])
    score = mean_a @ mean_r.T

    def value(s):
        return float(sum(score[i, s[i]] for i in range(4)))

    best = max(_PERMS, key=value)

    def split(s):
        return frozenset(i for i in range(4) if s[i] in _TEAM_IDX["T1"])

    rivals: dict[frozenset, tuple[int, ...]] = {}
    for s in sorted(_PERMS, key=value, reverse=True):
        rivals.setdefault(split(s), s)
    del rivals[split(best)]
    pair = all(_secure(blocks_a, mean_a, blocks_r, mean_r, best, s) for s in rivals.values())
    mates = {}
    for team, (p, q) in _TEAM_IDX.items():
        other = tuple(q if v == p else p if v == q else v for v in best)
        mates[team] = pair and _secure(blocks_a, mean_a, blocks_r, mean_r, best, other)
    return best, pair, mates


def _assignment(best: tuple[int, ...], pair: bool, mates: dict[str, bool]) -> tuple[int, ...]:
    """Permutación a aplicar (`perm[i]` = nombre nuevo de i): sólo lo asegurado. Sin pareja, ninguna. Con pareja y sin
    compañeros, quien ya llevaba un nombre de esa pareja lo conserva; si cambia la pareja entera, P1 ↔ P3 y P2 ↔ P4
    (convención, no medida)."""
    perm = [0, 1, 2, 3]
    if not pair:
        return tuple(perm)
    for team, idx in _TEAM_IDX.items():
        members = [i for i in range(4) if best[i] in idx]
        if mates[team]:
            for i in members:
                perm[i] = best[i]
            continue
        free = [name for name in idx if name not in members]
        for i in members:
            if i in idx:
                perm[i] = i
        for i, name in zip((i for i in members if i not in idx), free, strict=True):
            perm[i] = name
    return tuple(perm)


def _contradicts(perm: tuple[int, ...], secured: set[str]) -> bool:
    """¿Aplicar `perm` hacia atrás cambiaría algo ya asegurado?"""
    if "pair" in secured and any((i < 2) != (perm[i] < 2) for i in range(4)):
        return True
    return any(team in secured and any(perm[i] != i for i in idx) for team, idx in _TEAM_IDX.items())


def _claims(d: ClothingDecision) -> set[str]:
    return {k for k, v in {"pair": d.pair, **d.mates}.items() if v}


def _apply(perm: tuple[int, ...], cut: int, arrays: list[list[np.ndarray]]) -> None:
    for per_identity in arrays:
        old = [a[cut:].copy() for a in per_identity]
        for i in range(4):
            per_identity[perm[i]][cut:] = old[i]


def _side_changes(track: PlayerTrack, positions: list[np.ndarray], min_s: float) -> list:
    """Cambios de lado repasados sobre la historia corregida, con la regla del tracker."""
    seen = np.all([np.isfinite(xy[:, 1]) for xy in positions], axis=0)
    if not seen.any():
        return list(track.side_changes)
    k0 = int(np.argmax(seen))  # el tracker se inicializa con los cuatro a la vista
    team_side, pending, changes = {"T1": "near", "T2": "far"}, {}, []
    y = {p: float(xy[k0, 1]) for p, xy in zip(PLAYER_IDS, positions, strict=True)}
    for k in range(k0 + 1, len(track.times)):
        for p, xy in zip(PLAYER_IDS, positions, strict=True):
            if np.isfinite(xy[k, 1]):
                y[p] = float(xy[k, 1])
        _side_change_step(float(track.times[k]), int(track.frames[k]), y, team_side, pending, changes, min_s)
    return changes


def review_clothing(track: PlayerTrack, frames: list[FrameDetections],
                    side_change_min_s: float) -> tuple[PlayerTrack, list[ClothingDecision]]:
    """Revisa por la ropa la salida de `track_players` sobre `frames` (los mismos fotogramas que vio el tracker, en
    el mismo orden). Devuelve `(salida corregida, decisiones)`; la entrada no se muta. `side_change_min_s` es el del
    tracker y sólo se usa si hay alguna permutación."""
    if len(frames) != len(track.times) or any(fd.frame != f for fd, f in zip(frames, track.frames, strict=True)):
        raise ValueError("los fotogramas no son los del track")
    positions = [track.positions[p].copy() for p in PLAYER_IDS]
    bboxes = [track.bboxes[p].copy() for p in PLAYER_IDS]
    desc = _descriptors(track, frames)
    times = np.asarray(track.times, float)
    number = [int(f) for f in track.frames]
    bad, closures = _doubtful(times, positions)

    decisions: list[ClothingDecision] = []
    names = list(range(4))  # nombre actual (índice) de lo que la entrada llamaba i, en la cola de la historia

    def new_entry(start: int, cut: int, end: int, after_gap: bool, reason: str = "similar") -> ClothingDecision:
        d = ClothingDecision(number[start], number[cut], number[end], tuple(PLAYER_IDS[v] for v in names), False,
                             {"T1": False, "T2": False}, reason, after_gap)
        decisions.append(d)
        return d

    evaluable = ((a, b, blocks) for a, b in _segments(bad, closures) if (blocks := _blocks(times, desc, a, b)) is not None)
    first = next(evaluable, None)
    if first is None:
        if closures:
            new_entry(closures[0], closures[-1], len(times) - 1, False, "no_data")
        return _output(track, positions, bboxes, False, side_change_min_s), decisions
    ref_start, ref_end, reference = first
    before = [c for c in closures if c <= ref_start]
    after_gap = bool(before)
    if before:  # la referencia es posterior a un hueco: nada con lo que compararlo
        new_entry(before[0], before[-1], ref_end, True, "no_data")

    permuted = False
    floor = before[-1] if before else None  # desde dónde se aplica: el último cierre de hueco o el último corte
    secured: set[str] = set()  # asegurado desde el último cierre de hueco; un corte a mitad no lo olvida
    current: ClothingDecision | None = None  # decisión que todavía puede alargarse
    episode = False  # ha habido hueco o permutación: lo que se asegure se anota
    pending = [c for c in closures if c > ref_end]
    for a, b, blocks in evaluable:  # perezoso: los bloques salen ya con los nombres corregidos
        new = [c for c in pending if c <= a]
        pending = pending[len(new):]
        if new:
            floor, secured, episode = new[-1], set(), True
            current = new_entry(new[0], floor, b, after_gap)
        best, pair, mates = _compare(blocks, reference)
        perm = _assignment(best, pair, mates)
        moved, cut = perm != (0, 1, 2, 3), a
        if moved:
            # la referencia cuenta como asegurada: nunca se reescribe
            if floor is not None and floor > ref_end and not _contradicts(perm, secured):
                cut = floor
            _apply(perm, cut, [positions, bboxes, desc])
            names = [perm[v] for v in names]
            floor, permuted, episode = cut, True, True
            blocks = _blocks(times, desc, a, b)
        flags = {"pair": pair, **mates}
        claims = {k for k, v in flags.items() if v}
        secured |= claims
        # una decisión no cubre un tramo que no confirma todo lo que ella asegura
        held = set() if current is None else _claims(current)
        confirms = current is not None and held <= claims and (not moved or cut < a)
        if current is None or (held and not (confirms and (claims == held or moved))):
            current = new_entry(a, cut, b, after_gap) if claims and episode else None
        if current is not None:
            current.cut_frame = number[cut] if moved else current.cut_frame
            current.end_frame = number[b]
            current.names = tuple(PLAYER_IDS[v] for v in names)
            current.pair = pair
            current.mates = dict(mates)
            current.reason = "ok" if all(flags.values()) else "similar"
        if all(flags.values()):
            reference = [np.vstack([r, block]) for r, block in zip(reference, blocks, strict=True)]
    if pending:
        new_entry(pending[0], pending[-1], len(times) - 1, after_gap, "no_data")
    return _output(track, positions, bboxes, permuted, side_change_min_s), decisions


def _output(track: PlayerTrack, positions, bboxes, permuted: bool, min_s: float) -> PlayerTrack:
    changes = _side_changes(track, positions, min_s) if permuted else list(track.side_changes)
    return PlayerTrack(times=track.times, frames=track.frames,
                       positions=dict(zip(PLAYER_IDS, positions, strict=True)), side_changes=changes,
                       bboxes=dict(zip(PLAYER_IDS, bboxes, strict=True)))
