"""Escenarios sintéticos de movimiento de los 4 jugadores para probar el tracker.

Convención de identidades (la misma que usa el tracker al inicializar):
P1/P2 = pareja T1 en la mitad cercana (P1 a la izquierda), P3/P4 = pareja T2 en la lejana.
"""

from __future__ import annotations

import numpy as np

from padel.sim import Camera, make_frames
from padel.types import PLAYER_IDS, FrameDetections

FPS = 30.0
HOME = {"P1": (3.0, 6.5), "P2": (7.0, 6.0), "P3": (3.0, 13.5), "P4": (7.0, 14.0)}


def times(duration: float) -> np.ndarray:
    return np.arange(round(duration * FPS)) / FPS


def wander(t: np.ndarray, seed: int, amp=(1.2, 1.8)) -> dict[str, np.ndarray]:
    """Movimiento suave alrededor de la posición base de cada jugador (suma de senos),
    con velocidades de hasta unos 4 m/s, siempre en su mitad."""
    rng = np.random.default_rng(seed)
    out = {}
    for pid in PLAYER_IDS:
        x0, y0 = HOME[pid]
        xy = np.zeros((len(t), 2))
        for axis, a in enumerate(amp):
            for _ in range(3):
                f = rng.uniform(0.15, 0.6)
                ph = rng.uniform(0, 2 * np.pi)
                xy[:, axis] += a / 3 * np.sin(2 * np.pi * f * t + ph)
        xy[:, 0] += x0
        xy[:, 1] += y0
        out[pid] = xy
    return out


def max_speed(xy: dict[str, np.ndarray]) -> float:
    return max(float(np.linalg.norm(np.diff(v, axis=0), axis=1).max() * FPS) for v in xy.values())


def segment(p0, p1, n: int) -> np.ndarray:
    s = (1 - np.cos(np.linspace(0, np.pi, n))) / 2  # acelera y frena
    return np.asarray(p0, float) + s[:, None] * (np.asarray(p1, float) - np.asarray(p0, float))


def detections(
    cam: Camera,
    t: np.ndarray,
    players_xy: dict[str, np.ndarray],
    ankles: bool = True,
    shuffle_seed: int | None = 0,
    tag_origin: bool = False,
    **kw,
) -> list[FrameDetections]:
    """Detecciones sintéticas con keypoints COCO-17 realistas del simulador (tobillos a
    `ANKLE_HEIGHT` del suelo) si `ankles=True`, o sólo bbox. El orden de las detecciones se
    baraja en cada fotograma.

    Con `tag_origin=True`, antes de barajar, `track_id` = índice de la clave en `players_xy` (por
    orden de inserción; sólo las visibles) y `len(players_xy) + e` para la persona `e` de
    `extra_people`: el origen real de cada detección, para medir identidades (`origin_report`).
    El tracker no lee `track_id`."""
    frames = make_frames(cam, t, players_xy=players_xy, keypoints=ankles, **kw)
    if tag_origin:
        n = len(players_xy or {})
        for k, fd in enumerate(frames):
            ids = [i for i, xy in enumerate((players_xy or {}).values()) if not np.isnan(xy[k]).any()]
            ids += [n + e for e in range(len(kw.get("extra_people") or []))]
            for det, i in zip(fd.players, ids, strict=True):
                det.track_id = i
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for fd in frames:
        if rng is not None:
            rng.shuffle(fd.players)
    return frames


def identity_report(track, truth: dict[str, np.ndarray], far_m: float = 0.5) -> dict:
    """Compara la salida del tracker con el ground truth fotograma a fotograma.

    La identidad real detrás de cada salida es la del jugador real más cercano.
    - `wrong`: fotogramas en los que una identidad está sobre otro jugador.
    - `switches`: veces que cambia el jugador real que hay detrás de una identidad.
    - `far`: fotogramas con la identidad correcta pero a más de `far_m` (ruido grande o
      asignación a algo que no es un jugador).
    - `mean_err` / `max_err`: error de posición con la identidad correcta.
    """
    wrong, switches, far, errs = 0, 0, 0, []
    for pid in PLAYER_IDS:
        pos = track.positions[pid]
        last = None
        for k in range(len(pos)):
            if np.isnan(pos[k]).any():
                continue
            d = {q: np.linalg.norm(pos[k] - truth[q][k]) for q in PLAYER_IDS if not np.isnan(truth[q][k]).any()}
            who = min(d, key=d.get)
            if who != pid:
                wrong += 1
            else:
                errs.append(d[pid])
                far += d[pid] > far_m
            if last is not None and who != last:
                switches += 1
            last = who
    return {
        "wrong": wrong,
        "switches": switches,
        "far": int(far),
        "mean_err": float(np.mean(errs)) if errs else float("nan"),
        "max_err": float(np.max(errs)) if errs else float("nan"),
        "tracked": len(errs),
    }


def add_ankle_noise(frames, sigma_px: float, seed: int = 0):
    """Ruido gaussiano en los dos tobillos (el mismo desplazamiento en ambos: el punto de apoyo
    recibe un error de `sigma_px` por eje, como en un detector real)."""
    rng = np.random.default_rng(seed)
    for fd in frames:
        for det in fd.players:
            if det.keypoints is None:  # público: sin keypoints
                continue
            du, dv = rng.normal(0, sigma_px, 2)
            for k in (15, 16):
                u, v, c = det.keypoints[k]
                det.keypoints[k] = (u + du, v + dv, c)
    return frames


def rally(seconds: float = 6.0, fps: float = FPS) -> dict[str, np.ndarray]:
    """Los 4 jugadores se mueven en su mitad (laterales, red/fondo) sin cruzarse (T-130)."""
    t = np.arange(int(seconds * fps)) / fps
    w = 2 * np.pi
    return {
        "A": np.c_[2.5 + 1.2 * np.sin(w * 0.30 * t), 4.0 + 2.0 * np.sin(w * 0.20 * t)],
        "B": np.c_[7.5 + 1.2 * np.sin(w * 0.25 * t + 1), 5.0 + 2.5 * np.sin(w * 0.15 * t)],
        "C": np.c_[2.5 + 1.0 * np.sin(w * 0.35 * t + 2), 15.5 + 2.0 * np.sin(w * 0.22 * t)],
        "D": np.c_[7.5 + 1.3 * np.sin(w * 0.28 * t + 3), 16.0 + 2.0 * np.sin(w * 0.18 * t + 1)],
    }


# ---------------------------------------------------------------------- descriptores simulados (T-009)
DESC_DIM = 16  # dimensión del descriptor de apariencia simulado
DESC_LATENT_SEED = 9  # semilla de los latentes: el latente i es fijo por índice de persona
DESC_SIGMA = 2.0  # ruido ("ruidoso"): ‖ruido‖ ≈ σ frente a latente de norma 1 → vecino más cercano ≈ 82 % entre 4
DESC_MISLEAD_P = 0.1  # fracción de detecciones "engañosas" con el latente de otra persona
DESC_MODES = ("ninguno", "ruidosos", "no_informativos", "no_informativos_ruido", "enganosos")
_DESC_NEUTRAL = 999  # índice del latente compartido por los controles no informativos


def desc_latent(i: int) -> np.ndarray:
    """Latente fijo de la persona `i`: N(0, I) normalizado a norma 1."""
    v = np.random.default_rng(np.random.SeedSequence((DESC_LATENT_SEED, i))).normal(size=DESC_DIM)
    return v / np.linalg.norm(v)


def add_descriptors(frames, mode: str, seed: int, n_people: int):
    """Pone `embedding` a cada detección según el origen real (`track_id`, ver `detections(tag_origin=True)`).

    - `ninguno`: no hace nada.
    - `ruidosos`: latente[origen] + DESC_SIGMA·N(0, I/D), `default_rng((seed, 0xA9))`.
    - `enganosos`: como `ruidosos`, pero con p = DESC_MISLEAD_P usa el latente de otra persona
      (uniforme entre las demás), `default_rng((seed, 0xBAD))`.
    - `no_informativos`: el mismo vector (latente 999) para todos, sin ruido.
    - `no_informativos_ruido`: latente 999 + ruido para todos.
    """
    if mode not in DESC_MODES:
        raise ValueError(f"modo de descriptor desconocido: {mode}")
    if mode == "ninguno":
        return frames
    rng = np.random.default_rng((seed, 0xBAD if mode == "enganosos" else 0xA9))
    for fd in frames:
        for det in fd.players:
            if det.track_id is None:
                raise ValueError("add_descriptors necesita detections(..., tag_origin=True)")
            noise = DESC_SIGMA * rng.normal(size=DESC_DIM) / np.sqrt(DESC_DIM)
            who = det.track_id
            if mode == "enganosos":
                swap, alt = rng.random() < DESC_MISLEAD_P, int(rng.integers(max(n_people - 1, 1)))
                if swap:
                    who = alt if alt < det.track_id else alt + 1
            if mode == "no_informativos":
                emb = desc_latent(_DESC_NEUTRAL)
            elif mode == "no_informativos_ruido":
                emb = desc_latent(_DESC_NEUTRAL) + noise
            else:
                emb = desc_latent(who) + noise
            det.embedding = emb.tolist()
    return frames


def origin_report(track, frames, truth: dict[str, np.ndarray], amb_m: float = 0.5) -> dict:
    """Identidad por ORIGEN de la detección (D1 de T-009), no por cercanía al jugador real.

    Casa el bbox que guarda el tracker en cada fotograma con la detección de `frames` y lee su
    `track_id` (hace falta `detections(tag_origin=True)`).
    - `strict`: fotogramas en los que una identidad tiene la detección de otra persona.
    - `origin`: como `strict`, pero sólo si las dos personas reales están a más de `amb_m` (o si
      la detección es de alguien que no es jugador): a menos se solapan en la imagen y un
      cambio de etiqueta ni se distingue ni cambia ninguna estadística.
    - `unassigned`: detecciones de jugador (índice < 4) que no ha tomado ningún track.
    - `ambiguous`: bboxes del tracker que casan con 0 o con ≥ 2 detecciones (debe ser 0).
    """
    keys = list(truth)
    strict = origin = unassigned = ambiguous = 0
    for k, fd in enumerate(frames):
        used = set()
        for i, pid in enumerate(PLAYER_IDS):
            bb = track.bboxes[pid][k]
            if np.isnan(bb).any():
                continue
            hits = [d for d in fd.players if np.allclose(d.bbox, bb, rtol=0, atol=1e-9)]
            if len(hits) != 1:
                ambiguous += 1
                continue
            used.add(id(hits[0]))
            j = hits[0].track_id
            if j is None or j == i:
                continue
            strict += 1
            if j >= 4:
                origin += 1
                continue
            a, b = truth[keys[i]][k], truth[keys[j]][k]
            if np.isnan(a).any() or np.isnan(b).any() or float(np.linalg.norm(a - b)) > amb_m:
                origin += 1
        unassigned += sum(1 for d in fd.players if d.track_id is not None and d.track_id < 4 and id(d) not in used)
    return {"strict": strict, "origin": origin, "unassigned": unassigned, "ambiguous": ambiguous}


MEET_EXIT_SEP_M = 1.5  # separación mínima entre compañeros al empezar y al acabar `meet_and_stop`


def meet_and_stop(seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(d) de T-009: en cada pareja, los dos compañeros llegan al mismo punto (separados 5–10 cm),
    se quedan quietos 1 s y salen en direcciones de semilla (`default_rng((seed, 0xD))`; no consume
    ningún otro generador). Devuelve (t, truth). Los dos están siempre en su mitad de pista."""
    rng = np.random.default_rng((seed, 0xD))
    n_hold, n_move, n_stop = 15, 30, 30
    t = times((2 * n_hold + 2 * n_move + n_stop) / FPS)
    truth: dict[str, np.ndarray] = {}
    for a, b, (y_lo, y_hi) in (("P1", "P2", (2.0, 8.0)), ("P3", "P4", (12.0, 18.0))):
        m = np.array([rng.uniform(3.0, 7.0), rng.uniform(y_lo + 1, y_hi - 1)])
        th0 = rng.uniform(0, 2 * np.pi)
        off = rng.uniform(0.05, 0.1) * np.array([np.cos(th0), np.sin(th0)])
        meet = {a: m, b: m + off}
        ends: dict[str, list[np.ndarray]] = {a: [], b: []}
        for _ in range(2):  # origen y destino a 2,0–3,0 m en dirección aleatoria, dentro de la mitad
            while True:  # separados ≥ MEET_EXIT_SEP_M: si no, el episodio no puede cerrarse (limitación declarada)
                pts = []
                for pid in (a, b):
                    th, r = rng.uniform(0, 2 * np.pi), rng.uniform(2.0, 3.0)
                    pts.append(np.clip(meet[pid] + r * np.array([np.cos(th), np.sin(th)]), [1.0, y_lo], [9.0, y_hi]))
                if float(np.linalg.norm(pts[0] - pts[1])) >= MEET_EXIT_SEP_M:
                    break
            ends[a].append(pts[0])
            ends[b].append(pts[1])
        if ends[a][0][0] > ends[b][0][0]:  # el tracker inicializa P1/P3 = el de más a la izquierda
            ends[a][0], ends[b][0] = ends[b][0], ends[a][0]
        for pid in (a, b):
            src, dst = ends[pid]
            truth[pid] = np.vstack([
                np.tile(src, (n_hold, 1)),
                segment(src, meet[pid], n_move),
                np.tile(meet[pid], (n_stop, 1)),
                segment(meet[pid], dst, n_move),
                np.tile(dst, (n_hold, 1)),
            ])
    return t, truth
