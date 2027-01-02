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


def times(duration: float, fps: float = FPS) -> np.ndarray:
    return np.arange(round(duration * fps)) / fps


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
DESC_MODES = ("ninguno", "ruidosos", "no_informativos", "no_informativos_ruido", "enganosos", "contaminado")
_DESC_NEUTRAL = 999  # índice del latente compartido por los controles no informativos

# Modo `contaminado` (T-244): descriptor más realista que `ruidosos`.
DESC_CONTAM_R_M = 0.7  # radio de vecino (m) = PERSON_WIDTH: a menos, las cajas se solapan
DESC_CONTAM_W = 0.35  # peso de mezcla con el latente del vecino durante una racha
DESC_CONTAM_ON_S = 0.3  # duración media (s) de una racha de contaminación
DESC_CONTAM_OFF_S = 0.1  # duración media (s) del hueco entre rachas mientras siguen cerca (~75 % contaminado)
DESC_TEAM_RHO = 0.6  # fracción del latente común a la pareja (correlación declarada entre compañeros)
DESC_TEAM_LATENT = 2000  # índice base de los latentes comunes: T1 = desc_latent(2000), T2 = desc_latent(2001)


def desc_latent(i: int) -> np.ndarray:
    """Latente fijo de la persona `i`: N(0, I) normalizado a norma 1."""
    v = np.random.default_rng(np.random.SeedSequence((DESC_LATENT_SEED, i))).normal(size=DESC_DIM)
    return v / np.linalg.norm(v)


def desc_latents(n_people: int, rho: float = DESC_TEAM_RHO) -> np.ndarray:
    """Latentes `(n_people, D)` con componente común por pareja (T-244).

    Para `i < 4`: `sqrt(1-rho)·desc_latent(i) + sqrt(rho)·desc_latent(DESC_TEAM_LATENT + i // 2)`
    (0,1 = T1; 2,3 = T2). Sin renormalizar: con `rho == 0` es exactamente `desc_latent(i)`.
    Para `i >= 4` (público), `desc_latent(i)` sin componente."""
    out = np.empty((n_people, DESC_DIM))
    for i in range(n_people):
        if i < 4:
            out[i] = np.sqrt(1 - rho) * desc_latent(i) + np.sqrt(rho) * desc_latent(DESC_TEAM_LATENT + i // 2)
        else:
            out[i] = desc_latent(i)
    return out


def _neighbor(people_xy, k: int, i: int):
    """Vecino más cercano `(n, d)` de la persona `i` en el fotograma `k` (posición real, finita), o None."""
    if np.isnan(people_xy[i][k]).any():
        return None
    best = None
    for n, xy in enumerate(people_xy):
        if n == i or np.isnan(xy[k]).any():
            continue
        d = float(np.linalg.norm(xy[k] - people_xy[i][k]))
        if best is None or d < best[1]:
            best = (n, d)
    return best


def contamination_states(frames, people_xy, seed: int) -> list[set[tuple[int, int]]]:
    """Cadena de Markov de dos estados por par no ordenado `(i, j)`, `i < j` (T-244).

    Por fotograma, para cada par a < DESC_CONTAM_R_M (orden de pares, un `random()` por par y fotograma): apagado se
    enciende con `1-exp(-dt/OFF_S)`, encendido se apaga con `1-exp(-dt/ON_S)` (`dt` = diferencia de `fd.t`, en s).
    Un par que deja de estar cerca se apaga. Devuelve por fotograma el conjunto de pares encendidos.
    `default_rng((seed, 0xC0))`, independiente del generador de ruido."""
    rng = np.random.default_rng((seed, 0xC0))
    n = len(people_xy)
    ts = [fd.t for fd in frames]
    on: set[tuple[int, int]] = set()
    out = []
    for k in range(len(frames)):
        if k > 0:
            dt = ts[k] - ts[k - 1]
        elif len(ts) > 1:
            dt = ts[1] - ts[0]
        else:
            dt = 1.0 / FPS
        p_on = 1 - np.exp(-dt / DESC_CONTAM_OFF_S)
        p_off = 1 - np.exp(-dt / DESC_CONTAM_ON_S)
        new: set[tuple[int, int]] = set()
        for i in range(n):
            for j in range(i + 1, n):
                a, b = people_xy[i][k], people_xy[j][k]
                if np.isnan(a).any() or np.isnan(b).any() or float(np.linalg.norm(a - b)) >= DESC_CONTAM_R_M:
                    continue
                u = rng.random()
                if (i, j) in on:
                    if u >= p_off:
                        new.add((i, j))
                elif u < p_on:
                    new.add((i, j))
        on = new
        out.append(set(on))
    return out


def add_descriptors(frames, mode: str, seed: int, n_people: int, *, people_xy=None,
                    mix_w: float = DESC_CONTAM_W, rho: float = DESC_TEAM_RHO, latents=None):
    """Pone `embedding` a cada detección según el origen real (`track_id`, ver `detections(tag_origin=True)`).

    - `ninguno`: no hace nada.
    - `contaminado` (T-244): exige `people_xy` (una matriz `(T, 2)` con la posición REAL por índice de origen).
      `e = (1-a)·l_i + a·l_n + DESC_SIGMA·N(0, I/D)`, con `l = desc_latents(n_people, rho)` y `a = mix_w` mientras
      la cadena del par `{i, n}` (vecino a < DESC_CONTAM_R_M) está encendida (`contamination_states`), 0 si no.
      Con `mix_w=0` y `rho=0` es bit a bit `ruidosos`. Ruido: `default_rng((seed, 0xA9))`, como `ruidosos`.
    - `ruidosos`: latente[origen] + DESC_SIGMA·N(0, I/D), `default_rng((seed, 0xA9))`.
    - `enganosos`: como `ruidosos`, pero con p = DESC_MISLEAD_P usa el latente de otra persona
      (uniforme entre las demás), `default_rng((seed, 0xBAD))`.
    - `no_informativos`: el mismo vector (latente 999) para todos, sin ruido.
    - `no_informativos_ruido`: latente 999 + ruido para todos.

    T-243: `latents` (matriz `(n_people, D)`), sólo en `ruidosos`, sustituye a `desc_latent(i)` (p. ej. dos
    compañeros con la misma ropa). Con `None` nada cambia.
    """
    if mode not in DESC_MODES:
        raise ValueError(f"modo de descriptor desconocido: {mode}")
    if mode == "ninguno":
        return frames
    custom, latents, states = latents, None, None  # `latents` (parámetro) pasa a `custom`
    if mode == "contaminado":
        if people_xy is None or len(people_xy) != n_people or any(len(p) != len(frames) for p in people_xy):
            raise ValueError("contaminado exige people_xy con n_people entradas y la longitud de frames")
        latents = desc_latents(n_people, rho)
        states = contamination_states(frames, people_xy, seed)
    rng = np.random.default_rng((seed, 0xBAD if mode == "enganosos" else 0xA9))
    for k, fd in enumerate(frames):
        for det in fd.players:
            if det.track_id is None:
                raise ValueError("add_descriptors necesita detections(..., tag_origin=True)")
            noise = DESC_SIGMA * rng.normal(size=DESC_DIM) / np.sqrt(DESC_DIM)
            who = det.track_id
            if mode == "contaminado":
                nb = _neighbor(people_xy, k, who)
                emb = latents[who]
                if nb is not None and nb[1] < DESC_CONTAM_R_M and (min(who, nb[0]), max(who, nb[0])) in states[k]:
                    emb = (1 - mix_w) * latents[who] + mix_w * latents[nb[0]]
                det.embedding = (emb + noise).tolist()
                continue
            if mode == "enganosos":
                swap, alt = rng.random() < DESC_MISLEAD_P, int(rng.integers(max(n_people - 1, 1)))
                if swap:
                    who = alt if alt < det.track_id else alt + 1
            if mode == "no_informativos":
                emb = desc_latent(_DESC_NEUTRAL)
            elif mode == "no_informativos_ruido":
                emb = desc_latent(_DESC_NEUTRAL) + noise
            elif custom is not None and mode == "ruidosos":
                emb = np.asarray(custom[who], float) + noise
            else:
                emb = desc_latent(who) + noise
            det.embedding = emb.tolist()
    return frames


def descriptor_accuracy(frames, people_xy, n_people: int, rho: float = DESC_TEAM_RHO) -> dict:
    """Acierto del descriptor suelto (T-244, a2): cada detección con `embedding` se asigna al latente más
    cercano (euclídea) de `desc_latents(n_people, rho)` y se compara con su origen. «Cerca» = tiene vecino a
    < DESC_CONTAM_R_M (haya o no racha encendida); «resto» = las demás."""
    lat = desc_latents(n_people, rho)
    out = {"near_ok": 0, "near_n": 0, "rest_ok": 0, "rest_n": 0}
    for k, fd in enumerate(frames):
        for det in fd.players:
            if det.embedding is None:
                continue
            nb = _neighbor(people_xy, k, det.track_id)
            key = "near" if nb is not None and nb[1] < DESC_CONTAM_R_M else "rest"
            ok = int(np.argmin(np.linalg.norm(lat - np.asarray(det.embedding), axis=1))) == det.track_id
            out[key + "_n"] += 1
            out[key + "_ok"] += ok
    return out


def origin_report(track, frames, truth: dict[str, np.ndarray], amb_m: float = 0.5, ids=None) -> dict:
    """Identidad por ORIGEN de la detección (D1 de T-009), no por cercanía al jugador real.

    Casa el bbox que guarda el tracker en cada fotograma con la detección de `frames` y lee su
    `track_id` (hace falta `detections(tag_origin=True)`).
    - `strict`: fotogramas en los que una identidad tiene la detección de otra persona.
    - `origin`: como `strict`, pero sólo si las dos personas reales están a más de `amb_m` (o si
      la detección es de alguien que no es jugador): a menos se solapan en la imagen y un
      cambio de etiqueta ni se distingue ni cambia ninguna estadística.
    - `unassigned`: detecciones de jugador (índice < 4) que no ha tomado ningún track.
    - `ambiguous`: bboxes del tracker que casan con 0 o con ≥ 2 detecciones (debe ser 0).
    T-254: `ids` (subconjunto de `PLAYER_IDS`) limita `strict`/`origin`/`ambiguous` a esas filas; `None` = todas.
    """
    keys = list(truth)
    strict = origin = unassigned = ambiguous = 0
    for k, fd in enumerate(frames):
        used = set()
        for i, pid in enumerate(PLAYER_IDS):
            bb = track.bboxes[pid][k]
            if np.isnan(bb).any():
                continue
            counted = ids is None or pid in ids
            hits = [d for d in fd.players if np.allclose(d.bbox, bb, rtol=0, atol=1e-9)]
            if len(hits) != 1:
                ambiguous += counted
                continue
            used.add(id(hits[0]))
            j = hits[0].track_id
            if j is None or j == i or not counted:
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


def meet_and_stop(seed: int, fps: float = FPS) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(d) de T-009: en cada pareja, los dos compañeros llegan al mismo punto (separados 5–10 cm),
    se quedan quietos 1 s y salen en direcciones de semilla (`default_rng((seed, 0xD))`; no consume
    ningún otro generador). Devuelve (t, truth). Los dos están siempre en su mitad de pista.
    T-243: `fps` cambia sólo el muestreo (0,5 s quietos, 1 s de movimiento, 1 s de parada); a 30 fps son
    15/30/30 fotogramas, como siempre, y los sorteos no dependen de `fps`."""
    rng = np.random.default_rng((seed, 0xD))
    n_hold, n_move, n_stop = round(0.5 * fps), round(1.0 * fps), round(1.0 * fps)
    t = np.arange(2 * n_hold + 2 * n_move + n_stop) / fps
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


MEET_SEP_M = 1.0  # distancia a partir de la cual los compañeros cuentan como separados (`swap_amb_m` por defecto)
MEET_STOP_END = 75  # índice (a 30 fps) del último fotograma de la parada de `meet_and_stop`: 15 + 30 + 30


def partner_lost_near(seed: int, lost_s: float = 4.0, tail_s: float = 1.5):
    """(1) de T-243: `meet_and_stop(seed)` hasta el final de la parada; después P2 desaparece (sin detección)
    `lost_s` s y se aleja 2,5 m del punto de encuentro mientras P1 se queda a < 0,8 m de él (se mueve ≤ 0,5 m,
    sin velocidad media); P2 reaparece ya separado, y el escenario sigue `tail_s` s con los dos visibles. P3 y P4
    siguen el final de `meet_and_stop` y se quedan quietos. Devuelve `(t, truth, observed)`; `observed` = `truth`
    con P2 a NaN durante la ausencia. P1 es siempre el de la izquierda al inicio, como en `meet_and_stop`."""
    t0, base = meet_and_stop(seed)
    rng = np.random.default_rng((seed, 0xF1))
    n_lost, n_tail = round(lost_s * FPS), round(tail_s * FPS)
    k0 = MEET_STOP_END
    n = k0 + n_lost + n_tail
    t = np.arange(n) / FPS
    truth: dict[str, np.ndarray] = {}
    for pid in ("P3", "P4"):
        truth[pid] = np.vstack([base[pid][:len(t0)], np.tile(base[pid][-1], (n - len(t0), 1))])[:n]
    m1, m2 = base["P1"][k0 - 1], base["P2"][k0 - 1]
    th = rng.uniform(0, 2 * np.pi)
    wob = 0.5 * np.sin(np.linspace(0, 2 * np.pi, n - k0, endpoint=False) * 1.0)  # ida y vuelta de ≤ 0,5 m
    p1_dir = np.array([np.cos(th), np.sin(th)])
    away = np.array([np.cos(th + np.pi), np.sin(th + np.pi)])  # P2 se va al lado opuesto
    p2_end = np.clip(m2 + 2.5 * away, [0.5, 2.0], [9.5, 8.0])
    for _ in range(20):  # sin salirse de la mitad cercana: se invierte si no hay 2,5 m
        if float(np.linalg.norm(p2_end - m2)) >= 2.0:
            break
        away = -away
        p2_end = np.clip(m2 + 2.5 * away, [0.5, 2.0], [9.5, 8.0])
    truth["P1"] = np.vstack([base["P1"][:k0], m1 + 0.5 * np.abs(wob)[:, None] * p1_dir])
    p2_move = segment(m2, p2_end, round(2.0 * FPS))
    truth["P2"] = np.vstack([base["P2"][:k0], p2_move, np.tile(p2_end, (n - k0 - len(p2_move), 1))])
    truth = {p: truth[p] for p in ("P1", "P2", "P3", "P4")}
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P2"][k0 : k0 + n_lost] = np.nan
    return t, truth, observed


def partner_lost_near_t2_cross(seed: int, lost_s: float = 10.0, tail_s: float = 10.0, cross_at_s: float = 6.0,
                               mate_returns: bool = True):
    """T-254: `partner_lost_near(seed, lost_s, tail_s)` más un CRUCE de T2 (P3 y P4) mientras T1 tiene al compañero
    ausente. Desde `kc = k_last + round(cross_at_s · FPS)` (`k_last` = última detección de P2): acercamiento 1 s a su
    punto medio (P4 desfasado 5–10 cm, `default_rng((seed, 0xF254))`), parada 1 s juntos (< `swap_amb_m`: abre el
    episodio T2), salida 1 s cada uno al punto de reposo del otro y quietos hasta el final. Todo en `y ∈ [12, 18]`.
    `mate_returns=False`: P2 queda sin observar desde `k0` hasta el final (la verdad de P2 no cambia).
    Devuelve `(t, truth, observed, kc)`. `ValueError` si el cruce no cabe (≥ 0,5 s quieto al final) o `kc` cae
    dentro del `meet_and_stop` de P3/P4."""
    t, truth, observed = partner_lost_near(seed, lost_s, tail_s)
    n = len(t)
    k_last = MEET_STOP_END - 1
    kc = k_last + round(cross_at_s * FPS)
    n_seg = round(1.0 * FPS)
    if kc < len(meet_and_stop(seed)[0]) or kc + 3 * n_seg + round(0.5 * FPS) > n:
        raise ValueError("el cruce de T2 no cabe en el escenario")
    rng = np.random.default_rng((seed, 0xF254))
    a, b = truth["P3"][kc].copy(), truth["P4"][kc].copy()
    m = (a + b) / 2
    th = rng.uniform(0, 2 * np.pi)
    off = rng.uniform(0.05, 0.1) * np.array([np.cos(th), np.sin(th)])
    for pid, src, meet, dst in (("P3", a, m, b), ("P4", b, m + off, a)):
        truth[pid] = np.vstack([
            truth[pid][:kc],
            segment(src, meet, n_seg),
            np.tile(meet, (n_seg, 1)),
            segment(meet, dst, n_seg),
            np.tile(dst, (n - kc - 3 * n_seg, 1)),
        ])
    observed = {p: v.copy() for p, v in truth.items()}
    k0 = MEET_STOP_END
    observed["P2"][k0 : k0 + round(lost_s * FPS)] = np.nan
    if not mate_returns:
        observed["P2"][k0:] = np.nan
    return t, truth, observed, kc


def meet_twice(seed: int, hidden_s: float = 0.6, apart_s: float = 3.0):
    """(6) de T-243: `meet_and_stop(seed)` (primer encuentro de T1) y un SEGUNDO encuentro de P1 y P2. Justo cuando
    se separan del primero (distancia ≥ `MEET_SEP_M` = `swap_amb_m` por defecto) P2 queda oculto `hidden_s` s: la evidencia
    posterior (< `swap_min_obs_s`) no basta para decidir el intercambio que la geometría haya hecho en el
    primero. Siguen `apart_s` s separados y visibles, y el segundo encuentro: llegan a un punto (5–10 cm entre
    ellos, `default_rng((seed, 0xF6))`), se paran 1 s y salen a puntos separados ≥ `MEET_EXIT_SEP_M` con los dos
    visibles. P3 y P4 hacen su `meet_and_stop` y se quedan en su punto final. Devuelve `(t, truth, observed, k2)`;
    `k2` = fotograma en que empieza el acercamiento del segundo encuentro."""
    t0, base = meet_and_stop(seed)
    rng = np.random.default_rng((seed, 0xF6))
    d = np.linalg.norm(base["P1"] - base["P2"], axis=1)
    k_sep = next(k for k in range(MEET_STOP_END, len(t0)) if d[k] >= MEET_SEP_M)
    n_hidden = round(hidden_s * FPS)
    k2 = max(k_sep + round(apart_s * FPS), len(t0))
    n_in, n_stop, n_out, n_end = 30, 30, 30, 15
    m = np.array([rng.uniform(3.0, 7.0), rng.uniform(3.0, 7.0)])
    th0 = rng.uniform(0, 2 * np.pi)
    meet = {"P1": m, "P2": m + rng.uniform(0.05, 0.1) * np.array([np.cos(th0), np.sin(th0)])}
    while True:
        pts = [np.clip(meet[p] + rng.uniform(2.0, 3.0) * np.array([np.cos(a), np.sin(a)]), [1.0, 2.0], [9.0, 8.0])
               for p, a in (("P1", rng.uniform(0, 2 * np.pi)), ("P2", rng.uniform(0, 2 * np.pi)))]
        if float(np.linalg.norm(pts[0] - pts[1])) >= MEET_EXIT_SEP_M:
            break
    dst = {"P1": pts[0], "P2": pts[1]}
    n = k2 + n_in + n_stop + n_out + n_end
    t = np.arange(n) / FPS
    truth: dict[str, np.ndarray] = {}
    for pid in ("P1", "P2"):
        last = base[pid][-1]
        truth[pid] = np.vstack([
            base[pid],
            np.tile(last, (k2 - len(t0), 1)),
            segment(last, meet[pid], n_in),
            np.tile(meet[pid], (n_stop, 1)),
            segment(meet[pid], dst[pid], n_out),
            np.tile(dst[pid], (n_end, 1)),
        ])
    for pid in ("P3", "P4"):
        truth[pid] = np.vstack([base[pid], np.tile(base[pid][-1], (n - len(t0), 1))])
    truth = {p: truth[p] for p in ("P1", "P2", "P3", "P4")}
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P2"][k_sep : k_sep + n_hidden] = np.nan
    return t, truth, observed, k2


def rivals_at_net(cross_s: float = 1.8, occ: int = 10, n_hold_s: float = 1.0):
    """(3) de T-243: dos RIVALES se cruzan pegados a la red. P2 (cercano, y = 9,6) y P3 (lejano, y = 10,4) cruzan en `x`
    (2,5 ↔ 7,5) en `cross_s` s; P1 (1,0; 6,5) y P4 (9,0; 14,0) quietos a los lados (P1 a la izquierda de P2 y P4 a la
    derecha de P3, como espera la inicialización). P3 queda ocluido `occ` fotogramas en el cruce.
    Devuelve `(t, truth, observed, k_mid)`."""
    n_hold, n_cross = round(n_hold_s * FPS), round(cross_s * FPS)
    t = np.arange(2 * n_hold + n_cross) / FPS
    n = len(t)
    p2 = np.vstack([segment((2.5, 9.6), (2.5, 9.6), n_hold), segment((2.5, 9.6), (7.5, 9.6), n_cross),
                    segment((7.5, 9.6), (7.5, 9.6), n_hold)])
    p3 = np.vstack([segment((7.5, 10.4), (7.5, 10.4), n_hold), segment((7.5, 10.4), (2.5, 10.4), n_cross),
                    segment((2.5, 10.4), (2.5, 10.4), n_hold)])
    truth = {"P1": np.tile((1.0, 6.5), (n, 1)), "P2": p2, "P3": p3, "P4": np.tile((9.0, 14.0), (n, 1))}
    k = n_hold + n_cross // 2
    observed = {p: v.copy() for p, v in truth.items()}
    observed["P3"][k - occ // 2 : k + occ // 2] = np.nan
    return t, truth, observed, k


def origin_frames(track, frames) -> dict[str, np.ndarray]:
    """Índice de la persona (`track_id`, ver `detections(tag_origin=True)`) que hay detrás de cada identidad en cada
    fotograma; −1 si la identidad no tiene detección o su caja no casa con una sola."""
    out = {p: np.full(len(frames), -1, int) for p in PLAYER_IDS}
    for k, fd in enumerate(frames):
        for pid in PLAYER_IDS:
            bb = track.bboxes[pid][k]
            if np.isnan(bb).any():
                continue
            box = bb.tolist()  # comparación en Python puro: `np.allclose` era la mitad del coste de esta función
            hits = [d for d in fd.players if all(abs(a - b) <= 1e-9 for a, b in zip(d.bbox, box, strict=True))]
            if len(hits) == 1 and hits[0].track_id is not None:
                out[pid][k] = hits[0].track_id
    return out


# ------------------------------------------------------------- escenarios de mezcla de parejas (T-306)
# GENERADORES CONGELADOS desde su primer commit (geometría, sorteos y rechazos): se eligieron mirando sólo el
# tracker sin cambios (SC4). Las semillas 20–39 son la reserva de QA.
# Los sorteos no dependen de `fps`: cada trayectoria es una función del tiempo y `fps` sólo cambia el muestreo;
# las condiciones se comprueban sobre el muestreo maestro de 30 fps.

MIX_PLAY_S = 22.0  # s de juego tras la última reaparición (se puntúa desde 1 s después: ≥ 20 s)
MIX_MAX_SPEED = 8.0  # m/s
MIX_TRIES = 4000
FENCE_X = 11.0  # más allá de `court_margin` (1 m): no se ve


class _Path:
    """Trayectoria por puntos de paso `(t, xy)` (tramos rectos a velocidad constante) más un vaivén suave
    (suma de senos) en los intervalos de juego, que entra y sale en rampa de 1,5 s."""

    def __init__(self, t0: float, xy0):
        self.ts = [float(t0)]
        self.xs = [np.asarray(xy0, float)]
        self.play: list[tuple[float, float, np.ndarray, np.ndarray]] = []

    @property
    def t(self) -> float:
        return self.ts[-1]

    @property
    def xy(self) -> np.ndarray:
        return self.xs[-1]

    def wait(self, until: float) -> None:
        if until > self.t:
            self.ts.append(float(until))
            self.xs.append(self.xy)

    def walk(self, xy, speed: float) -> None:
        xy = np.asarray(xy, float)
        d = float(np.linalg.norm(xy - self.xy))
        if d > 0:
            self.ts.append(self.t + d / speed)
            self.xs.append(xy)

    def wander(self, rng, t_from: float, t_to: float) -> None:
        """Juego entre `t_from` y `t_to` alrededor del punto (el jugador no camina en ese intervalo)."""
        f = rng.uniform(0.15, 0.5, (2, 3))
        ph = rng.uniform(0, 2 * np.pi, (2, 3))
        self.play.append((t_from, t_to, f, ph))

    def __call__(self, t: np.ndarray) -> np.ndarray:
        x = np.array(self.xs)
        out = np.c_[np.interp(t, self.ts, x[:, 0]), np.interp(t, self.ts, x[:, 1])]
        for t_from, t_to, f, ph in self.play:
            ramp = np.clip(np.minimum((t - t_from) / 1.5, (t_to - t) / 1.5), 0.0, 1.0)
            for axis, amp in enumerate((1.0, 1.2)):
                wave = np.sin(2 * np.pi * f[axis][:, None] * t[None, :] + ph[axis][:, None]).sum(axis=0)
                out[:, axis] += ramp * amp / 3 * wave
        return out


def _speed_ok(pos: dict[str, np.ndarray]) -> bool:
    return all(float(np.linalg.norm(np.diff(v, axis=0), axis=1).max()) * FPS <= MIX_MAX_SPEED for v in pos.values())


def _min_sep_ok(obs: dict[str, np.ndarray], pairs, sep: float) -> bool:
    for a, b in pairs:
        d = np.linalg.norm(obs[a] - obs[b], axis=1)
        if np.any(d[np.isfinite(d)] < sep):
            return False
    return True


_RIVALS = (("P1", "P3"), ("P1", "P4"), ("P2", "P3"), ("P2", "P4"))
_ALL_PAIRS = (("P1", "P2"), ("P3", "P4"), *_RIVALS)


def _gate_draw(rng, variant: str):
    """Un sorteo del cambio de lado: cada jugador juega en su mitad, camina a la puerta derecha, sale (por detrás de
    la valla si se esconde), entra por la mitad contraria y juega allí."""
    seen_pid = PLAYER_IDS[int(rng.integers(4))] if variant == "a1" else None
    paths, leave, back = {}, {}, {}
    lanes = {side: rng.permutation([3.0, 7.0]) + rng.uniform(-0.6, 0.6, 2) for side in ("near", "far")}
    n_side = {"near": 0, "far": 0}
    for pid in PLAYER_IDS:
        home = np.array(HOME[pid]) + rng.uniform(-0.5, 0.5, 2)
        sgn = 1.0 if home[1] < 10 else -1.0  # +1: de la mitad cercana a la lejana
        dest_side = "far" if sgn > 0 else "near"
        dest = np.array([lanes[dest_side][n_side[dest_side]], 10.0 + sgn * rng.uniform(3.0, 4.5)])
        n_side[dest_side] += 1
        t_leave = 3.0 + rng.uniform(0.0, 5.0)
        speed = rng.uniform(2.0, 3.5)
        p = _Path(0.0, home)
        p.wander(rng, 0.0, t_leave)
        p.wait(t_leave)
        p.walk((9.4, 10.0 - sgn * rng.uniform(0.6, 1.6)), speed)
        if pid == seen_pid:
            x_out = rng.uniform(9.8, 10.7)
            p.walk((x_out, 10.0 - sgn * rng.uniform(0.1, 0.5)), speed)
            p.wait(p.t + rng.uniform(0.0, 2.0))
            p.walk((x_out, 10.0 + sgn * rng.uniform(0.1, 0.5)), speed)
        else:
            x_out = rng.uniform(11.4, 12.2)
            y_out = 10.0 + rng.uniform(-1.5, 1.5)
            p.walk((10.3, 10.0 - sgn * rng.uniform(0.1, 0.6)), speed)
            p.walk((x_out, y_out), speed)
            p.wait(p.t + rng.uniform(0.5, 4.0))
            p.walk((10.3, 10.0 + sgn * rng.uniform(0.1, 0.6)), speed)
        p.walk((9.4, 10.0 + sgn * rng.uniform(0.6, 1.6)), speed)
        p.walk(dest, speed)
        paths[pid], leave[pid], back[pid] = p, t_leave, p.t
    duration = max(back.values()) + MIX_PLAY_S + 1.0
    for pid, p in paths.items():
        p.wander(rng, back[pid], duration + 10.0)
    return paths, seen_pid, duration


def _gate_observed(pos: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    obs = {p: v.copy() for p, v in pos.items()}
    for v in obs.values():
        v[v[:, 0] > FENCE_X] = np.nan
    return obs


def _gate_t_last(t: np.ndarray, obs: dict[str, np.ndarray]) -> float:
    """Primer instante en que el último jugador vuelve a verse dentro de las líneas, ya en su mitad nueva."""
    last = 0.0
    for pid, v in obs.items():
        near0 = HOME[pid][1] < 10
        there = np.isfinite(v).all(axis=1) & (v[:, 0] <= 10.0) & ((v[:, 1] > 10) if near0 else (v[:, 1] < 10))
        last = max(last, float(t[np.argmax(there)]))
    return last


def _rivals_cross_in_door(obs: dict[str, np.ndarray]) -> bool:
    """Dos rivales, los dos a la vista junto a la puerta (x ≥ 9, |y − 10| ≤ 2), a ≤ 1,5 m y en sentidos contrarios."""
    for a, b in _RIVALS:
        pa, pb = obs[a], obs[b]
        near_door = np.ones(len(pa), bool)
        for v in (pa, pb):
            near_door &= np.isfinite(v).all(axis=1) & (v[:, 0] >= 9.0) & (np.abs(v[:, 1] - 10.0) <= 2.0)
        va = np.r_[0.0, np.diff(pa[:, 1])] * FPS
        vb = np.r_[0.0, np.diff(pb[:, 1])] * FPS
        with np.errstate(invalid="ignore"):
            hit = near_door & (np.linalg.norm(pa - pb, axis=1) <= 1.5) & (va * vb < -0.25)
        if hit.any():
            return True
    return False


def gate_side_change(seed: int, variant: str, fps: float = FPS):
    """(a) de T-306: cambio de lado de los cuatro por la puerta derecha, con salidas escalonadas y dos rivales que se
    cruzan en ella a la vista; después, ≥ 20 s de juego. `variant`: «a1» (uno se ve todo el rato y los otros tres
    pasan por detrás de la valla) o «a2» (los cuatro dejan de verse). Los visibles están siempre a ≥ 0,5 m.
    Devuelve `(t, truth, observed, meta)`; `meta`: `t_last` (último que vuelve a verse dentro) y `seen`."""
    if variant not in ("a1", "a2"):
        raise ValueError(f"variante desconocida: {variant!r}")
    rng = np.random.default_rng((seed, 0x3061, 1 if variant == "a1" else 2))
    for _ in range(MIX_TRIES):
        paths, seen, duration = _gate_draw(rng, variant)
        t30 = times(duration)
        truth = {p: paths[p](t30) for p in PLAYER_IDS}
        obs = _gate_observed(truth)
        hidden = {p for p in PLAYER_IDS if np.isnan(obs[p]).any()}
        if hidden != set(PLAYER_IDS) - {seen} or not _speed_ok(truth):
            continue
        if not _min_sep_ok(obs, _ALL_PAIRS, 0.5) or not _rivals_cross_in_door(obs):
            continue
        t_last = _gate_t_last(t30, obs)
        t = times(duration, fps)
        truth = {p: paths[p](t) for p in PLAYER_IDS}
        return t, truth, _gate_observed(truth), {"t_last": t_last, "seen": seen}
    raise RuntimeError(f"gate_side_change({seed}, {variant}): sin sorteo válido en {MIX_TRIES} intentos")


def rivals_lost(seed: int, fps: float = FPS):
    """(b) de T-306: un jugador de cada pareja deja de verse 3–5 s, sin cambio de lado, y reaparece dentro de las
    líneas en su mitad (a la vez o escalonado); los otros dos se ven siempre. Dos compañeros visibles están siempre a
    ≥ 1 m. Devuelve `(t, truth, observed, meta)`; `meta`: `t_last` (segunda reaparición) y `lost`."""
    rng = np.random.default_rng((seed, 0x3062))
    for _ in range(MIX_TRIES):
        a = ("P1", "P2")[int(rng.integers(2))]
        b = ("P3", "P4")[int(rng.integers(2))]
        x_net = rng.uniform(3.0, 7.0)
        start = {a: 3.0 + rng.uniform(0.0, 1.0)}
        start[b] = start[a] + rng.uniform(0.0, 3.0)
        if rng.random() < 0.5:
            start[a], start[b] = start[b], start[a]
        gap = {p: rng.uniform(3.0, 5.0) for p in (a, b)}
        if rng.random() < 0.25:  # reaparecen a la vez
            end = max(start[a] + 3.0, start[b] + 3.0)
            gap = {p: end - start[p] for p in (a, b)}
            if max(gap.values()) > 5.0:
                continue
        paths = {}
        for pid in PLAYER_IDS:
            home = np.array(HOME[pid]) + rng.uniform(-0.5, 0.5, 2)
            sgn = 1.0 if home[1] < 10 else -1.0
            p = _Path(0.0, home)
            if pid in (a, b):
                lose = np.array([x_net + rng.uniform(-0.75, 0.75), 10.0 - sgn * rng.uniform(0.4, 1.5)])
                speed = 3.0
                t_go = start[pid] - float(np.linalg.norm(lose - home)) / speed
                if t_go < 0.0:
                    t_go, speed = 0.0, float(np.linalg.norm(lose - home)) / start[pid]
                p.wander(rng, 0.0, t_go)
                p.wait(t_go)
                p.walk(lose, speed)
                t_back = start[pid] + gap[pid]
                again = np.array([np.clip(lose[0] + rng.uniform(-2.0, 2.0), 0.5, 9.5),
                                  10.0 - sgn * rng.uniform(0.4, 2.5)])
                p.walk(again, max(float(np.linalg.norm(again - lose)) / (gap[pid] * 0.9), 0.1))
                p.wait(t_back + 0.5)
                p.walk(home, 1.5)
            paths[pid] = p
        t_last = max(start[p] + gap[p] for p in (a, b))
        duration = t_last + MIX_PLAY_S + 1.0
        for pid, p in paths.items():
            p.wander(rng, p.t if pid in (a, b) else 0.0, duration + 10.0)

        def sample(t, a=a, b=b, paths=paths, start=start, gap=gap):
            truth = {p: paths[p](t) for p in PLAYER_IDS}
            obs = {p: v.copy() for p, v in truth.items()}
            for p in (a, b):
                obs[p][(t >= start[p]) & (t < start[p] + gap[p])] = np.nan
            return truth, obs

        truth, obs = sample(times(duration))
        inside = all(np.all((v >= (0.0, 0.0)) & (v <= (10.0, 20.0))) for v in truth.values())
        halves = all(np.all((truth[p][:, 1] < 10) == (HOME[p][1] < 10)) for p in PLAYER_IDS)
        if not inside or not halves or not _speed_ok(truth):
            continue
        if not _min_sep_ok(obs, (("P1", "P2"), ("P3", "P4")), 1.0):
            continue
        t = times(duration, fps)
        truth, obs = sample(t)
        return t, truth, obs, {"t_last": t_last, "lost": (a, b)}
    raise RuntimeError(f"rivals_lost({seed}): sin sorteo válido en {MIX_TRIES} intentos")


LEGIT_KINDS = {"uno_3s": (("P2",), 3.0), "uno_8s": (("P2",), 8.0), "dos_rivales_3s": (("P2", "P3"), 3.0),
               "dos_rivales_8s": (("P2", "P3"), 8.0), "pareja_4s": (("P1", "P2"), 4.0)}


def legit_visit(seed: int, kind: str, fps: float = FPS):
    """(d) de T-306: con todos a la vista y a ≥ 1 m entre sí, uno, dos rivales o una pareja pasan a la otra mitad,
    están allí los segundos de `kind` (de cruzar la red a volver a cruzarla) y vuelven.
    Devuelve `(t, truth, observed, meta)`; `observed` es `truth`."""
    movers, away_s = LEGIT_KINDS[kind]
    rng = np.random.default_rng((seed, 0x3064, list(LEGIT_KINDS).index(kind)))
    for _ in range(MIX_TRIES):
        paths = {}
        duration = 3.0 + away_s + 14.0
        for pid in PLAYER_IDS:
            home = np.array(HOME[pid]) + rng.uniform(-0.5, 0.5, 2)
            sgn = 1.0 if home[1] < 10 else -1.0
            p = _Path(0.0, home)
            if pid in movers:
                net_a = np.array([home[0] + rng.uniform(-1.0, 1.0), 10.0])
                dest = np.array([np.clip(net_a[0] + rng.uniform(-1.5, 1.5), 0.5, 9.5), 10.0 + sgn * rng.uniform(1.0, 2.5)])
                speed = rng.uniform(3.0, 4.5)
                t_go = 3.0 + rng.uniform(0.0, 0.5)
                p.wander(rng, 0.0, t_go)
                p.wait(t_go)
                p.walk(net_a, speed)
                t_net = p.t
                leg = float(np.linalg.norm(dest - net_a)) / speed
                p.walk(dest, speed)
                p.wait(t_net + away_s - leg)
                p.walk(net_a, speed)
                p.walk(home, speed)
                p.wander(rng, p.t, duration + 10.0)
            else:
                p.wander(rng, 0.0, duration + 10.0)
            paths[pid] = p
        t30 = times(duration)
        truth = {p: paths[p](t30) for p in PLAYER_IDS}
        if not _speed_ok(truth) or not _min_sep_ok(truth, _ALL_PAIRS, 1.0):
            continue
        if any(float((truth[p][:, 1] > 10).mean() if HOME[p][1] < 10 else (truth[p][:, 1] < 10).mean()) == 0.0
               for p in movers):
            continue
        t = times(duration, fps)
        truth = {p: paths[p](t) for p in PLAYER_IDS}
        return t, truth, truth, {"movers": movers, "away_s": away_s}
    raise RuntimeError(f"legit_visit({seed}, {kind}): sin sorteo válido en {MIX_TRIES} intentos")


def mix_frames(cam: Camera, t, observed, seed: int, noise_px: float) -> list[FrameDetections]:
    """Detecciones con origen de un escenario de T-306, con ruido de tobillos `noise_px`."""
    frames = detections(cam, t, observed, shuffle_seed=seed, tag_origin=True)
    return add_ankle_noise(frames, noise_px, seed) if noise_px else frames


def mix_scores(t, origin: dict[str, np.ndarray], t_from: float) -> dict[str, int]:
    """Recuentos por fotograma desde `t_from` (una identidad sin detección no cuenta ni a favor ni en contra):
    `other_team` identidad en alguien de la otra pareja; `apart` compañeros que no están sobre una misma pareja real
    (o las dos parejas de etiquetas sobre la misma); `wrong` identidad en otra persona; `wrong_pair` = `other_team`;
    `missing` identidades sin detección; `frames` fotogramas del tramo."""
    o = np.stack([origin[p] for p in PLAYER_IDS], axis=1)[t >= t_from - 1e-9]
    team_of_origin = np.where(o < 0, -1, o // 2)
    label = np.array([0, 0, 1, 1])
    other = ((team_of_origin >= 0) & (team_of_origin != label)).any(axis=1)
    wrong = ((o >= 0) & (o != np.arange(4))).any(axis=1)
    apart = np.zeros(len(o), bool)
    for k, row in enumerate(team_of_origin):
        s1, s2 = {v for v in row[:2] if v >= 0}, {v for v in row[2:] if v >= 0}
        apart[k] = len(s1) > 1 or len(s2) > 1 or bool(s1 & s2)
    return {"frames": len(o), "other_team": int(other.sum()), "wrong": int(wrong.sum()), "apart": int(apart.sum()),
            "missing": int((o < 0).sum())}


def ends_mixed(t, origin: dict[str, np.ndarray]) -> bool:
    """(c) de T-306: en el último segundo alguna identidad está sobre alguien de la otra pareja y P1 y P2 no están
    sobre una misma pareja real."""
    o = np.stack([origin[p] for p in PLAYER_IDS], axis=1)[t >= t[-1] - 1.0]
    for row in o:
        other = any(j >= 0 and j // 2 != i // 2 for i, j in enumerate(row))
        p1p2_apart = row[0] >= 0 and row[1] >= 0 and row[0] // 2 != row[1] // 2
        if other and p1p2_apart:
            return True
    return False


HIDDEN_NOISE_PX = 2.0  # ruido de tobillos de `rival_hidden_at_net`
HIDDEN_FROM_S = 4.5  # s: el rival deja de detectarse 0,5 s después de llegar (3 s quieto + 1 s subiendo)


def rival_hidden_at_net(seed: int, lost_s: float, me: str = "P2", rival: str = "P3", tail_s: float = 0.0):
    """Un rival tapado detrás de un jugador junto a la red (T-250).

    `me` (pareja T1) espera 3 s en `(x, 7)`, sube en 1 s a `(x, y)` y se queda; `rival` (pareja T2) espera en
    `(x + dx, 13)` y sube a la vez a `(x + dx, y + dy)`, justo detrás. Los otros dos están quietos y lejos. Desde 0,5 s
    después de llegar, el rival no se detecta durante `lost_s`. Con `tail_s` > 0, al acabar la oclusión vuelve a
    `y` = 13 en 1 s y el escenario sigue hasta `tail_s` s después de la oclusión. Generador propio,
    `default_rng((seed, 0x250))`. Devuelve `(t, truth, observed, hidden)`; `hidden` es el `slice` de fotogramas
    ocultos."""
    rng = np.random.default_rng((seed, 0x250))
    x = rng.uniform(3.5, 6.5)
    y = rng.uniform(9.55, 9.70)
    dy = rng.uniform(0.5, 0.6)
    dx = rng.uniform(-0.15, 0.15)
    n_wait, n_move = round(3.0 * FPS), round(1.0 * FPS)
    first, n_lost, n_tail = round(HIDDEN_FROM_S * FPS), round(lost_s * FPS), round(tail_s * FPS)
    n = first + n_lost + n_tail
    t = np.arange(n) / FPS
    mate = {"P1": "P2", "P2": "P1", "P3": "P4", "P4": "P3"}
    still = {"P1": (1.5, 3.0), "P2": (8.5, 3.0), "P3": (1.5, 17.0), "P4": (8.5, 17.0)}
    truth = {p: np.tile(still[p], (n, 1)) for p in (mate[me], mate[rival])}

    def path(start, end):
        up = np.vstack([np.tile(start, (n_wait, 1)), segment(start, end, n_move)])
        return np.vstack([up, np.tile(end, (n - len(up), 1))])

    truth[me] = path((x, 7.0), (x, y))
    truth[rival] = path((x + dx, 13.0), (x + dx, y + dy))
    if n_tail:
        back = segment((x + dx, y + dy), (x + dx, 13.0), n_move)
        rest = np.vstack([back, np.tile((x + dx, 13.0), (max(n_tail - n_move, 0), 1))])[:n_tail]
        truth[rival][first + n_lost :] = rest
    truth = {p: truth[p] for p in PLAYER_IDS}
    observed = {p: v.copy() for p, v in truth.items()}
    hidden = slice(first, first + n_lost)
    observed[rival][hidden] = np.nan
    return t, truth, observed, hidden


def rival_hidden_frames(cam: Camera, t, truth, observed, seed: int, mix_w: float = DESC_CONTAM_W):
    """Detecciones de `rival_hidden_at_net`: descriptores `contaminado` (con la verdad completa: el rival tapado sigue
    mezclándose en la caja) y 2 px de ruido de tobillos."""
    frames = detections(cam, t, observed, shuffle_seed=seed, tag_origin=True)
    add_descriptors(frames, "contaminado", seed, 4, people_xy=[truth[p] for p in PLAYER_IDS], mix_w=mix_w)
    return add_ankle_noise(frames, HIDDEN_NOISE_PX, seed)


def rival_hidden_trace(tracker, frames, me: str, rival: str) -> list[dict]:
    """Pasa `frames` por `tracker` y devuelve, tras cada fotograma: el prototipo de `me` (copia) y si el rival está
    `occluded` y ausente (`_absent`)."""
    out = []
    for fd in frames:
        tracker.update(fd)
        a, b = tracker.tracks.get(me), tracker.tracks.get(rival)
        out.append({
            "proto": None if a is None or a.embedding is None else a.embedding.copy(),
            "occluded": b is not None and b.occluded,
            "absent": b is not None and tracker._absent(b, fd.t),
        })
    return out


def prototype_cosines(trace: list[dict], hidden: slice, me: str) -> tuple[float, float]:
    """Coseno del prototipo de `me` con su latente al empezar la oclusión (fotograma anterior) y al acabarla (último
    oculto). La baja es el primero menos el segundo."""
    latent = desc_latents(4)[PLAYER_IDS.index(me)]
    latent = latent / np.linalg.norm(latent)
    return float(trace[hidden.start - 1]["proto"] @ latent), float(trace[hidden.stop - 1]["proto"] @ latent)


def crossing(depth_gap: float, cross_s: float, ys=(6.0, 14.0), n_hold_s: float = 1.0, fps: float = FPS):
    """Cruce de compañeros (T-243): la geometría de `_crossing` de `test_tracking_players.py`, con el centro en `y`
    de cada pareja (`ys`), el tiempo quieto (`n_hold_s`) y los fps como parámetros. Devuelve `(t, truth, k_mid)`."""
    n_hold, n_cross = round(n_hold_s * fps), round(cross_s * fps)
    t = np.arange(2 * n_hold + n_cross) / fps
    truth = {}
    for (a, b), y in zip((("P1", "P2"), ("P3", "P4")), ys):
        pa0, pb0 = (2.5, y - depth_gap / 2), (7.5, y + depth_gap / 2)
        pa1, pb1 = (7.5, y - depth_gap / 2), (2.5, y + depth_gap / 2)
        truth[a] = np.vstack([segment(pa0, pa0, n_hold), segment(pa0, pa1, n_cross), segment(pa1, pa1, n_hold)])
        truth[b] = np.vstack([segment(pb0, pb0, n_hold), segment(pb0, pb1, n_cross), segment(pb1, pb1, n_hold)])
    return t, truth, n_hold + n_cross // 2
