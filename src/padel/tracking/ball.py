"""Reconstrucción de la trayectoria de la pelota y detección de eventos.

Entrada: detecciones 2D por fotograma (TrackNet / YOLO), con huecos y falsos positivos.

Con UNA cámara la posición 3D de la pelota en vuelo no es medible directamente. Los eventos
se obtienen con un modelo balístico por tramos anclado a planos conocidos (suelo y paredes):
ver `ball_events.py` y ADR-005. Lo que se publica es medible:
  * BOTE: la pelota está en el suelo → posición real en la pista.
  * PARED: contacto con un plano conocido → qué pared y dónde.
  * GOLPE: cambio de velocidad no físico junto a un jugador → posición ≈ la del jugador.
Con eso se estima la velocidad horizontal media de cada golpe (golpe → siguiente evento).
Nunca se publican alturas ni velocidades 3D de la pelota.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from padel.court import LENS_INPUT_MSG, CourtCalibration, side_of
from padel.tracking.ball_events import FREE, EventParams, segment


@dataclass
class BallEvent:
    frame_idx: int
    t: float
    kind: str  # "hit" | "bounce" | "wall" | "other"
    uv: tuple[float, float]  # píxeles del espacio de análisis (sin distorsión con `k1 ≠ 0`, T-270)
    court_xy: tuple[float, float] | None = None
    player: str | None = None
    wall: str | None = None
    side: str | None = None  # mitad de la pista donde ocurre (bote)

    def to_dict(self):
        return asdict(self)


@dataclass
class Shot:
    """Golpe: desde un 'hit' hasta el siguiente evento con posición conocida."""

    player: str
    t_start: float
    t_end: float
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    speed_kmh: float
    end_kind: str


@dataclass
class BallTrack:
    t: np.ndarray
    uv: np.ndarray  # (N, 2) con NaN donde no hay pelota; píxeles del espacio de análisis (T-270)
    interpolated: np.ndarray  # (N,) bool
    events: list[BallEvent]
    shots: list[Shot]


# ---------------------------------------------------------------------- limpieza
def remove_outliers(uv: np.ndarray, max_jump_px: float = 80.0, min_support: int = 2) -> np.ndarray:
    """Elimina falsos positivos: saltos imposibles y detecciones aisladas."""
    uv = uv.copy()
    n = len(uv)
    valid = ~np.isnan(uv[:, 0])
    for i in range(n):
        if not valid[i]:
            continue
        # vecinos válidos más cercanos a cada lado (máx. 3 fotogramas)
        prev = next((j for j in range(i - 1, max(i - 4, -1), -1) if valid[j]), None)
        nxt = next((j for j in range(i + 1, min(i + 4, n)) if valid[j]), None)
        support = sum(
            1
            for j in (prev, nxt)
            if j is not None and np.linalg.norm(uv[j] - uv[i]) <= max_jump_px * abs(j - i)
        )
        if prev is not None and nxt is not None:
            neigh_ok = np.linalg.norm(uv[nxt] - uv[prev]) <= max_jump_px * (nxt - prev)
            if support == 0 and neigh_ok:
                uv[i] = np.nan
                valid[i] = False
                continue
        if support == 0 and min_support > 0:
            # aislado: ningún vecino coherente
            window = valid[max(0, i - 5) : i + 6].sum() - 1
            if window < min_support:
                uv[i] = np.nan
                valid[i] = False
    return uv


def interpolate_gaps(
    t: np.ndarray, uv: np.ndarray, max_gap: int = 8, context: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Rellena huecos cortos (oclusiones) con un polinomio de grado ≤2 ajustado a los
    puntos válidos de alrededor. Devuelve (uv_relleno, máscara_interpolado)."""
    uv = uv.copy()
    interp = np.zeros(len(uv), bool)
    valid = ~np.isnan(uv[:, 0])
    i = 0
    n = len(uv)
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < n and not valid[j]:
            j += 1
        gap = j - i
        if i > 0 and j < n and gap <= max_gap:
            left = [k for k in range(i - 1, max(-1, i - 1 - context), -1) if valid[k]]
            right = [k for k in range(j, min(n, j + context)) if valid[k]]
            idx = np.array(sorted(left + right))
            deg = min(2, len(idx) - 1)
            tt = t[idx]
            fill = np.empty((gap, 2))
            for d in range(2):
                coef = np.polyfit(tt, uv[idx, d], deg)
                resid = np.abs(np.polyval(coef, tt) - uv[idx, d]).max()
                if resid > 5.0:  # hay un bote/golpe dentro del hueco: lineal entre extremos
                    coef = np.polyfit(t[[i - 1, j]], uv[[i - 1, j], d], 1)
                fill[:, d] = np.polyval(coef, t[i:j])
            uv[i:j] = fill
            interp[i:j] = True
        i = j
    return uv, interp


# ---------------------------------------------------------------------- eventos
def detect_direction_changes(
    t: np.ndarray, uv: np.ndarray, w: int = 3, min_rel_change: float = 0.6, min_speed: float = 30.0
) -> list[int]:
    """Índices donde la velocidad 2D cambia bruscamente (golpe, bote, pared)."""
    n = len(uv)
    score = np.zeros(n)
    for i in range(w, n - w):
        seg = uv[i - w : i + w + 1]
        if np.isnan(seg).any():
            continue
        v_in = (uv[i] - uv[i - w]) / (t[i] - t[i - w])
        v_out = (uv[i + w] - uv[i]) / (t[i + w] - t[i])
        m = max(np.linalg.norm(v_in), np.linalg.norm(v_out))
        if m < min_speed:
            continue
        score[i] = np.linalg.norm(v_out - v_in) / m
    peaks = []
    for i in range(n):
        if score[i] < min_rel_change:
            continue
        lo, hi = max(0, i - w), min(n, i + w + 1)
        if score[i] == score[lo:hi].max() and (not peaks or i - peaks[-1] > w):
            peaks.append(i)
    return _refine_peaks(uv, peaks, w)


def _refine_peaks(uv: np.ndarray, peaks: list[int], w: int) -> list[int]:
    """Ajusta cada pico al fotograma real del contacto: el extremo local de la curva
    (máximo/mínimo de v o de u) dentro de la ventana."""
    out = []
    for i in peaks:
        lo, hi = max(0, i - w + 1), min(len(uv), i + w)
        seg = uv[lo:hi]
        if np.isnan(seg).any():
            out.append(i)
            continue
        # extremo de mayor "punta" respecto a la recta entre extremos de la ventana
        a, b = seg[0], seg[-1]
        ab = b - a
        norm = np.linalg.norm(ab) + 1e-9
        dist = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / norm
        out.append(lo + int(np.argmax(dist)))
    return out


def build_shots(events: list[BallEvent], min_dt: float = 0.05) -> list[Shot]:
    shots = []
    for k, ev in enumerate(events):
        if ev.kind != "hit" or ev.court_xy is None:
            continue
        nxt = next((e for e in events[k + 1 :] if e.court_xy is not None), None)
        if nxt is None:
            continue
        # si antes del siguiente evento con posición hay otro golpe sin posición, se descarta
        between = events[k + 1 : events.index(nxt)]
        if any(e.kind == "hit" for e in between):
            continue
        dt = nxt.t - ev.t
        if dt < min_dt:
            continue
        dist = float(np.hypot(nxt.court_xy[0] - ev.court_xy[0], nxt.court_xy[1] - ev.court_xy[1]))
        shots.append(
            Shot(
                player=ev.player,
                t_start=ev.t,
                t_end=nxt.t,
                start_xy=ev.court_xy,
                end_xy=nxt.court_xy,
                speed_kmh=dist / dt * 3.6,
                end_kind=nxt.kind,
            )
        )
    return shots


def _player_at(i: int, uv_pt, player_bboxes, bbox_pad: float = 0.15) -> str | None:
    """Jugador cuyo bbox (ampliado) contiene el punto de imagen en el fotograma i."""
    if not player_bboxes or uv_pt is None:
        return None
    best = None
    for pid, bbs in player_bboxes.items():
        if i >= len(bbs) or np.isnan(bbs[i]).any():
            continue
        x1, y1, x2, y2 = bbs[i]
        pw, ph = (x2 - x1) * bbox_pad, (y2 - y1) * bbox_pad
        if x1 - pw <= uv_pt[0] <= x2 + pw and y1 - ph <= uv_pt[1] <= y2 + ph:
            d = abs(uv_pt[0] - (x1 + x2) / 2)
            if best is None or d < best[0]:
                best = (d, pid)
    return best[1] if best else None


def contacts_to_events(contacts, t: np.ndarray, uv: np.ndarray, cam, player_bboxes=None,
                       player_pos=None) -> list[BallEvent]:
    """Convierte los contactos del modelo balístico en eventos publicables."""
    events = []
    for c in contacts:
        i = int(np.clip(np.searchsorted(t, c.t), 0, len(t) - 1))
        if i > 0 and abs(t[i - 1] - c.t) < abs(t[i] - c.t):
            i -= 1
        if c.plane == FREE or c.point is None:
            obs = np.flatnonzero(~np.isnan(uv[:, 0]))
            k = obs[np.argmin(np.abs(obs - i))] if len(obs) else None
            p_img = tuple(map(float, uv[k])) if k is not None else (float("nan"),) * 2
            ev = BallEvent(frame_idx=i, t=float(c.t), kind="other", uv=p_img)
            pid = _player_at(i, uv[k] if k is not None else None, player_bboxes)
            if pid is not None:
                ev.kind, ev.player = "hit", pid
                if player_pos is not None and not np.isnan(player_pos[pid][i]).any():
                    ev.court_xy = tuple(map(float, player_pos[pid][i]))
        else:
            p_img = tuple(map(float, cam.project(c.point)[0]))
            xy = (float(c.point[0]), float(c.point[1]))
            if c.plane == "floor":
                ev = BallEvent(frame_idx=i, t=float(c.t), kind="bounce", uv=p_img, court_xy=xy, side=side_of(xy[1]))
            else:
                ev = BallEvent(frame_idx=i, t=float(c.t), kind="wall", uv=p_img, court_xy=xy, wall=c.plane)
        events.append(ev)
    return events


def track_ball(
    t: np.ndarray,
    uv: np.ndarray,
    calib: CourtCalibration,
    player_bboxes: dict[str, np.ndarray] | None = None,
    player_pos: dict[str, np.ndarray] | None = None,
    max_gap: int = 8,
    max_jump_px: float = 80.0,
    params: EventParams | None = None,
    workers: int = 1,
) -> BallTrack:
    """Trayectoria limpia (con huecos cortos interpolados, sólo para visualizar) y eventos.

    Los eventos se calculan sobre las detecciones reales (no sobre las interpoladas) con el
    modelo balístico por tramos. Necesita `calib.image_size` para recuperar la cámara.
    `workers` > 1 reparte los tramos independientes (≈ puntos) entre procesos: para un partido
    entero (~1,2–1,5 s de CPU por golpe en un núcleo, medido en T-028).

    `uv` en píxeles del espacio de análisis: con una lente `k1 ≠ 0` (T-270, ADR-033) los de `lens_input.prepare` y
    su calibración (sin distorsión); con la original, `ValueError`. Los umbrales en píxeles (`max_jump_px`, ...) son
    píxeles sin distorsión: en las esquinas de una lente de barril la escala crece (límite, ver ADR-033).
    """
    if calib.k1 != 0.0:
        raise ValueError(LENS_INPUT_MSG)
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    clean = remove_outliers(uv, max_jump_px=max_jump_px)
    filled, interp = interpolate_gaps(t, clean, max_gap=max_gap)
    fps = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 30.0
    cam = calib.camera()
    contacts, _ = segment(cam, t, clean, fps, params, workers=workers)
    events = contacts_to_events(contacts, t, clean, cam, player_bboxes, player_pos)
    return BallTrack(t=t, uv=filled, interpolated=interp, events=events, shots=build_shots(events))
