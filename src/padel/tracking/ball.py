"""Reconstrucción de la trayectoria de la pelota y detección de eventos.

Entrada: detecciones 2D por fotograma (TrackNet / YOLO), con huecos y falsos positivos.

Limitación física importante: con UNA cámara, la pelota en el aire no tiene posición
3D observable. Lo que sí es medible:
  * En un BOTE la pelota está en el suelo → la homografía da su posición real exacta.
  * En un GOLPE la pelota está junto al jugador → su posición de pista ≈ la del jugador.
  * La proyección al suelo de un punto elevado cae MÁS LEJOS de la cámara: si al
    proyectar un evento cae fuera de la pista por el fondo o los laterales, la pelota
    estaba en una pared (cristal / malla).
Con eso se estima la velocidad horizontal media de cada golpe (golpe → siguiente evento).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from padel.court import COURT_LENGTH, COURT_WIDTH, CourtCalibration, in_court, side_of


@dataclass
class BallEvent:
    frame_idx: int
    t: float
    kind: str  # "hit" | "bounce" | "wall" | "other"
    uv: tuple[float, float]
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
    uv: np.ndarray  # (N, 2) con NaN donde no hay pelota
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


def classify_event(
    i: int,
    t: np.ndarray,
    uv: np.ndarray,
    calib: CourtCalibration,
    player_bboxes: dict[str, np.ndarray] | None,
    player_pos: dict[str, np.ndarray] | None,
    w: int = 3,
    bbox_pad: float = 0.15,
) -> BallEvent:
    p = uv[i]
    ev = BallEvent(frame_idx=i, t=float(t[i]), kind="other", uv=(float(p[0]), float(p[1])))

    # 1) Golpe: la pelota está dentro del bbox (ampliado) de un jugador
    if player_bboxes:
        best = None
        for pid, bbs in player_bboxes.items():
            bb = bbs[i]
            if np.isnan(bb).any():
                continue
            x1, y1, x2, y2 = bb
            pw, ph = (x2 - x1) * bbox_pad, (y2 - y1) * bbox_pad
            if x1 - pw <= p[0] <= x2 + pw and y1 - ph <= p[1] <= y2 + ph:
                cx = (x1 + x2) / 2
                d = abs(p[0] - cx)
                if best is None or d < best[0]:
                    best = (d, pid)
        if best is not None:
            ev.kind, ev.player = "hit", best[1]
            if player_pos is not None:
                xy = player_pos[best[1]][i]
                if not np.isnan(xy).any():
                    ev.court_xy = (float(xy[0]), float(xy[1]))
            return ev

    lo, hi = max(0, i - w), min(len(uv) - 1, i + w)
    dv_in = uv[i, 1] - uv[lo, 1]
    dv_out = uv[hi, 1] - uv[i, 1]
    du_in = uv[i, 0] - uv[lo, 0]
    du_out = uv[hi, 0] - uv[i, 0]
    xy = calib.to_court(p)[0]

    # 2) Pared: la proyección al suelo cae fuera de la pista → la pelota estaba elevada
    if not in_court(xy, margin=0.3):
        if xy[1] > COURT_LENGTH:
            ev.wall = "back_far"
        elif xy[1] < 0:
            ev.wall = "back_near"
        elif xy[0] < 0:
            ev.wall = "left"
        elif xy[0] > COURT_WIDTH:
            ev.wall = "right"
        ev.kind = "wall"
        return ev

    # 3) Bote: la pelota bajaba en la imagen y pasa a subir (máximo local de v)
    if dv_in > 0 and dv_out < 0:
        ev.kind = "bounce"
        ev.court_xy = (float(xy[0]), float(xy[1]))
        ev.side = side_of(xy[1])
        return ev

    # 4) Rebote en pared cercana / lateral dentro de la proyección: inversión de u o v
    if du_in * du_out < 0 or (dv_in < 0 and dv_out > 0):
        ev.kind = "wall"
        ev.wall = "unknown"
    return ev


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


def track_ball(
    t: np.ndarray,
    uv: np.ndarray,
    calib: CourtCalibration,
    player_bboxes: dict[str, np.ndarray] | None = None,
    player_pos: dict[str, np.ndarray] | None = None,
    max_gap: int = 8,
    max_jump_px: float = 80.0,
) -> BallTrack:
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    clean = remove_outliers(uv, max_jump_px=max_jump_px)
    filled, interp = interpolate_gaps(t, clean, max_gap=max_gap)
    idx = detect_direction_changes(t, filled)
    events = [classify_event(i, t, filled, calib, player_bboxes, player_pos) for i in idx]
    return BallTrack(t=t, uv=filled, interpolated=interp, events=events, shots=build_shots(events))
