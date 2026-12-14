"""Suavizado e interpolación de huecos cortos de las trayectorias de los jugadores (T-010).

Suavizador de Rauch-Tung-Striebel (Kalman adelante + atrás) de velocidad constante en metros, por jugador y por
tramo. Es un post-proceso offline: mira al futuro, así que no tiene retraso. La escala del ruido de medida se estima
de los propios datos (MAD de las segundas diferencias en píxeles) y se lleva al suelo con el jacobiano de la
homografía. Sólo `numpy`; no toca `PlayerTrack` ni `detections.jsonl`.

Reglas (docs/INVARIANTS.md, «Trayectorias suavizadas»): un hueco de hasta `max_gap_s` (segundos reales) con
observación a ambos lados se rellena y se marca en `interpolated`; nunca se extrapola antes del primer ni después
del último observado; un hueco largo o un salto imposible corta el tramo y deja NaN.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from padel.court import CourtCalibration
from padel.tracking.players import PlayerTrack

_V0_SIGMA = 5.0  # m/s: incertidumbre inicial de la velocidad de cada tramo


@dataclass
class SmoothedTrack:
    """Trayectorias suavizadas: posición en metros, NaN fuera de los tramos."""

    times: np.ndarray  # (N,) copia de PlayerTrack.times
    frames: np.ndarray  # (N,)
    positions: dict[str, np.ndarray]  # pid -> (N, 2) m, NaN fuera de tramos
    interpolated: dict[str, np.ndarray]  # pid -> (N,) bool, True = rellenado (no observado)
    segments: dict[str, list[tuple[int, int]]]  # pid -> [(k0, k1)] inclusivos, en orden
    noise_px: dict[str, float]  # pid -> sigma usada (estimada o fija), en píxeles


def _ground_jacobian(calib: CourtCalibration, xy: np.ndarray) -> np.ndarray:
    """Jacobiano imagen->pista (m por píxel) en cada fila de `xy` (n, 2): devuelve (n, 2, 2)."""
    uv = calib.to_image(xy)
    p0 = calib.to_court(uv)
    pu = calib.to_court(uv + np.array([1.0, 0.0]))
    pv = calib.to_court(uv + np.array([0.0, 1.0]))
    return np.stack([pu - p0, pv - p0], axis=2)


def _noise_scale(
    t: np.ndarray,
    uv: np.ndarray,
    obs: np.ndarray,
    time_cut: np.ndarray,
    period: float,
    noise_floor_px: float,
    noise_fallback_px: float,
    min_noise_samples: int,
) -> float:
    """Sigma (px) por eje del ruido de medida: MAD de las segundas diferencias de la imagen.

    `uv` son las posiciones en píxeles de los observados `obs`; `time_cut[i]` es True si hay corte por tiempo entre
    `obs[i]` y `obs[i+1]`. Sólo cuentan triples consecutivos con espaciado igual dentro del mismo tramo de tiempo."""
    n = len(obs)
    if n < 3:
        return noise_fallback_px
    tt = t[obs]
    d1 = tt[1:-1] - tt[:-2]
    d2 = tt[2:] - tt[1:-1]
    # espaciado casi igual (tolera el jitter de los timestamps reales: 10 % del periodo)
    ok = (np.abs(d1 - d2) <= 0.1 * period) & ~time_cut[:-1][: n - 2] & ~time_cut[1:][: n - 2]
    if int(ok.sum()) < min_noise_samples:
        warnings.warn(
            f"ruido de medida: menos de {min_noise_samples} triples utilizables; se usa el respaldo "
            f"de {noise_fallback_px} px en vez de estimarlo",
            stacklevel=3,
        )
        return noise_fallback_px
    # residuo frente a la interpolación lineal de los vecinos (con espaciado igual: segunda diferencia / 2)
    w = (d1 / (d1 + d2))[:, None]
    r = (uv[1:-1] - (uv[:-2] + (uv[2:] - uv[:-2]) * w))
    scale = np.sqrt(1.0 + w**2 + (1.0 - w) ** 2)  # desviación del residuo = sigma * scale
    r = (r / scale)[ok].ravel()
    mad = np.median(np.abs(r - np.median(r)))
    return float(max(1.4826 * mad, noise_floor_px))


def _split(cut_after: np.ndarray) -> list[tuple[int, int]]:
    """Tramos de índices (posiciones en la lista de observados) a partir de los cortes entre vecinos."""
    n = len(cut_after) + 1
    out, start = [], 0
    for i in range(n - 1):
        if cut_after[i]:
            out.append((start, i))
            start = i + 1
    out.append((start, n - 1))
    return out


def _rts(
    t: np.ndarray,
    z: np.ndarray,
    observed: np.ndarray,
    R: np.ndarray,
    accel_sigma: float,
) -> np.ndarray:
    """RTS de velocidad constante sobre una rejilla contigua. `t` (m,), `z` (m, 2) (NaN si no observado),
    `observed` (m,) bool (el primero y el último son True), `R` (m, 2, 2) (sólo se mira donde se observa).
    Devuelve las posiciones suavizadas (m, 2)."""
    m = len(t)
    I2 = np.eye(2)
    H = np.hstack([I2, np.zeros((2, 2))])
    s_f = np.zeros((m, 4))
    P_f = np.zeros((m, 4, 4))
    s_p = np.zeros((m, 4))
    P_p = np.zeros((m, 4, 4))
    Fs = np.zeros((m, 4, 4))
    s = np.concatenate([z[0], [0.0, 0.0]])
    P = np.zeros((4, 4))
    P[:2, :2] = R[0]
    P[2:, 2:] = _V0_SIGMA**2 * I2
    s_f[0], P_f[0], s_p[0], P_p[0] = s, P, s, P
    q2 = accel_sigma**2
    for k in range(1, m):
        dt = t[k] - t[k - 1]
        F = np.eye(4)
        F[:2, 2:] = dt * I2
        Q = np.zeros((4, 4))
        Q[:2, :2] = q2 * dt**3 / 3.0 * I2
        Q[:2, 2:] = q2 * dt**2 / 2.0 * I2
        Q[2:, :2] = q2 * dt**2 / 2.0 * I2
        Q[2:, 2:] = q2 * dt * I2
        s = F @ s
        P = F @ P @ F.T + Q
        Fs[k] = F
        s_p[k], P_p[k] = s, P
        if observed[k]:
            S = H @ P @ H.T + R[k]
            K = np.linalg.solve(S, H @ P).T  # P Hᵀ S⁻¹ (S y P simétricas)
            s = s + K @ (z[k] - H @ s)
            IKH = np.eye(4) - K @ H
            P = IKH @ P @ IKH.T + K @ R[k] @ K.T  # forma de Joseph
            P = (P + P.T) / 2.0
        s_f[k], P_f[k] = s, P
    s_s = s_f.copy()
    for k in range(m - 2, -1, -1):
        # C = P_f[k] Fᵀ P_p[k+1]⁻¹  ->  C ᵀ = solve(P_p[k+1], F P_f[k])
        C = np.linalg.solve(P_p[k + 1], Fs[k + 1] @ P_f[k]).T
        s_s[k] = s_f[k] + C @ (s_s[k + 1] - s_p[k + 1])
    return s_s[:, :2]


def smooth_trajectory(
    t,
    xy,
    calib: CourtCalibration,
    *,
    max_gap_s: float = 0.5,
    accel_sigma: float = 4.0,
    meas_noise_px: float | None = None,
    noise_floor_px: float = 0.1,
    noise_fallback_px: float = 2.0,
    min_noise_samples: int = 20,
    max_speed: float = 8.0,
    jump_sigmas: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], float]:
    """Suaviza la trayectoria `xy` (N, 2) en metros (NaN = ausente) muestreada en `t` (N,) segundos.

    Devuelve `(positions, interpolated, segments, noise_px)`; ver `SmoothedTrack`. `accel_sigma` (m/s^2·√s) fija la
    fuerza del suavizado (más alto = sigue más a la entrada); `meas_noise_px=None` estima el ruido de los datos
    (si no hay triples suficientes usa `noise_fallback_px` y avisa con un `UserWarning`).

    Un valor no finito (NaN o inf) en `xy` cuenta como ausente: si cae dentro de un tramo sale rellenado y marcado
    en `interpolated`. Un tramo de un solo observado se devuelve tal cual."""
    if max_gap_s < 0:
        raise ValueError("max_gap_s debe ser >= 0")
    if accel_sigma <= 0:
        raise ValueError("accel_sigma debe ser > 0")
    if meas_noise_px is not None and meas_noise_px <= 0:
        raise ValueError("meas_noise_px debe ser > 0")
    if noise_floor_px <= 0:
        raise ValueError("noise_floor_px debe ser > 0")
    if jump_sigmas <= 0:
        raise ValueError("jump_sigmas debe ser > 0")
    if max_speed <= 0:
        raise ValueError("max_speed debe ser > 0")
    t = np.asarray(t, float)
    z = np.asarray(xy, float)
    if t.ndim != 1 or z.shape != (len(t), 2):
        raise ValueError("t debe ser (N,) y xy (N, 2)")
    if len(t) > 1 and not (np.diff(t) > 0).all():
        raise ValueError("t debe ser estrictamente creciente")

    n = len(t)
    out = np.full((n, 2), np.nan)
    interp = np.zeros(n, bool)
    obs = np.flatnonzero(np.isfinite(z).all(axis=1))
    if len(obs) == 0:
        return out, interp, [], float(noise_fallback_px if meas_noise_px is None else meas_noise_px)
    period = float(np.median(np.diff(t))) if n > 1 else 1.0

    zo = z[obs]
    to = t[obs]
    # tolerancia relativa al periodo: `detections_io` redondea `t` a 6 decimales (0,5 s exactos deben rellenarse)
    tol = 1e-3 * period
    # 2. cortes por hueco largo (en tiempo real)
    cut_gap = (np.diff(to) - period) > max_gap_s + tol
    # 3. escala del ruido (una sola vez, sobre la entrada)
    uv = calib.to_image(zo)
    if meas_noise_px is None:
        sigma = _noise_scale(t, uv, obs, cut_gap, period, noise_floor_px, noise_fallback_px, min_noise_samples)
    else:
        sigma = float(meas_noise_px)
    # 4. covarianza de medida
    J = _ground_jacobian(calib, zo)
    Ro = np.einsum("nij,nkj->nik", J, J) * sigma**2

    def cuts(keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cortes por hueco (2) y por salto imposible (5, sin los que ya son de hueco) entre los observados `keep`."""
        tk, zk, Rk = to[keep], zo[keep], Ro[keep]
        c_gap = (np.diff(tk) - period) > max_gap_s + tol
        c_jump = np.zeros(len(tk) - 1, bool)
        if len(tk) > 1:
            d = zk[1:] - zk[:-1]
            dist = np.linalg.norm(d, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                u = np.where(dist[:, None] > 0, d / dist[:, None], 0.0)
            sd = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u, Rk[1:] + Rk[:-1], u), 0.0))
            c_jump = (dist > max_speed * np.diff(tk) + jump_sigmas * sd) & ~c_gap
        return c_gap, c_jump

    # 5b. islas: tramo corto (<= max_gap_s) con salto a ambos lados; sus observaciones se descartan y se repite
    keep = np.ones(len(obs), bool)
    while True:
        c_gap, c_jump = cuts(keep)
        kt, kk = to[keep], np.flatnonzero(keep)
        drop = []
        for a, b in _split(c_gap | c_jump):
            if a > 0 and c_jump[a - 1] and b < len(kt) - 1 and c_jump[b] and (kt[b] - kt[a]) + period <= max_gap_s + tol:
                drop.extend(kk[a : b + 1])
        if not drop:
            break
        keep[drop] = False
    obs, to, zo, Ro = obs[keep], to[keep], zo[keep], Ro[keep]
    cut = np.logical_or(*cuts(np.ones(len(obs), bool)))

    segments: list[tuple[int, int]] = []
    for a, b in _split(cut):
        k0, k1 = int(obs[a]), int(obs[b])
        segments.append((k0, k1))
        if k0 == k1:
            out[k0] = z[k0]
            continue
        sl = slice(k0, k1 + 1)
        m = k1 - k0 + 1
        observed = np.zeros(m, bool)
        observed[obs[a : b + 1] - k0] = True
        Rfull = np.zeros((m, 2, 2))
        Rfull[obs[a : b + 1] - k0] = Ro[a : b + 1]
        out[sl] = _rts(t[sl], z[sl], observed, Rfull, accel_sigma)
        interp[sl] = ~observed
    return out, interp, segments, sigma


def smooth_tracks(track: PlayerTrack, calib: CourtCalibration, **params) -> SmoothedTrack:
    """Aplica `smooth_trajectory` a cada jugador de `track` (parámetros: ver `smooth_trajectory`)."""
    positions, interpolated, segments, noise = {}, {}, {}, {}
    for pid, xy in track.positions.items():
        positions[pid], interpolated[pid], segments[pid], noise[pid] = smooth_trajectory(
            track.times, xy, calib, **params
        )
    return SmoothedTrack(
        times=np.array(track.times, float),
        frames=np.array(track.frames),
        positions=positions,
        interpolated=interpolated,
        segments=segments,
        noise_px=noise,
    )
