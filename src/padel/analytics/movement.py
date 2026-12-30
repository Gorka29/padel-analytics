"""Distancia recorrida y velocidad (media, máxima, p95) por jugador (T-011).

Consume las trayectorias suavizadas (`padel.tracking.smoothing.SmoothedTrack`, T-010) y sólo usa `numpy`.

**Velocidades horizontales en el suelo (m/s)**, estimadas del punto de apoyo suavizado; nunca 3D. La distancia es
la integral de la velocidad local con una **puerta de parada**: *un desplazamiento más lento que `gate_speed`
(por defecto 0,3 m/s) no suma distancia ni muestras de velocidad*. Así el ruido residual de un jugador parado no se
acumula como recorrido.

Método, por jugador y por tramo (nada cruza un corte de tramo):

1. Velocidad local: polinomio de orden `speed_order` ajustado por mínimos cuadrados a `x` e `y` en `t` real sobre
   una ventana centrada de `W` fotogramas (`window_s` segundos, `W` impar desde la mediana del periodo); la
   velocidad es la derivada en el centro. Los `W // 2` fotogramas de cada borde usan el polinomio de la primera o
   la última ventana completa.
2. Puerta: velocidad de una recta (orden 1) en la misma ventana; el fotograma está «en movimiento» si su módulo
   es >= `gate_speed`.
3. Distancia = integral (trapecios) de `|v|` en los fotogramas en movimiento; tiempo = `t_fin - t_ini` del tramo.
4. Máx. y p95: sólo fotogramas en movimiento y con ventana completa dentro del tramo (no los bordes).
5. Tramos más cortos que la ventana: una recta a todo el tramo da velocidad y puerta constantes; suman tiempo y
   distancia pero ninguna muestra. Un tramo de un fotograma no suma nada.

Límite conocido (movimiento rápido con giros): la ventana de 1,5 s suaviza giros de menos de ~1 s y la puerta se
cierra en idas y vueltas cortas, así que la distancia puede quedar un 3-8 % por debajo y máx./p95 hasta un 8 % por
debajo en jugadores muy móviles. La distancia también puede **pasarse**: hasta +4,83 % dentro de los puntos de los
partidos 0–9 de `build_match(preserve=True)`, donde los jugadores arrancan y paran en seco (la causa probable, no
medida, es el ajuste cúbico). Con jugadores reales no está medido.

**Máscara (T-308).** `player_movement(mask=…)` cuenta sólo esos fotogramas. La integral por trapecios es una suma por
fotograma (cada uno pesa la mitad de sus dos intervalos vecinos, sin salir del tramo): se suman los de la máscara, con
la velocidad y la puerta calculadas sobre la trayectoria completa, así que máscara + complementaria = partido entero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from padel.analytics.play_map import check_mask
from padel.tracking.smoothing import SmoothedTrack


@dataclass(frozen=True)
class MovementStats:
    distance_m: float
    time_s: float
    mean_speed: float | None  # m/s, distance_m / time_s
    max_speed: float | None  # m/s, sólo fotogramas en movimiento con ventana completa
    p95_speed: float | None  # m/s, ídem
    n_speed_samples: int
    n_segments: int
    n_interpolated: int


@dataclass(frozen=True)
class MovementReport:
    window_s: float
    speed_order: int
    gate_speed: float  # m/s
    players: dict[str, MovementStats]


def _window_size(sm: SmoothedTrack, window_s: float, speed_order: int, gate_speed: float) -> int:
    if not (np.isfinite(window_s) and window_s > 0):
        raise ValueError(f"window_s debe ser finito y > 0, no {window_s}")
    if speed_order < 1:
        raise ValueError(f"speed_order debe ser >= 1, no {speed_order}")
    if not gate_speed >= 0:
        raise ValueError(f"gate_speed debe ser >= 0, no {gate_speed}")
    times = np.asarray(sm.times, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("sm.times debe ser finito y estrictamente creciente")
    if len(times) < 2:
        # Sin periodo medible no hay ventana en fotogramas; el resultado no se usa (no hay tramos con muestras).
        return 2 * round(window_s / 2) + 1
    period = float(np.median(np.diff(sm.times)))
    w = 2 * round(window_s / (2 * period)) + 1
    if w < speed_order + 2:
        raise ValueError(f"ventana de {w} fotogramas insuficiente para orden {speed_order} (mínimo {speed_order + 2})")
    return w


def _vander(tau: np.ndarray, order: int) -> np.ndarray:
    return tau[..., None] ** np.arange(order + 1)


def _fit_windows(t: np.ndarray, xy: np.ndarray, w: int, order: int, half: float) -> np.ndarray:
    """Coeficientes (nw, order+1, 2) del ajuste en cada ventana, con tau = (t - t_centro) / half."""
    tw = sliding_window_view(t, w)  # (nw, w)
    yw = np.moveaxis(sliding_window_view(xy, w, axis=0), 2, 1)  # (nw, w, 2)
    tau = (tw - tw[:, w // 2 : w // 2 + 1]) / half
    v = _vander(tau, order)  # (nw, w, p+1)
    vt = np.swapaxes(v, 1, 2)
    return np.linalg.solve(vt @ v, vt @ yw)


def _window_velocity(t: np.ndarray, xy: np.ndarray, w: int, order: int, half: float) -> np.ndarray:
    """Velocidad (n, 2) de un tramo de n >= w fotogramas: centro de cada ventana y polinomio de borde en los bordes."""
    n, h = len(t), w // 2
    c = _fit_windows(t, xy, w, order, half)
    vel = np.empty((n, 2))
    vel[h : n - h] = c[:, 1, :] / half

    def deriv(coef: np.ndarray, tau: np.ndarray) -> np.ndarray:
        m = np.arange(1, order + 1)
        return (coef[None, m, :] * m[None, :, None] * tau[:, None, None] ** (m - 1)[None, :, None]).sum(1) / half

    vel[:h] = deriv(c[0], (t[:h] - t[h]) / half)
    vel[n - h :] = deriv(c[-1], (t[n - h :] - t[n - 1 - h]) / half)
    return vel


def _line_velocity(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Pendiente (2,) de la recta de mínimos cuadrados de todo el tramo."""
    tc = t - t.mean()
    return (tc[:, None] * (xy - xy.mean(axis=0))).sum(0) / (tc @ tc)


def speed_profile(
    sm: SmoothedTrack, pid: str, *, window_s: float = 1.5, speed_order: int = 3, gate_speed: float = 0.3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perfil de velocidad horizontal en el suelo del jugador `pid`.

    Devuelve `(speed, moving, sample)`: `speed` (N,) en m/s (NaN fuera de tramos y en tramos de un fotograma),
    `moving` (N,) bool (módulo de la recta local >= `gate_speed`) y `sample` (N,) bool (en movimiento y con ventana
    completa dentro del tramo: los fotogramas que cuentan para máx./p95). Un desplazamiento más lento que
    `gate_speed` no cuenta como movimiento."""
    w = _window_size(sm, window_s, speed_order, gate_speed)
    h = w // 2
    t_all, pos = np.asarray(sm.times, float), sm.positions[pid]
    n_all = len(t_all)
    speed = np.full(n_all, np.nan)
    moving = np.zeros(n_all, bool)
    sample = np.zeros(n_all, bool)
    for k0, k1 in sm.segments[pid]:
        t, xy = t_all[k0 : k1 + 1], pos[k0 : k1 + 1]
        if not np.isfinite(xy).all():
            raise ValueError(f"tramo ({k0}, {k1}) de {pid} con posiciones no finitas")
        n = len(t)
        if n < 2:
            continue
        if n < w:
            v = np.linalg.norm(_line_velocity(t, xy))
            speed[k0 : k1 + 1] = v
            moving[k0 : k1 + 1] = v >= gate_speed
            continue
        half = window_s / 2
        v = np.linalg.norm(_window_velocity(t, xy, w, speed_order, half), axis=1)
        g = np.linalg.norm(_window_velocity(t, xy, w, 1, half), axis=1)
        speed[k0 : k1 + 1] = v
        mv = g >= gate_speed
        moving[k0 : k1 + 1] = mv
        full = np.zeros(n, bool)
        full[h : n - h] = True
        sample[k0 : k1 + 1] = mv & full
    return speed, moving, sample


def _masked_totals(t: np.ndarray, speed, moving, segments, mask: np.ndarray) -> tuple[float, float, int]:
    """`(distancia, tiempo, tramos con algún fotograma)` de los fotogramas de `mask`."""
    dist = time = 0.0
    n_segments = 0
    for k0, k1 in segments:
        inside = mask[k0 : k1 + 1]
        n_segments += bool(inside.any())
        if k1 <= k0:
            continue
        half = np.diff(t[k0 : k1 + 1]) / 2
        w = np.zeros(k1 - k0 + 1)
        w[:-1] += half
        w[1:] += half
        g = np.where(moving[k0 : k1 + 1], speed[k0 : k1 + 1], 0.0)
        dist += float(np.sum((g * w)[inside]))
        time += float(w[inside].sum())
    return dist, time, n_segments


def player_movement(
    sm: SmoothedTrack, *, window_s: float = 1.5, speed_order: int = 3, gate_speed: float = 0.3, mask=None
) -> MovementReport:
    """Estadísticas de movimiento por jugador (distancia, tiempo, velocidad media, máx. y p95).

    Velocidades en m/s, horizontales en el suelo, estimadas del punto de apoyo suavizado; nunca 3D. Un
    desplazamiento más lento que `gate_speed` no suma distancia ni muestras; máx./p95 excluyen los fotogramas
    parados y los bordes de tramo (`None` sin muestras); los tramos más cortos que la ventana no dan muestras. Los
    fotogramas ausentes no suman nada (un hueco largo corta el tramo y no se cruza); los interpolados sí cuentan y
    `n_interpolated` dice cuántos hubo. Límite conocido: en movimiento rápido con giros de menos de ~1 s la
    distancia y las velocidades máximas se subestiman (ver docstring del módulo).

    `mask` (T-308): bool `(N,)`; con ella sólo cuentan esos fotogramas (distancia, tiempo, muestras, tramos tocados e
    interpolados). `None` = todos."""
    t = np.asarray(sm.times, float)
    if mask is not None:
        mask = check_mask(mask, len(t))
    players: dict[str, MovementStats] = {}
    for pid in sm.positions:
        speed, moving, sample = speed_profile(
            sm, pid, window_s=window_s, speed_order=speed_order, gate_speed=gate_speed
        )
        dist = time = 0.0
        n_segments = len(sm.segments[pid])
        interpolated = sm.interpolated[pid]
        if mask is not None:
            dist, time, n_segments = _masked_totals(t, speed, moving, sm.segments[pid], mask)
            sample = sample & mask
            interpolated = interpolated & mask
        else:
            for k0, k1 in sm.segments[pid]:
                if k1 <= k0:
                    continue
                g = np.where(moving[k0 : k1 + 1], speed[k0 : k1 + 1], 0.0)
                tt = t[k0 : k1 + 1]
                dist += float(np.sum(0.5 * (g[:-1] + g[1:]) * np.diff(tt)))
                time += float(tt[-1] - tt[0])
        vals = speed[sample]
        players[pid] = MovementStats(
            distance_m=dist,
            time_s=time,
            mean_speed=dist / time if time > 0 else None,
            max_speed=float(vals.max()) if len(vals) else None,
            p95_speed=float(np.percentile(vals, 95)) if len(vals) else None,
            n_speed_samples=len(vals),
            n_segments=n_segments,
            n_interpolated=int(interpolated.sum()),
        )
    return MovementReport(window_s, speed_order, gate_speed, players)
