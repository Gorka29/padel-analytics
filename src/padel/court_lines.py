"""Refinado de la calibración por las líneas pintadas de la pista y aviso de cámara movida (T-111).

Dos piezas de numpy/scipy sobre imágenes en gris (lado detect/calibración; `analytics` y `tracking`
no las importan, y este módulo no importa el simulador ni nada de `detection/`):

- `refine_calibration`: desde una calibración manual (clics), proyecta las líneas conocidas del suelo
  (fondos, saque, central, laterales; nunca la red), busca el borde blanco a lo largo de la normal de cada
  muestra y reajusta la homografía con pérdida robusta (Huber). Si una guarda falla devuelve la
  calibración de entrada intacta con `ok=False` y el motivo; nunca una a medias. No muta la entrada.
- `CameraMotionMonitor`: mide el desplazamiento de las mismas líneas contra su PROPIA referencia (sus
  primeras comprobaciones) con un periodo en segundos sobre el `t` real, y avisa una vez por evento.

Convención de píxel: el píxel de la fila `i`, columna `j` tiene su centro en `(u, v) = (j, i)` y cubre
`[j-½, j+½] × [i-½, i+½]`; el muestreo es `map_coordinates(gray, [v, u], order=1)` sin desplazar medio
píxel. La homografía guardada sigue siendo imagen→pista (`CourtCalibration.H_img2court`); el ajuste
trabaja internamente con su inversa (pista→imagen).

Supuestos: suelo plano, líneas de 5 cm centradas en la geometría de `court.py`, imagen en gris con las líneas
más claras que el suelo. Unidades: píxeles, metros y segundos (`t`).

Distorsión de lente (T-271, ADR-034): con `calib.k1 ≠ 0` se usa el modelo radial de `court.py`. Las muestras de
las líneas se proyectan con `distort_points` (curvas) y la medida es en píxeles REALES; el ajuste trabaja en el
espacio sin distorsión (donde las líneas son rectas y vive la homografía) con el residuo expresado en píxeles
reales, y reajusta `k1` junto con la homografía (9 parámetros; con `k1 = 0` el camino es el de siempre, 8
parámetros y sin distorsión, bit a bit). El monitor usa muestras curvas y no toca `k1`.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from padel.court import COURT_LINES, K1_BOUND, CourtCalibration, distort_points, undistort_points

Segment = tuple[tuple[float, float], tuple[float, float]]

_NAMES = ("back_near", "side_right", "back_far", "side_left", "net", "service_near", "service_far",
          "center")
# La red no está pintada en el suelo: no es una línea del refinado.
FLOOR_LINES: Mapping[str, Segment] = MappingProxyType({
    n: seg for n, seg in zip(_NAMES, COURT_LINES, strict=True) if n != "net"})
# σ_min/σ_max mínimo del jacobiano normalizado: los degenerados de rango 7 miden ~5e-8, los bien
# condicionados ~6e-2 (medido); 1e-4 deja margen a ambos lados.
MIN_SV_RATIO = 1e-4
_GAIN_H_PX = 0.01  # paso (px reales) de las diferencias centrales de `undistort_points`
_NORMAL_EPS_M = 1e-3  # paso (m) para la tangente de la línea curva en la imagen

LINE_HALF_WIDTH_M = 0.025  # las líneas miden 5 cm
PROFILE_STEP_PX = 0.25
EXCLUDE_NEAR_M = 0.30  # sin muestras a menos de esto de un cruce, una T o un extremo
BG_BAND_PX = 1.5  # banda de cada extremo del perfil para el fondo y el ruido local
MIN_CONTRAST = 5.0  # niveles de gris
PASSES = ((12.0, 1.0), (6.0, 0.5), (5.0, 0.3), (5.0, 0.3))  # (R px, f_scale px)
_GRID = np.array([(x, y) for x in np.arange(0.0, 10.01, 0.5) for y in np.arange(0.0, 20.01, 0.5)])


# ---------------------------------------------------------------------------------------------
# Muestras y perfiles
# ---------------------------------------------------------------------------------------------


@dataclass
class _Samples:
    pts: np.ndarray  # (N, 2) puntos de la recta proyectada (px)
    normal: np.ndarray  # (N, 2) normal unitaria a la recta proyectada
    hw: np.ndarray  # (N,) semiventana del perfil (px)
    wesp: np.ndarray  # (N,) ancho proyectado esperado de la línea (px)
    line: np.ndarray  # (N,) índice de línea
    lhom: np.ndarray  # (N, 3) la línea en coordenadas de pista (homogéneas)
    names: tuple[str, ...] = field(default_factory=tuple)
    # Con lente: píxeles sin distorsión a lo largo de la normal de la recta por píxel real a lo largo de
    # `normal`; `None` sin lente (camino de siempre).
    gain: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.pts)


def _orient(Hc2i: np.ndarray) -> np.ndarray:
    """Homografía pista→imagen con el signo en que los puntos delante de la cámara tienen w > 0."""
    return -Hc2i if (Hc2i @ np.array([5.0, 10.0, 1.0]))[2] < 0 else Hc2i


def _project(Hc2i: np.ndarray, g: np.ndarray):
    ph = np.c_[g, np.ones(len(g))] @ Hc2i.T
    w = ph[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return ph[:, :2] / w[:, None], w


def _dist_to_segment(g: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    t = np.clip(((g - a) @ d) / (d @ d), 0.0, 1.0)
    return np.linalg.norm(g - (a + t[:, None] * d), axis=1)


def _proj_lens(Hc2i: np.ndarray, g: np.ndarray, k1: float, size: tuple[int, int]):
    """Pista → píxel real (con `k1`); `ok` = delante de la cámara y finito."""
    uv, w = _project(Hc2i, g)
    ok = (w > 1e-9) & np.isfinite(uv).all(axis=1)
    out = np.full_like(uv, np.nan)
    if ok.any():
        out[ok] = distort_points(uv[ok], k1, size)
    return out, ok & np.isfinite(out).all(axis=1)


def _make_samples_lens(Hc2i: np.ndarray, lines: Mapping[str, Segment], step_px: float,
                       shape: tuple[int, int], R: float, k1: float) -> _Samples:
    """`_make_samples` con distorsión radial `k1` (T-271, §2.3 del diseño): muestras sobre la línea curva."""
    Hh, Ww = shape
    size = (Ww, Hh)
    Hc2i = _orient(Hc2i)
    Mt = np.linalg.inv(Hc2i).T
    names = tuple(lines)
    segs = [(np.array(a, float), np.array(b, float)) for a, b in lines.values()]
    cols: dict[str, list] = {k: [] for k in ("pts", "normal", "hw", "wesp", "line", "lhom", "gain")}
    t_dense = np.linspace(0.0, 1.0, 801)
    eps, hg = _NORMAL_EPS_M, _GAIN_H_PX
    for li, (a, b) in enumerate(segs):
        ud, okd = _proj_lens(Hc2i, a + t_dense[:, None] * (b - a), k1, size)
        if okd.sum() < 2:
            continue
        ud, td = ud[okd], t_dense[okd]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ud, axis=0), axis=1))]
        total = arc[-1]
        n = int(total // step_px)
        if n < 1:
            continue
        t_s = np.interp((np.arange(n) + 0.5) * total / n, arc, td)
        g = a + t_s[:, None] * (b - a)
        keep = np.minimum(np.linalg.norm(g - a, axis=1), np.linalg.norm(g - b, axis=1)) >= EXCLUDE_NEAR_M
        for lj, (c, d) in enumerate(segs):
            if lj != li:
                keep &= _dist_to_segment(g, c, d) >= EXCLUDE_NEAR_M
        lhom = np.cross(np.r_[a, 1.0], np.r_[b, 1.0])
        m = Mt @ lhom
        n_u = m[:2] / np.hypot(m[0], m[1])  # normal de la recta en el espacio sin distorsión
        d_u = (b - a) / np.linalg.norm(b - a)
        perp = np.array([-d_u[1], d_u[0]]) * LINE_HALF_WIDTH_M
        pts, ok0 = _proj_lens(Hc2i, g, k1, size)
        tp, okp = _proj_lens(Hc2i, g + eps * d_u, k1, size)
        tm, okm = _proj_lens(Hc2i, g - eps * d_u, k1, size)
        tang = tp - tm
        with np.errstate(invalid="ignore", divide="ignore"):
            tang = tang / np.linalg.norm(tang, axis=1, keepdims=True)
        n_d = np.c_[-tang[:, 1], tang[:, 0]]
        n_d = np.where(((n_d @ n_u) < 0)[:, None], -n_d, n_d)
        pp, okpp = _proj_lens(Hc2i, g + perp, k1, size)
        pm, okpm = _proj_lens(Hc2i, g - perp, k1, size)
        wesp = np.abs(((pp - pm) * n_d).sum(axis=1))
        hw = wesp / 2.0 + 2.0
        ext = (R + hw)[:, None] * n_d
        lo, hi = pts - ext, pts + ext
        with np.errstate(invalid="ignore"):
            inside = ((lo >= 0) & (hi >= 0) & (lo <= [Ww - 1, Hh - 1]) & (hi <= [Ww - 1, Hh - 1])).all(axis=1)
        with np.errstate(invalid="ignore"):
            su = undistort_points(pts + hg * n_d, k1, size) - undistort_points(pts - hg * n_d, k1, size)
        gain = (su @ n_u) / (2.0 * hg)
        with np.errstate(invalid="ignore"):
            keep &= (ok0 & okp & okm & okpp & okpm & inside & np.isfinite(wesp) & np.isfinite(n_d).all(axis=1)
                     & np.isfinite(gain) & (gain > 0))
        if not keep.any():
            continue
        k = int(keep.sum())
        cols["pts"].append(pts[keep])
        cols["normal"].append(n_d[keep])
        cols["hw"].append(hw[keep])
        cols["wesp"].append(wesp[keep])
        cols["line"].append(np.full(k, li))
        cols["lhom"].append(np.tile(lhom, (k, 1)))
        cols["gain"].append(gain[keep])
    if not cols["pts"]:
        z = np.zeros((0, 2))
        return _Samples(z, z, np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros((0, 3)), names,
                        np.zeros(0))
    return _Samples(**{k: np.concatenate(v) for k, v in cols.items()}, names=names)


def _make_samples(Hc2i: np.ndarray, lines: Mapping[str, Segment], step_px: float,
                  shape: tuple[int, int], R: float, k1: float = 0.0) -> _Samples:
    """Muestras de las líneas con la `H` pista→imagen dada (ver el diseño T-111, §2.2).

    Se excluyen los puntos a < 0,30 m de otra línea o de su extremo, los detrás de la cámara y aquellos
    cuyo perfil completo (`±(R + hw)` a lo largo de la normal) no cabe en la imagen. Con `k1 ≠ 0` las
    muestras son las de la línea curva (`_make_samples_lens`).
    """
    if k1 != 0.0:
        return _make_samples_lens(Hc2i, lines, step_px, shape, R, k1)
    Hh, Ww = shape
    Hc2i = _orient(Hc2i)
    Mt = np.linalg.inv(Hc2i).T
    names = tuple(lines)
    segs = [(np.array(a, float), np.array(b, float)) for a, b in lines.values()]
    cols: dict[str, list] = {k: [] for k in ("pts", "normal", "hw", "wesp", "line", "lhom")}
    t_dense = np.linspace(0.0, 1.0, 801)
    for li, (a, b) in enumerate(segs):
        gd = a + t_dense[:, None] * (b - a)
        uv, w = _project(Hc2i, gd)
        good = (w > 1e-9) & np.isfinite(uv).all(axis=1)
        if good.sum() < 2:
            continue
        uv, td = uv[good], t_dense[good]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))]
        total = arc[-1]
        n = int(total // step_px)
        if n < 1:
            continue
        t_s = np.interp((np.arange(n) + 0.5) * total / n, arc, td)
        g = a + t_s[:, None] * (b - a)
        keep = np.minimum(np.linalg.norm(g - a, axis=1), np.linalg.norm(g - b, axis=1)) >= EXCLUDE_NEAR_M
        for lj, (c, d) in enumerate(segs):
            if lj != li:
                keep &= _dist_to_segment(g, c, d) >= EXCLUDE_NEAR_M
        lhom = np.cross(np.r_[a, 1.0], np.r_[b, 1.0])
        m = Mt @ lhom
        nrm = m[:2] / np.hypot(m[0], m[1])
        d_u = (b - a) / np.linalg.norm(b - a)
        perp = np.array([-d_u[1], d_u[0]]) * LINE_HALF_WIDTH_M
        pp, wp = _project(Hc2i, g + perp)
        pm, wm = _project(Hc2i, g - perp)
        wesp = np.abs((pp - pm) @ nrm)
        pts, w_s = _project(Hc2i, g)
        hw = wesp / 2.0 + 2.0
        ext = (R + hw)[:, None] * nrm[None]
        lo, hi = pts - ext, pts + ext
        inside = ((lo >= 0) & (hi >= 0) & (lo <= [Ww - 1, Hh - 1]) & (hi <= [Ww - 1, Hh - 1])).all(axis=1)
        keep &= (w_s > 1e-9) & (wp > 1e-9) & (wm > 1e-9) & inside & np.isfinite(wesp)
        if not keep.any():
            continue
        k = int(keep.sum())
        cols["pts"].append(pts[keep])
        cols["normal"].append(np.tile(nrm, (k, 1)))
        cols["hw"].append(hw[keep])
        cols["wesp"].append(wesp[keep])
        cols["line"].append(np.full(k, li))
        cols["lhom"].append(np.tile(lhom, (k, 1)))
    if not cols["pts"]:
        z = np.zeros((0, 2))
        return _Samples(z, z, np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros((0, 3)), names)
    return _Samples(**{k: np.concatenate(v) for k, v in cols.items()}, names=names)


def _measure(gray: np.ndarray, S: _Samples, R: float, min_contrast: float = MIN_CONTRAST) -> np.ndarray:
    """Centro del perfil (px, con signo, a lo largo de la normal) de cada muestra; NaN si no se acepta.

    El perfil va de `-(R + hw)` a `R + hw` (paso 0,25 px, bilineal). Fondo = mediana de los 1,5 px de cada
    extremo; ruido local = 1,4826·MAD de esos valores. Se acepta si el pico (en `|s| ≤ R`) alcanza
    `max(4·ruido, min_contrast)`; el centro es el centroide en la ventana `hw` (3 iteraciones) y se
    rechaza si cae fuera de `|s| ≤ R`, si fuera de `hw + 1` algo supera la mitad del pico (un solo pico:
    cinta de la red, ropa blanca, cruces) o si el ancho a media altura supera `2,5·(wesp + 2)`.
    """
    N = len(S)
    out = np.full(N, np.nan)
    if N == 0:
        return out
    K = int(np.ceil((R + S.hw.max()) / PROFILE_STEP_PX))
    s = np.arange(-K, K + 1) * PROFILE_STEP_PX
    u = S.pts[:, 0, None] + s[None] * S.normal[:, 0, None]
    v = S.pts[:, 1, None] + s[None] * S.normal[:, 1, None]
    g32 = np.asarray(gray, dtype=np.float32)
    prof = map_coordinates(g32, [v.ravel(), u.ravel()], order=1, mode="nearest").reshape(N, -1)
    prof = prof.astype(np.float64)
    ext = (R + S.hw)[:, None]
    a = np.abs(s)[None]
    valid = a <= ext
    ends = valid & (a >= ext - BG_BAND_PX)
    ends_vals = np.where(ends, prof, np.nan)
    bg = np.nanmedian(ends_vals, axis=1)
    noise = 1.4826 * np.nanmedian(np.abs(ends_vals - bg[:, None]), axis=1)
    f = np.where(valid, prof - bg[:, None], 0.0)
    search = a <= R
    fs = np.where(search, f, -np.inf)
    i0 = fs.argmax(axis=1)
    peak = fs[np.arange(N), i0]
    c = s[i0].copy()
    ok = peak >= np.maximum(4.0 * noise, min_contrast)
    hw = S.hw[:, None]
    for _ in range(3):
        win = valid & (np.abs(s[None] - c[:, None]) <= hw)
        den = (f * win).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(den > 0, (s[None] * f * win).sum(axis=1) / den, np.nan)
    ok &= np.isfinite(c) & (np.abs(c) <= R)
    half = 0.5 * peak[:, None]
    with np.errstate(invalid="ignore"):
        outside = valid & (np.abs(s[None] - c[:, None]) > hw + 1.0) & (f > half)
        win = valid & (np.abs(s[None] - c[:, None]) <= hw)
        fwhm = ((f >= half) & win).sum(axis=1) * PROFILE_STEP_PX
    ok &= ~outside.any(axis=1) & (fwhm <= 2.5 * (S.wesp + 2.0))
    out[ok] = c[ok]
    return out


# ---------------------------------------------------------------------------------------------
# Refinado
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RefineReport:
    """Resultado del refinado. `ok=False` ⇒ la calibración devuelta es la de entrada, intacta."""

    ok: bool
    reason: str
    samples_per_line: dict[str, int]
    accept_fraction: float
    rms_px: float
    max_shift_m: float
    passes: int


def _grid_shift(Hold: np.ndarray, Hnew: np.ndarray) -> float:
    """Máx. (m) sobre la rejilla de 0,5 m entre un punto proyectado con `Hold` y devuelto a la pista con `Hnew`."""
    img, _ = _project(_orient(Hold), _GRID)
    ph = np.c_[img, np.ones(len(img))] @ np.linalg.inv(Hnew).T
    back = ph[:, :2] / ph[:, 2:3]
    return float(np.linalg.norm(back - _GRID, axis=1).max())


def _grid_shift_lens(Hold: np.ndarray, kold: float, Hnew: np.ndarray, knew: float,
                     size: tuple[int, int]) -> float:
    """`_grid_shift` con lente: la rejilla se lleva a la imagen real con `(Hold, kold)` y se devuelve a la
    pista con `(Hnew, knew)`. Ignora los `NaN`; si todos lo son, `inf` (falla cerrada)."""
    img, _ = _project(_orient(Hold), _GRID)
    real = distort_points(img, kold, size)
    und = undistort_points(real, knew, size)
    ph = np.c_[und, np.ones(len(und))] @ np.linalg.inv(Hnew).T
    with np.errstate(divide="ignore", invalid="ignore"):
        back = ph[:, :2] / ph[:, 2:3]
    d = np.linalg.norm(back - _GRID, axis=1)
    d = d[np.isfinite(d)]
    return float(d.max()) if len(d) else float("inf")


def _h_of(Hbase: np.ndarray, p: np.ndarray) -> np.ndarray:
    P = np.zeros(9)
    P[:8] = p
    return Hbase @ (np.eye(3) + P.reshape(3, 3))


def _residuals(p: np.ndarray, Hbase: np.ndarray, lhom: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distancia con signo (px) de cada punto detectado a la recta imagen de su línea con `H(p)`."""
    Mt = np.linalg.inv(_h_of(Hbase, p)).T
    m = lhom @ Mt.T
    num = m[:, 0] * q[:, 0] + m[:, 1] * q[:, 1] + m[:, 2]
    return num / np.hypot(m[:, 0], m[:, 1])


def _residuals_lens(p: np.ndarray, Hbase: np.ndarray, lhom: np.ndarray, q_d: np.ndarray, gain: np.ndarray,
                    kcur: float, size: tuple[int, int]) -> np.ndarray:
    """Residuo con lente: distancia a la recta `H(p[:8])` en el espacio sin distorsión (con `kcur + p[8]`),
    dividida por `gain` para expresarla en píxeles reales de la imagen."""
    return _residuals(p[:8], Hbase, lhom, undistort_points(q_d, kcur + p[8], size)) / gain


def _check_gray(gray, calib: CourtCalibration) -> np.ndarray:
    g = np.asarray(gray)
    if g.ndim != 2:
        raise ValueError(f"la imagen debe ser 2D en gris; recibida con forma {g.shape}")
    if calib.image_size is not None and g.shape != (calib.image_size[1], calib.image_size[0]):
        raise ValueError(
            f"la imagen tiene tamaño (alto, ancho) = {g.shape}, la calibración (ancho, alto) = "
            f"{tuple(calib.image_size)}")
    if not np.isfinite(g).all():
        raise ValueError("la imagen contiene valores no finitos (NaN o inf)")
    return g


def _families(names: tuple[str, ...], lines: Mapping[str, Segment], ids) -> tuple[int, int]:
    """Nº de líneas de `ids` paralelas a x y paralelas a y en la pista."""
    horiz = vert = 0
    for i in ids:
        (x0, y0), (x1, y1) = lines[names[i]]
        if abs(y1 - y0) < 1e-9:
            horiz += 1
        if abs(x1 - x0) < 1e-9:
            vert += 1
    return horiz, vert


def _reject_view(calib: CourtCalibration) -> None:
    """La vista sin distorsión de T-270 (`calib.lens`) no sirve para las líneas: hay que usar la original."""
    if getattr(calib, "lens", None) is not None:
        raise ValueError("vista sin distorsión: pasa la calibración original")


def refine_calibration(
    gray: np.ndarray,
    calib: CourtCalibration,
    *,
    lines: Mapping[str, Segment] = FLOOR_LINES,
    step_px: float = 4.0,
    min_contrast: float = MIN_CONTRAST,
    min_samples_per_line: int = 20,
    min_accept_fraction: float = 0.6,
    max_shift_m: float = 1.0,
) -> tuple[CourtCalibration, RefineReport]:
    """Reajusta la homografía de `calib` con las líneas pintadas visibles en `gray` (ver el módulo).

    Cuatro pasadas `(R, f_scale)` = (12, 1,0), (6, 0,5), (5, 0,3), (5, 0,3) px, remuestreando con la `H`
    nueva y parando antes si el cambio en la rejilla de 0,5 m entre pasadas es < 1 mm. Guardas (fallan
    cerradas): (G1) ≥ 4 líneas con ≥ `min_samples_per_line` muestras aceptadas, al menos dos de cada
    familia (paralelas a `x` y a `y`; 3+1 deja rango 7) y jacobiano bien condicionado (σ_min/σ_max >
    `MIN_SV_RATIO`); (G2) aceptadas / muestras dentro de la imagen
    ≥ `min_accept_fraction` en la última pasada; (G3) cambio máximo en la rejilla entre la entrada y el
    resultado ≤ `max_shift_m` (cota de producto: clics a más de ~1 m de error se rechazan aunque el ajuste
    converja). Si falla una devuelve `calib` (el mismo objeto, sin tocar) y `ok=False`.

    Una calibración con cámara ajustada con puntos de altura (`calib.pinhole`, T-047) se rechaza igual, antes de
    medir líneas.

    Con `calib.k1 ≠ 0` (T-271, ADR-034): muestras y medida sobre las líneas curvas en píxeles reales, ajuste en el
    espacio sin distorsión con el residuo en píxeles reales, y `k1` se reajusta junto con la homografía (9
    parámetros, `k1` acotado a `|k1| < K1_BOUND`). Fallan cerradas, además: `|k1|` de entrada o reajustado
    ≥ `K1_BOUND - 0,001`, rango < 9 y el cambio en el suelo (G3) medido a través de la imagen real con ambos `k1`.
    Devuelve `dataclasses.replace(calib, H_img2court=…, k1=…)` (la entrada no se modifica). Con `k1 = 0` no se
    libera `k1` (camino de T-111, bit a bit). `RefineReport` y los diagnósticos de la calibración
    (`radial_fit`, `reprojection_error_m`, `ground_error_1px_m`) siguen describiendo los clics: `radial_fit.k1`
    es el de los clics, no el devuelto.

    Raises:
        ValueError: `calib` es una vista sin distorsión (`calib.lens`, T-270); `gray` no es 2D, no casa con `calib.image_size` o tiene valores no finitos.
    """
    _reject_view(calib)
    gray = _check_gray(gray, calib)
    Hin = _orient(np.linalg.inv(calib.H_img2court))
    Hcur = Hin / Hin[2, 2]
    names = tuple(lines)
    per_line = dict.fromkeys(names, 0)
    accept_fraction = 0.0
    rms = float("nan")
    shift = float("nan")
    n_pass = 0

    def fail(reason: str) -> tuple[CourtCalibration, RefineReport]:
        return calib, RefineReport(False, reason, per_line, accept_fraction, rms, shift, n_pass)

    if calib.pinhole is not None:
        # la cámara y la homografía salen de los mismos clics: una `H` nueva no conserva la cámara (T-047)
        return fail("cámara ajustada con puntos de altura: el refinado por líneas no la reajusta todavía; calibra "
                    "sin puntos de altura para refinar")

    lens = calib.k1 != 0.0
    kcur = float(calib.k1)
    size = (gray.shape[1], gray.shape[0])
    if lens and abs(kcur) > K1_BOUND - 1e-3:
        return fail(f"k1 de entrada en la cota ({kcur:.3f}, cota {K1_BOUND}): calibración de partida sin fiar")

    for R, fscale in PASSES:
        S = _make_samples(Hcur, lines, step_px, gray.shape, R, kcur) if lens else \
            _make_samples(Hcur, lines, step_px, gray.shape, R)
        c = _measure(gray, S, R, min_contrast)
        acc = np.isfinite(c)
        if lens:  # puntos medidos fuera del dominio de la lente con el `k1` actual: no aceptados
            qa = np.where(acc[:, None], S.pts + np.nan_to_num(c)[:, None] * S.normal, 0.0)
            acc &= np.isfinite(undistort_points(qa, kcur, size)).all(axis=1)
        per_line = {n: int((acc & (S.line == i)).sum()) for i, n in enumerate(names)}
        accept_fraction = float(acc.sum() / max(len(S), 1))
        n_pass += 1
        good = [i for i, n in enumerate(names) if per_line[n] >= min_samples_per_line]
        if len(good) < 4:
            return fail(f"líneas insuficientes: {len(good)} con ≥ {min_samples_per_line} muestras "
                        f"aceptadas (mínimo 4); por línea {per_line}")
        horiz, vert = _families(names, lines, good)
        if horiz < 2 or vert < 2:
            # 3+ paralelas y 1 perpendicular dejan la homografía con rango 7 (tres rectas concurrentes
            # en el infinito): hacen falta ≥ 2 líneas de cada familia.
            return fail(f"líneas insuficientes: hacen falta ≥ 2 líneas de cada familia (paralelas a x: "
                        f"{horiz}, paralelas a y: {vert}) entre las detectadas {[names[i] for i in good]}")
        q = S.pts[acc] + c[acc, None] * S.normal[acc]
        lhom = S.lhom[acc]
        n_par = 9 if lens else 8
        try:
            if lens:
                gain = S.gain[acc]
                lb = np.r_[np.full(8, -np.inf), -K1_BOUND - kcur]
                ub = np.r_[np.full(8, np.inf), K1_BOUND - kcur]
                res = least_squares(_residuals_lens, np.zeros(9), args=(Hcur, lhom, q, gain, kcur, size),
                                    bounds=(lb, ub), loss="huber", f_scale=fscale, x_scale="jac")
            else:
                res = least_squares(_residuals, np.zeros(8), args=(Hcur, lhom, q), loss="huber",
                                    f_scale=fscale, x_scale="jac")
        except (ValueError, np.linalg.LinAlgError) as exc:
            return fail(f"el ajuste no converge: {exc}")
        if not np.isfinite(res.x).all():
            return fail("el ajuste no converge: parámetros no finitos")
        J = res.jac
        norms = np.linalg.norm(J, axis=0)
        if (norms <= 0).any():
            return fail("sistema mal condicionado: jacobiano con columnas nulas")
        sv = np.linalg.svd(J / norms, compute_uv=False)
        if len(sv) < n_par or sv[-1] / sv[0] <= MIN_SV_RATIO:
            return fail(f"sistema mal condicionado: jacobiano de rango < {n_par}")
        knew = kcur + float(res.x[8]) if lens else kcur
        if lens and abs(knew) > K1_BOUND - 1e-3:
            return fail(f"k1 en la cota del refinado: {knew:.3f} (cota {K1_BOUND}): distorsión mayor que "
                        "el modelo o clics erróneos")
        Hnew = _h_of(Hcur, res.x[:8])
        if not np.isfinite(Hnew).all() or abs(Hnew[2, 2]) < 1e-12:
            return fail("el ajuste no converge: homografía degenerada")
        Hnew = Hnew / Hnew[2, 2]
        if lens:
            r_fin = _residuals_lens(np.zeros(9), Hnew, lhom, q, gain, knew, size)
        else:
            r_fin = _residuals(np.zeros(8), Hnew, lhom, q)
        inl = np.abs(r_fin) < 1.0
        rms = float(np.sqrt(np.mean(r_fin[inl] ** 2))) if inl.any() else float("nan")
        step_change = _grid_shift_lens(Hcur, kcur, Hnew, knew, size) if lens else _grid_shift(Hcur, Hnew)
        Hcur = Hnew
        kcur = knew
        if n_pass >= 2 and step_change < 1e-3:
            break

    def total_shift() -> float:
        return _grid_shift_lens(Hin, float(calib.k1), Hcur, kcur, size) if lens else _grid_shift(Hin, Hcur)

    # La última pasada decide G2 con sus propios contadores (aceptadas / muestras dentro de la imagen).
    if accept_fraction < min_accept_fraction:
        shift = total_shift()
        return fail(f"fracción de muestras aceptadas baja: {accept_fraction:.2f} < {min_accept_fraction:.2f}"
                    " (clics muy lejos de las líneas o líneas ocluidas)")
    shift = total_shift()
    if shift > max_shift_m:
        return fail(f"cambio en el suelo excesivo: {shift:.2f} m > {max_shift_m:.2f} m")
    Hi2c = np.linalg.inv(Hcur)
    if lens:
        refined = dataclasses.replace(calib, H_img2court=Hi2c / Hi2c[2, 2], k1=kcur)
    else:
        refined = dataclasses.replace(calib, H_img2court=Hi2c / Hi2c[2, 2])
    return refined, RefineReport(True, "", per_line, accept_fraction, rms, shift, n_pass)


# ---------------------------------------------------------------------------------------------
# Aviso de cámara movida
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MotionAlert:
    """Aviso de cámara movida: instante `t` (s del vídeo), causa, desplazamiento (px) y fracción válida."""

    t: float
    reason: str  # "shift" | "lines_lost"
    shift_px: float
    valid_fraction: float


_HUBER_PX = 0.5
_MIN_VALID = 10


class CameraMotionMonitor:
    """Detecta que la cámara se ha movido midiendo las líneas de la calibración contra su propia referencia.

    Las muestras (líneas del suelo proyectadas con la `H` de `calib`, cada `step_px`) se fijan al construir.
    Cada comprobación mide el desplazamiento con signo del centro del perfil a lo largo de la normal
    (ventana `±search_px`; NaN si la muestra no se acepta). La referencia es la mediana de las `ref_checks`
    primeras comprobaciones (sin avisos mientras se forma): el monitor no depende del error residual de la
    calibración ni de la distorsión de la lente. SE ARRANCA CON LA CÁMARA QUIETA: un movimiento durante la
    referencia la mezcla.

    Estadístico: ajuste lineal robusto (IRLS-Huber, 0,5 px) de `d_i - d0_i ≈ n_i · (t + θ·J(p_i - c))`
    (traslación y giro en el plano); `shift_px` = RMS de `‖t + θ·J(p_i - c)‖` en las muestras válidas.
    Una comprobación es anómala si `shift_px > threshold_px` o `valid_fraction < min_valid_fraction` (o hay
    < 10 muestras válidas). Aviso cuando `persist = (n, m)`: ≥ n de las m últimas son anómalas; un solo aviso
    por evento (`moved = True`) hasta `reset(calib)`. El periodo `period_s` va en segundos sobre el `t` real.
    Misma convención de píxel que el módulo. `history` = lista de `(t, shift_px, valid_fraction)`.
    """

    def __init__(self, calib: CourtCalibration, *, period_s: float = 0.5, threshold_px: float = 1.5,
                 persist: tuple[int, int] = (3, 4), ref_checks: int = 4,
                 min_valid_fraction: float = 0.4, search_px: float = 12.0, step_px: float = 8.0,
                 lines: Mapping[str, Segment] = FLOOR_LINES, min_contrast: float = MIN_CONTRAST):
        if period_s <= 0 or threshold_px <= 0 or ref_checks < 1:
            raise ValueError("period_s, threshold_px y ref_checks deben ser positivos")
        if not 1 <= persist[0] <= persist[1]:
            raise ValueError(f"persist = (n, m) con 1 ≤ n ≤ m; recibido {persist}")
        self.period_s = period_s
        self.threshold_px = threshold_px
        self.persist = persist
        self.ref_checks = ref_checks
        self.min_valid_fraction = min_valid_fraction
        self.search_px = search_px
        self.step_px = step_px
        self._lines = lines
        self._min_contrast = min_contrast
        self.reset(calib)

    def reset(self, calib: CourtCalibration) -> None:
        """Rearma el monitor con una calibración (nueva referencia, sin historial ni aviso previo)."""
        _reject_view(calib)
        if calib.image_size is None:
            raise ValueError("el monitor necesita calib.image_size para saber el tamaño de la imagen")
        w, h = calib.image_size
        self._shape = (int(h), int(w))
        Hc2i = _orient(np.linalg.inv(calib.H_img2court))
        self._S = _make_samples(Hc2i / Hc2i[2, 2], self._lines, self.step_px, self._shape, self.search_px,
                                k1=calib.k1)
        if len(self._S) < _MIN_VALID:
            raise ValueError(f"la calibración deja sólo {len(self._S)} muestras de línea en la imagen")
        self._ref_rows: list[np.ndarray] = []
        self._d0: np.ndarray | None = None
        self._last_t: float | None = None
        self._flags: list[str | None] = []  # None = normal; si no, la causa de la anomalía
        self.history: list[tuple[float, float, float]] = []
        self.moved = False

    def due(self, t: float) -> bool:
        """¿Toca comprobar en el instante `t` (s del vídeo)? Verdadero la primera vez y cada `period_s`."""
        if not np.isfinite(t):
            raise ValueError(f"t debe ser finito (s del vídeo); recibido {t}")
        return self._last_t is None or t < self._last_t or t - self._last_t >= self.period_s - 1e-9

    def _stat(self, dd: np.ndarray) -> tuple[float, float]:
        """(shift_px, valid_fraction) de las diferencias `dd` (NaN donde no hay medida o referencia)."""
        has_ref = np.isfinite(self._d0)
        ok = np.isfinite(dd) & has_ref
        frac = float(ok.sum() / max(int(has_ref.sum()), 1))
        if ok.sum() < _MIN_VALID:
            return float("nan"), frac
        n, p, y = self._S.normal[ok], self._S.pts[ok], dd[ok]
        q = p - p.mean(axis=0)
        A = np.c_[n[:, 0], n[:, 1], -n[:, 0] * q[:, 1] + n[:, 1] * q[:, 0]]
        wt = np.ones(len(y))
        x = np.zeros(3)
        for _ in range(5):
            sw = np.sqrt(wt)
            x = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
            r = np.abs(y - A @ x)
            wt = np.minimum(1.0, _HUBER_PX / np.maximum(r, 1e-12))
        disp = np.c_[x[0] - x[2] * q[:, 1], x[1] + x[2] * q[:, 0]]
        return float(np.sqrt(np.mean((disp ** 2).sum(axis=1)))), frac

    def update(self, t: float, gray: np.ndarray) -> MotionAlert | None:
        """Mide en `t` si toca (si no, devuelve `None` sin leer la imagen). Devuelve un aviso o `None`."""
        if not self.due(t):
            return None
        g = np.asarray(gray)
        if g.shape != self._shape:
            raise ValueError(f"la imagen tiene tamaño (alto, ancho) = {g.shape}, la calibración "
                             f"{self._shape}")
        if not np.isfinite(g).all():
            raise ValueError("la imagen contiene valores no finitos (NaN o inf)")
        self._last_t = t
        d = _measure(g, self._S, self.search_px, self._min_contrast)
        if self._d0 is None:
            self._ref_rows.append(d)
            self.history.append((t, float("nan"), float(np.isfinite(d).mean())))
            if len(self._ref_rows) >= self.ref_checks:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # muestras NaN en toda la referencia
                    self._d0 = np.nanmedian(np.vstack(self._ref_rows), axis=0)
            return None
        shift, frac = self._stat(d - self._d0)
        self.history.append((t, shift, frac))
        if not np.isfinite(shift) or frac < self.min_valid_fraction:
            cause: str | None = "lines_lost"
        elif shift > self.threshold_px:
            cause = "shift"
        else:
            cause = None
        self._flags = (self._flags + [cause])[-self.persist[1]:]
        bad = [c for c in self._flags if c is not None]
        if self.moved or len(bad) < self.persist[0]:
            return None
        self.moved = True
        reason = max(("shift", "lines_lost"), key=lambda r: (bad.count(r), r == "shift"))
        return MotionAlert(t, reason, shift, frac)

