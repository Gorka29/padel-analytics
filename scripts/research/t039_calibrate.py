"""T-039: altura del tobillo y radio de apoyo medidos con el mocap de PadelVic, y error del pie con la fusión del
tobillo con la base del bbox (`fuse_bbox_base`) encendida y apagada, en PadelVic y en PadelTracker100 (PT100).

LICENCIA: los valores derivados de PadelVic (mocap Xsens, «research only», `docs/research/LICENSE_AUDIT.md`) son sólo
de investigación. Antes del SaaS: consultar a PadelVic o recalibrar con datos propios (`LicenseRef-padel-own`).
AVISO PT100: su GT es la media de los tobillos proyectada con la homografía del suelo, es decir, «a nivel de tobillo»:
el brazo `naive` la reproduce por construcción y la altura del tobillo no se puede calibrar con ella (sería circular).

Subcomandos (E/S sólo en `main`; el resto son funciones puras importables):

    mocap    --mocap <zip|bvh|dir> --out <json>   altura (todos los fotogramas), radio de apoyo y error del pie
    pt100    --data datasets/pt100 --out <json>   error del pie frente a la GT de PT100 (sin tracker)
    verdict  --mocap <json> --pt100 <json>        regla de encendido de `fuse_bbox_base` (6 celdas primarias)

Los JSON no llevan fechas, rutas ni versión de Python, con claves ordenadas y floats a 4 decimales.
Diseño: docs/designs/T-039.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import padelvic_bvh as pb
import pt100_b02 as b02s

from padel.bench import b02, pt100, simdet, stats
from padel.bench.tracking import block_ids
from padel.court import ANKLE_HEIGHT, CourtCalibration
from padel.sim import Camera
from padel.tracking.players import (
    ANKLE_FUSE_CAP,
    ANKLE_FUSE_GAIN,
    EDGE_PX,
    _ankle_height_from_base,
    _edges,
    ground_position,
)
from padel.types import PlayerDetection

LICENSE_NOTE = (
    "Derivado de PadelVic (mocap Xsens; research-only, docs/research/LICENSE_AUDIT.md). Antes del SaaS: consultar a "
    "PadelVic o recalibrar con datos propios (LicenseRef-padel-own)."
)
PT100_WARNING = (
    "GT a nivel de tobillo: la posición GT de PT100 es la media de los tobillos proyectada con la homografía del "
    "suelo (ya supone el tobillo a altura 0); el brazo naive la reproduce por construcción y no calibra la altura "
    "del tobillo (sería circular)."
)

SEED = 39
N_BOOT = stats.N_BOOTSTRAP
STEP_HZ = 30.0
BLOCK_S = 30.0  # bloque de B-02 (ADR-021)
MIN_BLOCK_S = 5.0
L_STEP_S = 5.0
MIN_BLOCKS = 10
ACF_THRESHOLD = 0.1
DRIFT_WARN_M = 0.03
FLOOR_Q = 1.0
ARMS = ("naive", "off", "on", "bbox", "base")
CAMERA_ORDER = ("default", "corner", "roll+", "roll-")
PRIMARY_CAMS = ("default", "corner")
PLACEMENTS = ("near", "far")
CENTERS = {"near": (5.0, 5.0), "far": (5.0, 15.0)}
TOLS = (0.02, 0.03, 0.05)
VMAXS = (0.2, 0.3, 0.5)
CENTRAL = (0.03, 0.3)
HEEL_BACKS = (0.0, 0.05)
PT100_CLIPS = ("FinalM_1", "FinalF_1")
PRIMARY_CLIP = "FinalM_1"
PRIMARY_CELLS = [
    "default:0px",
    "corner:0px",
    "default:2px",
    "corner:2px",
    f"pt100:{PRIMARY_CLIP}:b20",
    f"pt100:{PRIMARY_CLIP}:best",
]
CONF = 0.9
# Altura máxima que la fusión puede aplicar (ronda de revisión): ANKLE_HEIGHT + ganancia·tope = 0,095 m.
FUSION_CAP_HEIGHT = ANKLE_HEIGHT + ANKLE_FUSE_GAIN * ANKLE_FUSE_CAP
QUIET_V = 0.2  # m/s: «casi quieto» para el suelo alternativo (los dos tobillos más lentos que esto)
ALT_FLOOR_MIN_FRAMES = 10


# ----------------------------------------------------------------------------------------------- cámaras y detección
@dataclass
class CamSetup:
    cam: Camera | None  # cámara simulada (sólo mocap; en PT100 es None)
    calib: CourtCalibration
    pc: object | None  # cámara recuperada de la calibración (puede no existir)


def make_camera(name: str) -> Camera:
    if name == "default":
        return Camera.default()
    if name == "corner":
        return Camera.corner()
    if name == "roll+":
        return Camera.default().rotated(roll_deg=5.0)
    if name == "roll-":
        return Camera.default().rotated(roll_deg=-5.0)
    raise ValueError(f"cámara desconocida: {name}")


def make_setup(name: str) -> CamSetup:
    cam = make_camera(name)
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    return CamSetup(cam, calib, calib.camera())


def mocap_detection(uv: np.ndarray, ankle_ids: tuple[int, int], size: tuple[int, int], noise=(0.0, 0.0, 0.0)):
    """Detección de un jugador a partir de la imagen de sus puntos del cuerpo `uv (K, 2)`.

    bbox = envolvente de todos los puntos (articulaciones, End Site y talones: el conjunto de p*), con el ruido
    independiente `noise[2]` en `y2` y luego recortada a la imagen; keypoints 15 y 16 = los tobillos con el mismo
    desplazamiento `noise[:2]` y `conf` 0,9 si caen dentro de la imagen (0 si no); el resto `(0, 0, 0)`.
    """
    w, h = size
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    y2 = y2 + noise[2]
    bbox = (
        float(np.clip(x1, 0, w)),
        float(np.clip(y1, 0, h)),
        float(np.clip(x2, 0, w)),
        float(np.clip(y2, 0, h)),
    )
    kps = [(0.0, 0.0, 0.0)] * 17
    for slot, a in zip((15, 16), ankle_ids, strict=True):
        u, v = float(uv[a, 0] + noise[0]), float(uv[a, 1] + noise[1])
        inside = 0 <= u < w and 0 <= v < h
        kps[slot] = (u, v, CONF if inside else 0.0)
    return PlayerDetection(bbox=bbox, conf=CONF, keypoints=kps)


def arm_positions(dets: list[PlayerDetection], setup: CamSetup) -> dict[str, np.ndarray]:
    """(N, 2) por brazo, NaN donde el brazo no da posición (nunca 0):
    naive = `ground_position(cam=None)`; off = por defecto; on = `fuse_bbox_base=True`; bbox = sin keypoints;
    base = base-centro del bbox proyectada (referencia)."""
    n = len(dets)
    out = {a: np.full((n, 2), np.nan) for a in ARMS}
    calib, pc = setup.calib, setup.pc
    _, hh = calib.image_size
    for i, d in enumerate(dets):
        out["naive"][i] = ground_position(d, calib, None)
        x1, _, x2, y2 = d.bbox
        if y2 < hh - EDGE_PX:
            out["base"][i] = calib.to_court(((x1 + x2) / 2.0, y2))[0]
        if pc is None:
            continue
        for arm, kw in (("off", {}), ("on", {"fuse_bbox_base": True})):
            g = ground_position(d, calib, pc, **kw)
            if g is not None:
                out[arm][i] = g
        g = ground_position(PlayerDetection(d.bbox, d.conf, None), calib, pc)
        if g is not None:
            out["bbox"][i] = g
    return out


def fusion_height_bias(dets: list[PlayerDetection], setup: CamSetup) -> np.ndarray:
    """z_b de `_ankle_height_from_base` por detección (NaN si no se puede), con la misma puerta que `ground_position`."""
    out = np.full(len(dets), np.nan)
    if setup.pc is None:
        return out
    for i, d in enumerate(dets):
        left, right, top, bottom = _edges(d.bbox, setup.calib)
        good = [(u, v) for u, v, c in (d.keypoints[15], d.keypoints[16]) if c >= 0.5]
        if bottom or left or right or top or len(good) != 2:
            continue
        z = _ankle_height_from_base(setup.calib, setup.pc, good, d.bbox[3])
        if z is not None:
            out[i] = z
    return out


def ankles_at_height(setup: CamSetup, dets: list[PlayerDetection], z: float) -> np.ndarray:
    """(N, 2): punto medio de los dos tobillos a la altura `z`, igual que el camino por defecto con otra constante
    (`_at_height(...).mean(axis=0)`); NaN si no hay dos tobillos fiables."""
    out = np.full((len(dets), 2), np.nan)
    if setup.pc is None:
        return out
    c, cz = setup.pc.C[:2], float(setup.pc.C[2])
    for i, d in enumerate(dets):
        good = [(u, v) for u, v, k in (d.keypoints[15], d.keypoints[16]) if k >= 0.5]
        if len(good) != 2:
            continue
        g = setup.calib.to_court(good)
        out[i] = (g + (c - g) * (z / cz)).mean(axis=0)
    return out


def foot_errors(pts, gt, ankle_ids, setup: CamSetup, noise=None, z_alt=None, want_zb=False) -> dict[str, np.ndarray]:
    """Error del pie (m) por brazo para N fotogramas del mocap colocado (`pts (N, K, 3)` con z sobre el suelo,
    `gt (N, 2)`), proyectado con la cámara simulada. NaN = el brazo no da posición. `noise (N, 3)`: (du, dv, dy2) en px.
    Con `z_alt`: el error con los dos tobillos a esa altura (clave `alt`); con `want_zb`: `zb_err` = z_b − altura real."""
    pts = np.asarray(pts, float)
    n, k = pts.shape[:2]
    uv = setup.cam.project(pts.reshape(-1, 3)).reshape(n, k, 2)
    size = (setup.cam.width, setup.cam.height)
    dets = [
        mocap_detection(uv[i], ankle_ids, size, noise[i] if noise is not None else (0.0, 0.0, 0.0)) for i in range(n)
    ]
    pos = arm_positions(dets, setup)
    out = {a: np.linalg.norm(pos[a] - gt, axis=1) for a in ARMS}
    if z_alt is not None:
        alt = np.linalg.norm(ankles_at_height(setup, dets, z_alt) - gt, axis=1)
        alt[~np.isfinite(out["off"])] = np.nan  # mismas observaciones que `off` (el `None` de la base recortada)
        out["alt"] = alt
    if want_zb:
        h_true = pts[:, list(ankle_ids), 2].mean(axis=1)
        zb = fusion_height_bias(dets, setup)
        out["zb"] = zb
        out["zb_err"] = zb - h_true
        # control diagnóstico (no entra en la regla): los dos tobillos a la altura constante tope de la fusión
        const = np.linalg.norm(ankles_at_height(setup, dets, FUSION_CAP_HEIGHT) - gt, axis=1)
        const[~np.isfinite(out["off"])] = np.nan
        out["const"] = const
    return out


# ------------------------------------------------------------------------------------------- suelo, altura, radio
def lowest_foot_z(take: pb.Take) -> np.ndarray:
    """(F,) altura del punto más bajo de los dos pies (tobillo, punta, End Site y talón)."""
    return np.minimum(take.foot_points("l")[..., 2].min(axis=1), take.foot_points("r")[..., 2].min(axis=1))


def floor_per_block(low_z: np.ndarray, blocks: np.ndarray, q: float = FLOOR_Q) -> tuple[np.ndarray, np.ndarray]:
    """Suelo por bloque = percentil `q` de la altura más baja (absorbe la deriva vertical de Xsens).
    Devuelve (suelo por fotograma, suelo por bloque)."""
    uniq = np.unique(blocks)
    floors = np.array([np.percentile(low_z[blocks == b], q) for b in uniq])
    return floors[np.searchsorted(uniq, blocks)], floors


def quiet_mask(take: pb.Take, vmax: float = QUIET_V) -> np.ndarray:
    """Fotogramas «casi quietos»: los dos tobillos con velocidad horizontal < `vmax` (frecuencia nativa)."""
    if take.n_frames < 2:
        return np.ones(take.n_frames, dtype=bool)
    ok = np.ones(take.n_frames, dtype=bool)
    for s in ("l", "r"):
        ok &= np.linalg.norm(np.gradient(take.ankle(s)[:, :2], take.frame_time, axis=0), axis=1) < vmax
    return ok


def floor_alt_per_block(
    low_z: np.ndarray, quiet: np.ndarray, blocks: np.ndarray, fallback_f: np.ndarray
) -> tuple[np.ndarray, int]:
    """Suelo alternativo (diagnóstico, no el principal): mediana del punto más bajo de los pies en los fotogramas casi
    quietos de cada bloque (pie plano). Con < `ALT_FLOOR_MIN_FRAMES` fotogramas quietos usa el suelo principal de ese
    bloque. Devuelve (suelo por fotograma, bloques que usaron el respaldo)."""
    out = np.array(fallback_f, float, copy=True)
    n_fb = 0
    for b in np.unique(blocks):
        m = blocks == b
        q = m & quiet
        if q.sum() >= ALT_FLOOR_MIN_FRAMES:
            out[m] = float(np.median(low_z[q]))
        else:
            n_fb += 1
    return out, n_fb


def ankle_heights(take: pb.Take, floor_f: np.ndarray) -> np.ndarray:
    """(F,) media de la altura sobre el suelo de los dos tobillos."""
    return 0.5 * (take.ankle("l")[:, 2] + take.ankle("r")[:, 2]) - floor_f


def mid_ankle_xy(take: pb.Take) -> np.ndarray:
    return 0.5 * (take.ankle("l")[:, :2] + take.ankle("r")[:, :2])


def front_angles(take: pb.Take) -> np.ndarray:
    """(F,) ángulo del frente `f = l × up` (l = cadera izquierda − derecha, en horizontal): f = (l_y, −l_x)."""
    lv = take.pos[:, take.idx["hip_l"], :2] - take.pos[:, take.idx["hip_r"], :2]
    return np.arctan2(-lv[:, 0], lv[:, 1])


def circular_mean(angles: np.ndarray) -> tuple[float, float]:
    """(media circular en rad, longitud resultante R en [0, 1]: 1 = sin dispersión)."""
    s, c = float(np.sin(angles).sum()), float(np.cos(angles).sum())
    return math.atan2(s, c), math.hypot(s, c) / max(1, len(angles))


@dataclass
class Placed:
    pts: np.ndarray  # (F, K, 3)
    gt: np.ndarray  # (F, 2) punto medio de los tobillos bajado al suelo
    inside: np.ndarray  # (F,) GT dentro de [0, 10] × [0, 20]
    n_excluded: int
    front_mean: float
    front_R: float


def place_trajectory(pts: np.ndarray, m_xy: np.ndarray, front: np.ndarray, where: str) -> Placed:
    """Centra la trayectoria horizontal de m en su mediana y la gira (un solo giro propio alrededor de la vertical)
    para que la media circular del frente mire a la red: «near» lleva el centro a (5, 5) con el frente hacia +y y «far»
    a (5, 15) con el frente hacia −y (giro de 180° sobre la vertical, no un espejo). La z no cambia."""
    mean, r = circular_mean(front)
    th = (math.pi / 2 if where == "near" else -math.pi / 2) - mean
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]])
    centre = np.median(m_xy, axis=0)
    cx, cy = CENTERS[where]
    out = np.array(pts, float, copy=True)
    out[..., :2] = (out[..., :2] - centre) @ rot.T + np.array([cx, cy])
    gt = (np.asarray(m_xy, float) - centre) @ rot.T + np.array([cx, cy])
    inside = (gt[:, 0] >= 0) & (gt[:, 0] <= 10) & (gt[:, 1] >= 0) & (gt[:, 1] <= 20)
    return Placed(out, gt, inside, int((~inside).sum()), mean, r)


def support_radius(pts: np.ndarray, m_xy: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Radio de apoyo r = (p* − m)·d̂ por fotograma y el índice de p* en `pts`.

    p* = el punto del cuerpo de mayor v proyectado (el que fija la base del bbox); m = punto medio de los tobillos
    bajado al suelo; d̂ = vector horizontal unitario de m hacia el centro de la cámara. r > 0: el borde visible está
    más cerca de la cámara que el centro."""
    pts = np.asarray(pts, float)
    n, k = pts.shape[:2]
    v = cam.project(pts.reshape(-1, 3)).reshape(n, k, 2)[:, :, 1]
    star = np.argmax(v, axis=1)
    p_xy = pts[np.arange(n), star, :2]
    d = cam.C[:2] - m_xy
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    return np.einsum("ij,ij->i", p_xy - m_xy, d), star


def stance_mask(foot_pts: np.ndarray, floor_f: np.ndarray, frame_time: float, tol: float, vmax: float) -> np.ndarray:
    """Pie en apoyo: su punto más bajo a < `tol` del suelo y velocidad horizontal del tobillo < `vmax` (a la
    frecuencia nativa)."""
    low = foot_pts[..., 2].min(axis=1) - floor_f
    if len(foot_pts) < 2:
        return low < tol
    vel = np.linalg.norm(np.gradient(foot_pts[:, 0, :2], frame_time, axis=0), axis=1)
    return (low < tol) & (vel < vmax)


# ------------------------------------------------------------------------------------------------- bloques e IC95
@dataclass
class Obs:
    """Coordenadas de las observaciones para formar bloques: fuente (toma o clip) y fotograma muestreado."""

    src: np.ndarray
    fidx: np.ndarray
    nfr: list[int]
    dts: list[float]


def blocks_for(obs: Obs, length_s: float) -> np.ndarray:
    """Bloque global de cada observación: `block_ids` por fuente con `round(L/dt)` fotogramas (un resto de menos de
    medio bloque se une al anterior); los bloques nunca cruzan fuentes."""
    out = np.zeros(len(obs.src), dtype=np.int64)
    base = 0
    for i, (n, dt) in enumerate(zip(obs.nfr, obs.dts, strict=True)):
        if n == 0:
            continue
        b = block_ids(np.arange(n), max(1, round(length_s / dt)))
        m = obs.src == i
        out[m] = base + b[obs.fidx[m]]
        base += int(b.max()) + 1
    return out


def _ceil_to(x: float, step: float) -> float:
    return math.ceil(x / step - 1e-9) * step


def plan_blocks(obs: Obs, series: list[tuple[np.ndarray, float]], valid: np.ndarray) -> dict:
    """Longitud de bloque: 30 s, o 2·τ₀ (a múltiplos de 5 s) si 2·τ₀ > 30 s; si con ella no hay `MIN_BLOCKS` bloques
    con datos, se baja hasta max(2·τ₀, 5 s); si aun así no, `L_s = None` (IC `None`)."""
    taus = []
    for x, dt in series:
        lag = stats.decorrelation_lag(x, ACF_THRESHOLD)
        if lag is not None:
            taus.append(lag * dt)
    tau0 = float(np.median(taus)) if taus else None
    length = BLOCK_S
    if tau0 is not None and 2 * tau0 > BLOCK_S:
        length = _ceil_to(2 * tau0, L_STEP_S)
    lo = max(2 * tau0 if tau0 is not None else 0.0, MIN_BLOCK_S)

    def n_blocks(length_s: float) -> int:
        return len(np.unique(blocks_for(obs, length_s)[valid])) if valid.any() else 0

    cands = [length]
    x = length - L_STEP_S
    while x > lo + 1e-9:
        cands.append(x)
        x -= L_STEP_S
    if lo < length - 1e-9:
        cands.append(lo)
    for c in cands:
        nb = n_blocks(c)
        if nb >= MIN_BLOCKS:
            return {"L_s": c, "tau0_s": tau0, "n_blocks": nb}
    return {"L_s": None, "tau0_s": tau0, "n_blocks": n_blocks(cands[-1])}


def _r(x, nd: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def value_summary(values: np.ndarray, obs: Obs, series: list[tuple[np.ndarray, float]]) -> dict:
    """Mediana con su IC95 por bloques contiguos (L, τ₀ y número de bloques, y el IC con L/3 y 2L como sensibilidad)."""
    ok = np.isfinite(values)
    if not ok.any():
        return {"median": None, "ci95": None, "n": 0, "L_s": None, "tau0_s": None, "n_blocks": 0, "sensitivity": {}}
    plan = plan_blocks(obs, series, ok)
    res = {"median": _r(np.median(values[ok])), "n": int(ok.sum()), "ci95": None, "sensitivity": {}, **plan}
    if plan["L_s"] is None:
        return res
    for label, length in (("L", plan["L_s"]), ("L/3", plan["L_s"] / 3), ("2L", plan["L_s"] * 2)):
        ci = stats.block_bootstrap_ci(values[ok], blocks_for(obs, length)[ok], np.median, N_BOOT, SEED)
        if label == "L":
            res["ci95"] = None if ci is None else [_r(ci[0]), _r(ci[1])]
        else:
            res["sensitivity"][label] = None if ci is None else [_r(ci[0]), _r(ci[1])]
    return res


def _p95(v: np.ndarray) -> float:
    return float(np.percentile(v, 95))


def summarize_cell(errs: dict[str, np.ndarray], obs: Obs, series: list[tuple[np.ndarray, float]]) -> dict:
    """Mediana y p95 de cada brazo sobre las observaciones en que `off` y `on` dan posición, y la diferencia pareada
    D = mediana(on) − mediana(off) con su IC95 por bloques (mismos bloques en los dos brazos)."""
    common = np.isfinite(errs["off"]) & np.isfinite(errs["on"])
    arms = {}
    for a in ARMS:
        v = errs[a][common & np.isfinite(errs[a])]
        arms[a] = {
            "median": _r(np.median(v)) if v.size else None,
            "p95": _r(_p95(v)) if v.size else None,
            "n": int(v.size),
            "n_none": int(np.isnan(errs[a]).sum()),
        }
    cell = {
        "arms": arms,
        "n_obs": len(common),
        "n_paired": int(common.sum()),
        "n_unpaired": stats.count_unpaired(errs["on"], errs["off"]),
        "median_off": arms["off"]["median"],
        "median_on": arms["on"]["median"],
        "p95_off": arms["off"]["p95"],
        "p95_on": arms["on"]["p95"],
        "d_median": None,
        "d_ci": None,
        "sensitivity": {},
        "status": "no_decidible",
    }
    if not common.any():
        return cell
    cell["d_median"] = _r(np.median(errs["on"][common]) - np.median(errs["off"][common]))
    plan = plan_blocks(obs, series, common)
    cell.update({k: plan[k] for k in ("L_s", "tau0_s", "n_blocks")})
    if plan["L_s"] is None:
        return cell
    for label, length in (("L", plan["L_s"]), ("L/3", plan["L_s"] / 3), ("2L", plan["L_s"] * 2)):
        ci = stats.paired_block_bootstrap_ci(
            errs["on"][common], errs["off"][common], blocks_for(obs, length)[common], np.median, N_BOOT, SEED
        )
        ci = None if ci is None else [_r(ci[0]), _r(ci[1])]
        if label == "L":
            cell["d_ci"] = ci
        else:
            cell["sensitivity"][label] = ci
    cell["status"] = "ok" if cell["d_ci"] is not None else "no_decidible"
    return cell


# ----------------------------------------------------------------------------------------------- veredicto (SC14)
def fuse_foot_verdict(cells: dict[str, dict]) -> dict:
    """Regla de encendido de `fuse_bbox_base`, escrita antes de medir (espíritu de ADR-027).

    Una celda pasa si mediana(on) < mediana(off), p95(on) ≤ p95(off) y el extremo superior del IC95 de
    D = mediana(on) − mediana(off) es < 0. `encender_candidata` si pasan las 6 primarias (`PRIMARY_CELLS`); `apagada`
    si alguna celda con cifras válidas falla (con la lista; las no decidibles se anotan aparte: un fallo comprobado
    basta para dejarla apagada); `no_decidible` si ninguna falla pero falta una celda, una cifra no es finita, un IC
    es `None` o una celda es `no_informativa`."""
    failing: list[str] = []
    undecidable: list[dict] = []
    rows = []
    for cid in PRIMARY_CELLS:
        c = cells.get(cid)
        if c is None:
            undecidable.append({"cell": cid, "reason": "falta la celda"})
            continue
        if c.get("status") == "no_informativa":
            undecidable.append({"cell": cid, "reason": c.get("reason") or "celda no informativa"})
            continue
        nums = [c.get(k) for k in ("median_off", "median_on", "p95_off", "p95_on")]
        if any(x is None or not np.isfinite(x) for x in nums):
            undecidable.append({"cell": cid, "reason": "una cifra no es finita"})
            continue
        ci = c.get("d_ci")
        if ci is None or any(x is None or not np.isfinite(x) for x in ci):
            undecidable.append({"cell": cid, "reason": "IC95 de D no disponible"})
            continue
        m_off, m_on, p_off, p_on = nums
        checks = {"median": m_on < m_off, "p95": p_on <= p_off, "ci": ci[1] < 0}
        rows.append({"cell": cid, "pass": all(checks.values()), "checks": checks})
        if not all(checks.values()):
            failing.append(cid)
    if failing:
        verdict = "apagada"
    elif undecidable:
        verdict = "no_decidible"
    else:
        verdict = "encender_candidata"
    return {"verdict": verdict, "failing": failing, "undecidable": undecidable, "rows": rows}


def format_verdict(cells: dict[str, dict], v: dict) -> str:
    lines = ["celda | mediana off | mediana on | p95 off | p95 on | IC95 de D | pasa"]
    passed = {r["cell"]: r for r in v["rows"]}
    for cid in PRIMARY_CELLS:
        c = cells.get(cid, {})
        lines.append(
            f"{cid} | {c.get('median_off')} | {c.get('median_on')} | {c.get('p95_off')} | {c.get('p95_on')} | "
            f"{c.get('d_ci')} | {passed[cid]['pass'] if cid in passed else 'no decidible'}"
        )
    lines.append(f"veredicto: {v['verdict']}")
    if v["failing"]:
        lines.append("celdas que fallan: " + ", ".join(v["failing"]))
    for u in v["undecidable"]:
        lines.append(f"no decidible: {u['cell']}: {u['reason']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------- PT100 (SC13)
def pt100_observations(clip: pt100.Pt100Clip, calib: CourtCalibration, b_y: float) -> dict:
    """Una observación por anotación, sin tracker: detección = la del nivel «cero» de `simdet` (la caja tal cual y
    los keypoints con `conf = simdet.DET_CONF` si su visibilidad > 0, y 0 si no); GT = `to_ours(loc, b_y)` sólo si la
    posición PT100 está dentro de `extent`. Cuenta las anotaciones, las de fuera de `extent`, las que tienen dos
    tobillos fiables y la fracción de cajas cuya base coincide con la v máxima de los keypoints visibles (±1 px)."""
    dets, gts, frames = [], [], []
    n_ann = n_out = n_two = n_box = n_box_den = 0
    for f in sorted(clip.frames):
        for p in clip.frames[f]:
            n_ann += 1
            vis = p.kps[:, 2] > 0
            if vis.any():
                n_box_den += 1
                n_box += int(abs(float(p.bbox[3]) - float(p.kps[vis, 1].max())) <= 1.0)
            if not pt100.inside_extent(clip, p.loc)[0]:
                n_out += 1
                continue
            kps = [(float(p.kps[i, 0]), float(p.kps[i, 1]), simdet.DET_CONF if vis[i] else 0.0) for i in range(17)]
            dets.append(PlayerDetection(tuple(float(x) for x in p.bbox), simdet.DET_CONF, kps))
            gts.append(pt100.to_ours(p.loc, b_y))
            frames.append(f)
            n_two += int(vis[15] and vis[16])
    return {
        "dets": dets,
        "gt": np.array(gts).reshape(-1, 2),
        "frames": np.array(frames, dtype=np.int64),
        "n_annotations": n_ann,
        "n_outside_extent": n_out,
        "n_two_ankles": n_two,
        "box_from_keypoints_fraction": (n_box / n_box_den) if n_box_den else None,
    }


def pt100_cell(clip: pt100.Pt100Clip, b_y: float, setup: CamSetup) -> dict:
    """Celda de PT100 (clip × `b_y`): errores por brazo, control de la caja, conteos y D con su IC95 por bloques."""
    o = pt100_observations(clip, setup.calib, b_y)
    pos = arm_positions(o["dets"], setup)
    errs = {a: np.linalg.norm(pos[a] - o["gt"], axis=1) for a in ARMS}
    nfr = clip.hi - clip.lo + 1
    fidx = o["frames"] - clip.lo
    obs = Obs(np.zeros(len(fidx), dtype=np.int64), fidx, [nfr], [1.0 / pt100.FPS])
    series = np.full(nfr, np.nan)
    e_off = errs["off"]
    if np.isfinite(e_off).any():
        sums = np.bincount(fidx[np.isfinite(e_off)], weights=e_off[np.isfinite(e_off)], minlength=nfr)
        cnt = np.bincount(fidx[np.isfinite(e_off)], minlength=nfr)
        with np.errstate(invalid="ignore", divide="ignore"):
            series = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    cell = summarize_cell(errs, obs, [(series, 1.0 / pt100.FPS)])
    frac = o["box_from_keypoints_fraction"]
    cell["warning"] = PT100_WARNING
    cell["counts"] = {
        "n_annotations": o["n_annotations"],
        "n_outside_extent": o["n_outside_extent"],
        "n_two_ankles": o["n_two_ankles"],
        "n_measured": len(o["dets"]),
        "n_none": {a: int(np.isnan(errs[a]).sum()) for a in ARMS},
    }
    cell["box_control"] = {"box_from_keypoints_fraction": _r(frac), "threshold": 0.5}
    cell["b_y"] = _r(b_y)
    if setup.pc is None:
        cell["status"], cell["reason"] = "no_informativa", "cámara no recuperable de la calibración"
    elif frac is None or frac >= 0.5:
        cell["status"], cell["reason"] = "no_informativa", "la caja sale de los keypoints: la fusión no se puede medir"
    return cell


# -------------------------------------------------------------------------------------------------------- mocap
@dataclass
class Prep:
    """Una toma muestreada a ≈ 30 Hz, en el marco de la pista (z sobre el suelo)."""

    name: str
    sha256: str
    info: dict
    step: int
    dt: float  # s entre fotogramas muestreados
    n: int  # fotogramas muestreados
    pts: np.ndarray  # (n, K, 3) con z − suelo
    kinds: list[str]
    names: list[str]
    m: np.ndarray  # (n, 2)
    front: np.ndarray  # (n,)
    h: np.ndarray  # (n,) altura media de los tobillos sobre el suelo
    ankle_ids: tuple[int, int]
    floor: dict
    stance: dict = field(default_factory=dict)  # (tol, vmax) -> (mask_l, mask_r, h_l, h_r) muestreados
    h_alt: np.ndarray | None = None  # altura media del tobillo con el suelo alternativo (diagnóstico)
    stance_alt: tuple | None = None  # (mask_l, mask_r, h_l, h_r) con el suelo alternativo y los parámetros centrales


def sample_step(frame_time: float) -> int:
    return max(1, round(1.0 / (STEP_HZ * frame_time)))


def prepare_take(take: pb.Take, sha256: str = "") -> Prep:
    ft, nf = take.frame_time, take.n_frames
    step = sample_step(ft)
    low = lowest_foot_z(take)
    fb = block_ids(np.arange(nf), max(1, round(BLOCK_S / ft)))
    floor_f, floors = floor_per_block(low, fb)
    idx = np.arange(0, nf, step)
    pts_all, kinds = take.all_points()
    pts = pts_all[idx].copy()
    pts[..., 2] -= floor_f[idx][:, None]
    h = ankle_heights(take, floor_f)
    feet = {s: take.foot_points(s) for s in ("l", "r")}
    stance = {}
    for tol in TOLS:
        for vmax in VMAXS:
            ml = stance_mask(feet["l"], floor_f, ft, tol, vmax)[idx]
            mr = stance_mask(feet["r"], floor_f, ft, tol, vmax)[idx]
            stance[(tol, vmax)] = (ml, mr)
    h_l = (take.ankle("l")[:, 2] - floor_f)[idx]
    h_r = (take.ankle("r")[:, 2] - floor_f)[idx]
    quiet = quiet_mask(take)
    floor_alt_f, n_fb = floor_alt_per_block(low, quiet, fb, floor_f)
    h_alt = ankle_heights(take, floor_alt_f)
    ml_a = stance_mask(feet["l"], floor_alt_f, ft, *CENTRAL)[idx]
    mr_a = stance_mask(feet["r"], floor_alt_f, ft, *CENTRAL)[idx]
    fl = {
        "alt_minus_p1_median_m": float(np.median(floor_alt_f - floor_f)),
        "alt_fallback_blocks": n_fb,
        "quiet_fraction": float(quiet.mean()),
        "floor_median_m": float(np.median(floors)),
        "p0_5": float(np.percentile(low, 0.5)),
        "p1": float(np.percentile(low, 1.0)),
        "p5": float(np.percentile(low, 5.0)),
        "drift_m": float(floors.max() - floors.min()),
        "n_blocks": len(floors),
    }
    prep = Prep(
        name=take.name,
        sha256=sha256,
        info={**take.info, "duration_s": nf * ft},
        step=step,
        dt=ft * step,
        n=len(idx),
        pts=pts,
        kinds=kinds,
        names=take.names + ["heel_l", "heel_r"],
        m=mid_ankle_xy(take)[idx],
        front=front_angles(take)[idx],
        h=h[idx],
        ankle_ids=(take.idx["ankle_l"], take.idx["ankle_r"]),
        floor=fl,
    )
    prep.stance = {k: (v[0], v[1], h_l, h_r) for k, v in stance.items()}
    prep.h_alt = h_alt[idx]
    prep.stance_alt = (
        ml_a,
        mr_a,
        (take.ankle("l")[:, 2] - floor_alt_f)[idx],
        (take.ankle("r")[:, 2] - floor_alt_f)[idx],
    )
    return prep


_WORK: dict = {}


def _init_work(preps, z_alt):
    _WORK["preps"] = preps
    _WORK["z_alt"] = z_alt


KIND_CODE = {"heel": 0, "toe": 1, "other": 2}


def _cell_task(args):
    """Una celda cámara × ruido: errores por brazo de todas las tomas y colocaciones (mismo orden siempre)."""
    cam_name, noise_px, arms = args
    preps: list[Prep] = _WORK["preps"]
    z_alt = _WORK["z_alt"]
    setup = make_setup(cam_name)
    i_cam = CAMERA_ORDER.index(cam_name)
    res: dict = {
        "src": [], "fidx": [], "err": {}, "r": {}, "star_kind": {}, "series": [], "r_series": [], "excluded": {},
    }  # fmt: skip
    for i_pl, where in enumerate(PLACEMENTS):
        rng = np.random.default_rng([SEED, i_cam, i_pl])
        res["r"][where], res["star_kind"][where], res["excluded"][where] = [], [], 0
        for i, p in enumerate(preps):
            pl = place_trajectory(p.pts, p.m, p.front, where)
            res["excluded"][where] += pl.n_excluded
            sel = np.flatnonzero(pl.inside)
            pts, gt = pl.pts[sel], pl.gt[sel]
            noise = rng.normal(0.0, noise_px, (len(sel), 3)) if noise_px > 0 else None
            r, star = support_radius(pts, gt, setup.cam)
            res["r"][where].append(r)
            res["star_kind"][where].append(np.array([KIND_CODE[p.kinds[k]] for k in star], dtype=np.int8))
            full_r = np.full(p.n, np.nan)
            full_r[sel] = r
            res["r_series"].append((full_r, p.dt))
            if arms:
                e = foot_errors(pts, gt, p.ankle_ids, setup, noise, z_alt, want_zb=True) if len(sel) else {}
                for k, v in e.items():
                    res["err"].setdefault(k, []).append(v)
                full = np.full(p.n, np.nan)
                full[sel] = e["off"] if len(sel) else []
                res["series"].append((full, p.dt))
            res["src"].append(np.full(len(sel), i, dtype=np.int64))
            res["fidx"].append(sel.astype(np.int64))
    res["src"] = np.concatenate(res["src"])
    res["fidx"] = np.concatenate(res["fidx"])
    res["err"] = {k: np.concatenate(v) for k, v in res["err"].items()}
    return (cam_name, noise_px), res


def _run_tasks(tasks, preps, z_alt, workers):
    if workers <= 1 or len(tasks) <= 1:
        _init_work(preps, z_alt)
        return [_cell_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), initializer=_init_work, initargs=(preps, z_alt)) as ex:
        return list(ex.map(_cell_task, tasks))


def _height_obs(preps: list[Prep]) -> tuple[Obs, np.ndarray, list[tuple[np.ndarray, float]]]:
    src = np.concatenate([np.full(p.n, i, dtype=np.int64) for i, p in enumerate(preps)])
    fidx = np.concatenate([np.arange(p.n, dtype=np.int64) for p in preps])
    obs = Obs(src, fidx, [p.n for p in preps], [p.dt for p in preps])
    return obs, np.concatenate([p.h for p in preps]), [(p.h, p.dt) for p in preps]


def analyze(preps: list[Prep], cams=CAMERA_ORDER, noises=(0.0, 2.0), workers: int = 1, arms: bool = True) -> dict:
    """Altura del tobillo, radio de apoyo y (con `arms`) error del pie de todas las tomas."""
    obs_h, h_all, series_h = _height_obs(preps)
    h_sum = value_summary(h_all, obs_h, series_h)
    z_alt = None if h_sum["median"] is None else round(h_sum["median"] / 0.005) * 0.005
    out: dict = {"ankle_height": h_sum, "z_alt_m": _r(z_alt)}
    # --- diagnósticos de la altura: suelo, deriva y apoyo (D1, D2)
    drifts = [p.floor["drift_m"] for p in preps]
    out["floor"] = {
        "drift_max_m": _r(max(drifts)),
        "drift_median_m": _r(float(np.median(drifts))),
        "takes_over_3cm": int(sum(d > DRIFT_WARN_M for d in drifts)),
        "per_take": [{"take": p.name, **{k: _r(v) for k, v in p.floor.items()}} for p in preps],
    }
    d1, d2 = {}, {}
    for key in preps[0].stance:
        vals, srcs, fidxs = [], [], []
        both = tot = 0
        for i, p in enumerate(preps):
            ml, mr, hl, hr = p.stance[key]
            for m, hh in ((ml, hl), (mr, hr)):
                vals.append(hh[m])
                srcs.append(np.full(int(m.sum()), i, dtype=np.int64))
                fidxs.append(np.flatnonzero(m).astype(np.int64))
            both += int((ml & mr).sum())
            tot += p.n
        label = f"tol={key[0]}_vmax={key[1]}"
        v = np.concatenate(vals)
        o = Obs(np.concatenate(srcs), np.concatenate(fidxs), [p.n for p in preps], [p.dt for p in preps])
        d1[label] = (
            value_summary(v, o, series_h) if key == CENTRAL else {"median": _r(np.median(v)) if v.size else None, "n": int(v.size)}
        )
        d2[label] = _r(both / tot) if tot else None
    out["ankle_height_stance_D1"] = d1
    out["both_feet_stance_fraction_D2"] = d2
    # --- suelo alternativo (diagnóstico de la ronda de revisión; el principal sigue siendo el p1 por bloque)
    h_alt_all = np.concatenate([p.h_alt for p in preps])
    vals, srcs, fidxs = [], [], []
    for i, p in enumerate(preps):
        ml, mr, hl, hr = p.stance_alt
        for m, hh in ((ml, hl), (mr, hr)):
            vals.append(hh[m])
            srcs.append(np.full(int(m.sum()), i, dtype=np.int64))
            fidxs.append(np.flatnonzero(m).astype(np.int64))
    o_alt = Obs(np.concatenate(srcs), np.concatenate(fidxs), [p.n for p in preps], [p.dt for p in preps])
    out["alt_floor"] = {
        "definition": (
            f"mediana del punto más bajo de los pies en los fotogramas casi quietos (los dos tobillos < {QUIET_V} m/s) "
            "de cada bloque de 30 s; respaldo al p1 con < 10 fotogramas quietos"
        ),
        "minus_p1_median_per_take_m": _r(float(np.median([p.floor["alt_minus_p1_median_m"] for p in preps]))),
        "fallback_blocks": int(sum(p.floor["alt_fallback_blocks"] for p in preps)),
        "ankle_height_all_frames": value_summary(h_alt_all, obs_h, [(p.h_alt, p.dt) for p in preps]),
        "ankle_height_stance_central": value_summary(np.concatenate(vals), o_alt, [(p.h_alt, p.dt) for p in preps]),
        "caveat": (
            "El IC95 sólo recoge el ruido de muestreo de este jugador y de este suelo; no recoge el error sistemático del "
            "suelo (p1 del mínimo de 8 puntos: sesgo a la baja) ni la variación entre sujetos."
        ),
    }
    tasks =[(c, px, arms) for c in cams for px in noises]
    results = dict(_run_tasks(tasks, preps, z_alt, workers))
    # --- radio de apoyo y p*
    radius: dict = {}
    for cam_name in cams:
        res = results[(cam_name, noises[0])]
        per_pl = {w: np.concatenate(res["r"][w]) if res["r"][w] else np.zeros(0) for w in PLACEMENTS}
        radius[cam_name] = {
            "median_by_placement": {w: _r(np.median(per_pl[w])) if per_pl[w].size else None for w in PLACEMENTS},
            "p_star_pct": {
                w: {
                    k: _r(100.0 * float(np.mean(np.concatenate(res["star_kind"][w]) == c)))
                    for k, c in KIND_CODE.items()
                }
                for w in PLACEMENTS
                if res["star_kind"][w] and np.concatenate(res["star_kind"][w]).size
            },
            "excluded_outside_court": res["excluded"],
        }
        both = np.concatenate([per_pl[w] for w in PLACEMENTS])
        # observaciones: «near» de todas las tomas y luego «far», el mismo orden que `res["src"]`
        o = Obs(res["src"], res["fidx"], [p.n for p in preps], [p.dt for p in preps])
        radius[cam_name]["both_placements"] = value_summary(both, o, res["r_series"])
    out["support_radius"] = radius
    if not arms:
        return out
    cells: dict = {}
    for (cam_name, px), res in results.items():
        o = Obs(res["src"], res["fidx"], [p.n for p in preps], [p.dt for p in preps])
        errs = {a: res["err"][a] for a in ARMS}
        cell = summarize_cell(errs, o, res["series"])
        cell["primary"] = cam_name in PRIMARY_CAMS
        cell["camera"], cell["noise_px"] = cam_name, px
        if "alt" in res["err"]:
            alt = res["err"]["alt"]
            ok = np.isfinite(alt)
            cell["D3_height_candidate"] = {
                "z_alt_m": _r(z_alt),
                "z_default_m": ANKLE_HEIGHT,
                "median_alt": _r(np.median(alt[ok])) if ok.any() else None,
                "p95_alt": _r(_p95(alt[ok])) if ok.any() else None,
                "median_default": cell["median_off"],
                "p95_default": cell["p95_off"],
            }
        if "zb" in res["err"]:
            zb = res["err"]["zb"]
            fz = np.isfinite(zb)
            cell["fusion_cap"] = {
                "cap_m": ANKLE_FUSE_CAP,
                "gain": ANKLE_FUSE_GAIN,
                "max_applied_height_m": _r(FUSION_CAP_HEIGHT),
                "fraction_at_cap": _r(float(np.mean(np.abs(zb[fz] - ANKLE_HEIGHT) > ANKLE_FUSE_CAP))) if fz.any() else None,
                "fraction_zb_finite": _r(float(fz.mean())),
                "zb_median_m": _r(float(np.median(zb[fz]))) if fz.any() else None,
            }
            const = res["err"]["const"]
            common = np.isfinite(errs["off"]) & np.isfinite(errs["on"]) & np.isfinite(const)
            cell["control_const_0095"] = {
                "height_m": _r(FUSION_CAP_HEIGHT),
                "note": "diagnóstico: los dos tobillos a la altura tope de la fusión; no entra en la regla de las 6 celdas",
                "median": _r(float(np.median(const[common]))) if common.any() else None,
                "p95": _r(_p95(const[common])) if common.any() else None,
                "median_on_minus_const": _r(float(np.median(errs["on"][common]) - np.median(const[common])))
                if common.any()
                else None,
                "n": int(common.sum()),
            }
        if px == 0 and "zb_err" in res["err"]:
            zb = res["err"]["zb_err"]
            cell["fusion_bias_zb_minus_h"] = value_summary(zb, o, res["series"]) if np.isfinite(zb).any() else None
        cells[f"{cam_name}:{px:g}px"] = cell
    out["cells"] = cells
    return out


# ------------------------------------------------------------------------------------------------------ E/S y CLI
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, obj: dict) -> str:
    text = json.dumps(jsonable(obj), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


MAX_BVH_BYTES = 2 * 1024**3


def read_bvh_texts(path: Path) -> list[tuple[str, str]]:
    """(nombre, texto) de cada toma de un zip, un `.bvh` o un directorio. Un zip no se extrae: se lee en memoria y el
    nombre del miembro es sólo una etiqueta."""
    out: list[tuple[str, str]] = []
    if path.is_dir():
        for f in sorted(path.glob("*.bvh")):
            out.append((f.name, f.read_bytes().decode("latin-1")))
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            infos = sorted((i for i in z.infolist() if i.filename.lower().endswith(".bvh")), key=lambda i: i.filename)
            for i in infos:
                if i.file_size > MAX_BVH_BYTES:
                    raise SystemExit(f"{i.filename}: demasiado grande")
                out.append((PurePosixPath(i.filename).name, z.read(i).decode("latin-1")))
    else:
        out.append((path.name, path.read_bytes().decode("latin-1")))
    if not out:
        raise SystemExit("no hay ficheros .bvh")
    return out


def cmd_mocap(a) -> int:
    texts = read_bvh_texts(Path(a.mocap))
    cams = tuple(c for c in a.cams.split(",") if c)
    noises = tuple(float(x) for x in a.noise_px.split(",") if x)
    preps0: list[Prep] = []
    preps5: list[Prep] = []
    for name, text in texts:
        sha = hashlib.sha256(text.encode("latin-1")).hexdigest()
        bvh = pb.parse_bvh(text)
        preps0.append(prepare_take(pb.build_take(bvh, name, HEEL_BACKS[0]), sha))
        preps5.append(prepare_take(pb.build_take(bvh, name, HEEL_BACKS[1]), sha))
    main_run = analyze(preps0, cams, noises, a.workers, arms=True)
    sens = analyze(preps5, cams[:1] or ("default",), noises[:1] or (0.0,), a.workers, arms=False)
    front = [circular_mean(p.front) for p in preps0]
    out = {
        "schema": "t039_mocap/1",
        "license_note": LICENSE_NOTE,
        "units": "m (z sobre el suelo por bloque); segundos; px",
        "config": {
            "block_s": BLOCK_S,
            "min_blocks": MIN_BLOCKS,
            "n_boot": N_BOOT,
            "seed": SEED,
            "cams": list(cams),
            "noise_px": list(noises),
            "step_hz": STEP_HZ,
            "heel_back_main_m": HEEL_BACKS[0],
        },
        "takes": [
            {
                "name": p.name,
                "sha256": p.sha256,
                "sampled_frames": p.n,
                "step": p.step,
                "front_circular_R": _r(r),
                **p.info,
            }
            for p, (_, r) in zip(preps0, front, strict=True)
        ],
        "joint_names": preps0[0].names,
        "ankle_height": main_run["ankle_height"],
        "z_alt_m": main_run["z_alt_m"],
        "floor": main_run["floor"],
        "alt_floor": main_run["alt_floor"],
        "ankle_height_stance_D1": main_run["ankle_height_stance_D1"],
        "both_feet_stance_fraction_D2": main_run["both_feet_stance_fraction_D2"],
        "support_radius": main_run["support_radius"],
        "cells": main_run.get("cells", {}),
        "heel_back_sensitivity": {
            "heel_back_m": HEEL_BACKS[1],
            "ankle_height_median": sens["ankle_height"]["median"],
            "support_radius": sens["support_radius"],
            "floor_drift_max_m": sens["floor"]["drift_max_m"],
        },
    }
    sha = write_json(Path(a.out), out)
    print(f"escrito {Path(a.out).name} sha256 {sha}")
    return 0


def _pt100_task(args):
    data, dj, clip_name, key = args
    clip = b02s.load(Path(data), clip_name)
    est = b02s.estimated_b_y(Path(dj))[clip_name]
    b_y = 20.0 if key == "b20" else est
    calib, pc = b02._calibration(clip, b_y)
    cell = pt100_cell(clip, b_y, CamSetup(None, calib, pc))
    return (clip_name, key), cell, est


def cmd_pt100(a) -> int:
    clips = tuple(c for c in a.clips.split(",") if c)
    tasks = [(str(a.data), str(a.datasets_json), c, k) for c in clips for k in ("b20", "best")]
    if a.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
            res = list(ex.map(_pt100_task, tasks))
    else:
        res = [_pt100_task(t) for t in tasks]
    cells, b_ys = {}, {}
    for (clip, key), cell, est in res:
        cell["primary"] = clip == PRIMARY_CLIP
        cells[f"pt100:{clip}:{key}"] = cell
        b_ys.setdefault(clip, {"b20": 20.0})["best"] = est
    out = {
        "schema": "t039_pt100/1",
        "warning": PT100_WARNING,
        "config": {"block_s": BLOCK_S, "min_blocks": MIN_BLOCKS, "n_boot": N_BOOT, "seed": SEED, "fps": pt100.FPS},
        "b_y": b_ys,
        "cells": cells,
    }
    sha = write_json(Path(a.out), out)
    print(f"escrito {Path(a.out).name} sha256 {sha}")
    return 0


def cmd_verdict(a) -> int:
    cells: dict = {}
    for p in (a.mocap, a.pt100):
        cells.update(json.loads(Path(p).read_text())["cells"])
    v = fuse_foot_verdict(cells)
    print(format_verdict(cells, v))
    return 2 if v["verdict"] == "no_decidible" else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mocap")
    m.add_argument("--mocap", type=Path, default=ROOT / "datasets" / "padelvic" / "mocap" / "bvh.zip")
    m.add_argument("--out", type=Path, default=ROOT / "datasets" / "padelvic" / "t039_mocap.json")
    m.add_argument("--cams", default=",".join(CAMERA_ORDER))
    m.add_argument("--noise-px", default="0,2")
    m.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("pt100")
    p.add_argument("--data", type=Path, default=ROOT / "datasets" / "pt100")
    p.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    p.add_argument("--clips", default=",".join(PT100_CLIPS))
    p.add_argument("--out", type=Path, default=ROOT / "datasets" / "pt100" / "t039_pt100.json")
    p.add_argument("--workers", type=int, default=1)
    v = sub.add_parser("verdict")
    v.add_argument("--mocap", type=Path, default=ROOT / "datasets" / "padelvic" / "t039_mocap.json")
    v.add_argument("--pt100", type=Path, default=ROOT / "datasets" / "pt100" / "t039_pt100.json")
    a = ap.parse_args(argv)
    return {"mocap": cmd_mocap, "pt100": cmd_pt100, "verdict": cmd_verdict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
