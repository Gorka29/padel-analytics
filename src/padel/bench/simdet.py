"""Detecciones simuladas a partir de la GT de pose de PT100 (T-132, B-02).

«Calibrado» quiere decir DECLARADO: aún no hay un detector real con el que calibrar (los valores de `LEVELS` son
supuestos, no medidas). Supuestos que van a `BASELINE_RESULTS.md`:

- sin apariencia (no hay píxeles); ruido independiente por fotograma;
- los falsos positivos no persisten entre fotogramas (un reflejo real sí persiste: el nivel fuerte lo subestima); T-240:
  ½ caen DENTRO de pista (con 0,5 m de margen), ¼ en el cristal del fondo (reflejo) y ¼ fuera de las líneas laterales;
- los fallos son ráfagas (cadena de Markov de 2 estados por identidad GT).

La detección es la caja y los keypoints de la pose GT (`conf` 0,9; keypoints con visibilidad 0 → `conf` 0 con las
coordenadas del fichero). Las detecciones viven en la imagen: no dependen de `b_y`.

Aleatoriedad: `default_rng([SEED, crc32(clip), índice de nivel])`; cada fotograma consume el MISMO número de variables
aleatorias pase lo que pase (como `SimReferenceNoisy`), así un cambio de tasa no desplaza el resto del flujo.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass

import numpy as np

from padel.bench.gt_identity import GTIdentity
from padel.bench.pt100 import FPS, Pt100Clip
from padel.court import distort_bbox, undistort_bbox
from padel.detections_io import DetectionsHeader
from padel.types import FrameDetections, PlayerDetection

SEED = 132
DET_CONF = 0.9
FP_CONF = (0.3, 0.6)
MAX_PLAYERS = 8  # jugadores GT por fotograma que admite el generador (PT100 llega a 5)
MAX_FP = 8  # falsos positivos por fotograma (con λ = 1 la cola por encima de 8 es 1e-6)
OFF_COURT_X = ((-3.0, -0.5), (10.5, 13.0))  # m (convención PT100)
OFF_COURT_Y = (0.0, 20.0)
N_NOISE = 4 + 17 * 2


@dataclass(frozen=True)
class Level:
    name: str
    box_sigma: float  # σ por coordenada de la caja, en fracción del alto de la caja GT
    kp_sigma: float  # σ de los keypoints visibles, en fracción del alto
    miss_rate: float  # tasa estacionaria de fallo (por identidad GT)
    miss_burst: float  # longitud media de la ráfaga de fallo (f)
    fp_rate: float  # falsos positivos por fotograma (Poisson)


LEVELS: dict[str, Level] = {
    "cero": Level("cero", 0.0, 0.0, 0.0, 1.0, 0.0),
    "medio": Level("medio", 0.02, 0.01, 0.05, 5.0, 0.2),
    "fuerte": Level("fuerte", 0.05, 0.025, 0.15, 15.0, 1.0),
}
LEVEL_ORDER = tuple(LEVELS)


def levels_declared() -> dict[str, dict]:
    return {k: asdict(v) for k, v in LEVELS.items()}


def _markov(level: Level) -> tuple[float, float]:
    """(P(fallo→fallo), P(ok→fallo)) para tasa `r` y ráfaga media `L`."""
    r, L = level.miss_rate, level.miss_burst
    if r <= 0.0:
        return 0.0, 0.0
    return 1.0 - 1.0 / L, r / (L * (1.0 - r))


def _jac_det(Hinv: np.ndarray, p: np.ndarray) -> float:
    """|det J| de la proyección metros → píxeles en `p` (px² por m²)."""
    A, t, c, d = Hinv[:2, :2], Hinv[:2, 2], Hinv[2, :2], Hinv[2, 2]
    w = float(c @ p + d)
    g = (A @ p + t) / w
    return abs(float(np.linalg.det((A - np.outer(g, c)) / w)))


def _project(Hinv: np.ndarray, p: np.ndarray) -> np.ndarray:
    v = Hinv @ np.array([p[0], p[1], 1.0])
    return v[:2] / v[2]


def _clip_box(b: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.array([np.clip(b[0], 0, size[0]), np.clip(b[1], 0, size[1]),
                     np.clip(b[2], 0, size[0]), np.clip(b[3], 0, size[1])])


def simulate(clip: Pt100Clip, identity: GTIdentity, level: str | Level, seed: int = SEED,
             ) -> tuple[DetectionsHeader, list[FrameDetections]]:
    """Un `FrameDetections` por índice de `[lo, hi]` (los huecos van como fotogramas sin jugadores)."""
    lv = LEVELS[level] if isinstance(level, str) else level
    order = LEVEL_ORDER.index(lv.name) if lv.name in LEVEL_ORDER else len(LEVEL_ORDER)
    rng = np.random.default_rng([seed, zlib.crc32(clip.name.encode()), order])
    p_stay, p_enter = _markov(lv)
    Hinv = np.linalg.inv(clip.H_pt)
    W, H = clip.image_size
    fail = rng.random(4) < lv.miss_rate  # estado inicial: estacionario
    frames: list[FrameDetections] = []
    fp_counts = dict.fromkeys(FP_KINDS, 0)
    for f in range(clip.lo, clip.hi + 1):
        gt = clip.frames.get(f, [])
        if len(gt) > MAX_PLAYERS:
            raise ValueError(f"fotograma {f}: {len(gt)} jugadores GT (máximo {MAX_PLAYERS})")
        # variables aleatorias de este fotograma (siempre las mismas, haya lo que haya)
        u_chain = rng.random(4)
        u_extra = rng.random(MAX_PLAYERS)
        noise = rng.normal(0.0, 1.0, (MAX_PLAYERS, N_NOISE))
        n_fp = min(int(rng.poisson(lv.fp_rate)), MAX_FP)
        fp_u = rng.random((MAX_FP, 5))  # tipo, x/lado, y, jugador, conf
        fp_c = rng.uniform(FP_CONF[0], FP_CONF[1], MAX_FP)
        fail = np.where(fail, u_chain < p_stay, u_chain < p_enter)
        lbl = identity.labels.get(f, {})
        players: list[PlayerDetection] = []
        for j, p in enumerate(gt):
            k = lbl.get(p.ann_id, -1)
            missed = bool(fail[k]) if k >= 0 else bool(u_extra[j] < lv.miss_rate)
            if missed:
                continue
            h = float(p.bbox[3] - p.bbox[1])
            box = p.bbox + noise[j, :4] * lv.box_sigma * h
            box = _clip_box(box, (W, H)) if lv.box_sigma else box
            vis = p.kps[:, 2] > 0
            kxy = p.kps[:, :2] + np.where(vis[:, None], noise[j, 4:].reshape(17, 2) * lv.kp_sigma * h, 0.0)
            kps = [(float(kxy[i, 0]), float(kxy[i, 1]), DET_CONF if vis[i] else 0.0) for i in range(17)]
            players.append(PlayerDetection(tuple(float(x) for x in box), DET_CONF, kps))
        for i in range(n_fp if gt else 0):
            det, kind = _false_positive(clip, gt, Hinv, fp_u[i], float(fp_c[i]))
            players.append(det)
            fp_counts[kind] += 1
        frames.append(FrameDetections(frame=f, t=f / FPS, players=players, ball=None))
    meta = {"source": "padel.bench.simdet", "clip": clip.name, "level": lv.name, "seed": seed,
            "levels": levels_declared(), "fp_counts": fp_counts}
    return DetectionsHeader(fps=FPS, image_size=(W, H), meta=meta), frames


FP_KINDS = ("fuera", "reflejo", "dentro")
FP_OUTSIDE_BELOW, FP_REFLECTION_BELOW = 0.25, 0.5  # umbrales de `u[0]`: fuera < 0,25 ≤ reflejo < 0,5 ≤ dentro
FP_INSIDE_MARGIN_M = 0.5  # los FP «dentro» caen a ≥ 0,5 m de las líneas (convención PT100: x∈[0,10], y∈[0,20])


def _false_positive(clip: Pt100Clip, gt, Hinv: np.ndarray, u: np.ndarray, conf: float) -> tuple[PlayerDetection, str]:
    """Falso positivo sin keypoints y su tipo. Reparto por `u[0]` (T-240; la misma variable que en T-132, el flujo no
    cambia): ¼ «fuera de pista» (pie uniforme fuera de las líneas laterales), ¼ «reflejo» en el cristal del fondo (un
    jugador de la mitad lejana con `y_pt → −y_pt`; sin lejanos cuenta como fuera) y ½ «dentro» de pista (pie uniforme en
    la pista con 0,5 m de margen a las líneas)."""
    far = [p for p in gt if p.loc[1] < 10.0]  # PT100 con b_y = 20: y_pt < 10 ⇔ mitad lejana (y_ours > 10)
    kind = "fuera" if u[0] < FP_OUTSIDE_BELOW else "reflejo" if u[0] < FP_REFLECTION_BELOW else "dentro"
    if kind == "reflejo" and not far:
        kind = "fuera"
    if kind == "reflejo":
        src = far[min(int(u[3] * len(far)), len(far) - 1)]
        dest = np.array([src.loc[0], -src.loc[1]])
    else:
        src = gt[min(int(u[3] * len(gt)), len(gt) - 1)]
        if kind == "dentro":
            m = FP_INSIDE_MARGIN_M
            dest = np.array([m + (10.0 - 2 * m) * u[2], m + (20.0 - 2 * m) * u[4]])
        else:
            side = OFF_COURT_X[0] if u[1] < 0.5 else OFF_COURT_X[1]
            dest = np.array([side[0] + (side[1] - side[0]) * u[2],
                             OFF_COURT_Y[0] + (OFF_COURT_Y[1] - OFF_COURT_Y[0]) * u[4]])
    s = float(np.sqrt(_jac_det(Hinv, dest) / _jac_det(Hinv, np.asarray(src.loc, float))))
    if clip.k1 != 0.0:
        # T-270: con lente `H_pt` vive en el espacio sin distorsión. La caja del FP se construye allí, sin recortar
        # (tamaño de la fuente sin distorsión), se lleva a píxeles reales y se recorta después: la escena
        # distorsionada es la equivalente de la de `k1 = 0`.
        ub = undistort_bbox(src.bbox, clip.k1, clip.image_size)
        w, h = (ub[2] - ub[0]) * s, (ub[3] - ub[1]) * s
        uf, vf = _project(Hinv, dest)
        real = distort_bbox((uf - w / 2, vf - h, uf + w / 2, vf), clip.k1, clip.image_size)
        box = _clip_box(np.array(real), clip.image_size)
        return PlayerDetection(tuple(float(x) for x in box), conf, None), kind
    w, h = (src.bbox[2] - src.bbox[0]) * s, (src.bbox[3] - src.bbox[1]) * s
    uf, vf = _project(Hinv, dest)
    box = _clip_box(np.array([uf - w / 2, vf - h, uf + w / 2, vf]), clip.image_size)
    return PlayerDetection(tuple(float(x) for x in box), conf, None), kind
