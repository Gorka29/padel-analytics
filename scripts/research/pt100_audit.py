"""Auditoría de PadelTracker100 (T-234). Sin red; lee `labels.zip`/`scripts.zip` en memoria, sin extraer.

Deduce la convención de `location_m` (sentido de `H`, ejes, escala, origen), la fracción de posiciones dentro de
pista y de `extent`, reconcilia los conteos del paper, busca marcas de recorte en `scripts.zip`/notebook (sólo como
texto: nunca se importa ni ejecuta) y compara las versiones de Zenodo. La salida es un único JSON determinista.

Uso:
    python scripts/research/pt100_audit.py --schema        # claves/tipos/formas de cada JSON de labels.zip
    python scripts/research/pt100_audit.py [--out F.json]  # auditoría completa (datasets/pt100/audit_t234.json)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from padel.court import COURT_LENGTH, COURT_WIDTH, NET_Y, SERVICE_Y_FAR, SERVICE_Y_NEAR

MAX_JSON_BYTES = 2 * 1024**3  # límite descomprimido por JSON de etiquetas
MAX_TEXT_BYTES = 5 * 1024**2  # límite por fichero de texto de scripts.zip
IMAGE_SIZES = ((1920, 1080), (1280, 720))
IMAGE_MARGIN = 0.05
DIRECTION_MIN_FRAC = 0.95
MIN_SPREAD = 0.1  # dispersión p5–p95 de las imágenes proyectadas, como fracción del tamaño de imagen
DELTA_PX = 20.0
DOMINANCE_RATIO = 3.0
CANON_Y = (0.0, 10.0, 20.0)
CANON_X = (0.0, 5.0, 10.0)
CANON_TOL = 0.5
SCALE_RANGE = (7.0, 11.0)
SWEEP_STEP = 0.05
MAX_LISTED_SEGMENTS = 20
CLIPS = ("FinalF_1", "FinalM_1")
# Cifras del paper (Data in Brief 65, 112546; leídas en T-106, nivel [A]).
PAPER = {
    "FinalF_1": {"frames": 45934, "ball_frames": 37904},
    "FinalM_1": {"frames": 53953, "ball_frames": 19320},
}
ANKLE_IDX = (15, 16)
YOUTUBE_IDS = ("Mdq42o4jdg0", "tCuZ6i-aVbY")
TEXT_SUFFIXES = (".py", ".ipynb", ".md", ".txt", ".sh", ".json", ".yaml", ".yml", ".cfg")
CUT_PATTERNS = {
    "timestamp": re.compile(r"\b\d{1,2}:\d{2}(:\d{2})?\b"),
    "-ss": re.compile(r"(?<![\w-])-ss\b"),
    "-to": re.compile(r"(?<![\w-])-to\b"),
    "ffmpeg": re.compile(r"ffmpeg", re.IGNORECASE),
    "yt-dlp/youtube": re.compile(r"yt-dlp|youtube", re.IGNORECASE),
    "youtube_id": re.compile("|".join(re.escape(i) for i in YOUTUBE_IDS)),
    "CAP_PROP_POS_FRAMES": re.compile(r"CAP_PROP_POS_FRAMES"),
    "CAP_PROP_POS_MSEC": re.compile(r"CAP_PROP_POS_MSEC"),
    "start/end/offset/trim+num": re.compile(r"\b(start|end|offset|trim)\w*\W{1,4}\d", re.IGNORECASE),
}
LICENSE_HINT = re.compile(r"\b(license|licence|copyright|spdx)\b", re.IGNORECASE)


# --------------------------------------------------------------------------------------------------------------------
# Esquema
# --------------------------------------------------------------------------------------------------------------------


def schema_of(obj, depth: int = 0, max_depth: int = 6):
    """Forma de un valor JSON sin valores: tipos, claves y longitudes."""
    if isinstance(obj, dict):
        if depth >= max_depth:
            return {"type": "dict", "n": len(obj)}
        return {"type": "dict", "n": len(obj), "keys": {k: schema_of(v, depth + 1, max_depth) for k, v in obj.items()}}
    if isinstance(obj, list):
        out = {"type": "list", "n": len(obj)}
        if obj and depth < max_depth:
            out["first"] = schema_of(obj[0], depth + 1, max_depth)
        return out
    return {"type": type(obj).__name__}


def read_json_member(zf: zipfile.ZipFile, name: str):
    info = zf.getinfo(name)
    if info.file_size > MAX_JSON_BYTES:
        raise ValueError(f"{name}: demasiado grande")
    with zf.open(name) as f:
        return json.load(f)


def cmd_schema(labels_zip: Path) -> dict:
    out = {}
    with zipfile.ZipFile(labels_zip) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.filename.endswith(".json"):
                out[info.filename] = schema_of(read_json_member(zf, info.filename))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Homografía y posiciones
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Frame:
    image_id: int
    H: np.ndarray  # 3x3
    extent: tuple  # (x0, x1, y0, y1) en las unidades de `extent` del fichero
    pos: np.ndarray  # (n, 2) `location_m` (puede tener NaN)
    px: np.ndarray | None = None  # (n, 2) `location_px_raw` si existe


def _pts(v) -> list:
    try:
        if v is not None and len(v) == 2:
            return [float(v[0]), float(v[1])]
    except (TypeError, ValueError):
        pass
    return [math.nan, math.nan]


def parse_homography(entries: list[dict]) -> tuple[list[Frame], dict]:
    """Un `Frame` por `image_id` (la primera entrada); cuenta duplicados exactos y no idénticos."""
    seen: dict[int, str] = {}
    frames: list[Frame] = []
    dup_entries = 0
    nonidentical = 0
    for e in entries:
        iid = int(e["image_id"])
        sig = json.dumps(e, sort_keys=True)
        if iid in seen:
            dup_entries += 1
            if seen[iid] != sig:
                nonidentical += 1
            continue
        seen[iid] = sig
        loc = e.get("location_m") or {}
        pos = np.array([_pts(v) for v in loc.values()], float).reshape(-1, 2)
        rawpx = e.get("location_px_raw")
        px = np.array([_pts(v) for v in rawpx.values()], float).reshape(-1, 2) if rawpx else None
        ext = tuple(float(v) for v in e.get("extent", (math.nan,) * 4))
        frames.append(Frame(iid, np.array(e["H"], float), ext, pos, px))
    frames.sort(key=lambda f: f.image_id)
    return frames, {"entries": len(entries), "dup_entries": dup_entries, "dup_nonidentical": nonidentical}


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float)).reshape(-1, 2)
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(all="ignore"):
        return ph[:, :2] / ph[:, 2:3]


def is_singular(H: np.ndarray) -> bool:
    if not np.all(np.isfinite(H)):
        return True
    sv = np.linalg.svd(H, compute_uv=False)
    return bool(sv[0] == 0 or sv[-1] <= 1e-12 * sv[0])


def _groups(frames: list[Frame]) -> dict[bytes, list[int]]:
    g: dict[bytes, list[int]] = {}
    for i, f in enumerate(frames):
        g.setdefault(f.H.tobytes(), []).append(i)
    return g


def h_direction(frames: list[Frame], sizes=IMAGE_SIZES, margin: float = IMAGE_MARGIN) -> dict:
    """Sentido de `H` probando `H` y `H^-1` sobre `location_m`: el sentido en que las imágenes caen dentro de la
    imagen (± margin) para ≥ 95 % de las posiciones es pista→imagen; el otro, imagen→pista (`G`).

    `direction`: `image_to_court` (H mapea píxeles a `location_m`), `court_to_image`, `ambiguous` o `none`.
    """
    chunks: list[tuple[np.ndarray, np.ndarray]] = []  # (H, posiciones finitas) de las H no singulares
    for idxs in _groups(frames).values():
        H = frames[idxs[0]].H
        if is_singular(H):
            continue
        pos = np.vstack([frames[i].pos for i in idxs])
        pos = pos[np.all(np.isfinite(pos), axis=1)]
        if len(pos):
            chunks.append((H, pos))
    n = int(sum(len(p) for _, p in chunks))
    result = {"direction": "none", "size": None, "n_positions": n, "tried": []}
    if n == 0:
        return result
    for w, h in sizes:
        lo = np.array([-margin * w, -margin * h])
        hi = np.array([(1 + margin) * w, (1 + margin) * h])
        proj = {"h": [], "hinv": []}
        for H, pos in chunks:
            proj["h"].append(_apply(H, pos))
            proj["hinv"].append(_apply(np.linalg.inv(H), pos))
        frac, spread = {}, {}
        for fn, parts in proj.items():
            q = np.vstack(parts)
            with np.errstate(invalid="ignore"):
                frac[fn] = float(np.mean(np.all((q >= lo) & (q <= hi), axis=1)))
            qf = q[np.all(np.isfinite(q), axis=1)]
            # un mapa metros→píxeles reparte los jugadores por la imagen; una H que aplicada a metros da
            # valores diminutos «cae dentro» de la imagen sin significar nada: se exige dispersión
            spread[fn] = (
                [float(np.percentile(qf[:, k], 95) - np.percentile(qf[:, k], 5)) / s for k, s in enumerate((w, h))]
                if len(qf)
                else [0.0, 0.0]
            )
        fh, fhi = frac["h"], frac["hinv"]
        result["tried"].append(
            {
                "size": [w, h],
                "frac_H_in_image": fh,
                "frac_Hinv_in_image": fhi,
                "spread_H": spread["h"],
                "spread_Hinv": spread["hinv"],
            }
        )
        pass_h = fh >= DIRECTION_MIN_FRAC and min(spread["h"]) >= MIN_SPREAD
        pass_hinv = fhi >= DIRECTION_MIN_FRAC and min(spread["hinv"]) >= MIN_SPREAD
        if pass_h and pass_hinv:
            result.update(direction="ambiguous", size=[w, h])
            return result
        if pass_hinv:
            result.update(direction="image_to_court", size=[w, h])
            return result
        if pass_h:
            result.update(direction="court_to_image", size=[w, h])
            return result
    return result


def g_matrix(H: np.ndarray, direction: str) -> np.ndarray:
    """`G`: matriz píxel → coordenadas de `location_m` (la propia `H` o su inversa según el sentido)."""
    if direction == "image_to_court":
        return H
    if direction == "court_to_image":
        return np.linalg.inv(H)
    raise ValueError(f"sentido de H no determinado: {direction}")


def axes_from_homography(G: np.ndarray, Q: np.ndarray, delta: float = DELTA_PX) -> tuple[np.ndarray, np.ndarray]:
    """Matriz `A` (2x2, entera) por punto base de imagen `Q` (m,2), con `p_ours = A·p_pt + b`.

    Eje largo de PT100 = componente de mayor |d_down| (d_down = G(q+(0,Δ))−G(q), hacia la cámara); `y` nuestra
    crece al alejarse de la cámara: signo −sign(d_down[largo]). `x` nuestra crece hacia la derecha de la imagen:
    signo +sign(d_right[ancho]). Devuelve (A (m,2,2), dominante (m,) = |d_down[largo]| ≥ 3·|d_down[ancho]|).
    Un punto con signo nulo o no finito da A = 0 y dominante falso.
    """
    Q = np.atleast_2d(np.asarray(Q, float))
    g0 = _apply(G, Q)
    dd = _apply(G, Q + np.array([0.0, delta])) - g0
    dr = _apply(G, Q + np.array([delta, 0.0])) - g0
    m = len(Q)
    A = np.zeros((m, 2, 2), int)
    dom = np.zeros(m, bool)
    for i in range(m):
        if not (np.all(np.isfinite(dd[i])) and np.all(np.isfinite(dr[i]))):
            continue
        L = int(np.argmax(np.abs(dd[i])))
        W = 1 - L
        sy = -np.sign(dd[i, L])
        sx = np.sign(dr[i, W])
        if sy == 0 or sx == 0:
            continue
        A[i, 0, W] = int(sx)
        A[i, 1, L] = int(sy)
        dom[i] = abs(dd[i, L]) >= DOMINANCE_RATIO * abs(dd[i, W])
    return A, dom


def axes_per_frame(frames: list[Frame], direction: str) -> dict:
    """`A` por fotograma (con jugadores y `H` no singular) y su resumen: mayoritaria, acuerdo y tramos."""
    codes: dict[int, tuple] = {}
    dom: dict[int, bool] = {}
    for idxs in _groups(frames).values():
        H = frames[idxs[0]].H
        if is_singular(H):
            continue
        G = g_matrix(H, direction)
        Ginv = np.linalg.inv(G)
        use, Q = [], []
        for i in idxs:
            p = frames[i].pos
            p = p[np.all(np.isfinite(p), axis=1)]
            if len(p):
                use.append(i)
                Q.append(_apply(Ginv, p).mean(axis=0))
        if not use:
            continue
        A, d = axes_from_homography(G, np.array(Q))
        for k, i in enumerate(use):
            codes[i] = tuple(int(v) for v in A[k].ravel())
            dom[i] = bool(d[k])
    order = sorted(codes)
    if not order:
        return {"n_frames": 0, "majority": None}
    cnt = Counter(codes[i] for i in order)
    maj, nmaj = cnt.most_common(1)[0]
    valid = [i for i in order if any(codes[i])]
    segs, cur = [], None
    for i in order:
        bad = codes[i] != maj
        if bad and cur is None:
            cur = [frames[i].image_id, frames[i].image_id, 1]
        elif bad:
            cur[1], cur[2] = frames[i].image_id, cur[2] + 1
        elif cur is not None:
            segs.append(cur)
            cur = None
    if cur is not None:
        segs.append(cur)
    M = np.array(maj).reshape(2, 2)
    return {
        "n_frames": len(order),
        "majority": list(maj),
        "majority_matrix": M.tolist(),
        "det_A": round(float(np.linalg.det(M))),
        "agreement": nmaj / len(order),
        "dominant_fraction": sum(dom[i] for i in order) / len(order),
        "n_invalid_frames": len(order) - len(valid),
        "n_codes": len(cnt),
        "segments_total": len(segs),
        "segments": segs[:MAX_LISTED_SEGMENTS],
    }


def to_court(pos: np.ndarray, A: np.ndarray, b) -> np.ndarray:
    """`p_ours = A·p_pt + b` para posiciones (n,2)."""
    return np.asarray(pos, float) @ np.asarray(A, float).T + np.asarray(b, float)


def estimate_origin(pos_list: list[np.ndarray]) -> dict:
    """Origen `b` tras aplicar `A` (con `b = 0`): red = intervalo de `y` que separa 2+2 en más fotogramas con
    exactamente 4 posiciones; centro lateral = (p1+p99)/2 de `x`. Sólo se fija un valor canónico exacto si el
    estimado está a ≤ 0,5 m de uno; si no, se usa el estimado y se dice «origen no canónico»."""
    lo, hi = [], []
    for p in pos_list:
        if len(p) == 4 and np.all(np.isfinite(p)):
            ys = np.sort(p[:, 1])
            lo.append(ys[1])
            hi.append(ys[2])
    lo, hi = np.array(lo), np.array(hi)
    out: dict = {"n_four_frames": len(lo), "n_hat": None, "separating_fraction": None}
    if len(lo):
        grid = np.arange(lo.min(), hi.max() + SWEEP_STEP / 2, SWEEP_STEP)
        counts = np.zeros(len(grid), int)
        for s in range(0, len(grid), 256):
            g = grid[s : s + 256, None]
            counts[s : s + 256] = np.sum((lo[None, :] < g) & (g < hi[None, :]), axis=1)
        best = counts.max()
        idx = np.flatnonzero(counts == best)
        run_end = idx[0]
        while run_end + 1 < len(counts) and counts[run_end + 1] == best:
            run_end += 1
        out["n_hat"] = float((grid[idx[0]] + grid[run_end]) / 2)
        out["separating_fraction"] = float(best / len(lo))
        # diagnóstico (no fija nada): mediana del punto medio del hueco 2+2 de cada fotograma
        out["net_midgap_median"] = float(np.median((lo + hi) / 2))
    allpos = np.vstack([p for p in pos_list if len(p)]) if pos_list else np.empty((0, 2))
    allpos = allpos[np.all(np.isfinite(allpos), axis=1)]
    if len(allpos):
        p1, p99 = np.percentile(allpos[:, 0], [1, 99])
        out["x_p1"], out["x_p99"], out["c_hat"] = float(p1), float(p99), float((p1 + p99) / 2)
    else:
        out["c_hat"] = None
    by_est = None if out["n_hat"] is None else NET_Y - out["n_hat"]
    bx_est = None if out["c_hat"] is None else COURT_WIDTH / 2 - out["c_hat"]
    canonical = True
    b = []
    for est, canon in ((bx_est, CANON_X), (by_est, CANON_Y)):
        if est is None:
            b.append(None)
            canonical = False
            continue
        near = min(canon, key=lambda c: abs(c - est))
        if abs(near - est) <= CANON_TOL:
            b.append(near)
        else:
            b.append(est)
            canonical = False
    out.update(
        b_x_est=bx_est,
        b_y_est=by_est,
        b=b,
        canonical=canonical,
        label="canónico" if canonical else "origen no canónico",
    )
    return out


def scale_check(pos_A: np.ndarray) -> dict:
    """Ancho p0,5–p99,5 de `x` tras `A`: debe estar en [7, 11] m; si no, «escala dudosa»."""
    p = np.asarray(pos_A, float)
    p = p[np.all(np.isfinite(p), axis=1)]
    if not len(p):
        return {"width_m": None, "ok": False, "label": "escala dudosa"}
    lo, hi = np.percentile(p[:, 0], [0.5, 99.5])
    w = float(hi - lo)
    ok = SCALE_RANGE[0] <= w <= SCALE_RANGE[1]
    return {"width_m": w, "ok": ok, "label": "escala plausible" if ok else "escala dudosa"}


def inside_mask(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 2)
    with np.errstate(invalid="ignore"):
        return (p[:, 0] >= 0) & (p[:, 0] <= COURT_WIDTH) & (p[:, 1] >= 0) & (p[:, 1] <= COURT_LENGTH)


def fraction_inside(pts: np.ndarray, singular: np.ndarray | None = None) -> dict:
    """Dentro de [0,10]×[0,20]. No finitas y posiciones de fotogramas con `H` singular se cuentan aparte: nunca
    cuentan como dentro ni como 0."""
    p = np.asarray(pts, float).reshape(-1, 2)
    fin = np.all(np.isfinite(p), axis=1)
    sing = np.zeros(len(p), bool) if singular is None else np.asarray(singular, bool)
    ok = fin & ~sing
    inside = int(np.sum(ok & inside_mask(p)))
    n = len(p)
    return {
        "n": n,
        "inside": inside,
        "outside": int(np.sum(ok)) - inside,
        "non_finite": int(np.sum(~fin)),
        "singular_h": int(np.sum(fin & sing)),
        "fraction_inside": inside / n if n else None,
    }


def extent_semantics(frames: list[Frame]) -> str:
    vals = [abs(v) for f in frames for v in f.extent if math.isfinite(v)]
    return "metros" if vals and max(vals) < 50 else "píxeles"


def inside_extent_masks(frames: list[Frame], direction: str) -> list[np.ndarray]:
    """Por fotograma, máscara de posiciones dentro de su `extent` (x0, x1, y0, y1). En metros se prueba sobre
    `location_m`; en píxeles, sobre `G^-1(location_m)`. No finito o `extent` ausente → fuera."""
    sem = extent_semantics(frames)
    out = []
    for f in frames:
        p = f.pos
        if sem == "píxeles":
            if is_singular(f.H):
                out.append(np.zeros(len(p), bool))
                continue
            p = _apply(np.linalg.inv(g_matrix(f.H, direction)), p)
        x0, x1, y0, y1 = f.extent
        with np.errstate(invalid="ignore"):
            out.append((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1))
    return out


def outside_extent(frames: list[Frame], direction: str) -> dict:
    masks = inside_extent_masks(frames, direction)
    n = sum(len(m) for m in masks)
    non_finite = sum(int(np.sum(~np.all(np.isfinite(f.pos), axis=1))) for f in frames)
    inside = sum(int(m.sum()) for m in masks)
    outside = n - inside - non_finite
    return {
        "semantics": extent_semantics(frames),
        "n": n,
        "inside": inside,
        "outside": outside,
        "non_finite": non_finite,
        "fraction_outside": outside / n if n else None,
    }


def extent_corroboration(frames: list[Frame], A: np.ndarray, b) -> dict:
    """Límites de `extent` (en metros) transformados a nuestra convención y líneas de pista a ≤ 0,3 m."""
    lines_x = {"lateral izq.": 0.0, "lateral der.": COURT_WIDTH}
    lines_y = {
        "fondo cercano": 0.0,
        "saque cercano": SERVICE_Y_NEAR,
        "red": NET_Y,
        "saque lejano": SERVICE_Y_FAR,
        "fondo lejano": COURT_LENGTH,
    }
    ext = Counter(f.extent for f in frames)
    if not ext or extent_semantics(frames) != "metros":
        return {"distinct_extents": len(ext), "matches": []}
    e = ext.most_common(1)[0][0]
    corners = np.array([[e[0], e[2]], [e[1], e[3]]])
    c = to_court(corners, A, b)
    xs, ys = sorted(c[:, 0]), sorted(c[:, 1])
    matches = []
    for axis, vals, lines in (("x", xs, lines_x), ("y", ys, lines_y)):
        for v in vals:
            near = [n for n, ln in lines.items() if abs(v - ln) <= 0.3]
            matches.append({"axis": axis, "value_m": float(v), "line": near[0] if near else None})
    return {"distinct_extents": len(ext), "extent_ours": [xs[0], xs[1], ys[0], ys[1]], "matches": matches}


# --------------------------------------------------------------------------------------------------------------------
# (c) conteos
# --------------------------------------------------------------------------------------------------------------------


def frame_index(file_name: str, fallback: int) -> int:
    m = re.findall(r"\d+", file_name or "")
    return int(m[-1]) if m else fallback


def count_report(
    coco: dict,
    hom_indices: set[int] | None = None,
    pose_indices: set[int] | None = None,
    main_category: int | None = None,
) -> dict:
    """Conteos de un COCO (imágenes, cajas, histograma por imagen, duplicados, área 0, categorías, huecos de índice).
    `hom_indices`/`pose_indices`: índices de fotograma con jugadores en la homografía / en la pose (para los huecos)."""
    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    idx_of = {im["id"]: frame_index(im.get("file_name", ""), im["id"]) for im in images}
    per_image = Counter(a["image_id"] for a in anns)
    hist = Counter("1" if c == 1 else "2" if c == 2 else "3+" for c in per_image.values())
    seen = set()
    dup = zero = 0
    for a in anns:
        key = (a["image_id"], a.get("category_id"), tuple(a.get("bbox", ())))
        if key in seen:
            dup += 1
        seen.add(key)
        if not a.get("area", 1):
            zero += 1
    cats = Counter(a.get("category_id") for a in anns)
    other = None if main_category is None else len(anns) - cats.get(main_category, 0)
    indices = sorted(set(idx_of.values()))
    out: dict = {
        "images": len(images),
        "boxes": len(anns),
        "images_with_box": len(per_image),
        "images_without_box": len(images) - len(per_image),
        "images_with_2_boxes_or_more": int(sum(1 for c in per_image.values() if c >= 2)),
        "boxes_per_image_hist": {k: hist.get(k, 0) for k in ("1", "2", "3+")},
        "duplicate_boxes": dup,
        "zero_area_boxes": zero,
        "boxes_other_category": other,
        "category_hist": {str(k): v for k, v in sorted(cats.items(), key=lambda kv: str(kv[0]))},
        "annotations_with_unknown_image": sum(1 for a in anns if a["image_id"] not in idx_of),
    }
    if indices:
        lo, hi = indices[0], indices[-1]
        have = set(indices)
        gaps = [i for i in range(lo, hi + 1) if i not in have]
        out.update(index_min=lo, index_max=hi, index_span=hi - lo + 1, gaps=len(gaps))
        if hom_indices is not None:
            out["gaps_with_players_in_homography"] = sum(1 for i in gaps if i in hom_indices)
        if pose_indices is not None:
            out["gaps_with_players_in_pose"] = sum(1 for i in gaps if i in pose_indices)
    return out


def explain_ball(rep: dict, paper_ball_frames: int) -> dict:
    n_multi = rep["images_with_2_boxes_or_more"]
    if rep["images_with_box"] == paper_ball_frames:
        cause = f"el paper cuenta fotogramas con pelota; {n_multi} imágenes con más de una caja"
        explained = True
    else:
        cause = "sin explicar"
        explained = False
    return {
        "paper": paper_ball_frames,
        "boxes": rep["boxes"],
        "images_with_box": rep["images_with_box"],
        "difference_boxes_minus_paper": rep["boxes"] - paper_ball_frames,
        "images_with_more_than_one_box": n_multi,
        "explained": explained,
        "cause": cause,
    }


def explain_frames(rep: dict, paper_frames: int) -> dict:
    span = rep.get("index_span")
    gaps = rep.get("gaps", 0)
    with_players = rep.get("gaps_with_players_in_homography", 0) + rep.get("gaps_with_players_in_pose", 0)
    if span == paper_frames and gaps and with_players == 0:
        cause = f"los {gaps} huecos del índice de fotograma son fotogramas sin jugador (ni en homografía ni en pose)"
        explained = True
    elif span == paper_frames and gaps:
        cause = f"el rango de índices casa con el paper; de {gaps} huecos, {with_players} tienen jugadores"
        explained = False
    elif span == paper_frames:
        cause = "el rango de índices casa con el paper y no hay huecos"
        explained = True
    else:
        cause = "sin explicar"
        explained = False
    return {
        "paper": paper_frames,
        "images": rep["images"],
        "index_span": span,
        "gaps": gaps,
        "difference_span_minus_images": None if span is None else span - rep["images"],
        "explained": explained,
        "cause": cause,
    }


# --------------------------------------------------------------------------------------------------------------------
# (d) recorte de los vídeos
# --------------------------------------------------------------------------------------------------------------------


def scan_cut_markers(sources: list[tuple[str, str]]) -> dict:
    """Busca patrones de recorte en ficheros de texto `(nombre, contenido)`. Devuelve fichero, línea y patrones,
    nunca la línea literal (la licencia de `scripts.zip` no está verificada y el repo es público)."""
    hits = []
    lic = []
    for name, text in sources:
        for n, line in enumerate(text.splitlines(), 1):
            pats = sorted(p for p, rx in CUT_PATTERNS.items() if rx.search(line))
            if pats:
                hits.append({"file": name, "line": n, "patterns": pats})
            if LICENSE_HINT.search(line):
                lic.append({"file": name, "line": n})
    return {"matches": hits, "license_hints": lic}


LENGTH_RE = re.compile(r"\['length'\]\s*=\s*'(\d+):(\d{2}):(\d{2}(?:\.\d+)?)'")
FPS = 30


def notebook_clip_lengths(texts: list[str]) -> list[dict]:
    """Duraciones de clip (`H:MM:SS.ss`) que escribe el notebook, en s y en fotogramas a 30 fps. Sólo dice la
    duración del clip, no dónde empieza dentro del vídeo de YouTube."""
    out = []
    for t in texts:
        for h, m, s in LENGTH_RE.findall(t):
            sec = int(h) * 3600 + int(m) * 60 + float(s)
            out.append({"seconds": sec, "frames_at_30fps": sec * FPS})
    return out


def read_text_members(zip_path: Path) -> tuple[list[tuple[str, int]], list[tuple[str, str]]]:
    """(miembros con tamaño, textos legibles) de un zip, en memoria y sin extraer."""
    members, texts = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            members.append((info.filename, info.file_size))
            if info.filename.lower().endswith(TEXT_SUFFIXES) and info.file_size <= MAX_TEXT_BYTES:
                texts.append((info.filename, zf.read(info).decode("utf-8", "replace")))
    return members, texts


# --------------------------------------------------------------------------------------------------------------------
# (e) versiones de Zenodo
# --------------------------------------------------------------------------------------------------------------------


def _record_files(rec: dict) -> dict[str, dict]:
    out = {}
    for f in rec.get("files", []):
        key = f.get("key") or f.get("filename") or f.get("filename_")
        out[key] = {"key": key, "size": f.get("size"), "checksum": f.get("checksum")}
    return out


def _record_license(rec: dict):
    lic = (rec.get("metadata") or {}).get("license")
    return lic.get("id") if isinstance(lic, dict) else lic


def compare_versions(old: dict, new: dict) -> dict:
    fo, fn = _record_files(old), _record_files(new)
    same = sorted(k for k in fo if k in fn and fo[k]["checksum"] == fn[k]["checksum"])
    diff = sorted(k for k in fo if k in fn and fo[k]["checksum"] != fn[k]["checksum"])
    only_old = sorted(k for k in fo if k not in fn)
    only_new = sorted(k for k in fn if k not in fo)
    sums_new = {v["checksum"] for v in fn.values()}
    sums_old = {v["checksum"] for v in fo.values()}
    unpaired_old = sorted(k for k, v in fo.items() if v["checksum"] not in sums_new)
    unpaired_new = sorted(k for k, v in fn.items() if v["checksum"] not in sums_old)
    return {
        "old": {"id": old.get("id"), "license": _record_license(old), "files": [fo[k] for k in sorted(fo)]},
        "new": {"id": new.get("id"), "license": _record_license(new), "files": [fn[k] for k in sorted(fn)]},
        "same": same,
        "different_checksum": diff,
        "only_old": only_old,
        "only_new": only_new,
        "unpaired_old_by_checksum": unpaired_old,
        "unpaired_new_by_checksum": unpaired_new,
        "differ_in_content": bool(unpaired_old or unpaired_new),
    }


# --------------------------------------------------------------------------------------------------------------------
# Auditoría de un clip
# --------------------------------------------------------------------------------------------------------------------


def _residuals(res: np.ndarray) -> dict:
    res = res[np.isfinite(res)]
    if not len(res):
        return {"n": 0, "median_m": None, "p95_m": None}
    return {"n": len(res), "median_m": float(np.median(res)), "p95_m": float(np.percentile(res, 95))}


def px_raw_residual(frames: list[Frame], direction: str) -> dict:
    """[C] `G(location_px_raw)` frente a `location_m`, mismo orden de claves."""
    res = []
    for f in frames:
        if f.px is None or len(f.px) != len(f.pos) or is_singular(f.H):
            continue
        G = g_matrix(f.H, direction)
        res.append(np.linalg.norm(_apply(G, f.px) - f.pos, axis=1))
    return _residuals(np.concatenate(res)) if res else {"n": 0, "median_m": None, "p95_m": None}


def ankle_residual(frames: list[Frame], pose: dict, direction: str) -> dict:
    """[C] Media de los tobillos (COCO 15 y 16, visibilidad > 0) proyectada con `G`, emparejada por vecino más
    cercano con `location_m` del mismo `image_id`."""
    by_id = {f.image_id: f for f in frames}
    pts: dict[int, list] = {}
    for a in pose.get("annotations", []):
        f = by_id.get(a["image_id"])
        if f is None or is_singular(f.H):
            continue
        kp = a["keypoints"]
        vis = [(kp[3 * i], kp[3 * i + 1]) for i in ANKLE_IDX if kp[3 * i + 2] > 0]
        if vis:
            pts.setdefault(a["image_id"], []).append(np.mean(vis, axis=0))
    res = []
    for iid in sorted(pts):
        f = by_id[iid]
        loc = f.pos[np.all(np.isfinite(f.pos), axis=1)]
        if not len(loc):
            continue
        proj = _apply(g_matrix(f.H, direction), np.array(pts[iid]))
        d = np.linalg.norm(proj[:, None, :] - loc[None, :, :], axis=2)
        res.append(d.min(axis=1))
    return _residuals(np.concatenate(res)) if res else {"n": 0, "median_m": None, "p95_m": None}


def audit_positions(frames: list[Frame], hom_stats: dict) -> dict:
    """(a) y (b) sobre los fotogramas de un clip."""
    out: dict = {"homography": dict(hom_stats)}
    out["homography"]["distinct_H"] = len(_groups(frames))
    out["homography"]["singular_h_frames"] = sum(1 for f in frames if is_singular(f.H))
    counts = Counter(len(f.pos) for f in frames)
    out["homography"]["players_per_frame_hist"] = {str(k): v for k, v in sorted(counts.items())}
    out["homography"]["frames"] = len(frames)
    d = h_direction(frames)
    out["direction"] = d
    if d["direction"] not in ("image_to_court", "court_to_image"):
        out["verdict"] = "sentido de H no determinado"
        return out
    out["px_raw_residual"] = px_raw_residual(frames, d["direction"])
    ax = axes_per_frame(frames, d["direction"])
    out["axes"] = ax
    if not ax["n_frames"] or not any(ax["majority"]):
        out["verdict"] = "ejes no determinados"
        return out
    A = np.array(ax["majority"]).reshape(2, 2)
    pos_A = [to_court(f.pos, A, (0, 0)) for f in frames]
    out["scale"] = scale_check(np.vstack(pos_A))
    org = estimate_origin(pos_A)
    out["origin"] = org
    b = np.array([0.0 if v is None else v for v in org["b"]])
    sing = np.concatenate([np.full(len(f.pos), is_singular(f.H)) for f in frames])
    pos_all = to_court(np.vstack([f.pos for f in frames]), A, b)
    inside = fraction_inside(pos_all, sing)
    masks = np.concatenate(inside_extent_masks(frames, d["direction"]))
    ok = np.all(np.isfinite(pos_all), axis=1) & ~sing
    ins = inside_mask(pos_all) & ok
    inside["breakdown"] = {
        "inside_court_inside_extent": int(np.sum(ins & masks)),
        "inside_court_outside_extent": int(np.sum(ins & ~masks)),
        "outside_court_inside_extent": int(np.sum(ok & ~ins & masks)),
        "outside_court_outside_extent": int(np.sum(ok & ~ins & ~masks)),
    }
    # diagnóstico: con el origen canónico más cercano al estimado (no sustituye al estimado)
    near_b = [min(c, key=lambda v: abs(v - e)) for c, e in ((CANON_X, b[0]), (CANON_Y, b[1]))]
    alt = fraction_inside(to_court(np.vstack([f.pos for f in frames]), A, near_b), sing)
    inside["alt_canonical_origin"] = {"b": near_b, "fraction_inside": alt["fraction_inside"], "inside": alt["inside"]}
    out["inside_court"] = inside
    out["outside_extent"] = outside_extent(frames, d["direction"])
    out["extent_corroboration"] = extent_corroboration(frames, A, b)
    out["A"] = ax["majority_matrix"]
    out["b"] = [float(v) for v in b]
    out["canonical_origin"] = org["canonical"]
    return out


def _pose_indices(pose: dict) -> set[int]:
    idx = {im["id"]: frame_index(im.get("file_name", ""), im["id"]) for im in pose.get("images", [])}
    return {idx.get(a["image_id"], a["image_id"]) for a in pose.get("annotations", [])}


def audit_clip(clip: str, hom: dict, ball: dict, pose: dict) -> dict:
    frames, hstats = parse_homography(hom["homography"])
    out = audit_positions(frames, hstats)
    out["ankle_residual"] = (
        ankle_residual(frames, pose, out["direction"]["direction"])
        if out["direction"]["direction"] in ("image_to_court", "court_to_image")
        else None
    )
    hom_idx = {frame_index(e.get("file_name", ""), e["image_id"]) for e in hom["homography"]}
    pose_idx = _pose_indices(pose)
    ball_rep = count_report(ball, hom_idx, pose_idx, main_category=1)
    pose_rep = count_report(pose, hom_idx, pose_idx)
    out["counts"] = {
        "ball": ball_rep,
        "pose": pose_rep,
        "ball_vs_paper": explain_ball(ball_rep, PAPER[clip]["ball_frames"]),
        "frames_vs_paper": explain_frames(ball_rep, PAPER[clip]["frames"]),
        "paper_presence": {
            "paper_ball_frames": PAPER[clip]["ball_frames"],
            "paper_frames": PAPER[clip]["frames"],
            "ratio": PAPER[clip]["ball_frames"] / PAPER[clip]["frames"],
        },
    }
    return out


# --------------------------------------------------------------------------------------------------------------------
# Salida determinista y E/S
# --------------------------------------------------------------------------------------------------------------------


def canonical(obj):
    """Floats a 4 decimales (NaN/inf → None), tipos numpy a nativos, tuplas a listas."""
    if isinstance(obj, dict):
        return {str(k): canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [canonical(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return round(obj, 4) if math.isfinite(obj) else None
    return obj


def dump_json(obj) -> str:
    return json.dumps(canonical(obj), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def audit(data: Path) -> dict:
    result: dict = {"schema": "pt100-audit/v1", "clips": {}}
    with zipfile.ZipFile(data / "labels.zip") as zf:
        for clip in CLIPS:
            base = f"2022_BCN_{clip}"
            hom = read_json_member(zf, f"{base}_homography.json")
            ball = read_json_member(zf, f"{base}_ball.json")
            pose = read_json_member(zf, f"{base}_pose.json")
            result["clips"][clip] = audit_clip(clip, hom, ball, pose)
            del hom, ball, pose
    sources: list[tuple[str, str]] = []
    members: list[tuple[str, int]] = []
    if (data / "scripts.zip").exists():
        members, texts = read_text_members(data / "scripts.zip")
        sources += [(f"scripts.zip/{n}", t) for n, t in texts]
    notebooks = sorted(p for p in data.glob("*.ipynb"))
    for nb in notebooks:
        sources.append((nb.name, nb.read_text(encoding="utf-8", errors="replace")))
    scan = scan_cut_markers(sources)
    scan["members"] = [{"name": n, "bytes": s} for n, s in members]
    scan["notebooks"] = [nb.name for nb in notebooks]
    scan["notebook_clip_lengths"] = notebook_clip_lengths([t for n, t in sources if n.endswith(".ipynb")])
    result["cut_markers"] = scan
    fetch = data / "fetch.json"
    if fetch.exists():
        rep = json.loads(fetch.read_text())
        result["downloaded_files"] = [
            {"name": f["name"], "bytes": f["bytes"], "sha256": f["sha256"]} for f in rep["files"]
        ]
    zen = data / "zenodo"
    if (zen / "14653706.json").exists() and (zen / "17020011.json").exists():
        result["zenodo_versions"] = compare_versions(
            json.loads((zen / "14653706.json").read_text()), json.loads((zen / "17020011.json").read_text())
        )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "pt100")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--schema", action="store_true")
    a = ap.parse_args(argv)
    if a.schema:
        sys.stdout.write(dump_json(cmd_schema(a.data / "labels.zip")))
        return 0
    out = a.out or a.data / "audit_t234.json"
    out.write_text(dump_json(audit(a.data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
