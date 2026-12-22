"""T-136: secuencias S1–S4 desde `padel.sim`, referencia congelada de TrackEval y tabla del diario.

Uso (con el extra `[bench]`, en el venv aparte; ver el diseño):
  python tests/trackeval_sequences.py --write    # regenera tests/data/trackeval_t136.json con TrackEval
  python tests/trackeval_sequences.py --report   # tabla Markdown secuencia × métrica (nuestro, TrackEval, diferencia)

El fichero guarda las ENTRADAS (ids y posiciones/cajas redondeadas), los valores de TrackEval y la procedencia.
Los tests sólo lo leen. Los constructores son puros: `padel.sim` + `default_rng(semilla)`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))

from padel.bench.tracking import TrackFrame, from_boxes, from_points, tracking_metrics
from padel.sim import SIM_VERSION, Camera, player_bbox, simulate_rally

DATA = ROOT / "tests" / "data" / "trackeval_t136.json"
N = 150  # fotogramas por secuencia (5 s a 30 fps)
SEED_RALLY = 1  # S1, S2, S4
SEED_NOISE = 5  # S3, S3b (el rally)
SEED_PRED = 136  # ruido de predicción de S3
SEED_BOX = 1360  # ruido de cajas de S3b
SIGMA_M = 0.12
SIGMA_PX = 2.0
DEC_M, DEC_PX = 4, 3  # redondeo de las entradas: 1e-4 m, 1e-3 px
CORE = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "IDSW", "Frag")
SEQ_ORDER = ("S1", "S2", "S3", "S3b", "S4a", "S4b", "S4c")


def _gt(seed: int) -> np.ndarray:
    """GT (N, 4, 2) = P1–P4 de `simulate_rally(seed)`, primeros N fotogramas (el rally debe durar ≥ N)."""
    r = simulate_rally(seed, detections=False)
    if len(r.t) < N:
        raise RuntimeError(f"semilla {seed}: el rally dura {len(r.t)} < {N} fotogramas")
    return np.stack([r.players_xy[f"P{i}"][:N] for i in range(1, 5)], axis=1)


def _pack(gt_ids, gt, pred_ids, pred, dec: int) -> list:
    cols = 2 if dec == DEC_M else 4
    g = np.round(np.asarray(gt, float).reshape(-1, cols), dec)
    p = np.round(np.asarray(pred, float).reshape(-1, cols), dec)
    return [[int(i) for i in gt_ids], g.tolist(), [int(i) for i in pred_ids], p.tolist()]


def _split_at(gt: np.ndarray, target: int, a: int, b: int) -> int:
    """Fotograma cercano a `target` (≥ 1) donde los compañeros `a`, `b` están a > 1 m."""
    d = np.linalg.norm(gt[:, a] - gt[:, b], axis=-1)
    for off in range(N):
        for k in (target + off, target - off):
            if 1 <= k < N and d[k] > 1.0 and d[k - 1] > 1.0:
                return k
    raise RuntimeError("no hay un fotograma con compañeros separados")


def s1() -> dict:
    gt = _gt(SEED_RALLY)
    frames = [_pack([1, 2, 3, 4], gt[t], [101, 102, 103, 104], gt[t], DEC_M) for t in range(N)]
    return {"kind": "points", "frames": frames}


def s2() -> dict:
    gt = _gt(SEED_RALLY)
    k1 = _split_at(gt, N // 2, 0, 1)
    k2 = _split_at(gt, 3 * N // 4, 2, 3)
    frames = []
    for t in range(N):
        ids = [101, 102, 103, 104]
        if t >= k1:
            ids[0], ids[1] = ids[1], ids[0]
        if t >= k2:
            ids[2], ids[3] = ids[3], ids[2]
        frames.append(_pack([1, 2, 3, 4], gt[t], ids, gt[t], DEC_M))
    return {"kind": "points", "frames": frames, "swap_frames": [k1, k2]}


def _s3_raw() -> tuple[
    np.ndarray, np.ndarray, list[list[int]], list[np.ndarray], list[list[int]], list[np.ndarray]
]:
    """GT (N,4,2) y, por fotograma, GT presente, ids y posiciones predichos (con el fantasma 900)."""
    gt = _gt(SEED_NOISE)
    rng = np.random.default_rng(SEED_PRED)
    pred = gt + rng.normal(0.0, SIGMA_M, gt.shape)
    big = rng.random((N, 4)) < 0.03  # 3 % con error de 0,6–0,9 m
    ang = rng.uniform(0.0, 2 * np.pi, (N, 4))
    mag = rng.uniform(0.6, 0.9, (N, 4))
    pred = np.where(big[..., None], gt + mag[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1), pred)
    present = np.ones((N, 4), bool)
    ids = np.tile(np.arange(101, 105), (N, 1))
    for j in range(4):
        for lo, hi in ((15, 50), (80, 125)):
            length = int(rng.integers(5, 21))
            start = int(rng.integers(lo, hi + 1))
            present[start:start + length, j] = False
        end = start + length
        ids[end:, j] = 201 + j  # tras el segundo hueco el track reaparece con id nuevo
    empty = int(rng.integers(5, 15))  # un fotograma entero sin predicciones
    a4 = int(rng.integers(30, 120))  # P4 sale de cámara 10 fotogramas, su predicción sigue
    gt_present = np.ones((N, 4), bool)
    gt_present[a4:a4 + 10, 3] = False
    p0 = int(rng.integers(0, N - 30))  # fantasma de la pista vecina, 30 fotogramas, x = −1,5 m
    ghost = np.zeros((N, 2))
    ghost[:, 0] = -1.5
    ghost[:, 1] = 6.0 + 0.05 * np.cumsum(rng.normal(0.0, 1.0, N))
    ghost += rng.normal(0.0, SIGMA_M, ghost.shape)
    gt_ids_t, pred_ids_t, pred_xy_t, gt_xy_t = [], [], [], []
    for t in range(N):
        gsel = np.flatnonzero(gt_present[t])
        gt_ids_t.append((gsel + 1).tolist())
        gt_xy_t.append(gt[t, gsel])
        psel = [] if t == empty else np.flatnonzero(present[t]).tolist()
        pi = [int(ids[t, j]) for j in psel]
        px = [pred[t, j] for j in psel]
        if p0 <= t < p0 + 30 and t != empty:
            pi.append(900)
            px.append(ghost[t])
        pred_ids_t.append(pi)
        pred_xy_t.append(np.array(px).reshape(-1, 2))
    return gt, gt_present, gt_ids_t, gt_xy_t, pred_ids_t, pred_xy_t


def s3() -> dict:
    _, _, gt_ids, gt_xy, pred_ids, pred_xy = _s3_raw()
    return {"kind": "points", "frames": [_pack(gt_ids[t], gt_xy[t], pred_ids[t], pred_xy[t], DEC_M)
                                         for t in range(N)]}


def s3b() -> dict:
    _, _, gt_ids, gt_xy, pred_ids, pred_xy = _s3_raw()
    cam = Camera.default()
    rng = np.random.default_rng(SEED_BOX)
    frames = []
    for t in range(N):
        gb = [player_bbox(cam, xy) for xy in gt_xy[t]]
        noise = rng.normal(0.0, SIGMA_PX, (len(pred_ids[t]), 4))
        pb = np.array([player_bbox(cam, xy) for xy in pred_xy[t]]).reshape(-1, 4) + noise
        frames.append(_pack(gt_ids[t], np.array(gb).reshape(-1, 4), pred_ids[t], pb, DEC_PX))
    return {"kind": "boxes", "frames": frames}


def s4() -> dict[str, dict]:
    gt = _gt(SEED_RALLY)[:20]
    full = lambda t: _pack([1, 2, 3, 4], gt[t], [], np.zeros((0, 2)), DEC_M)
    only_pred = lambda t: _pack([], np.zeros((0, 2)), [101, 102, 103, 104], gt[t], DEC_M)
    empty = _pack([], np.zeros((0, 2)), [], np.zeros((0, 2)), DEC_M)
    return {
        "S4a": {"kind": "points", "frames": [full(t) for t in range(20)]},
        "S4b": {"kind": "points", "frames": [only_pred(t) for t in range(20)]},
        "S4c": {"kind": "points", "frames": [empty for _ in range(20)]},
    }


def build_inputs() -> dict[str, dict]:
    return {"S1": s1(), "S2": s2(), "S3": s3(), "S3b": s3b(), **s4()}


def to_frames(seq: dict) -> list[TrackFrame]:
    """`TrackFrame`s de una secuencia guardada (la similitud se calcula en cada plataforma)."""
    cols = 4 if seq["kind"] == "boxes" else 2
    frames = [(g_ids, np.array(g, float).reshape(-1, cols), p_ids, np.array(p, float).reshape(-1, cols))
              for g_ids, g, p_ids, p in seq["frames"]]
    return from_boxes(frames) if seq["kind"] == "boxes" else from_points(frames)


def load(path: Path = DATA) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def provenance(commit: str) -> dict:
    import scipy

    return {
        "commit": commit, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "sim_version": SIM_VERSION,
        "seeds": {"rally": SEED_RALLY, "noise": SEED_NOISE, "pred": SEED_PRED, "box": SEED_BOX},
        "date": _dt.date.today().isoformat(), "n_frames": N,
    }


def write(path: Path = DATA) -> dict:
    from trackeval_oracle import trackeval_commit, trackeval_metrics

    seqs = build_inputs()
    for seq in seqs.values():
        seq["trackeval"] = trackeval_metrics(to_frames(seq))
    doc = {"trackeval": provenance(trackeval_commit()), "sequences": seqs}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    return doc


def report(doc: dict) -> str:
    rows = ["| Secuencia | Métrica | Nuestro | TrackEval | Diferencia |", "|---|---|---|---|---|"]
    for name in SEQ_ORDER:
        seq = doc["sequences"][name]
        ours = tracking_metrics(to_frames(seq))
        for m in CORE:
            o, t = ours[m], seq["trackeval"][m]
            diff = "NaN" if np.isnan(o) else f"{abs(o - t):.2e}"
            rows.append(f"| {name} | {m} | {o:.12g} | {t:.12g} | {diff} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--path", type=Path, default=DATA)
    a = ap.parse_args(argv)
    if a.write:
        doc = write(a.path)
        print(f"escrito {a.path} ({a.path.stat().st_size} bytes), TrackEval {doc['trackeval']['commit']}")
    else:
        print(report(load(a.path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
