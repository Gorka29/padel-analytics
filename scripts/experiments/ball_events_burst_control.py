"""Control negativo de las cajas de ráfaga (T-222): HIGH-1 (outliers aislados) y HIGH-2 (ráfagas en el borde).

Uso:
    .venv/bin/python scripts/experiments/ball_events_burst_control.py {high1,high2,all}
        [--config nombre[:clave=valor,...]]... [--n-high1 800] [--n-high2 80] [--jobs N]

Cada `--config` es un `EventParams` con esos campos (valores con `ast.literal_eval`). La PRIMERA es la
referencia y la salida compara cada una de las demás con ella; sin `--config` hay una sola, `main`, sin
sobrescribir nada (modo «antes»). Un campo que el `EventParams` importado no tiene es un error.
Para medir otro árbol: `PYTHONPATH=<worktree>/src` (la cabecera imprime `padel.__file__` y el SHA de git).

HIGH-1: `random_shot(default_rng([i, 9]), cam, noise_px=1, drop=0.1, outliers=3)`, i en 0..n-1. Tramo que cambia =
un tramo de `split_runs` cuya lista de cajas difiere de la referencia. Acierto = uno a uno, mismo tipo (y pared),
|Δt|·30 <= 2; de más = predichos - aciertos. Observaciones buenas anuladas = las que sobreviven a
`remove_outliers`, dentro de una caja `(a, b]`, a < 12 px de la proyección real.

HIGH-2: `random_shot(default_rng([i, 5]), cam, 1, 0.1)`; la ráfaga (25 px, ángulo aleatorio) de L fotogramas empieza
(o acaba) a 5-7 f del borde. Se cuenta las cajas mayoritariamente sobre datos reales. El orden de las llamadas a la
RNG y el literal 6.283 son parte del control.
Nada de tiempos en la salida: dos ejecuciones dan los mismos bytes.
"""

import argparse
import ast
import dataclasses
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

from ball_scenarios import random_shot

import padel
from padel.court import CourtCalibration
from padel.sim import Camera
from padel.tracking.ball import remove_outliers, track_ball
from padel.tracking.ball_events import EventParams, _find_bursts, split_runs

FPS = 30.0
GOOD_PX = 12.0  # los outliers de HIGH-1 están a 25 px y el ruido es de 1 px
HIGH2_LENGTHS = (14, 16, 20)
HIGH2_SIDES = ("inicio", "final")


def parse_config(spec: str) -> tuple[str, dict]:
    """`nombre[:clave=valor,...]` -> (nombre, campos); error si el `EventParams` importado no tiene un campo."""
    name, _, rest = spec.partition(":")
    kv = {}
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        kv[k] = ast.literal_eval(v)
    unknown = sorted(set(kv) - {f.name for f in dataclasses.fields(EventParams)})
    if unknown:
        raise ValueError(f"campos desconocidos en EventParams: {unknown} (configuración {name!r})")
    return name, kv


def match_events(got, events, tol_frames: float = 2.0) -> int:
    """Aciertos uno a uno: cada predicho empareja con un único real del mismo tipo (y pared) a ±`tol_frames`."""
    used: set[int] = set()
    n = 0
    for e in events:
        k = "bounce" if e.kind == "bounce" else "wall"
        cands = [(abs(p.t - e.t) * FPS, j) for j, p in enumerate(got)
                 if j not in used and p.kind == k and abs(p.t - e.t) * FPS <= tol_frames
                 and (k == "bounce" or p.wall == e.wall)]
        if cands:
            used.add(min(cands)[1])
            n += 1
    return n


def run_boxes(t: np.ndarray, uv: np.ndarray, prm: EventParams) -> list[tuple[slice, list[tuple[int, int]]]]:
    """Cajas `(a, b]` por tramo, por el camino de `track_ball`: `remove_outliers` -> `split_runs` -> `_find_bursts`.
    Las cajas llevan el inicio del tramo sumado (índices de la serie completa)."""
    clean = remove_outliers(uv)
    out = []
    for r in split_runs(clean, prm.split_gap_frames):
        bx = _find_bursts(t[r], clean[r], prm)
        out.append((r, [(r.start + a, r.start + b) for a, b in bx]))
    return out


def good_nullified(uv: np.ndarray, proj: np.ndarray, boxes: list[tuple[int, int]]) -> int:
    """Observaciones que sobreviven a `remove_outliers`, dentro de alguna caja `(a, b]`, a < 12 px de la real."""
    clean = remove_outliers(uv)
    near = np.hypot(*(clean - proj).T) < GOOD_PX  # NaN -> False
    cut = np.zeros(len(uv), bool)
    for a, b in boxes:
        cut[a + 1:b + 1] = True
    return int((cut & near).sum())


def mostly_real(box: tuple[int, int], s0: int, L: int) -> bool:
    """Caja `(a, b]` con menos de la mitad de sus fotogramas sobre la ráfaga `[s0, s0+L)`."""
    a, b = box
    overlap = min(b, s0 + L - 1) - max(a, s0 - 1)
    return overlap < 0.5 * (b - a)


def high2_burst(rng: np.random.Generator, n: int, L: int, side: str) -> tuple[int, np.ndarray]:
    """Inicio de la ráfaga y desplazamiento: 5-7 f del borde. El orden de las llamadas a la RNG es el del control."""
    q = int(rng.integers(5, 8))
    s0 = q if side == "inicio" else n - L - q
    ang = rng.uniform(0, 6.283)
    if s0 < 0 or s0 + L > n:
        raise ValueError(f"ráfaga fuera de la serie: s0={s0} L={L} n={n}")
    return s0, 25.0 * np.array([np.cos(ang), np.sin(ang)])


def run_high1(cfgs: list[tuple[str, dict]], n: int, jobs: int) -> list[str]:
    kvs = [kv for _, kv in cfgs]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(_h1_job, [(i, kvs) for i in range(n)], chunksize=8))
    lines = [f"HIGH-1: {n} golpes random_shot(default_rng([i, 9]), noise_px=1, drop=0.1, outliers=3)"]
    ref = cfgs[0][0]
    if len(cfgs) == 1:
        tot = sum(r["n_events"] for r in rows)
        hits = sum(r["cfg"][0]["hits"] for r in rows)
        pred = sum(r["cfg"][0]["pred"] for r in rows)
        lines.append(f"  [{ref}] (antes) golpes {n}  eventos reales {tot}  aciertos {hits}  predichos {pred}  "
                     f"de más {pred - hits}  cajas {sum(r['cfg'][0]['boxes'] for r in rows)}  "
                     f"buenas anuladas {sum(r['cfg'][0]['good'] for r in rows)}")
        return lines
    for k in range(1, len(cfgs)):
        name = cfgs[k][0]
        ch = [r for r in rows if r["cfg"][k]["changed"]]
        lines.append(f"  [{name}] frente a [{ref}]: tramos que cambian {sum(r['cfg'][k]['changed'] for r in ch)}"
                     f"  golpes que cambian {len(ch)}")
        if ch:
            tot = sum(r["n_events"] for r in ch)
            h0, h1 = (sum(r["cfg"][j]["hits"] for r in ch) for j in (0, k))
            p0, p1 = (sum(r["cfg"][j]["pred"] for r in ch) for j in (0, k))
            lines.append(f"    aciertos {h0}->{h1} de {tot}  predichos {p0}->{p1}  de más {p0 - h0}->{p1 - h1}")
        lines.append(f"    cajas {sum(r['cfg'][0]['boxes'] for r in rows)}->{sum(r['cfg'][k]['boxes'] for r in rows)}"
                     f"  buenas anuladas en tramos que cambian "
                     f"{sum(r['cfg'][k]['good_ref_changed'] for r in ch)}->{sum(r['cfg'][k]['good_changed'] for r in ch)}"
                     f"  en los {n}: {sum(r['cfg'][0]['good'] for r in rows)}->{sum(r['cfg'][k]['good'] for r in rows)}")
        for r in ch:
            c0, c1 = r["cfg"][0], r["cfg"][k]
            lines.append(f"    i={r['i']} cajas {c1['box_list']} aciertos {c0['hits']}->{c1['hits']} de {r['n_events']}"
                         f"  de más {c0['pred'] - c0['hits']}->{c1['pred'] - c1['hits']}")
    return lines


def _h1_job(args):
    """Un golpe de HIGH-1: cajas por configuración y, si alguna cambia, `track_ball` con las dos (o con la única)."""
    i, kvs = args
    cam = Camera.default()
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    s = random_shot(np.random.default_rng([i, 9]), cam, noise_px=1.0, drop=0.10, outliers=3)
    proj = cam.project(s.xyz)
    prms = [EventParams(**kv) for kv in kvs]
    runs = [run_boxes(s.t, s.uv, p) for p in prms]
    cfg = []
    for k, p in enumerate(prms):
        changed = [j for j, (_, bx) in enumerate(runs[k]) if bx != runs[0][j][1]] if k else []
        boxes = [b for _, bx in runs[k] for b in bx]
        cfg.append({"boxes": len(boxes), "box_list": boxes, "changed": len(changed),
                    "good": good_nullified(s.uv, proj, boxes),
                    "good_changed": good_nullified(s.uv, proj, [b for j in changed for b in runs[k][j][1]]),
                    "good_ref_changed": good_nullified(
                        s.uv, proj, [b for j in changed for b in runs[0][j][1]]),
                    "hits": None, "pred": None})
    if len(prms) == 1 or any(c["changed"] for c in cfg):
        for k, p in enumerate(prms):
            ev = track_ball(s.t, s.uv, calib, params=p).events
            cfg[k]["hits"], cfg[k]["pred"] = match_events(ev, s.events), len(ev)
    return {"i": i, "n_events": len(s.events), "cfg": cfg}


def _h2_job(args):
    side, L, i, kvs = args
    cam = Camera.default()
    rng = np.random.default_rng([i, 5])
    s = random_shot(rng, cam, 1.0, 0.1)
    s0, shift = high2_burst(rng, len(s.t), L, side)
    uv = s.uv.copy()
    uv[s0:s0 + L] += shift
    out = []
    for kv in kvs:
        boxes = [b for _, bx in run_boxes(s.t, uv, EventParams(**kv)) for b in bx]
        out.append((len(boxes), sum(mostly_real(b, s0, L) for b in boxes)))
    return out


def run_high2(cfgs: list[tuple[str, dict]], n: int, jobs: int) -> list[str]:
    kvs = [kv for _, kv in cfgs]
    lines = [f"HIGH-2: {n} golpes por celda, ráfaga de 25 px y ángulo aleatorio a 5-7 f del borde; "
             + "cajas mayoritariamente sobre datos reales / cajas"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for side in HIGH2_SIDES:
            for L in HIGH2_LENGTHS:
                rows = list(pool.map(_h2_job, [(side, L, i, kvs) for i in range(n)], chunksize=8))
                cells = "  ".join(f"[{name}] {sum(r[k][1] for r in rows)}/{sum(r[k][0] for r in rows)}"
                                  for k, (name, _) in enumerate(cfgs))
                lines.append(f"  {side:6s} L={L:<3d} {cells}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["high1", "high2", "all"])
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--n-high1", type=int, default=800)
    ap.add_argument("--n-high2", type=int, default=80)
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args(argv)
    try:
        cfgs = [parse_config(c) for c in a.config] or [("main", {})]
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    root = Path(padel.__file__).resolve().parents[2]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    print(f"padel.__file__ = {padel.__file__}  git={sha}  configs={cfgs}")
    if a.what in ("high1", "all"):
        print("\n".join(run_high1(cfgs, a.n_high1, a.jobs)))
    if a.what in ("high2", "all"):
        print("\n".join(run_high2(cfgs, a.n_high2, a.jobs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
