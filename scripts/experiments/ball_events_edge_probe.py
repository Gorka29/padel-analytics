"""Precriba de la guarda HIGH-2 de las semicajas de borde (T-224, ronda 3, paso 1). No toca `src/`.

Uso:
    .venv/bin/python scripts/experiments/ball_events_edge_probe.py

Carga `ball_events.py` de `cf3740b` (semicajas + guarda de la ronda 1) con `git show` a un directorio temporal y lo
importa con otro nombre de módulo; con `burst_edge=True` explícito. La guarda se cambia sustituyendo el atributo
`_edge_ambiguous` del módulo cargado (misma firma; G1-G3 ignoran `c`). Las guardas viven aquí; el paso 3 las porta.

1. Reproducción con la guarda de la ronda 1: 22 golpes HIGH-2 con semicaja mayoritariamente real (y sólo esos, entre
   los 80 por celda), E1 = [(-1, 6)], E2 = [(52, 59)] y 43 semicajas adoptadas en SC1. Si algo no reproduce, no se criba.
2. Para G1, G2 y G3: rechazados de 22, E1/E2, semicajas de SC1 perdidas de 43 y, informativo, HIGH-1 (i=245, 392, 612).
3. Regla fija: pasa la primera de G1 -> G2 -> G3 con E1 y E2 intactos, >= 20/22 rechazados y <= 21/43 perdidas.

Guardas (N = 2 * burst_max_frames = 24 f; P = picos GLR reales a 2..N f del borde cerrado):
  G1  contraste «semicaja» (u_S) frente a «ráfaga larga» (u_L) con un pico libre; ambigua si D(p') < burst_glr para algún p'.
  G2  igual con «un pico libre» o «dos picos libres lejanos» (`_far_pairs`, burst_edge_gap) en cada modelo.
  G3  ambigua si P no está vacío.
Nada de tiempos en la salida: dos ejecuciones dan los mismos bytes.
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tests"))

from ball_events_burst_control import high2_burst, mostly_real
from ball_events_burst_eval import _case, _series
from ball_scenarios import random_shot

from padel.sim import Camera
from padel.tracking.ball import remove_outliers

SRC_SHA = "cf3740b"
SHIFT = np.array([20.0, -15.0])
HIGH2_SETS = {  # (lado, L) -> golpes i (default_rng([i, 5]))
    ("inicio", 14): [9, 26],
    ("inicio", 16): [3, 9, 34, 58],
    ("inicio", 20): [3, 5, 42, 58],
    ("final", 14): [5, 6, 33, 55, 60],
    ("final", 16): [40, 55, 69, 76],
    ("final", 20): [40, 43, 55],
}
HIGH1_INFO = (245, 392, 612)


def load_module(sha: str = SRC_SHA):
    """`ball_events.py` del commit `sha`, importado como módulo `ball_events_<sha>`."""
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{sha}:src/padel/tracking/ball_events.py"],
                         check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"ball_events_{sha}.py"
        path.write_text(src)
        spec = importlib.util.spec_from_file_location(f"ball_events_{sha}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ guardas candidatas
def _candidates(real, a: int, b: int, n_max: int) -> list[int]:
    """P: picos reales a 2..N f del borde cerrado (b para `(-1, b]`, a para `(a, n-1]`)."""
    if a == -1:
        return [p for p in real if b + 2 <= p <= b + n_max]
    return [p for p in real if a - n_max <= p <= a - 2]


def _rss_pair(m, tt, Y, u, two: bool, gap: float) -> float:
    """RSS mínimo de `[B, H_j, H_j^2, u]` (un pico libre) y, con `two`, de dos picos libres lejanos."""
    cs = np.unique(tt)
    ks = (cs[:-1] + cs[1:]) / 2
    H = np.maximum(tt[None, :] - ks[:, None], 0)
    B = m._burst_base(tt, m.EventParams().burst_poly_deg)
    nk, mm = H.shape
    col = np.broadcast_to(u[None, :, None], (nk, mm, 1))
    base = np.broadcast_to(B, (nk, mm, B.shape[1]))
    A1 = np.concatenate([base, H[..., None], (H * H)[..., None], col], 2)
    best = float(m._batch_lsq(A1, Y)[0].min())
    if two:
        i1, i2 = np.triu_indices(nk, 1)
        i1, i2 = m._far_pairs(tt, i1, i2, gap)
        if len(i1):
            base2 = np.broadcast_to(B, (len(i1), mm, B.shape[1]))
            col2 = np.broadcast_to(u[None, :, None], (len(i1), mm, 1))
            A2 = np.concatenate([base2, H[i1][..., None], (H[i1] ** 2)[..., None],
                                 H[i2][..., None], (H[i2] ** 2)[..., None], col2], 2)
            best = min(best, float(m._batch_lsq(A2, Y)[0].min()))
    return best


def _contrast(m, t, uv, idx, a, b, pp, sigma, dt, prm, two) -> float | None:
    """D(p') = (RSS_L - RSS_S) / sigma^2 con p' el pico de salida de la ráfaga larga; None si la ventana no existe."""
    first = a == -1
    if first:
        left = idx[idx <= pp]
        right = idx[(idx > pp) & (idx <= pp + prm.max_window)][: prm.k]
        if len(right) < prm.min_side + 1:
            return None
    else:
        left = idx[(idx <= pp) & (idx > pp - prm.max_window)][-prm.k:]
        right = idx[idx > pp]
        if len(left) < prm.min_side + 1:
            return None
    w = np.r_[left, right]
    tt = (t[w] - t[w].mean()) / dt
    Y = uv[w]
    if first:
        u_s, u_l = (w <= b), ((w > b) & (w <= pp))
    else:
        u_s, u_l = (w > a), ((w > pp) & (w <= a))
    rs = _rss_pair(m, tt, Y, u_s.astype(float), two, prm.burst_edge_gap)
    rl = _rss_pair(m, tt, Y, u_l.astype(float), two, prm.burst_edge_gap)
    return (rl - rs) / sigma**2


def make_guard(m, kind: str, n_max: int | None = None):
    """Guarda `_edge_ambiguous(t, uv, idx, a, b, peaks, c, sigma, dt, prm) -> bool` (True = rechaza la semicaja)."""
    def guard(t, uv, idx, a, b, peaks, c, sigma, dt, prm) -> bool:
        nn = 2 * prm.burst_max_frames if n_max is None else n_max
        P = _candidates(peaks, a, b, nn)
        if kind == "G3":
            return bool(P)
        for p in P:
            for pp in (p - 1, p, p + 1):
                if not (pp > b if a == -1 else pp < a):
                    continue
                d = _contrast(m, t, uv, idx, a, b, pp, sigma, dt, prm, two=(kind == "G2"))
                if d is not None and d < prm.burst_glr:
                    return True
        return False
    return guard


# ------------------------------------------------------------------ cajas
def run_semiboxes(m, t, uv, prm):
    """Por el camino de `run_boxes`: `remove_outliers` -> `split_runs` -> `_find_bursts`. Devuelve
    `[(caja global (a, b), es_semicaja, inicio_tramo)]`."""
    clean = remove_outliers(uv)
    out = []
    for r in m.split_runs(clean, prm.split_gap_frames):
        n = r.stop - r.start
        for a, b in m._find_bursts(t[r], clean[r], prm):
            out.append(((r.start + a, r.start + b), a == -1 or b == n - 1, r.start))
    return out


def high2_case(i: int, L: int, side: str, cam):
    rng = np.random.default_rng([i, 5])
    s = random_shot(rng, cam, 1.0, 0.1)
    s0, shift = high2_burst(rng, len(s.t), L, side)
    uv = s.uv.copy()
    uv[s0:s0 + L] += shift
    return s.t, uv, s0


def real_semis(m, prm, i, L, side, cam) -> int:
    """Semicajas mayoritariamente sobre datos reales del golpe HIGH-2 `i`."""
    t, uv, s0 = high2_case(i, L, side, cam)
    return sum(semi and mostly_real(bx, s0, L) for bx, semi, _ in run_semiboxes(m, t, uv, prm))


def edge_case(cam, seed: int, end: bool, length: int = 7):
    """`_edge_case` de los tests de `cf3740b`: ráfaga de `length` f pegada al primer fotograma o acabando en el último."""
    t, xyz, _events = _case()
    rng = np.random.default_rng(seed)
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(t), 2))
    uv[rng.random(len(t)) < 0.10] = np.nan
    s0 = len(t) - length if end else 0
    uv[s0:s0 + length] += SHIFT
    return t, uv


def sc1_series(cam):
    """SC1: `displaced` edge / edge_end, L = 5, 7, 10, semillas 0-11 (las `_series` de `ball_events_burst_eval`)."""
    t, xyz, _events = _case()
    out = []
    for pos in ("edge", "edge_end"):
        for L in (5, 7, 10):
            s0 = 0 if pos == "edge" else len(t) - L
            for seed in range(12):
                uv, _ = _series(cam, t, xyz, None, "displaced", s0, L, SHIFT, seed)
                out.append((pos, L, seed, t, uv))
    return out


def sc1_semis(m, prm, t, uv) -> int:
    return sum(semi for _bx, semi, _ in run_semiboxes(m, t, uv, prm))


def main() -> int:
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], check=False,
                         capture_output=True, text=True).stdout.strip()
    print(f"ball_events_edge_probe  módulo={SRC_SHA}  git={sha}")
    m = load_module()
    prm = m.EventParams(burst_edge=True)
    orig = m._edge_ambiguous
    cam = Camera.default()
    sets = [(side, L, i) for (side, L), ii in HIGH2_SETS.items() for i in ii]
    series = sc1_series(cam)

    # ---- 1. reproducción con la guarda de la ronda 1
    print("\n== Reproducción (guarda de la ronda 1) ==")
    ok = True
    for (side, L), ii in HIGH2_SETS.items():
        got = [i for i in range(80) if real_semis(m, prm, i, L, side, cam) > 0]
        same = got == sorted(ii)
        ok &= same
        print(f"  {side:6s} L={L}: golpes con semicaja mayoritariamente real {got}  esperado {sorted(ii)}  "
              f"{'OK' if same else 'DIFIERE'}")
    t1, uv1 = edge_case(cam, 0, False)
    t2, uv2 = edge_case(cam, 2, True)
    e1, e2 = m._find_bursts(t1, uv1, prm), m._find_bursts(t2, uv2, prm)
    ok1, ok2 = e1 == [(-1, 6)], e2 == [(52, 59)]
    ok &= ok1 and ok2
    print(f"  E1 {e1} esperado [(-1, 6)] {'OK' if ok1 else 'DIFIERE'};  E2 {e2} esperado [(52, 59)] "
          f"{'OK' if ok2 else 'DIFIERE'}")
    base = {(pos, L, seed): sc1_semis(m, prm, t, uv) for pos, L, seed, t, uv in series}
    n_series = sum(1 for v in base.values() if v > 0)
    n_semis = sum(base.values())
    ok3 = n_semis == 43
    ok &= ok3
    print(f"  SC1: series con semicaja {n_series}, semicajas {n_semis} de {len(series)} series, esperado 43 "
          f"{'OK' if ok3 else 'DIFIERE'}")
    if not ok:
        print("\nREPRODUCCIÓN NO CUADRA: no se criba (NEEDS-TECH-ANSWER).")
        return 1

    # ---- 2. cribado
    print("\n== Precriba G1 / G2 / G3 ==")
    rows = {}
    for kind in ("G1", "G2", "G3"):
        m._edge_ambiguous = make_guard(m, kind)
        rej = [(side, L, i) for side, L, i in sets if real_semis(m, prm, i, L, side, cam) == 0]
        r1 = m._find_bursts(t1, uv1, prm)
        r2 = m._find_bursts(t2, uv2, prm)
        lost = [(pos, L, seed) for pos, L, seed, t, uv in series
                if base[(pos, L, seed)] > 0 and sc1_semis(m, prm, t, uv) == 0]
        h1 = {}
        for i in HIGH1_INFO:
            s = random_shot(np.random.default_rng([i, 9]), cam, noise_px=1.0, drop=0.10, outliers=3)
            h1[i] = [bx for bx, semi, _ in run_semiboxes(m, s.t, s.uv, prm) if semi]
        rows[kind] = (len(rej), r1, r2, len(lost))
        print(f"  {kind}: rechazados {len(rej)}/22  E1 {r1}  E2 {r2}  semicajas perdidas {len(lost)}/43")
        print(f"      no rechazados: {[x for x in sets if x not in rej]}")
        print(f"      perdidas: {lost}")
        print(f"      HIGH-1 (informativo) semicajas que quedan: {h1}")
    m._edge_ambiguous = orig

    print("\n== Regla ==")
    chosen = None
    for kind in ("G1", "G2", "G3"):
        n_rej, r1, r2, n_lost = rows[kind]
        passed = r1 == [(-1, 6)] and r2 == [(52, 59)] and n_rej >= 20 and n_lost <= 21
        print(f"  {kind}: E1/E2 {'intactos' if r1 == [(-1, 6)] and r2 == [(52, 59)] else 'ROTOS'}, "
              f"rechaza {n_rej}/22 (>= 20: {n_rej >= 20}), pierde {n_lost}/43 (<= 21: {n_lost <= 21}) -> "
              f"{'PASA' if passed else 'no pasa'}")
        if passed and chosen is None:
            chosen = kind
    print(f"  ELEGIDA: {chosen if chosen else 'ninguna (parada definitiva)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
