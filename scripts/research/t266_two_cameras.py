"""T-266: mejora medida de una segunda cámara en el fondo opuesto, simulada con `padel.sim` (fuera del gate).

Estudio de investigación: NO cambia el pipeline, `src/` ni `detections.jsonl`. La segunda cámara es un giro de 180°
de la primera alrededor de la vertical por el centro de la pista (`opposite`). Mide, con los rallies de las semillas
0–9 (`simulate_rally`, 30 fps): (a) error del punto de apoyo de los jugadores de la mitad lejana con una y con dos
cámaras; (b) fracción de fotogramas con algún jugador ocluido; (c) error de la posición 3D de la pelota en el aire por
triangulación con ruido de 1 y 2 px y desfase entre cámaras de 0, 5 y 20 ms; y tres extras (E1–E3).
Diseño: `docs/designs/T-266.md`. Informe: `docs/research/T266_SECOND_CAMERA.md`.

Uso: `.venv/bin/python scripts/research/t266_two_cameras.py` (la tabla va a stdout, sin hora ni rutas, idéntica en
cada ejecución; el tiempo total, a stderr). Sólo `numpy` y `padel`.
"""

from __future__ import annotations

import sys
import time
import warnings
from functools import partial

import numpy as np

from padel.court import ANKLE_HEIGHT, NET_Y, CourtCalibration, G
from padel.sim import (
    NET_HEIGHT,
    SIM_VERSION,
    Camera,
    player_bbox,
    player_keypoints,
    simulate_rally,
)
from padel.tracking.players import ground_position
from padel.types import PlayerDetection

FPS = 30.0
SEEDS = tuple(range(10))
PLAYERS = ("P1", "P2", "P3", "P4")
S_ROT = np.diag([-1.0, -1.0, 1.0])  # giro de 180° alrededor de la vertical
B_ROT = np.array([10.0, 20.0, 0.0])  # X' = S·X + b: el centro de la pista (5; 10) queda fijo
USEFUL_P95_M = 0.20  # regla de lectura (fijada antes de medir): útil si p95 ≤ 20 cm; inútil si mediana > 20 cm


# ------------------------------------------------------------------ cámaras


def configs() -> dict[str, Camera]:
    """Las cámaras «realistas» de T-038 (la cámara 2 de cada una es `opposite`)."""
    d = Camera.default()
    return {"default": d, "corner": Camera.corner(), "roll+5": d.rotated(roll_deg=5.0),
            "roll-5": d.rotated(roll_deg=-5.0)}


def opposite(cam: Camera) -> Camera:
    """Cámara del fondo opuesto: giro de 180° alrededor de la vertical por (5; 10); misma K, tamaño y altura.

    `C' = S·C + b`, `R' = R·S`, de modo que `cam'.project(S·X + b) == cam.project(X)` y `det R' = +1`
    (un reflejo en y = 10 daría det −1: una cámara imposible)."""
    return Camera(K=cam.K.copy(), R=cam.R @ S_ROT, C=S_ROT @ cam.C + B_ROT, width=cam.width, height=cam.height)


def setup(cam: Camera, rng: np.random.Generator | None = None, click_sigma: float = 0.0):
    """(calibración, cámara recuperada) como en T-038; con `click_sigma` los clics llevan ruido gaussiano (E2)."""
    pts = cam.reference_image_points()
    if click_sigma > 0 and rng is not None:
        pts = {n: (u + click_sigma * rng.normal(), v + click_sigma * rng.normal()) for n, (u, v) in pts.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calib = CourtCalibration.from_points(pts, image_size=(cam.width, cam.height))
    return calib, calib.camera()


# ------------------------------------------------------------------ pelota (c)


def flight_frames(rally) -> tuple[np.ndarray, dict[str, int]]:
    """Fotogramas k en vuelo libre: sin evento (de cualquier tipo) con t ∈ [t_{k−1}, t_{k+1}], z > 0 en k−1, k, k+1
    y residuo de la parábola ‖X_{k+1} − 2X_k + X_{k−1} + (g/fps²)ẑ‖∞ ≤ 1e-9 m. Devuelve también los excluidos por
    cada motivo (en ese orden de prueba)."""
    t, X, fps = rally.t, rally.ball_xyz, rally.fps
    ev_t = np.array([e.t for e in rally.events], float)
    res = X[2:] - 2 * X[1:-1] + X[:-2]
    res[:, 2] += G / fps ** 2
    resid = np.abs(res).max(axis=1)
    keep: list[int] = []
    counts = {"evento": 0, "z<=0": 0, "residuo": 0}
    for k in range(1, len(t) - 1):
        if np.any((ev_t >= t[k - 1] - 1e-9) & (ev_t <= t[k + 1] + 1e-9)):
            counts["evento"] += 1
        elif not np.all(X[k - 1:k + 2, 2] > 0):
            counts["z<=0"] += 1
        elif resid[k - 1] > 1e-9:
            counts["residuo"] += 1
        else:
            keep.append(k)
    return np.array(keep, int), counts


def velocity_at(X: np.ndarray, ks: np.ndarray, fps: float) -> np.ndarray:
    """Velocidad en t_k por diferencia central; exacta para la parábola sin arrastre de `simulate_ball`."""
    return (X[ks + 1] - X[ks - 1]) * fps / 2.0


def ball_at(X: np.ndarray, ks: np.ndarray, delta, fps: float) -> np.ndarray:
    """Posición de la pelota en t_k + Δ: `X_k + v_k·Δ − ½gΔ²ẑ`, exacta para |Δ| ≤ 1/fps en fotogramas en vuelo."""
    d = np.broadcast_to(np.asarray(delta, float), np.shape(ks))[:, None]
    p = X[ks] + velocity_at(X, ks, fps) * d
    p[:, 2] -= 0.5 * G * d[:, 0] ** 2
    return p


def visible(cam: Camera, pts: np.ndarray) -> np.ndarray:
    """Pelota delante de la cámara y dentro de la imagen (criterio de `_rally_frames`)."""
    pts = np.atleast_2d(pts)
    front = ((pts - cam.C) @ cam.R.T)[:, 2] > 0
    uv = cam.project(pts)
    return front & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)


def triangulate(P1: np.ndarray, P2: np.ndarray, uv1: np.ndarray, uv2: np.ndarray,
                size: tuple[int, int]) -> np.ndarray:
    """DLT de dos vistas (N puntos) con los píxeles condicionados al estilo de Hartley (centro de la imagen y
    escala fija `max(w, h)/2`: con un solo punto por vista no hay centroide que usar)."""
    w, h = size
    s = max(w, h) / 2.0
    T = np.array([[1 / s, 0, -w / 2 / s], [0, 1 / s, -h / 2 / s], [0, 0, 1.0]])
    rows = []
    for P, uv in ((P1, uv1), (P2, uv2)):
        Pn = T @ P
        uvn = (np.c_[uv, np.ones(len(uv))] @ T.T)[:, :2]
        rows.append(uvn[:, 0:1, None] * Pn[2] - Pn[0])
        rows.append(uvn[:, 1:2, None] * Pn[2] - Pn[1])
    A = np.concatenate(rows, axis=1)  # (N, 4, 4)
    X = np.linalg.svd(A)[2][:, -1, :]
    return X[:, :3] / X[:, 3:4]


def ball_errors(X: np.ndarray, ks: np.ndarray, fps: float, cams, Ps, noise: np.ndarray, sigma: float, delta,
                interp: bool = False):
    """Error 3D (N×3, m) de triangular la pelota de los fotogramas `ks` con la vista 2 retrasada Δ.

    `noise` (N, ≥2, 2): ruido normal unitario de la vista 1, de la vista 2 en t_k + Δ y (E3) de la vista 2 en
    t_{k−1} + Δ. Con `interp` (E3) la vista 2 se lleva a t_k interpolando linealmente entre las dos observaciones
    (pesos Δ·fps y 1 − Δ·fps). Devuelve (error de los visibles, máscara de visibles)."""
    cam1, cam2 = cams
    Xk = X[ks]
    d = np.broadcast_to(np.asarray(delta, float), ks.shape)
    p2 = ball_at(X, ks, d, fps)
    ok = visible(cam1, Xk) & visible(cam2, p2)
    uv1 = cam1.project(Xk) + sigma * noise[:, 0]
    obs = cam2.project(p2) + sigma * noise[:, 1]
    if interp:
        pa = ball_at(X, ks, d - 1.0 / fps, fps)
        ok &= visible(cam2, pa)
        w = (d * fps)[:, None]
        obs = w * (cam2.project(pa) + sigma * noise[:, 2]) + (1 - w) * obs
    Xh = triangulate(Ps[0], Ps[1], uv1[ok], obs[ok], (cam1.width, cam1.height))
    return Xh - Xk[ok], ok


# ------------------------------------------------------------------ jugadores (a) y oclusión (b)

BODY = {"height": 1.8, "width": 0.7, "depth": 0.3, "paddle": 0.6}  # cuerpo volumétrico de T-038


def bodies(seed: int) -> dict[str, dict]:
    """Cuerpo por jugador, fijo en todo el rally; el lado de la pala se sortea con el flujo [seed, 2]."""
    rng = np.random.default_rng([seed, 2])
    return {p: {**BODY, "paddle_side": 1 if rng.integers(2) else -1} for p in PLAYERS}


def detect(cam: Camera, xy, body: dict, *, ankle_height: float = ANKLE_HEIGHT, keypoints: bool = True,
           sigma: float = 0.0, noise: np.ndarray | None = None) -> PlayerDetection:
    """Detección simulada de un jugador en `cam`: bbox recortado y, con `keypoints`, tobillos a `ankle_height`.

    `noise` (38,) es ruido normal unitario: 4 para el bbox y 17×2 para los keypoints; se escala por `sigma` px
    después de proyectar, el bbox se vuelve a recortar y la `conf` no cambia."""
    bb = np.array(player_bbox(cam, xy, **body), float)
    noisy = sigma > 0 and noise is not None
    if noisy:
        bb = bb + sigma * noise[:4]
        bb[[0, 2]] = np.clip(bb[[0, 2]], 0, cam.width)
        bb[[1, 3]] = np.clip(bb[[1, 3]], 0, cam.height)
    kp = None
    if keypoints:
        kp = player_keypoints(cam, xy, body["height"], ankle_height=ankle_height)
        if noisy:
            kp = [(u + sigma * noise[4 + 2 * i], v + sigma * noise[5 + 2 * i], c) for i, (u, v, c) in enumerate(kp)]
    return PlayerDetection(bbox=tuple(float(b) for b in bb), conf=0.9, keypoints=kp)


def locate(det: PlayerDetection, calib, pc):
    """Posición de apoyo con `ground_position` tal cual (configuración por defecto, fusión apagada)."""
    return ground_position(det, calib, pc)


def choose_camera(g1, g2, c1, c2, ref=None):
    """Elige la cámara cuyo centro está más cerca en el plano de la posición de referencia (`ref`, o `g1`, o `g2`);
    empate → cámara 1. Si la elegida no dio posición se usa la otra. Devuelve (g, índice de cámara 0/1, ¿recurrió
    a la otra?). Nunca mira la verdad salvo que se pase como `ref` (el oráculo)."""
    if ref is None:
        ref = g1 if g1 is not None else g2
    if ref is None:
        return None, 0, False
    ref = np.asarray(ref, float)
    pick = 1 if np.linalg.norm(ref - c2) < np.linalg.norm(ref - c1) - 1e-9 else 0
    gs = (g1, g2)
    if gs[pick] is not None:
        return gs[pick], pick, False
    other = 1 - pick
    if gs[other] is not None:
        return gs[other], other, True
    return None, pick, False


def overlap_fraction(a, b) -> float:
    """Fracción del área de la caja `a` tapada por la caja `b` (cajas x1, y1, x2, y2 sin recortar)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0


def cover_fractions(cam: Camera, xys: dict, bods: dict) -> dict[str, float]:
    """Por jugador: la mayor fracción de su bbox sin recortar tapada por UN jugador más cercano a la cámara
    (profundidad = z en el sistema de la cámara del punto (x, y, 0,9))."""
    names = list(xys)
    depth = {n: float(((np.array([xys[n][0], xys[n][1], 0.9]) - cam.C) @ cam.R.T)[2]) for n in names}
    box = {n: player_bbox(cam, xys[n], clip=False, **bods[n]) for n in names}
    return {p: max([overlap_fraction(box[p], box[q]) for q in names if q != p and depth[q] < depth[p]],
                   default=0.0) for p in names}


def occluded(cam: Camera, xys: dict, bods: dict, tau: float) -> set[str]:
    """Jugadores cuyo bbox sin recortar queda tapado al menos `tau` por otro más cercano a la cámara."""
    return {p for p, f in cover_fractions(cam, xys, bods).items() if f >= tau}


def feet_behind_net(cam: Camera, xy, ankle_height: float = ANKLE_HEIGHT) -> bool:
    """¿El segmento cámara→tobillo cruza el plano de la red dentro de la pista y por debajo de su altura?
    (La red es malla: «pies tras la malla», no oclusión total.)"""
    p = np.array([xy[0], xy[1], ankle_height], float)
    dy = p[1] - cam.C[1]
    if dy == 0:
        return False
    s = (NET_Y - cam.C[1]) / dy
    if not 0.0 < s < 1.0:
        return False
    x, z = cam.C[0] + s * (p[0] - cam.C[0]), cam.C[2] + s * (p[2] - cam.C[2])
    return bool(0.0 <= x <= 10.0 and z < NET_HEIGHT)


# ------------------------------------------------------------------ estudio

ROWS = (("tobillos 5 cm", True, 0.05), ("tobillos 8 cm", True, 0.08), ("tobillos 11 cm", True, 0.11),
        ("sólo bbox", False, ANKLE_HEIGHT))
TAUS = (0.30, 0.50)
SIGMAS = (1.0, 2.0)
DELTAS_MS = (0, 5, 20)
ZONES = ("[0,5)", "[5,10)", "[10,15)", "[15,20]")
BETAS = ("[0,120)", "[120,150)", "[150,165)", "[165,180]")


def load_truth() -> dict[int, tuple]:
    """Verdad por semilla: (rally sin detecciones, cuerpos)."""
    return {s: (simulate_rally(s, FPS, detections=False), bodies(s)) for s in SEEDS}


def pstats(e_m) -> tuple[float, float]:
    """(mediana, p95) en cm de una lista de errores en m; NaN si está vacía."""
    e = np.asarray(e_m, float)
    if e.size == 0:
        return float("nan"), float("nan")
    return float(np.median(e) * 100), float(np.percentile(e, 95) * 100)


def verdict(med_cm: float, p95_cm: float) -> str:
    """Regla de lectura fijada antes de medir: útil (p95 ≤ 20 cm), inútil (mediana > 20 cm), limitada."""
    if med_cm > USEFUL_P95_M * 100:
        return "inútil"
    return "útil" if p95_cm <= USEFUL_P95_M * 100 else "limitada"


def _ms(e_m) -> str:
    m, p = pstats(e_m)
    return f"{m:6.2f} {p:7.2f}"


def study_a(cfgs, truth) -> None:
    print("\n== (a) Punto de apoyo de los jugadores de la mitad lejana (y > 10), cm; ruido 1 px ==")
    print("cada fila: n fotogramas-jugador | 1 cámara (mediana p95) | 2 cámaras por estimación | oráculo (verdad) | "
          "None c1 / c2 / ambas | recurre a la otra | % elegida cámara 2")
    for ci, (name, cam1) in enumerate(cfgs.items()):
        cam2 = opposite(cam1)
        (cal1, pc1), (cal2, pc2) = setup(cam1), setup(cam2)
        c1, c2 = pc1.C[:2], pc2.C[:2]
        for ri, (rname, kp, ah) in enumerate(ROWS):
            control = name == "default" and ri == 1
            e1, e2, eo, ctrl_near, ctrl_far2 = [], [], [], [], []
            n = none1 = none2 = none_b = fallback = used2 = 0
            for seed, (r, bod) in truth.items():
                noise = np.random.default_rng([seed, 3, ci, ri]).normal(size=(len(r.t), 4, 2, 38))
                for k in range(len(r.t)):
                    for pi, p in enumerate(PLAYERS):
                        xy = r.players_xy[p][k]
                        far = xy[1] > NET_Y
                        if not far and not control:
                            continue
                        g1 = locate(detect(cam1, xy, bod[p], ankle_height=ah, keypoints=kp, sigma=1.0,
                                           noise=noise[k, pi, 0]), cal1, pc1)
                        if not far:
                            if g1 is not None:
                                ctrl_near.append(np.linalg.norm(g1 - xy))
                            continue
                        g2 = locate(detect(cam2, xy, bod[p], ankle_height=ah, keypoints=kp, sigma=1.0,
                                           noise=noise[k, pi, 1]), cal2, pc2)
                        n += 1
                        none1 += g1 is None
                        none2 += g2 is None
                        none_b += g1 is None and g2 is None
                        if g1 is not None:
                            e1.append(np.linalg.norm(g1 - xy))
                        if control and g2 is not None:
                            ctrl_far2.append(np.linalg.norm(g2 - xy))
                        g, idx, fb = choose_camera(g1, g2, c1, c2)
                        if g is not None:
                            e2.append(np.linalg.norm(g - xy))
                            used2 += idx == 1
                        fallback += fb
                        go, _, _ = choose_camera(g1, g2, c1, c2, ref=xy)
                        if go is not None:
                            eo.append(np.linalg.norm(go - xy))
            print(f"{name:8s} {rname:14s} n={n:5d} | 1c {_ms(e1)} | 2c {_ms(e2)} | or {_ms(eo)} | "
                  f"None {none1:4d}/{none2:4d}/{none_b:4d} | recurre {fallback:4d} | cám2 {100 * used2 / max(len(e2), 1):5.1f} %")
            if control:
                print(f"  control ({name}, {rname}): mitad cercana con la cámara 1 (n={len(ctrl_near)}) "
                      f"{_ms(ctrl_near)} | mitad lejana con la cámara 2 sola (n={len(ctrl_far2)}) {_ms(ctrl_far2)}")


def study_b(cfgs, truth) -> None:
    print("\n== (b) Oclusión entre jugadores (bbox sin recortar, cuerpo de T-038, sin ruido) ==")
    print("fracción de fotogramas con algún jugador ocluido: cámara 1 (= una sola cámara) | cámara 2 | en al menos "
          "una vista | el MISMO jugador en las dos vistas")
    for ci, (name, cam1) in enumerate(cfgs.items()):
        cam2 = opposite(cam1)
        F1, F2, close, feet = [], [], [], []
        for r, bod in truth.values():
            for k in range(len(r.t)):
                xys = {p: r.players_xy[p][k] for p in PLAYERS}
                f1, f2 = cover_fractions(cam1, xys, bod), cover_fractions(cam2, xys, bod)
                F1.append([f1[p] for p in PLAYERS])
                F2.append([f2[p] for p in PLAYERS])
                close.append(np.linalg.norm(xys["P1"] - xys["P2"]) < 0.3 or np.linalg.norm(xys["P3"] - xys["P4"]) < 0.3)
                feet.append([[xys[p][1] > NET_Y, feet_behind_net(cam1, xys[p]), feet_behind_net(cam2, xys[p])]
                             for p in PLAYERS])
        F1, F2, close, feet = np.array(F1), np.array(F2), np.array(close), np.array(feet)
        for tau in TAUS:
            for excl in (False, True):
                m = ~close if excl else np.ones(len(close), bool)
                o1, o2 = F1[m] >= tau, F2[m] >= tau
                lab = "sin compañeros < 0,3 m" if excl else "todos los fotogramas"
                print(f"{name:8s} tau={tau:.2f} {lab:23s} N={int(m.sum()):5d} (quitados {int((~m).sum()):4d}) | "
                      f"c1 {100 * o1.any(1).mean():5.2f} % | c2 {100 * o2.any(1).mean():5.2f} % | "
                      f"alguna vista {100 * (o1 | o2).any(1).mean():5.2f} % | mismo jugador en ambas "
                      f"{100 * (o1 & o2).any(1).mean():5.2f} %")
        far = feet[:, :, 0].astype(bool)
        for half, mask in (("lejana", far), ("cercana", ~far)):
            print(f"{name:8s} pies tras la malla de la red, mitad {half:7s} (n={int(mask.sum()):5d}) | "
                  f"vista 1 {100 * feet[:, :, 1][mask].mean():5.2f} % | vista 2 {100 * feet[:, :, 2][mask].mean():5.2f} %")


def ray_angle(Xk: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Ángulo β (grados) entre los rayos X−C1 y X−C2: cerca de 180° (pelota cerca de la recta entre centros)
    la triangulación es mala en el eje de las cámaras."""
    a, b = Xk - c1, Xk - c2
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _flights(truth):
    out = {}
    for seed, (r, _) in truth.items():
        out[seed] = flight_frames(r)
    return out


def _cell_line(label: str, e3: np.ndarray, n_flight: int) -> str:
    n = np.linalg.norm(e3, axis=1)
    med, p95 = pstats(n)
    comp = " | ".join(f"|e{a}| {_ms(np.abs(e3[:, i]))}" for i, a in enumerate("xyz"))
    return (f"{label:30s} n={len(n):5d}/{n_flight:5d} | |e| {med:6.2f} {p95:7.2f} | {comp} | "
            f"{verdict(med, p95)}")


def study_c(cfgs, truth) -> None:
    flights = _flights(truth)
    n_flight = sum(len(f[0]) for f in flights.values())
    n_frames = sum(len(r.t) for r, _ in truth.values())
    excl = {k: sum(f[1][k] for f in flights.values()) for k in ("evento", "z<=0", "residuo")}
    speeds = np.concatenate([np.linalg.norm(velocity_at(r.ball_xyz, flights[s][0], r.fps), axis=1)
                             for s, (r, _) in truth.items()])
    print("\n== (c) Pelota en el aire por triangulación (DLT de dos vistas, P de la calibración) ==")
    print(f"fotogramas {n_frames}, en vuelo {n_flight}; excluidos (fotogramas k ∈ [1, n−2]): "
          f"evento {excl['evento']}, z<=0 {excl['z<=0']}, residuo {excl['residuo']}")
    print(f"‖v_k‖ (m/s) de los fotogramas en vuelo: mediana {np.median(speeds):.2f}, p95 {np.percentile(speeds, 95):.2f}"
          " (el desfase mueve la pelota ≈ ‖v‖·Δ)")
    cells: dict[tuple, dict] = {}
    extras: dict[tuple, dict] = {}

    def add(store, key, e, Xk, beta):
        d = store.setdefault(key, {"e": [], "X": [], "b": []})
        d["e"].append(e), d["X"].append(Xk), d["b"].append(beta)

    for ci, (name, cam1) in enumerate(cfgs.items()):
        if name not in ("default", "corner"):
            continue
        cam2 = opposite(cam1)
        (_, pc1), (_, pc2) = setup(cam1), setup(cam2)
        Ps = (pc1.P, pc2.P)
        fails = 0
        for seed, (r, _) in truth.items():
            ks = flights[seed][0]
            X, fps = r.ball_xyz, r.fps

            beta_of = partial(ray_angle, c1=cam1.C, c2=cam2.C)

            for isg, sg in enumerate(SIGMAS):
                for idl, dms in enumerate(DELTAS_MS):
                    noise = np.random.default_rng([seed, 4, ci, isg, idl]).normal(size=(len(ks), 3, 2))
                    e, ok = ball_errors(X, ks, fps, (cam1, cam2), Ps, noise, sg, dms / 1000.0)
                    add(cells, (name, sg, dms), e, X[ks][ok], beta_of(X[ks][ok]))
                    if sg == 1.0 and dms == 0:  # E2: clics de calibración ruidosos, mismas observaciones
                        crng = np.random.default_rng([seed, 5, ci])
                        try:
                            Pn = (setup(cam1, crng, 1.0)[1].P, setup(cam2, crng, 1.0)[1].P)
                            en, okn = ball_errors(X, ks, fps, (cam1, cam2), Pn, noise, sg, 0.0)
                            add(extras, (name, "E2"), en, X[ks][okn], beta_of(X[ks][okn]))
                        except ValueError:
                            fails += 1
            noise = np.random.default_rng([seed, 4, ci, 2, 0]).normal(size=(len(ks), 3, 2))
            delta = np.random.default_rng([seed, 4, ci, 2, 1]).uniform(0.0, 1.0 / fps, size=len(ks))
            e, ok = ball_errors(X, ks, fps, (cam1, cam2), Ps, noise, 1.0, delta)
            add(extras, (name, "E1"), e, X[ks][ok], beta_of(X[ks][ok]))
            noise = np.random.default_rng([seed, 4, ci, 3, 0]).normal(size=(len(ks), 3, 2))
            e, ok = ball_errors(X, ks, fps, (cam1, cam2), Ps, noise, 1.0, 0.020)
            add(extras, (name, "E3a"), e, X[ks][ok], beta_of(X[ks][ok]))
            e, ok = ball_errors(X, ks, fps, (cam1, cam2), Ps, noise, 1.0, 0.020, interp=True)
            add(extras, (name, "E3b"), e, X[ks][ok], beta_of(X[ks][ok]))
        extras[(name, "E2fails")] = {"n": fails}

    def cat(d):
        return np.concatenate(d["e"]), np.concatenate(d["X"]), np.concatenate(d["b"])

    print("celda | n visibles en las dos vistas / en vuelo | ‖e‖ y componentes |e_x|, |e_y|, |e_z| (cm: mediana p95) "
          "| veredicto (útil: p95 ≤ 20 cm; inútil: mediana > 20 cm)")
    for key in sorted(cells):
        name, sg, dms = key
        print(_cell_line(f"{name} σ={sg:.0f} px Δ={dms:2d} ms", cat(cells[key])[0], n_flight))
    print("\nDesglose de ‖e‖ por zona de y verdadera (cm: mediana p95 [n])")
    for key in sorted(cells):
        e, Xk, _ = cat(cells[key])
        z = np.digitize(Xk[:, 1], [5, 10, 15])
        parts = [f"{ZONES[i]} {_ms(np.linalg.norm(e[z == i], axis=1))} [{int((z == i).sum()):4d}]" for i in range(4)]
        print(f"{key[0]:8s} σ={key[1]:.0f} Δ={key[2]:2d} | " + " | ".join(parts))
    print("\nDesglose de ‖e‖ por ángulo entre rayos β = ∠(X−C1, X−C2) en grados (cm: mediana p95 [n])")
    for key in sorted(cells):
        e, _, b = cat(cells[key])
        z = np.digitize(b, [120, 150, 165])
        parts = [f"{BETAS[i]} {_ms(np.linalg.norm(e[z == i], axis=1))} [{int((z == i).sum()):4d}]" for i in range(4)]
        print(f"{key[0]:8s} σ={key[1]:.0f} Δ={key[2]:2d} | " + " | ".join(parts))
    print("\nExtras (no son el criterio), σ = 1 px")
    for name in ("default", "corner"):
        for tag, label in (("E1", "E1 Δ ~ U[0, 33,3) ms"), ("E2", "E2 clics de calibración con 1 px, Δ=0"),
                           ("E3a", "E3 Δ=20 ms sin compensar"), ("E3b", "E3 Δ=20 ms conocido, interpolado")):
            print(_cell_line(f"{name} {label}", cat(extras[(name, tag)])[0], n_flight))
        print(f"  {name}: calibraciones E2 fallidas: {extras[(name, 'E2fails')]['n']}")
    print("\nVeredicto por Δ (σ = 1 px y σ = 2 px; regla: útil si p95 ≤ 20 cm, inútil si mediana > 20 cm)")
    for dms in DELTAS_MS:
        parts = []
        for name in ("default", "corner"):
            for sg in SIGMAS:
                med, p95 = pstats(np.linalg.norm(cat(cells[(name, sg, dms)])[0], axis=1))
                parts.append(f"{name} σ={sg:.0f}: {verdict(med, p95)} (med {med:.1f}, p95 {p95:.1f} cm)")
        print(f"Δ={dms:2d} ms | " + " | ".join(parts))


def main() -> None:
    t0 = time.time()
    cfgs = configs()
    truth = load_truth()
    n_frames = sum(len(r.t) for r, _ in truth.values())
    print("T-266: segunda cámara en el fondo opuesto, simulada con padel.sim")
    print(f"SIM_VERSION {SIM_VERSION}; semillas {SEEDS[0]}-{SEEDS[-1]}; {FPS:.0f} fps; {n_frames} fotogramas; "
          f"cámaras: {', '.join(cfgs)} (la 2 es siempre opposite(cámara 1))")
    study_a(cfgs, truth)
    study_b(cfgs, truth)
    study_c(cfgs, truth)
    print(f"[{time.time() - t0:.1f} s]", file=sys.stderr)


if __name__ == "__main__":
    main()
