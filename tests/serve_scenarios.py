"""Escenarios del juez de línea del saque (T-263): generan saques, ejecutan el juez y calculan las métricas.

Los comparten `tests/test_serve_judge.py` y `scripts/experiments/serve_judge_eval.py`. Comunes: `Camera.default()`,
30 fps, calibración con los puntos de referencia proyectados, `t_hit` y `server_xy` de la verdad, `EventParams()`.
«No-net» = saques con `call != "net"` (= `kind != "net"` sin arrastre). Denominadores: (a) llamadas firmes («in»/«out»); (b) no-net cuya llamada sin
banda (signo de la línea decisiva) contradice la verdad; (c) no-net juzgados (sin «no_data» ni «net»).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from padel.analytics.serve_judge import ServeBands, ServeCall, judge_serve
from padel.court import CourtCalibration
from padel.sim import Camera, Serve, simulate_serve


def make_calib(cam: Camera) -> CourtCalibration:
    return CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))


def series(sv: Serve) -> tuple[np.ndarray, np.ndarray]:
    """`(t, uv)` de la pelota de un saque con detecciones (NaN donde no hay)."""
    uv = np.full((len(sv.frames), 2), np.nan)
    for i, fd in enumerate(sv.frames):
        if fd.ball is not None:
            uv[i] = (fd.ball.u, fd.ball.v)
    return sv.t, uv


def judge_truth(sv: Serve, calib: CourtCalibration, bands: ServeBands, *, t_hit_shift: float = 0.0,
                **kw) -> ServeCall:
    """Juez con el `t_hit` y el `server_xy` de la verdad (más `t_hit_shift` s para la robustez)."""
    t, uv = series(sv)
    return judge_serve(t, uv, calib, sv.t_hit + t_hit_shift, sv.server_xy, bands=bands, **kw)


@dataclass
class Metrics:
    n: int = 0
    n_net_truth: int = 0
    n_net_called: int = 0  # `net` verdad llamados «net»
    n_net_wrong: int = 0  # `net` verdad llamados in/out/doubtful
    n_net_nodata: int = 0
    n_nonnet_net: int = 0  # no-net llamados «net»
    n_nonnet: int = 0
    n_nodata: int = 0  # no-net sin datos
    n_firm: int = 0
    n_firm_ok: int = 0
    n_misjudged: int = 0  # (b) denominador
    n_misjudged_in_band: int = 0  # (b) numerador
    n_judged: int = 0  # (c) denominador
    n_doubtful: int = 0
    t_err: list[float] = field(default_factory=list)  # |t_bounce − verdad| de los juzgados
    calls: list[ServeCall] = field(default_factory=list)
    # (b′), aditivos: `net` verdad llamados «in»/«out» y cada llamada firme equivocada
    n_net_firm: int = 0
    firm_wrong: list[dict] = field(default_factory=list)

    @property
    def n_firm_all(self) -> int:
        """Todas las llamadas firmes («in»/«out»), también las de saques que en la verdad no pasan la red."""
        return self.n_firm + self.n_net_firm

    @property
    def n_firm_wrong(self) -> int:
        return (self.n_firm - self.n_firm_ok) + self.n_net_firm

    @property
    def acc(self) -> float:
        return self.n_firm_ok / self.n_firm if self.n_firm else float("nan")

    @property
    def coverage(self) -> float:
        return self.n_misjudged_in_band / self.n_misjudged if self.n_misjudged else float("nan")

    @property
    def doubtful(self) -> float:
        return self.n_doubtful / self.n_judged if self.n_judged else float("nan")

    @property
    def nodata(self) -> float:
        return self.n_nodata / self.n_nonnet if self.n_nonnet else float("nan")


def _wrong_entry(sv: Serve, call: ServeCall) -> dict:
    """Una llamada firme equivocada de (b′); todo en cm sin redondear (`None` si no hay dato)."""
    dx = 100.0 * (call.bounce_xy[0] - sv.bounce_xy[0])
    dy = 100.0 * (call.bounce_xy[1] - sv.bounce_xy[1])
    return {
        "seed": sv.seed, "half": sv.box.half, "truth": sv.call, "decision": call.decision, "line": call.line,
        "true_signed_cm": None if sv.call == "net" else 100.0 * sv.signed_distance_m,
        "judged_signed_cm": 100.0 * call.signed_distance_m,
        "dx_cm": dx, "dy_cm": dy, "err_cm": math.hypot(dx, dy),
    }


def reserve_failures(m: Metrics) -> list[str]:
    """Reglas de (b′): firmes equivocadas ≤ 1 % y «sin datos» ≤ 3 %. Lista vacía si pasa; denominador 0 falla."""
    out = []
    if m.n_firm_all == 0 or 100 * m.n_firm_wrong > m.n_firm_all:
        out.append(f"firmes equivocadas {m.n_firm_wrong}/{m.n_firm_all} > 1 %")
    if m.n_nonnet == 0 or 100 * m.n_nodata > 3 * m.n_nonnet:
        out.append(f"sin datos {m.n_nodata}/{m.n_nonnet} > 3 %")
    return out


def score(sv: Serve, call: ServeCall, m: Metrics) -> None:
    """Acumula una llamada en las métricas (a)–(c) y las de `net`."""
    m.n += 1
    m.calls.append(call)
    if sv.call == "net":  # = `kind == "net"` sin arrastre; con `drag_k` la verdad es el bote real
        m.n_net_truth += 1
        if call.decision == "net":
            m.n_net_called += 1
        elif call.decision == "no_data":
            m.n_net_nodata += 1
        else:
            m.n_net_wrong += 1
            if call.decision in ("in", "out"):
                m.n_net_firm += 1
                m.firm_wrong.append(_wrong_entry(sv, call))
        return
    m.n_nonnet += 1
    if call.decision == "net":
        m.n_nonnet_net += 1
        return
    if call.decision == "no_data":
        m.n_nodata += 1
        return
    m.n_judged += 1
    m.t_err.append(abs(call.t_bounce - sv.t_bounce))
    if call.decision == "doubtful":
        m.n_doubtful += 1
    else:
        m.n_firm += 1
        m.n_firm_ok += call.decision == sv.call
        if call.decision != sv.call:
            m.firm_wrong.append(_wrong_entry(sv, call))
    # (b): llamada sin banda (signo de la línea decisiva) frente a la verdad
    raw = "in" if call.signed_distance_m >= 0 else "out"
    if raw != sv.call:
        m.n_misjudged += 1
        m.n_misjudged_in_band += call.decision == "doubtful"


BANDS_REF = ServeBands(0.0, 0.0, 0.0, 0.0)  # sólo para medir errores: la posición no depende de las bandas


def measure_bands(seeds, noise_px: float, *, fps: float = 30.0) -> tuple[ServeBands, dict[str, int]]:
    """p99 de |error| del bote juzgado (Δx para la central, Δy para la línea de saque) por mitad del receptor, sin
    los saques `net` ni los «sin datos». Devuelve las bandas SIN redondear y el recuento por mitad."""
    cam = Camera.default()
    calib = make_calib(cam)
    ex = {"near": [], "far": []}
    ey = {"near": [], "far": []}
    for s in seeds:
        sv = simulate_serve(s, fps=fps, cam=cam, noise_px=noise_px)
        if sv.call == "net":
            continue
        c = judge_truth(sv, calib, BANDS_REF)
        if c.decision in ("no_data", "net"):
            continue
        ex[sv.box.half].append(abs(c.bounce_xy[0] - sv.bounce_xy[0]))
        ey[sv.box.half].append(abs(c.bounce_xy[1] - sv.bounce_xy[1]))
    p99 = {k: float(np.percentile(v, 99)) for k, v in {**{f"{h}x": ex[h] for h in ex},
                                                         **{f"{h}y": ey[h] for h in ey}}.items()}
    bands = ServeBands(near_center_m=p99["nearx"], near_service_m=p99["neary"], far_center_m=p99["farx"],
                       far_service_m=p99["fary"])
    return bands, {h: len(ex[h]) for h in ex}


def roundup_mm(bands: ServeBands) -> ServeBands:
    """Redondea hacia arriba al milímetro (con una tolerancia de 1e-9 m contra el ruido de coma flotante)."""
    def up(v: float) -> float:
        return math.ceil(v * 1000.0 - 1e-6) / 1000.0

    return ServeBands(up(bands.near_center_m), up(bands.near_service_m), up(bands.far_center_m),
                      up(bands.far_service_m))


def evaluate(seeds, bands: ServeBands, noise_px: float, *, t_hit_shift: float = 0.0, fps: float = 30.0,
             **sim_kw) -> Metrics:
    """Simula y juzga `seeds` con `noise_px`; devuelve las métricas."""
    cam = Camera.default()
    calib = make_calib(cam)
    m = Metrics()
    for s in seeds:
        sv = simulate_serve(s, fps=fps, cam=cam, noise_px=noise_px, **sim_kw)
        score(sv, judge_truth(sv, calib, bands, t_hit_shift=t_hit_shift), m)
    return m
