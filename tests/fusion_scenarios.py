"""Escenarios compartidos de T-037 (fusión de audio y trayectoria): tests y script. No escribe a disco.

Aquí vive el oráculo (la verdad de `padel.sim` y `padel.sim_audio`), nunca en `padel.tracking.hit_fusion`. Las
lecturas del diseño (`docs/designs/T-037.md`, «Lecturas del TL») que se aplican aquí:

- golpes de la verdad = todos los `hit` de `rally.events` (también el saque en t = 0);
- fotograma de un golpe = `round(t · fps)`; emparejamiento uno a uno con `padel.bench.events.match_events` a ±2;
- «jugador correcto» = TP cuyo `ShotRecord.player` de `shot_stats(eventos, truth_track(r))` es el del golpe emparejado.
"""

from __future__ import annotations

import functools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ball_hashes import rounded_bytes, sha
from shot_scenarios import truth_events, truth_track

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import rally_events_eval as rev

from padel.analytics.shots import shot_stats
from padel.audio.hits import CAND_REFRACTORY_S, Z_CAND
from padel.audio.onsets import analyze, local_maxima, suppress
from padel.bench.events import Event, match_events
from padel.court import CourtCalibration
from padel.sim import simulate_rally
from padel.sim_audio import PREAMBLE_S, synth_rally_audio
from padel.tracking.hit_fusion import FusionParams, OnsetTrack

__all__ = ["truth_events", "truth_track"]

TOL_FRAMES = 2
NEIGHBOR_ONSET_WINDOW_S = 0.005

# Valores de partida del diseño (antes de la pasada de ajuste). Los usan `hit_fusion_eval.py tune` (punto de partida
# de la regla de ajuste) y las puertas a mano de `tests/test_hit_fusion.py` (`HAND`).
START = FusionParams(min_score=8.0, refine_s=0.2, min_side=3, min_kink=0.8, kink_tol_s=0.035, max_ray_m=0.6,
                     contact_guard_s=0.1)


def fingerprint(audio) -> str:
    """Huella (SHA-256 de los flotantes redondeados, `ball_hashes.DECIMALS`) de un audio sintético:
    `x`, `hit_t`, `decoy_t` y `decoy_kind`. Los demás campos de `info` no entran (no cambian con el señuelo vecino)."""
    h = sha(rounded_bytes(audio.x) + rounded_bytes(audio.hit_t) + rounded_bytes(audio.decoy_t)
            + json.dumps(list(audio.info["decoy_kind"])).encode())
    return h


@dataclass
class Scenario:
    r: Any  # padel.sim.Rally
    calib: CourtCalibration
    t: np.ndarray
    uv: np.ndarray
    boxes: dict
    pos: dict
    audio: Any  # padel.sim_audio.SynthAudio
    onsets: OnsetTrack


def onset_track(audio) -> OnsetTrack:
    """La etapa 1 de `padel.audio.hits` sin rasgos, en tiempo de vídeo (`t0_s = −PREAMBLE_S`)."""
    fe = analyze(audio.x, audio.sr, t0_s=-PREAMBLE_S)
    idx = local_maxima(fe.z, Z_CAND)
    t = fe.frame_time(idx)
    score = fe.z[idx]
    keep = suppress(t, score, CAND_REFRACTORY_S)
    return OnsetTrack(t=np.asarray(t[keep], float), score=np.asarray(score[keep], float))


@functools.cache
def scenario(seed: int, snr_db: float = 10.0, neighbor: bool = True, sr: int = 48000) -> Scenario:
    """Escenario de (b): `simulate_rally(seed, fps=30, noise_px=1.0, drop=0.1)` y su audio. Caché por proceso: no
    se debe modificar lo que devuelve."""
    r = simulate_rally(seed, fps=30, noise_px=1.0, drop=0.1)
    calib = CourtCalibration.from_points(r.cam.reference_image_points(), image_size=(r.cam.width, r.cam.height))
    t, uv, boxes, pos = rev.rally_inputs(r)
    audio = synth_rally_audio(seed, sr=sr, snr_db=snr_db, neighbor=neighbor)
    return Scenario(r=r, calib=calib, t=np.asarray(t, float), uv=uv, boxes=boxes, pos=pos, audio=audio,
                    onsets=onset_track(audio))


# ---------------------------------------------------------------------------------------------- métricas (c)
def _frame(t: float, fps: float) -> int:
    return round(t * fps)


def counts(r, events) -> tuple[int, int, int, int]:
    """`(tp, fp, fn, jugador_ok)` de los golpes de `events` frente a los de la verdad de `r` (Lecturas 3-5)."""
    gt_hits = [e for e in r.events if e.kind == "hit"]
    pred_hits = [e for e in events if e.kind == "hit"]
    gt = [Event(_frame(e.t, r.fps), "hit") for e in gt_hits]
    pred = [Event(_frame(e.t, r.fps), "hit") for e in pred_hits]
    m = match_events(gt, pred, tol_frames=TOL_FRAMES)
    shots = shot_stats(events, truth_track(r)).shots
    ok = 0
    for g, p in m.tp:
        gi = next(i for i, x in enumerate(gt) if x is g)
        pi = next(i for i, x in enumerate(pred) if x is p)
        ok += shots[pi].player == gt_hits[gi].player
    return len(m.tp), len(m.fp), len(m.fn), ok


# ---------------------------------------------------------------------------------------------- oráculo de (d)
def neighbor_violations(r, audio, out, inputs=None) -> int:
    """Golpes de `out` a ±2 fotogramas de la emisión de un señuelo vecino y sin ningún golpe de la verdad también a ±2.

    Con `inputs=None` cuenta todos (`viol_all`); con la lista de entrada de la fusión sólo los que no son ninguno de
    sus objetos (`viol_audio`: golpe creado o movido). Se cuentan golpes, no señuelos."""
    fps = r.fps
    n_frames = [_frame(x, fps) for x in audio.info.get("neighbor_t", [])]
    g_frames = [_frame(e.t, fps) for e in r.events if e.kind == "hit"]
    total = 0
    for h in out:
        if h.kind != "hit":
            continue
        if inputs is not None and any(h is e for e in inputs):
            continue
        f = _frame(h.t, fps)
        if any(abs(f - n) <= TOL_FRAMES for n in n_frames) and not any(abs(f - g) <= TOL_FRAMES for g in g_frames):
            total += 1
    return total


def neighbor_onsets(audio, onsets, min_score: float) -> tuple[int, int]:
    """`(nº de señuelos vecinos, nº que dan un onset)`: con `score ≥ min_score` a ≤ 5 ms de su llegada al micrófono
    (en tiempo de vídeo, `llegada − PREAMBLE_S`)."""
    arr = [a for a, k in zip(audio.decoy_t, audio.info["decoy_kind"], strict=True) if k == "neighbor"]
    sel = onsets.score >= min_score
    ot = onsets.t[sel]
    n_on = sum(bool(np.any(np.abs(ot - (a - PREAMBLE_S)) <= NEIGHBOR_ONSET_WINDOW_S)) for a in arr)
    return len(arr), n_on
