"""Audio sintético de un rally simulado (T-141): impactos en instantes conocidos sobre ruido y señuelos.

Sólo para tests y scripts (como `sim_image`): usa `padel.sim` para los instantes de golpe, bote y pared, y los
convierte en llegadas al micrófono (`rally.cam.C`, 343 m/s, 0,5 s de preámbulo). La verdad del gate es la **llegada**.
`padel.audio` no importa este módulo ni `padel.sim` (verdad de simulación aparte).

Componentes:
- Golpe: ráfaga de banda ancha de 1 ms + 2–4 modos amortiguados en 1,5–4 kHz (constante de caída 5–20 ms).
- Señuelos con la misma potencia máxima en 10 ms que un golpe (±1 dB): bote (ataque suave de 3–5 ms, modos
  150–700 Hz y un chasquido de banda ancha de 2 ms), cristal en cada pared (ataque de 1 ms, modos 300–1500 Hz,
  caída larga y chasquido de 1 ms), pasos (Poisson 2/s, ruido
  < 800 Hz de 20 ms) y voz (Poisson 0,2/s, armónicos de f0 en [120, 250] Hz, 150–400 ms).
- Pista vecina (T-037, `neighbor=True`, apagado por defecto): golpes de pala sin pelota cerca de ningún jugador de
  nuestra pista, 6 dB más débiles, Poisson 0,5/s, fuente a 2–12 m fuera de la pared lateral. RNG propio
  `default_rng([seed, 8])` (orden de consumo en `_neighbor_hits`); el flujo `[seed, 7]` no cambia.
- Fondo rosa; reverberación exponencial (RT60 0,6–1,2 s, relación directo/reverberado 0–6 dB) sobre los eventos.
- SNR = 10·log10(potencia media del golpe seco en sus primeros 10 ms / potencia media del fondo): el generador
  escala el fondo para que cada golpe tenga exactamente `snr_db`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from padel.sim import simulate_rally

SOUND_SPEED = 343.0  # m/s
PREAMBLE_S = 0.5
TAIL_S = 1.0
E10_S = 0.010  # ventana de «energía en 10 ms»


@dataclass
class SynthAudio:
    x: np.ndarray  # float32 mono
    sr: int
    hit_t: np.ndarray  # s: llegada de cada golpe al micrófono (verdad del gate)
    decoy_t: np.ndarray  # s: llegada de cada señuelo
    info: dict[str, Any] = field(default_factory=dict)


def power_first_10ms(w: np.ndarray, sr: int) -> float:
    """Potencia media de los primeros 10 ms de una forma de onda seca."""
    n = round(E10_S * sr)
    return float(np.mean(np.asarray(w[:n], float) ** 2))


def peak_power_10ms(w: np.ndarray, sr: int) -> float:
    """Máxima potencia media en una ventana deslizante de 10 ms."""
    n = round(E10_S * sr)
    p = np.asarray(w, float) ** 2
    if len(p) <= n:
        return float(p.mean())
    c = np.concatenate([[0.0], np.cumsum(p)])
    return float(((c[n:] - c[:-n]) / n).max())


def _modes(rng, sr, n, f_lo, f_hi, k_lo, k_hi, d_lo, d_hi):
    tau = np.arange(n) / sr
    out = np.zeros(n)
    for _ in range(int(rng.integers(k_lo, k_hi + 1))):
        f = rng.uniform(f_lo, f_hi)
        d = rng.uniform(d_lo, d_hi)
        a = rng.uniform(0.6, 1.4)
        out += a * np.sin(2 * np.pi * f * tau + rng.uniform(0, 2 * np.pi)) * np.exp(-tau / d)
    return out


def _click(rng, tau: np.ndarray, dur_s: float, amp: float) -> np.ndarray:
    """Chasquido de banda ancha del contacto (el bote y el cristal reales también lo tienen)."""
    return amp * rng.standard_normal(len(tau)) * np.exp(-tau / (dur_s / 2.5)) * (tau < dur_s)


def _unit_first(w: np.ndarray, sr: int) -> np.ndarray:
    return w / np.sqrt(power_first_10ms(w, sr))


def _unit_peak(w: np.ndarray, sr: int) -> np.ndarray:
    return w / np.sqrt(peak_power_10ms(w, sr))


def _hit_wave(rng, sr):
    n = round(0.15 * sr)
    tau = np.arange(n) / sr
    burst = rng.standard_normal(n) * np.exp(-tau / 0.0004) * (tau < 0.001) * 2.5
    return _unit_first(burst + _modes(rng, sr, n, 1500, 4000, 2, 4, 0.005, 0.020), sr)


def _bounce_wave(rng, sr):
    n = round(0.25 * sr)
    tau = np.arange(n) / sr
    att = rng.uniform(0.003, 0.005)
    w = _modes(rng, sr, n, 150, 700, 2, 3, 0.020, 0.040) * np.minimum(tau / att, 1.0)
    return _unit_peak(w + _click(rng, tau, 0.002, 1.5), sr)


def _glass_wave(rng, sr):
    n = round(0.5 * sr)
    tau = np.arange(n) / sr
    w = _modes(rng, sr, n, 300, 1500, 2, 4, 0.040, 0.100) * np.minimum(tau / 0.001, 1.0)
    return _unit_peak(w + _click(rng, tau, 0.001, 2.0), sr)


def _step_wave(rng, sr):
    n = round(0.02 * sr)
    sos = butter(4, 800, btype="low", fs=sr, output="sos")
    w = sosfilt(sos, rng.standard_normal(n + round(0.01 * sr)))[-n:]
    return _unit_peak(w * np.sin(np.pi * np.arange(n) / n) ** 2, sr)


def _voice_wave(rng, sr):
    dur = rng.uniform(0.15, 0.4)
    n = round(dur * sr)
    tau = np.arange(n) / sr
    f0 = rng.uniform(120, 250)
    w = sum(np.sin(2 * np.pi * h * f0 * tau + rng.uniform(0, 2 * np.pi)) / h for h in range(1, 9))
    return _unit_peak(w * np.sin(np.pi * tau / dur) ** 2, sr)


def _pink(rng, n):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = spec / np.sqrt(f)
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def _add(track: np.ndarray, w: np.ndarray, start: int) -> None:
    if start >= len(track):
        return
    seg = w[: len(track) - start]
    track[start:start + len(seg)] += seg


NEIGHBOR_RATE = 0.5  # golpes por segundo de la pista vecina
NEIGHBOR_GAIN_DB = -6.0
NEIGHBOR_OUTSIDE_M = (2.0, 12.0)  # distancia a la pared lateral, hacia fuera de nuestra pista
NEIGHBOR_Z = 1.0


def _neighbor_hits(seed: int, sr: int, t_n: float, c: np.ndarray):
    """Golpes de pala de la pista vecina (T-037): `(t_e, xyz, onda seca, llegada)` ordenados por emisión `t_e`.

    RNG propio `default_rng([seed, 8])`, creado sólo con `neighbor=True`, que consume en este orden:
    `k ~ Poisson(0,5 · t_n)`; los `k` instantes de emisión `t_e ~ U(0, t_n)` ordenados; y, para cada uno, el lado
    (`integers(2)`: 0 = izquierda, 1 = derecha), la distancia `d ~ U(2, 12)` m fuera de la pared lateral (`x = −d`
    o `x = 10 + d`), `y ~ U(0, 20)`, `z = 1,0` y la forma de onda de un golpe (`_hit_wave`) 6 dB más débil. La
    llegada es `t_e + ‖src − C‖ / SOUND_SPEED + PREAMBLE_S`. Como los demás señuelos, no se atenúa con la distancia.
    """
    rng_n = np.random.default_rng([int(seed), 8])
    k = int(rng_n.poisson(NEIGHBOR_RATE * t_n))
    t_e = np.sort(rng_n.uniform(0.0, t_n, size=k))
    out = []
    for te in t_e:
        right = int(rng_n.integers(2))
        d = rng_n.uniform(*NEIGHBOR_OUTSIDE_M)
        x = 10.0 + d if right else -d
        y = rng_n.uniform(0.0, 20.0)
        xyz = np.array([x, y, NEIGHBOR_Z])
        w = _hit_wave(rng_n, sr) * 10 ** (NEIGHBOR_GAIN_DB / 20)
        arrival = float(te + np.linalg.norm(xyz - c) / SOUND_SPEED + PREAMBLE_S)
        out.append((float(te), xyz, w, arrival))
    return out


def synth_rally_audio(
    seed: int, *, sr: int = 48000, snr_db: float = 10.0, decoys: bool = True, neighbor: bool = False
) -> SynthAudio:
    """Audio sintético del rally `seed` de `padel.sim` (ver el docstring del módulo).

    `neighbor=True` añade golpes de una pista vecina (T-037), con su propio RNG (ver `_neighbor_hits`); apagado no
    ejecuta código nuevo y la salida es la de siempre. Tipo `"neighbor"` en `decoy_t`/`decoy_kind`/`decoy_dry`, y
    `info["neighbor_t"]` (emisión, tiempo de vídeo) y `info["neighbor_xyz"]` (fuente) ordenados por emisión.
    """
    rally = simulate_rally(seed, detections=False)
    rng = np.random.default_rng([int(seed), 7])
    c = np.asarray(rally.cam.C, float)

    def arrival(e) -> float:
        return float(e.t + np.linalg.norm(np.asarray(e.xyz, float) - c) / SOUND_SPEED + PREAMBLE_S)

    hits = [e for e in rally.events if e.kind == "hit"]
    hit_t = np.array([arrival(e) for e in hits])
    decoy_ev = [(arrival(e), "bounce" if e.kind == "bounce" else "glass")
                for e in rally.events if e.kind in ("bounce", "wall")]
    last = max([*hit_t, *[t for t, _ in decoy_ev]])
    n = int(np.ceil((last + TAIL_S) * sr))
    dur_s = n / sr

    events = np.zeros(n)
    hit_dry = []
    for t in hit_t:
        w = _hit_wave(rng, sr)
        hit_dry.append(w)
        _add(events, w, round(t * sr))

    decoy_t: list[float] = []
    decoy_kind: list[str] = []
    decoy_dry = []
    if decoys:
        maker = {"bounce": _bounce_wave, "glass": _glass_wave}
        for t, kind in decoy_ev:
            w = maker[kind](rng, sr)
            decoy_t.append(t); decoy_kind.append(kind); decoy_dry.append(w)
            _add(events, w, round(t * sr))
        for kind, rate, make in (("step", 2.0, _step_wave), ("voice", 0.2, _voice_wave)):
            k = int(rng.poisson(rate * dur_s))
            for t in np.sort(rng.uniform(0.0, dur_s - 0.5, size=k)):
                w = make(rng, sr)
                decoy_t.append(float(t)); decoy_kind.append(kind); decoy_dry.append(w)
                _add(events, w, round(float(t) * sr))

    neighbor_info: dict[str, Any] = {}
    if neighbor:
        nb = _neighbor_hits(seed, sr, last - PREAMBLE_S, c)
        for _te, _xyz, w, arr in nb:
            decoy_t.append(arr); decoy_kind.append("neighbor"); decoy_dry.append(w)
            _add(events, w, round(arr * sr))
        neighbor_info = {"neighbor_t": np.array([b[0] for b in nb], float),
                         "neighbor_xyz": np.array([b[1] for b in nb], float).reshape(-1, 3)}

    # Reverberación: IR = delta + cola exponencial (RT60) con energía = 10^(-DR/10) de la del directo.
    rt60 = float(rng.uniform(0.6, 1.2))
    dr_db = float(rng.uniform(0.0, 6.0))
    n_ir = round(rt60 * sr)
    start_tail = round(0.003 * sr)
    tau = np.arange(n_ir - start_tail) / sr
    tail = rng.standard_normal(len(tau)) * np.exp(-6.908 * tau / rt60)
    tail *= np.sqrt(10 ** (-dr_db / 10) / np.sum(tail ** 2))
    ir = np.zeros(n_ir)
    ir[0] = 1.0
    ir[start_tail:] = tail
    wet = fftconvolve(events, ir)[:n]

    bg = _pink(rng, n)
    bg_power = 10 ** (-snr_db / 10)  # potencia del golpe seco en 10 ms = 1
    bg *= np.sqrt(bg_power / np.mean(bg ** 2))
    x = wet + bg
    x = x * (0.5 / np.max(np.abs(x)))
    order = np.argsort(decoy_t) if decoy_t else np.array([], dtype=int)
    return SynthAudio(
        x=x.astype(np.float32), sr=sr, hit_t=hit_t,
        decoy_t=np.asarray(decoy_t, float)[order],
        info={"seed": int(seed), "rt60_s": rt60, "dr_db": dr_db, "bg": bg, "bg_power": float(np.mean(bg ** 2)),
              "snr_db": float(snr_db), "hit_dry": hit_dry,
              "decoy_dry": [decoy_dry[i] for i in order], "decoy_kind": [decoy_kind[i] for i in order],
              **neighbor_info},
    )
