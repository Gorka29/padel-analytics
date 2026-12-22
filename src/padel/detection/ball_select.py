"""Selección de la pelota entre los candidatos de cada fotograma (B-03, T-140). Sólo numpy: corre en CPU sobre lo que
`predict` (GPU) guardó, así que umbral y tracker se cambian sin volver a la GPU.

- `select_raw`: el candidato de mayor `score` sobre el umbral.
- `select_tracker`: la «predicción del tracker» de WASB (que su código no llama), en línea. Con 3 posiciones aceptadas en
  los últimos `MAX_GAP` fotogramas predice con aceleración constante (con 2, velocidad constante) y elige el candidato
  sobre el umbral más cercano a la predicción dentro de `GATE_PX` px de 1080p; si no hay, `None`; sin predicción, el de
  mayor `score`. **Nunca emite la predicción como detección**: la salida es siempre un candidato de la entrada.

Constantes fijadas antes de medir; no se ajustan en M. Los fotogramas con candidatos `None` (sin ventana: bordes y
cortes) no tienen salida, y la selección no cruza un corte: se reinicia en cada tramo.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MAX_GAP = 5  # fotogramas
GATE_PX = 80.0  # px de 1080p
REFERENCE_HEIGHT = 1080

Candidate = tuple[float, float, float]  # (u, v, score) en píxeles originales


def _over(cands: Sequence[Candidate] | None, threshold: float) -> list[Candidate]:
    if not cands:
        return []
    return [c for c in cands if c[2] >= threshold]


def select_raw(cands: Sequence[Sequence[Candidate] | None], threshold: float) -> list[Candidate | None]:
    """Mayor `score` entre los candidatos con `score ≥ threshold`; `None` si no hay (o no hay ventana)."""
    out: list[Candidate | None] = []
    for fc in cands:
        ok = _over(fc, threshold)
        out.append(max(ok, key=lambda c: c[2]) if ok else None)
    return out


def _predict(history: list[tuple[int, float, float]], t: int) -> np.ndarray | None:
    """Posición en `t` por el polinomio (grado ≤ 2) que pasa por las últimas posiciones aceptadas de la ventana."""
    pts = [h for h in history if t - h[0] <= MAX_GAP][-3:]
    if len(pts) < 2:
        return None
    ts = np.array([p[0] for p in pts], float)
    xy = np.array([[p[1], p[2]] for p in pts], float)
    pred = np.zeros(2)
    for i in range(len(pts)):  # Lagrange
        w = 1.0
        for j in range(len(pts)):
            if j != i:
                w *= (t - ts[j]) / (ts[i] - ts[j])
        pred += w * xy[i]
    return pred


def select_tracker(
    cands: Sequence[Sequence[Candidate] | None],
    threshold: float,
    *,
    image_height: int = REFERENCE_HEIGHT,
    cuts: Sequence[int] = (),
) -> list[Candidate | None]:
    """Selección en línea con predicción por aceleración constante y puerta de `GATE_PX` px de 1080p.

    `cuts`: fotogramas que abren un plano nuevo (la historia se reinicia en ellos).
    """
    gate = GATE_PX * image_height / REFERENCE_HEIGHT
    cut_set = {int(c) for c in cuts}
    history: list[tuple[int, float, float]] = []
    out: list[Candidate | None] = []
    for t, fc in enumerate(cands):
        if t in cut_set:
            history = []
        ok = _over(fc, threshold)
        pick: Candidate | None = None
        if ok:
            pred = _predict(history, t)
            if pred is None:
                pick = max(ok, key=lambda c: c[2])
            else:
                d = [float(np.hypot(c[0] - pred[0], c[1] - pred[1])) for c in ok]
                k = int(np.argmin(d))
                pick = ok[k] if d[k] <= gate else None
        if pick is not None:
            history.append((t, pick[0], pick[1]))
            history = history[-3:]
        out.append(pick)
    return out
