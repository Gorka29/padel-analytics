"""Adaptadores de modelo para `padel bench run` (T-137, ADR-017).

`--model REF` es una ref de `ADAPTERS`. Los adaptadores reales (T-134/T-135/T-140) se registran aquí y
cargan pesos SÓLO con `padel.model_card.load_weights` (invariante «Carga de pesos»).

Los dos adaptadores de referencia NO son modelos: leen la etiqueta GT del clip (generada con `padel.sim`)
y la devuelven tal cual (`sim-reference`) o perturbada con una semilla fija (`sim-reference-noisy`).
Sirven para probar el arnés con ground truth exacto; nunca se usan para decidir.

Contrato de `Adapter` (T-207, ADR-018):
- `kind`: `"reference"` (no es un modelo; nunca elegible como baseline) o `"model"`. Un nombre que empieza
  por `sim-reference` debe ser `"reference"`.
- `trained_on`: cadenas con lo que vio el modelo al entrenar, comparadas por igualdad exacta con el `id`, la
  `unit` o el `video.sha256` de los clips evaluados, con `"<set>@<version>"` (conjunto entero, incluye el split
  evaluado: falla cerrado) y con `"<set>@<version>:<split>"`. Califica con `:train` si sólo vio `train`.
- `weights_path`: fichero de pesos (`None` si `has_weights` es falso); `run` mide su SHA-256 y lo compara con su
  ficha `<pesos>.card.json`. El adaptador sigue cargando con `padel.model_card.load_weights`.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from padel.detections_io import DetectionsHeader, read_detections
from padel.types import BallDetection, FrameDetections, PlayerDetection

ID_SHIFT = 100  # los ids de jugador de la referencia no son los del GT: IDF1 = 1 prueba el emparejamiento
BALL_CONF = 0.9
FP_CONF = 0.5
BALL_SIGMA_PX = 1.5
BALL_DROP_RATE = 0.10
BALL_FP_RATE = 0.05
FP_MAX_TRIES = 100
FP_MIN_DIST_PX = 50.0
BOX_SIGMA_PX = 1.0
LICENSE = "LicenseRef-padel-own"


@dataclass(frozen=True)
class ClipInput:
    id: str
    video: Path | None  # absoluta, bajo --data-root; None en un clip sólo de etiquetas (T-132)
    labels: tuple[Path, ...]
    frames: tuple[int, int]  # [inicio, fin] incluidos
    seed: int


class Adapter(Protocol):
    name: str
    license: str | None
    trained_on: tuple[str, ...]
    has_weights: bool
    kind: Literal["reference", "model"]
    weights_path: Path | None

    def weights_sha256(self) -> str | None: ...

    def open(self, clip: ClipInput) -> tuple[DetectionsHeader, Iterator[FrameDetections]]: ...


def gt_label(clip: ClipInput) -> Path:
    """La única etiqueta `*.jsonl` del clip (si no es exactamente una → ValueError)."""
    jl = [p for p in clip.labels if p.name.endswith((".jsonl", ".jsonl.gz"))]
    if len(jl) != 1:
        raise ValueError(f"clip {clip.id}: se esperaba exactamente una etiqueta *.jsonl, hay {len(jl)}")
    return jl[0]


class SimReference:
    """Devuelve el GT del clip dentro de [inicio, fin], con ids de jugador desplazados."""

    name = "sim-reference"
    license: str | None = LICENSE
    trained_on: tuple[str, ...] = ()
    has_weights = False
    kind: Literal["reference", "model"] = "reference"
    weights_path: Path | None = None

    def weights_sha256(self) -> str | None:
        return None

    def _perturb(self, fd: FrameDetections, rng: np.random.Generator,
                 size: tuple[int, int]) -> FrameDetections:
        players = [PlayerDetection(p.bbox, p.conf, None, None,
                                   None if p.track_id is None else p.track_id + ID_SHIFT)
                   for p in fd.players]
        ball = BallDetection(fd.ball.u, fd.ball.v, BALL_CONF) if fd.ball is not None else None
        return FrameDetections(fd.frame, fd.t, players, ball)

    def open(self, clip: ClipInput) -> tuple[DetectionsHeader, Iterator[FrameDetections]]:
        gh, frames = read_detections(gt_label(clip))
        a, b = clip.frames
        rng = np.random.default_rng([clip.seed, zlib.crc32(clip.id.encode())])
        header = DetectionsHeader(fps=gh.fps, image_size=gh.image_size, meta={"adapter": self.name})

        def gen() -> Iterator[FrameDetections]:
            for fd in frames:
                if a <= fd.frame <= b:
                    yield self._perturb(fd, rng, gh.image_size)

        return header, gen()


class SimReferenceNoisy(SimReference):
    """Como `sim-reference` más ruido gaussiano, huecos de pelota y falsos positivos (semilla fija)."""

    name = "sim-reference-noisy"

    def _perturb(self, fd: FrameDetections, rng: np.random.Generator,
                 size: tuple[int, int]) -> FrameDetections:
        # se consume el mismo número de variables aleatorias por fotograma, pase lo que pase
        drop = rng.random() < BALL_DROP_RATE
        fp = rng.random() < BALL_FP_RATE
        noise = rng.normal(0.0, BALL_SIGMA_PX, 2)
        box = rng.normal(0.0, BOX_SIGMA_PX, (len(fd.players), 4))
        players = [PlayerDetection(tuple(float(x) for x in np.asarray(p.bbox) + box[i]), p.conf, None,
                                   None, None if p.track_id is None else p.track_id + ID_SHIFT)
                   for i, p in enumerate(fd.players)]
        ball = None
        if fd.ball is not None and not drop:
            ball = BallDetection(fd.ball.u + float(noise[0]), fd.ball.v + float(noise[1]), BALL_CONF)
        if fp:  # pelota de la pista vecina / reflejo: uniforme en la imagen, lejos de la GT
            for _ in range(FP_MAX_TRIES):  # tope: con image_size pequeño no hay punto lejano
                u, v = rng.uniform((0.0, 0.0), (float(size[0]), float(size[1])))
                if fd.ball is None or np.hypot(u - fd.ball.u, v - fd.ball.v) >= FP_MIN_DIST_PX:
                    break
            ball = BallDetection(float(u), float(v), FP_CONF)
        return FrameDetections(fd.frame, fd.t, players, ball)


ADAPTERS: dict[str, Callable[[], Adapter]] = {
    "sim-reference": SimReference,
    "sim-reference-noisy": SimReferenceNoisy,
}


def resolve(ref: str) -> Adapter:
    try:
        return ADAPTERS[ref]()
    except KeyError:
        raise KeyError(f"adaptador desconocido {ref!r}; disponibles: {sorted(ADAPTERS)}") from None
