"""GT de pelota de PadelTracker100 (`*_ball.json`, COCO) y comparación de dos versiones de etiquetas (T-140).

Sólo biblioteca estándar y numpy. Reglas (diseño T-140, «Datos»):

- El índice de fotograma sale de `pt100.frame_index(file_name)`, nunca de `image_id`.
- Una caja → punto en el centro `(x + w/2, y + h/2)`; ninguna → vacío; ≥ 2 cajas distintas (tras quitar duplicados
  idénticos) → **ambiguo** (fuera de entrenamiento y evaluación, contado); índice del rango sin imagen → **sin etiqueta**
  (fuera y contado), nunca vacío.
- Categoría `ball` e `image_size` 1920×1080 obligatorias: si no, error.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench.pt100 import EXPECTED_IMAGE_SIZE, frame_index

POINT, EMPTY, AMBIGUOUS, UNLABELED = "point", "empty", "ambiguous", "unlabeled"
MOVE_TOL_PX = 0.5  # un centro «se mueve» entre dos versiones si lo hace más que esto
LABEL_RULE = "labeled-range/v1"  # tramo sin etiquetar de los extremos (T-290, ADR-039)
LABEL_GAP = 900  # fotogramas seguidos sin caja (30 s a 30 fps) a partir de los cuales un extremo queda fuera


@dataclass
class BallGT:
    name: str
    sha256: str
    image_size: tuple[int, int]
    points: dict[int, tuple[float, float]]  # fotograma → centro
    empty: frozenset[int]
    ambiguous: frozenset[int]
    lo: int  # primer y último índice con imagen
    hi: int
    counts: dict[str, int] = field(default_factory=dict)
    sizes: dict[int, tuple[float, float]] = field(default_factory=dict)  # fotograma → (ancho, alto) de la caja

    def state(self, f: int) -> str:
        if f in self.points:
            return POINT
        if f in self.empty:
            return EMPTY
        if f in self.ambiguous:
            return AMBIGUOUS
        return UNLABELED

    def with_image(self) -> set[int]:
        return set(self.points) | set(self.empty) | set(self.ambiguous)

    def states(self, n_frames: int | None = None) -> list[str]:
        """Estado de cada fotograma del rango `[0, n_frames)` (por defecto `[0, hi]`)."""
        n = self.hi + 1 if n_frames is None else int(n_frames)
        return [self.state(f) for f in range(n)]

    def to_list(self, n_frames: int | None = None) -> tuple[list[tuple[float, float] | None], np.ndarray]:
        """(GT por fotograma con `None` donde no hay pelota, máscara de fotogramas utilizables).

        Ambiguos y sin etiqueta no son utilizables: ni vacíos ni puntos.
        """
        st = self.states(n_frames)
        gt = [self.points.get(f) for f in range(len(st))]
        usable = np.array([s in (POINT, EMPTY) for s in st], dtype=bool)
        return gt, usable

    def recount(self, n_frames: int | None = None) -> dict[str, int]:
        c = {k: 0 for k in (POINT, EMPTY, AMBIGUOUS, UNLABELED)}
        for s in self.states(n_frames):
            c[s] += 1
        return c


def _centre(box) -> tuple[float, float]:
    x, y, w, h = (float(v) for v in box)
    return (x + w / 2.0, y + h / 2.0)


def load_ball(path: str | Path) -> BallGT:
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data: Any = json.loads(raw.decode("utf-8"))
    name = Path(path).name
    cats = {int(c["id"]): str(c.get("name", "")) for c in data.get("categories", [])}
    ball_ids = {i for i, n in cats.items() if n.strip().casefold() == "ball"}  # en PT100 se llama `Ball`
    if not ball_ids:
        raise ValueError(f"{name}: sin categoría `ball` (categorías: {sorted(f'{i}={n!r}' for i, n in cats.items())})")
    images = {int(im["id"]): im for im in data.get("images", [])}
    if not images:
        raise ValueError(f"{name}: sin imágenes")
    sizes = {(int(im["width"]), int(im["height"])) for im in images.values()}
    if sizes != {EXPECTED_IMAGE_SIZE}:
        raise ValueError(f"{name}: image_size {sorted(sizes)} ≠ {EXPECTED_IMAGE_SIZE}")
    idx_of = {iid: frame_index(im.get("file_name", ""), iid) for iid, im in images.items()}
    if len(set(idx_of.values())) != len(idx_of):
        raise ValueError(f"{name}: dos imágenes con el mismo índice de fotograma")
    boxes: dict[int, list[tuple[float, ...]]] = {f: [] for f in idx_of.values()}
    for a in data.get("annotations", []):
        if int(a["category_id"]) not in ball_ids:
            raise ValueError(f"{name}: anotación {a.get('id')} de una categoría que no es `ball`")
        iid = int(a["image_id"])
        if iid not in images:
            raise ValueError(f"{name}: anotación {a.get('id')} de una imagen que no existe ({iid})")
        boxes[idx_of[iid]].append(tuple(float(v) for v in a["bbox"]))
    points: dict[int, tuple[float, float]] = {}
    sizes: dict[int, tuple[float, float]] = {}
    empty: set[int] = set()
    ambiguous: set[int] = set()
    duplicated = 0
    for f, bs in boxes.items():
        distinct = list(dict.fromkeys(bs))
        duplicated += len(bs) - len(distinct)
        if not distinct:
            empty.add(f)
        elif len(distinct) == 1:
            points[f] = _centre(distinct[0])
            sizes[f] = (float(distinct[0][2]), float(distinct[0][3]))
        else:
            ambiguous.add(f)
    lo, hi = min(idx_of.values()), max(idx_of.values())
    gt = BallGT(
        name=name, sha256=sha, image_size=EXPECTED_IMAGE_SIZE, points=points,
        empty=frozenset(empty), ambiguous=frozenset(ambiguous), lo=lo, hi=hi, sizes=sizes,
    )
    gt.counts = {**gt.recount(), "duplicates_resolved": duplicated, "images": len(images)}
    return gt


@dataclass(frozen=True)
class LabeledRange:
    """Rango etiquetado `[start, stop)` de un clip de `n_frames` según `labeled-range/v1`.

    `inside` y `outside` cuentan los fotogramas de dentro y de fuera por estado de `BallGT.states` (`unlabeled` = sin
    imagen). `last_box` es el índice de la última caja (punto o ambiguo).
    """

    rule: str
    gap: int
    start: int
    stop: int
    n_frames: int
    last_box: int
    inside: dict[str, int]
    outside: dict[str, int]

    @property
    def is_full(self) -> bool:
        return self.start == 0 and self.stop == self.n_frames

    def counts_by_state(self) -> dict[str, Any]:
        """Recuentos del clip entero: `unlabeled` = sin imagen dentro del rango + todo lo de fuera. Suman `n_frames`."""
        no_image, out = self.inside[UNLABELED], sum(self.outside.values())
        return {
            **{k: self.inside[k] for k in (POINT, EMPTY, AMBIGUOUS)},
            UNLABELED: no_image + out,
            "unlabeled_breakdown": {"no_image": no_image, "outside_range": out},
        }

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "stop": self.stop, "n_frames": self.n_frames, "last_box": self.last_box,
                "inside": dict(self.inside), "outside": dict(self.outside)}


def labeled_range(gt: BallGT, n_frames: int) -> LabeledRange:
    """Regla `labeled-range/v1`: sólo mira las etiquetas y la longitud del clip, nunca predicciones.

    Con caja = punto o ambiguo; vacío y sin imagen = sin caja. Un extremo con `LABEL_GAP` o más fotogramas seguidos sin
    caja queda fuera del rango. Un hueco interior así, un clip sin cajas o una caja fuera de `[0, n_frames)` → error.
    """
    n = int(n_frames)
    boxes = sorted(set(gt.points) | set(gt.ambiguous))
    if not boxes:
        raise ValueError(f"{gt.name}: el clip no tiene ninguna caja de pelota")
    first, last = boxes[0], boxes[-1]
    if first < 0 or last >= n:
        raise ValueError(f"{gt.name}: caja en el fotograma {last if last >= n else first}, fuera de [0, {n})")
    for a, b in itertools.pairwise(boxes):
        if b - a - 1 >= LABEL_GAP:
            raise ValueError(f"{gt.name}: hueco interior de {b - a - 1} fotogramas sin caja, del {a + 1} al {b - 1} "
                             f"(≥ {LABEL_GAP}): hay que mirarlo, {LABEL_RULE} no lo excluye")
    start = first if first >= LABEL_GAP else 0
    stop = last + 1 if n - 1 - last >= LABEL_GAP else n
    inside = {k: 0 for k in (POINT, EMPTY, AMBIGUOUS, UNLABELED)}
    outside = dict(inside)
    for f, s in enumerate(gt.states(n)):
        (inside if start <= f < stop else outside)[s] += 1
    return LabeledRange(LABEL_RULE, LABEL_GAP, start, stop, n, last, inside, outside)


def diff_ball(a: BallGT, b: BallGT) -> dict[str, Any]:
    """Diferencia de dos GT de pelota del mismo clip: por SHA-256 y, si difieren, semántica."""
    if a.sha256 == b.sha256:
        return {"identical": True, "sha256": a.sha256}
    only_a = a.with_image() - b.with_image()
    only_b = b.with_image() - a.with_image()
    state_changes = 0
    moved: list[float] = []
    for f in sorted(a.with_image() & b.with_image()):
        sa, sb = a.state(f), b.state(f)
        if sa != sb:
            state_changes += 1
        elif sa == POINT:
            d = float(np.hypot(a.points[f][0] - b.points[f][0], a.points[f][1] - b.points[f][1]))
            if d > MOVE_TOL_PX:
                moved.append(d)
    return {
        "identical": False,
        "sha256": {"a": a.sha256, "b": b.sha256},
        "frames_only_in_a": len(only_a),
        "frames_only_in_b": len(only_b),
        "state_changes": state_changes,
        "moved_centres": len(moved),
        "moved_median_px": float(np.median(moved)) if moved else None,
        "moved_max_px": float(max(moved)) if moved else None,
    }


def choose_gt(pass_17020011: bool, pass_14653706: bool) -> str | None:
    """Regla de elección de GT fijada antes de medir (diseño T-140, `check-data` 3).

    La de 17020011 (la vigente) salvo que no pase `check-gt` y la de 14653706 sí; si ninguna pasa, `None` (no se entrena).
    """
    if pass_17020011:
        return "17020011"
    if pass_14653706:
        return "14653706"
    return None
