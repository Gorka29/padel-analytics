"""Suites de benchmark versionadas (T-137, ADR-017): `benchmarks/suites/<name>@<version>.json`.

JSON y no YAML: el núcleo no tiene `pyyaml` y una dependencia de ejecución nueva es un cambio radical.
Las tolerancias se VALIDAN contra las constantes implementadas, no se configuran: una suite nunca cree
que mide algo que el código no mide.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from padel.bench import ball, events, stats, tracking

SUITE_SCHEMA = "padel-bench-suite/v1"
COMPONENTS = ("ball", "tracking", "events", "latency")
SPLITS = ("train", "val", "test")
REPETITIONS = 3  # protocolo §4: no configurable
_NAME = re.compile(r"[A-Za-z0-9._-]+")
_VERSION = re.compile(r"v\d+")
_KEYS = {"schema", "name", "version", "dataset", "manifest", "spec", "split", "components",
         "tolerances", "latency", "seed"}


class SuiteError(ValueError):
    """Suite mal formada o con tolerancias no soportadas: código 2."""


@dataclass(frozen=True)
class Suite:
    name: str
    version: str
    dataset: str
    manifest: Path  # absoluta, resuelta respecto al fichero de la suite
    spec: Path
    split: str
    components: tuple[str, ...]
    warmup_s: float
    seed: int
    path: Path
    manifest_rel: str  # tal como la da la suite

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"


def resolve_suite_path(value: str | Path) -> Path:
    p = Path(value)
    if p.is_file():
        return p
    alt = Path("benchmarks/suites") / f"{value}.json"
    if alt.is_file():
        return alt
    raise SuiteError(f"suite no encontrada: {value} (ni como ruta ni como {alt})")


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _same(got: Any, want: Any) -> bool:
    return isinstance(got, list) and [float(x) for x in got] == [float(x) for x in want]


def _check_tolerances(t: Any) -> None:
    if not isinstance(t, dict):
        raise SuiteError("suite: `tolerances` debe ser un objeto")
    want = {"ball_px": list(ball.TOLERANCES_PX), "event_frames": events.EVENT_TOL_FRAMES,
            "track_similarity": tracking.MATCH_THRESHOLD}
    for k, v in t.items():
        if k not in want:
            raise SuiteError(f"suite: tolerancia no soportada: {k!r}")
        ok = _same(v, want[k]) if k == "ball_px" else (
            isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == float(want[k]))
        if not ok:
            raise SuiteError(f"suite: tolerancia no soportada: {k}={v!r} (el código mide {want[k]!r})")


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise SuiteError(f"suite: no existe {path}") from e
    except (OSError, ValueError) as e:
        raise SuiteError(f"suite: no se puede leer {path}: {e}") from e
    if not isinstance(data, dict):
        raise SuiteError("suite: debe ser un objeto JSON")
    if data.get("schema") != SUITE_SCHEMA:
        raise SuiteError(f"suite: schema desconocido {data.get('schema')!r} (se esperaba {SUITE_SCHEMA})")
    unknown = set(data) - _KEYS
    if unknown:
        raise SuiteError(f"suite: claves desconocidas: {sorted(unknown)}")
    name, version = data.get("name"), data.get("version")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise SuiteError(f"suite: `name` inválido: {name!r}")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise SuiteError(f"suite: `version` inválida (vN): {version!r}")
    for k in ("dataset", "manifest", "spec"):
        if not isinstance(data.get(k), str) or not data[k]:
            raise SuiteError(f"suite: falta `{k}`")
    split = data.get("split", "test")
    if split not in SPLITS:
        raise SuiteError(f"suite: `split` debe ser uno de {SPLITS}, no {split!r}")
    comps = data.get("components")
    if (not isinstance(comps, list) or not comps or len(set(comps)) != len(comps)
            or any(c not in COMPONENTS for c in comps)):
        raise SuiteError(f"suite: `components` debe ser un subconjunto no vacío y sin repetidos de {COMPONENTS}")
    _check_tolerances(data.get("tolerances", {}))
    lat = data.get("latency", {})
    if not isinstance(lat, dict) or set(lat) - {"warmup_s"}:
        raise SuiteError("suite: `latency` sólo admite `warmup_s`")
    warmup = lat.get("warmup_s", stats.WARMUP_S)
    if isinstance(warmup, bool) or not isinstance(warmup, (int, float)) or warmup < 0:
        raise SuiteError(f"suite: `latency.warmup_s` debe ser ≥ 0, no {warmup!r}")
    seed = data.get("seed", 0)
    if not _is_int(seed) or seed < 0:
        raise SuiteError(f"suite: `seed` debe ser un entero ≥ 0, no {seed!r}")
    base = path.parent
    return Suite(name=name, version=version, dataset=data["dataset"], manifest=base / data["manifest"],
                 spec=base / data["spec"], split=split, components=tuple(comps),
                 warmup_s=float(warmup), seed=seed, path=path, manifest_rel=data["manifest"])
