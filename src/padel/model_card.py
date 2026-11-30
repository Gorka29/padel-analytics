"""Ficha de modelo y carga de pesos con bloqueo de licencias (T-150, ADR-013).

Única puerta por la que un adaptador de `Detector` obtiene los bytes de unos pesos.
Sólo biblioteca estándar (sin torch, MLflow ni OpenCV).

La ficha es JSON junto a los pesos: `<pesos>.card.json`. En modo producción (por
defecto, falla cerrado) se rechazan pesos `research_only`, sin ficha, con SHA-256
distinto, con datasets de licencia no permitida o con ficha incompleta.
Además, en producción sólo se aceptan las extensiones de `SAFE_WEIGHT_SUFFIXES`; el
resto se rechaza con `unsafe_format` antes de leer el fichero (T-202, ADR-007).
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REASONS = ("research_only", "missing_card", "sha_mismatch", "dataset_license", "invalid_card",
           "unsafe_format", "base_weights_license")

SCHEMA = "padel-model-card"
VERSION = 1
USAGES = ("production", "research_only")

#: Licencias de datasets permitidas (normalizadas). Todo lo demás se rechaza.
#: Reflejada en LICENSE_AUDIT.md (sección Licencias permitidas); un test exige que coincidan.
ALLOWED_LICENSES = frozenset({
    "CC-BY-4.0", "CC0-1.0", "MIT", "APACHE-2.0", "BSD-2-CLAUSE", "BSD-3-CLAUSE",
    "LICENSEREF-PADEL-OWN",
})

#: Extensiones (en minúsculas) de pesos que producción acepta: formatos sin pickle.
#: Fuente única; `docs/research/LICENSE_AUDIT.md` («Formatos seguros») la cita y un test lo comprueba.
SAFE_WEIGHT_SUFFIXES = frozenset({".onnx", ".safetensors"})

_SHA_RE = re.compile(r"[0-9a-fA-F]{64}")
_COMMIT_RE = re.compile(r"[0-9a-fA-F]{7,40}")


class ModelCardError(ValueError):
    """Pesos rechazados. `reasons` contiene las causas (subconjunto de `REASONS`)."""

    def __init__(self, reasons: tuple[str, ...], message: str) -> None:
        super().__init__(message)
        self.reasons = tuple(reasons)


class ModelCardWarning(UserWarning):
    """Aviso al cargar en modo investigación pesos que producción rechazaría."""


@dataclass(frozen=True)
class Dataset:
    name: str
    license: str


@dataclass(frozen=True)
class BaseWeights:
    """Pesos preentrenados de los que parte el modelo (procedencia declarada).

    `sha256` es declarativo: no se verifica contra ningún fichero. Su `license` se
    comprueba con la misma lista que la de los datasets.
    """

    name: str
    sha256: str
    license: str


@dataclass(frozen=True)
class ModelCard:
    name: str
    weights_sha256: str
    datasets: tuple[Dataset, ...]
    training_commit: str
    usage: str
    mlflow_run_id: str | None = None
    base_weights: tuple[BaseWeights, ...] = ()


@dataclass(frozen=True)
class LoadedWeights:
    path: Path
    data: bytes
    sha256: str
    card: ModelCard | None
    issues: tuple[str, ...]


def card_path(weights: str | Path) -> Path:
    """`rfdetr_s.onnx` -> `rfdetr_s.onnx.card.json`."""
    p = Path(weights)
    return p.with_name(p.name + ".card.json")


def _invalid(detail: str) -> ModelCardError:
    return ModelCardError(("invalid_card",), f"invalid_card: {detail}")


def _normalize_license(lic: str) -> str:
    lic = lic.strip()
    if not lic.isascii():  # `upper()` mapea "ı"->"I", "ſ"->"S": nunca una licencia permitida
        return "NON-ASCII"
    return re.sub(r"[\s_]+", "-", lic.upper())


def read_card(path: str | Path) -> ModelCard:
    """Lee y valida la forma de una ficha; lanza `ModelCardError(("invalid_card",))`.

    `base_weights` es opcional: ausente o `[]` = entrenado desde cero; presente debe ser una
    lista de `{name, sha256, license}` (`null` u otro tipo es `invalid_card`, falla cerrado).
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise _invalid(f"JSON ilegible en {path}: {e}") from e
    if not isinstance(raw, dict):
        raise _invalid(f"JSON de {path} no es un objeto")
    if raw.get("schema") != SCHEMA:
        raise _invalid(f"campo 'schema' debe ser {SCHEMA!r}")
    version = raw.get("version")
    if type(version) is not int or version != VERSION:
        raise _invalid(f"campo 'version' debe ser {VERSION} (recibido {version!r})")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _invalid("campo 'name' debe ser un str no vacío")
    sha = raw.get("weights_sha256")
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise _invalid("campo 'weights_sha256' debe ser 64 hex")
    datasets_raw = raw.get("datasets")
    if not isinstance(datasets_raw, list) or not datasets_raw:
        raise _invalid("campo 'datasets' debe ser una lista no vacía")
    datasets = []
    for i, d in enumerate(datasets_raw):
        if not isinstance(d, dict):
            raise _invalid(f"campo 'datasets[{i}]' debe ser un objeto")
        dn, dl = d.get("name"), d.get("license")
        if not isinstance(dn, str) or not dn.strip():
            raise _invalid(f"campo 'datasets[{i}].name' debe ser un str no vacío")
        if not isinstance(dl, str):
            raise _invalid(f"campo 'datasets[{i}].license' debe ser un str")
        datasets.append(Dataset(dn, dl))
    base_weights = []
    if "base_weights" in raw:
        bw_raw = raw["base_weights"]
        if not isinstance(bw_raw, list):
            raise _invalid("campo 'base_weights' debe ser una lista")
        for i, b in enumerate(bw_raw):
            if not isinstance(b, dict):
                raise _invalid(f"campo 'base_weights[{i}]' debe ser un objeto")
            bn, bs, bl = b.get("name"), b.get("sha256"), b.get("license")
            if not isinstance(bn, str) or not bn.strip():
                raise _invalid(f"campo 'base_weights[{i}].name' debe ser un str no vacío")
            if not isinstance(bs, str) or not _SHA_RE.fullmatch(bs):
                raise _invalid(f"campo 'base_weights[{i}].sha256' debe ser 64 hex")
            if not isinstance(bl, str):
                raise _invalid(f"campo 'base_weights[{i}].license' debe ser un str")
            base_weights.append(BaseWeights(bn, bs.lower(), bl))
    commit = raw.get("training_commit")
    if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
        raise _invalid("campo 'training_commit' debe ser un sha de git (7-40 hex)")
    run_id = raw.get("mlflow_run_id")
    if run_id is not None and not isinstance(run_id, str):
        raise _invalid("campo 'mlflow_run_id' debe ser str o null")
    usage = raw.get("usage")
    if usage not in USAGES:
        raise _invalid(f"campo 'usage' debe ser uno de {USAGES}")
    return ModelCard(name, sha.lower(), tuple(datasets), commit, usage, run_id,
                     tuple(base_weights))


def check(card: ModelCard | None, sha256: str) -> list[tuple[str, str]]:
    """Causas `(causa, detalle)` por las que producción rechazaría estos pesos."""
    if card is None:
        return [("missing_card", "sin ficha")]
    found: list[tuple[str, str]] = []
    if card.usage != "production":
        found.append(("research_only", f"uso declarado {card.usage!r}: sólo investigación"))
    for d in card.datasets:
        if _normalize_license(d.license) not in ALLOWED_LICENSES:
            found.append(("dataset_license", f"dataset {d.name!r} con licencia {d.license!r} no permitida"))
    for b in card.base_weights:
        if _normalize_license(b.license) not in ALLOWED_LICENSES:
            found.append(("base_weights_license", f"peso base {b.name!r} con licencia {b.license!r} no permitida"))
    if card.weights_sha256 != sha256.lower():
        found.append((
            "sha_mismatch",
            f"esperado {card.weights_sha256[:12]}, real {sha256[:12]}",
        ))
    return found


def _suffix_is_safe(path: Path) -> bool:
    """Último sufijo en la lista blanca (sin mayúsculas; falla cerrado ante no-ASCII)."""
    s = path.suffix
    return s.isascii() and s.lower() in SAFE_WEIGHT_SUFFIXES


def load_weights(
    weights: str | Path, *, mode: Literal["production", "research"] = "production"
) -> LoadedWeights:
    """Lee los pesos (una sola vez) y verifica su ficha. Producción por defecto."""
    if mode not in ("production", "research"):
        raise ValueError(f"mode debe ser 'production' o 'research', no {mode!r}")
    path = Path(weights)
    safe = _suffix_is_safe(path)
    unsafe_detail = (
        f"extensión {path.suffix!r} fuera de formatos seguros {tuple(sorted(SAFE_WEIGHT_SUFFIXES))}"
    )
    if not safe and mode == "production":
        raise ModelCardError(
            ("unsafe_format",),
            f"pesos {path} rechazados en producción (unsafe_format: {unsafe_detail})",
        )
    data = path.read_bytes()  # FileNotFoundError si no existe
    sha = hashlib.sha256(data).hexdigest()

    cpath = card_path(path)
    card: ModelCard | None = None
    found: list[tuple[str, str]]
    if not cpath.exists():
        found = [("missing_card", f"falta la ficha {cpath}")]
    else:
        try:
            card = read_card(cpath)
        except ModelCardError as e:
            found = [("invalid_card", str(e).removeprefix("invalid_card: "))]
        else:
            found = check(card, sha)

    if not safe:
        found.insert(0, ("unsafe_format", unsafe_detail))
    reasons = tuple(r for r, _ in found)
    if mode == "production":
        if found:
            detail = "; ".join(f"{r}: {d}" for r, d in found)
            raise ModelCardError(reasons, f"pesos {path} rechazados en producción ({detail})")
        return LoadedWeights(path, data, sha, card, ())
    if found:
        detail = "; ".join(f"{r}: {d}" for r, d in found)
        warnings.warn(
            f"pesos {path} cargados en modo investigación pese a {detail}",
            ModelCardWarning,
            stacklevel=2,
        )
    return LoadedWeights(path, data, sha, card, reasons)
