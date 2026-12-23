"""Manifiestos congelados de los splits y control de fuga (T-131, `BENCHMARK_PROTOCOL.md` §2).

- **spec** (`padel-bench-spec/v1`): entrada; qué clips forman el conjunto y en qué split.
- **manifiesto** (`padel-bench-manifest/v1`): la spec canonicalizada + SHA-256 y tamaño de cada fichero +
  el resultado del control pHash. `freeze` lo escribe (sin fecha ni rutas absolutas: dos `freeze` del
  mismo conjunto dan el mismo JSON byte a byte) y nunca sobrescribe uno existente distinto.
- `verify` reconstruye el manifiesto desde la spec y los ficheros actuales y lo compara con el congelado.

Sólo biblioteca estándar y numpy; `padel.video` se importa de forma perezosa en `video_frames`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from padel.bench import phash as ph

SPEC_SCHEMA = "padel-bench-spec/v1"
MANIFEST_SCHEMA = "padel-bench-manifest/v1"
SPLITS = ("train", "val", "test")
SPLIT_UNITS = ("match", "session")
MAX_HAMMING = 6
DEFAULT_STEP = 10
REASON_NO_PHASH = "manifiesto sin control pHash"  # motivo `incomplete` de un manifiesto sin pHash (ADR-021, ADR-027)
_NAME = re.compile(r"[A-Za-z0-9._-]+")
_VERSION = re.compile(r"v\d+")


class SpecError(ValueError):
    """Entrada mal formada (spec o manifiesto inválidos, fichero ausente al congelar): código 2."""


class ManifestError(Exception):
    """Discrepancia, fuga o casi-duplicado: código 1. `problems` lleva una línea por problema."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Clip:
    id: str
    unit: str
    split: str
    frames: tuple[int, int]  # [inicio, fin], ambos incluidos
    video: str | None  # None: clip sólo de etiquetas (T-132); sólo se congela con `phash=False`
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Spec:
    set: str
    version: str
    split_unit: str
    phash_step: int
    clips: tuple[Clip, ...]
    label_rule: str | None = None  # regla del tramo sin etiquetar de la GT de pelota (T-290)

    @property
    def name(self) -> str:
        return f"{self.set}@{self.version}"


FrameSource = Callable[[Clip, Path], Iterable[tuple[int, np.ndarray]]]


# ---------------------------------------------------------------- spec


def _read_json(path: str | Path, what: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError as e:
        raise SpecError(f"{what}: no existe {path}") from e
    except (OSError, ValueError) as e:  # JSONDecodeError es ValueError
        raise SpecError(f"{what}: no se puede leer {path}: {e}") from e


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_rel_path(rel: object, root: Path, where: str) -> Path:
    """Ruta relativa POSIX dentro de `root` (sin `..`, ni absoluta, ni symlink que escape)."""
    if not isinstance(rel, str) or not rel:
        raise SpecError(f"{where}: ruta vacía o no es texto")
    if "\\" in rel or rel.startswith("/") or PurePosixPath(rel).is_absolute():
        raise SpecError(f"{where}: ruta no relativa/POSIX: {rel}")
    if ".." in PurePosixPath(rel).parts:
        raise SpecError(f"{where}: la ruta contiene '..': {rel}")
    full = (root / rel).resolve()
    try:
        full.relative_to(root.resolve())
    except ValueError as e:
        raise SpecError(f"{where}: la ruta sale de la raíz: {rel}") from e
    return full


def parse_spec(data: Any, root: Path | None = None) -> Spec:
    if not isinstance(data, dict):
        raise SpecError("spec: debe ser un objeto JSON")
    if data.get("schema") != SPEC_SCHEMA:
        raise SpecError(f"spec: schema desconocido {data.get('schema')!r} (se esperaba {SPEC_SCHEMA})")
    name, version = data.get("set"), data.get("version")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise SpecError(f"spec: `set` inválido: {name!r}")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise SpecError(f"spec: `version` inválida (vN): {version!r}")
    unit = data.get("split_unit")
    if unit not in SPLIT_UNITS:
        raise SpecError(f"spec: `split_unit` debe ser uno de {SPLIT_UNITS}, no {unit!r}")
    step = data.get("phash_step", DEFAULT_STEP)
    if not _is_int(step) or step < 1:
        raise SpecError(f"spec: `phash_step` debe ser un entero ≥ 1, no {step!r}")
    rule = data.get("label_rule")
    if rule is not None:
        from padel.bench import pt100_ball  # perezoso: sólo con regla

        if rule != pt100_ball.LABEL_RULE:
            raise SpecError(f"spec: `label_rule` desconocida: {rule!r} (se admite {pt100_ball.LABEL_RULE})")
    raw = data.get("clips")
    if not isinstance(raw, list) or not raw:
        raise SpecError("spec: `clips` debe ser una lista no vacía")
    clips, seen = [], set()
    for k, c in enumerate(raw):
        cid = c.get("id") if isinstance(c, dict) else None
        if not isinstance(cid, str) or not cid:
            raise SpecError(f"spec: clip #{k} sin `id`")
        if cid in seen:
            raise SpecError(f"spec: clip {cid}: `id` repetido")
        seen.add(cid)
        if not isinstance(c.get("unit"), str) or not c["unit"]:
            raise SpecError(f"spec: clip {cid}: falta `unit`")
        if "video" not in c or not (c["video"] is None or (isinstance(c["video"], str) and c["video"])):
            raise SpecError(f"spec: clip {cid}: falta `video` (texto, o null en un clip sólo de etiquetas)")
        if c.get("split") not in SPLITS:
            raise SpecError(f"spec: clip {cid}: `split` debe ser uno de {SPLITS}, no {c.get('split')!r}")
        fr = c.get("frames")
        if (not isinstance(fr, list) or len(fr) != 2 or not all(_is_int(x) for x in fr)
                or not 0 <= fr[0] <= fr[1]):
            raise SpecError(f"spec: clip {cid}: `frames` debe ser [inicio, fin] enteros con 0 ≤ inicio ≤ fin")
        lab = c.get("labels")
        if not isinstance(lab, list) or not lab:
            raise SpecError(f"spec: clip {cid}: `labels` debe ser una lista no vacía")
        if len(set(lab)) != len(lab):
            raise SpecError(f"spec: clip {cid}: `labels` con rutas repetidas")
        if root is not None:
            for rel in [r for r in (c["video"], *lab) if r is not None]:
                check_rel_path(rel, root, f"spec: clip {cid}")
        clips.append(Clip(cid, c["unit"], c["split"], (fr[0], fr[1]), c["video"], tuple(sorted(lab))))
    return Spec(name, version, unit, step, tuple(sorted(clips, key=lambda x: x.id)), rule)


def load_spec(path: str | Path, root: Path | None = None) -> Spec:
    return parse_spec(_read_json(path, "spec"), root)


# ---------------------------------------------------------------- ficheros y manifiesto


def hash_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _file_entry(rel: str, root: Path, clip: str) -> dict[str, Any]:
    full = check_rel_path(rel, root, f"clip {clip}")
    if not full.is_file():
        raise SpecError(f"clip {clip}: no existe {rel}")
    sha, n = hash_file(full)
    return {"path": rel, "sha256": sha, "bytes": n}


def build_manifest(spec: Spec, root: Path) -> dict[str, Any]:
    """Manifiesto sin control pHash (`phash: None`). Falla si falta un fichero."""
    clips = []
    for c in spec.clips:
        clips.append({
            "id": c.id, "unit": c.unit, "split": c.split, "frames": list(c.frames),
            "video": _file_entry(c.video, root, c.id) if c.video is not None else None,
            "labels": [_file_entry(p, root, c.id) for p in c.labels],
        })
    manifest = {"schema": MANIFEST_SCHEMA, "set": spec.set, "version": spec.version,
                "split_unit": spec.split_unit, "clips": clips, "phash": None}
    if spec.label_rule is not None:  # sin regla no se añade ninguna clave (bytes de siempre)
        manifest["label_rule"] = _rule_block()
        for c, entry in zip(spec.clips, clips, strict=True):
            entry["labeled_range"] = _labeled_range(c, root)
    return manifest


def _rule_block() -> dict[str, Any]:
    from padel.bench import pt100_ball

    return {"name": pt100_ball.LABEL_RULE, "gap": pt100_ball.LABEL_GAP}


def _labeled_range(clip: Clip, root: Path) -> list[int]:
    """`[a, b)` de `labeled-range/v1` para un clip: su única etiqueta `*_ball.json` y `frames[1] + 1` fotogramas."""
    from padel.bench import pt100_ball

    balls = [p for p in clip.labels if p.endswith("_ball.json")]
    if len(balls) != 1:
        raise SpecError(f"clip {clip.id}: con `label_rule` hace falta exactamente una etiqueta `*_ball.json` "
                        f"(hay {len(balls)})")
    if clip.frames[0] != 0:
        raise SpecError(f"clip {clip.id}: con `label_rule`, `frames` debe empezar en 0 (empieza en {clip.frames[0]})")
    try:
        gt = pt100_ball.load_ball(check_rel_path(balls[0], root, f"clip {clip.id}"))
        lr = pt100_ball.labeled_range(gt, clip.frames[1] + 1)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SpecError(f"clip {clip.id}: {e}") from e
    return [lr.start, lr.stop]


def check_leaks(manifest: dict[str, Any]) -> list[str]:
    """Misma unidad (partido/sesión) o mismo vídeo (SHA-256) en más de un split."""
    problems: list[str] = []
    units: dict[str, set[str]] = {}
    videos: dict[str, dict[str, set[str]]] = {}
    for c in manifest["clips"]:
        units.setdefault(c["unit"], set()).add(c["split"])
        if c["video"] is None:  # clip sólo de etiquetas: la fuga por unidad sigue valiendo
            continue
        videos.setdefault(c["video"]["sha256"], {}).setdefault(c["split"], set()).add(c["video"]["path"])
    kind = "partido" if manifest["split_unit"] == "match" else "sesión"
    for u, sp in sorted(units.items()):
        if len(sp) > 1:
            problems.append(f"fuga: el {kind} {u!r} está en varios splits ({', '.join(sorted(sp))})")
    for sha, bysplit in sorted(videos.items()):
        if len(bysplit) > 1:
            paths = sorted({p for s in bysplit.values() for p in s})
            problems.append(
                f"fuga: el mismo vídeo (SHA-256 {sha[:12]}…: {', '.join(paths)}) está en varios "
                f"splits ({', '.join(sorted(bysplit))})")
    return problems


def trained_on_leaks(trained_on: Iterable[str], man: dict[str, Any], split: str) -> list[str]:
    """Fuga declarada por el adaptador: `trained_on` nombra un clip, unidad, vídeo o conjunto evaluado.

    Igualdad exacta con el `id`, la `unit` o el `video.sha256` de un clip del split, con
    `"<set>@<version>"` (conjunto entero) o con `"<set>@<version>:<split>"` del split evaluado.
    """
    clips = sorted((c for c in man["clips"] if c["split"] == split), key=lambda c: c["id"])
    whole = f"{man['set']}@{man['version']}"
    out: list[str] = []
    for entry in trained_on:
        if entry in (whole, f"{whole}:{split}"):
            ids = ", ".join(c["id"] for c in clips)
            out.append(f"fuga: el adaptador declara trained_on {entry!r}, que incluye el split "
                       f"{split} (clips {ids})")
            continue
        for c in clips:
            if entry in (c["id"], c["unit"], c["video"]["sha256"] if c["video"] else None):
                out.append(f"fuga: el adaptador declara trained_on {entry!r}, que es el clip "
                           f"{c['id']} (unidad {c['unit']}) del split {split}")
    return out


def sample_indices(clip: Clip, step: int) -> range:
    return range(clip.frames[0], clip.frames[1] + 1, step)


def video_frames(clip: Clip, root: Path, step: int = DEFAULT_STEP) -> Iterable[tuple[int, np.ndarray]]:
    """Fotogramas muestreados del vídeo del clip (ffmpeg, `padel.video`, importado aquí)."""
    from padel.video import VideoError, VideoReader

    wanted = set(sample_indices(clip, step))
    last = max(wanted)
    try:
        with VideoReader(check_rel_path(clip.video, root, f"clip {clip.id}"), pixel_format="rgb24") as r:
            for fr in r:
                if fr.index in wanted:
                    yield fr.index, fr.image
                if fr.index >= last:
                    return
    except VideoError as e:
        raise SpecError(f"clip {clip.id}: no se puede decodificar {clip.video}: {e}") from e
    raise SpecError(f"clip {clip.id}: el vídeo {clip.video} acaba antes del fotograma {last}")


def _phash_check(spec: Spec, manifest: dict[str, Any], root: Path,
                 frames: FrameSource | None) -> dict[str, Any]:
    src: FrameSource = frames or (lambda c, r: video_frames(c, r, spec.phash_step))
    hashes: dict[str, list[int]] = {s: [] for s in SPLITS}
    where: dict[str, list[str]] = {s: [] for s in SPLITS}
    flat = 0
    empty: list[str] = []
    for c in spec.clips:
        wanted = set(sample_indices(c, spec.phash_step))
        seen = 0
        for idx, img in src(c, root):
            if idx not in wanted:
                continue
            seen += 1
            h = ph.phash(img)
            if h is None:
                flat += 1
                continue
            hashes[c.split].append(h)
            where[c.split].append(f"{c.split}/{c.id}@{idx}")
        if seen == 0:
            empty.append(f"clip {c.id}: la fuente no aportó ningún fotograma muestreado para el pHash")
    missing = [f"split {s}: ningún fotograma hasheado (vacío o todo plano): el control pHash no se hizo"
               for s in sorted({c.split for c in spec.clips}) if not hashes[s]]
    if empty or missing:
        raise ManifestError([*empty, *missing])
    found: list[tuple[int, str]] = []
    present = [s for s in SPLITS if hashes[s]]
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            for x, y, d in ph.near_duplicates(np.array(hashes[a], dtype=np.uint64),
                                              np.array(hashes[b], dtype=np.uint64), MAX_HAMMING):
                found.append((d, f"casi-duplicado: {where[a][x]} ↔ {where[b][y]} (Hamming {d})"))
    if found:
        found.sort()
        probs = [m for _, m in found[:10]]
        probs.append(f"{len(found)} pares a Hamming ≤ {MAX_HAMMING} entre splits distintos")
        raise ManifestError(probs)
    return {"bits": 64, "resize": ph.SIZE, "dct": ph.DCT, "max_hamming": MAX_HAMMING,
            "step": spec.phash_step, "pairs": "splits distintos",
            "frames_hashed": {s: len(hashes[s]) for s in SPLITS if hashes[s]},
            "flat_skipped": flat}


def freeze(spec: Spec, root: str | Path, *, frames: FrameSource | None = None,
           phash: bool = True) -> dict[str, Any]:
    """Construye el manifiesto, comprueba fugas y casi-duplicados. No escribe nada."""
    root = Path(root)
    if phash:
        for c in spec.clips:
            if c.video is None:
                raise SpecError(f"clip {c.id}: sin vídeo no hay pHash (congela con --no-phash)")
    manifest = build_manifest(spec, root)
    leaks = check_leaks(manifest)
    if leaks:
        raise ManifestError(leaks)
    if phash:
        manifest["phash"] = _phash_check(spec, manifest, root, frames)
    return manifest


def canonical_json(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def write_manifest(manifest: dict[str, Any], out_dir: str | Path) -> Path:
    """Escribe `<set>@<version>.json`. Idempotente si es idéntico; nunca sobrescribe uno distinto."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{manifest['set']}@{manifest['version']}.json"
    text = canonical_json(manifest)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=out, prefix=".manifest-", suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        try:
            os.link(tmp_name, path)  # atómico y falla si ya existe
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise ManifestError([
                    f"el manifiesto {path} ya existe y difiere: sube la versión"]) from None
        except OSError:  # sistema de ficheros sin enlaces duros
            try:
                with open(path, "x", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
            except FileExistsError:
                if path.read_text(encoding="utf-8") != text:
                    raise ManifestError([
                        f"el manifiesto {path} ya existe y difiere: sube la versión"]) from None
    finally:
        os.unlink(tmp_name)
    return path


# ---------------------------------------------------------------- verify


def _check_entry(e: Any, where: str) -> None:
    if not (isinstance(e, dict) and isinstance(e.get("path"), str)
            and isinstance(e.get("sha256"), str) and _is_int(e.get("bytes"))):
        raise SpecError(f"manifiesto: {where}: entrada de fichero malformada")


def load_manifest(path: str | Path) -> dict[str, Any]:
    return _validate_manifest(_read_json(path, "manifiesto"), path)


def parse_manifest(data: bytes, where: str | Path) -> dict[str, Any]:
    """Como `load_manifest` pero sobre bytes ya leídos (una sola lectura: T-207)."""
    try:
        raw = json.loads(data.decode("utf-8"))
    except ValueError as e:  # UnicodeDecodeError y JSONDecodeError son ValueError
        raise SpecError(f"manifiesto: no se puede leer {where}: {e}") from e
    return _validate_manifest(raw, where)


def _validate_manifest(m: Any, path: str | Path) -> dict[str, Any]:
    if not isinstance(m, dict) or m.get("schema") != MANIFEST_SCHEMA or not isinstance(
            m.get("clips"), list):
        raise SpecError(f"manifiesto: schema desconocido o clips ausentes en {path}")
    for k in ("set", "version", "split_unit"):
        if not isinstance(m.get(k), str):
            raise SpecError(f"manifiesto: falta `{k}` en {path}")
    if m.get("phash") is not None and not isinstance(m["phash"], dict):
        raise SpecError(f"manifiesto: `phash` malformado en {path}")
    seen: set[str] = set()
    for c in m["clips"]:
        cid = c.get("id") if isinstance(c, dict) else None
        if not isinstance(cid, str):
            raise SpecError("manifiesto: clip sin `id`")
        if cid in seen:
            raise SpecError(f"manifiesto: id de clip duplicado: {cid}")
        seen.add(cid)
        if not (isinstance(c.get("unit"), str) and c.get("split") in SPLITS
                and isinstance(c.get("frames"), list) and isinstance(c.get("labels"), list)):
            raise SpecError(f"manifiesto: clip {cid}: campos malformados")
        if "video" not in c:
            raise SpecError(f"manifiesto: clip {cid}: falta `video`")
        if c["video"] is not None:
            _check_entry(c["video"], f"clip {cid} vídeo")
        for e in c["labels"]:
            _check_entry(e, f"clip {cid} etiquetas")
    rule = m.get("label_rule")
    if rule is not None:
        if not (isinstance(rule, dict) and isinstance(rule.get("name"), str) and _is_int(rule.get("gap"))):
            raise SpecError(f"manifiesto: `label_rule` malformada en {path}")
        for c in m["clips"]:
            r = c.get("labeled_range")
            if not (isinstance(r, list) and len(r) == 2 and all(_is_int(x) for x in r) and 0 <= r[0] < r[1]):
                raise SpecError(f"manifiesto: clip {c['id']}: `labeled_range` malformado")
    return m


def check_phash_block(man: dict[str, Any]) -> list[str]:
    """Forma y cobertura del bloque `phash` (None se acepta aquí; lo trata quien decide `valid`)."""
    ph_ = man.get("phash")
    if ph_ is None:
        return []
    probs = []
    for key, want in (("bits", 64), ("max_hamming", MAX_HAMMING), ("resize", ph.SIZE),
                      ("dct", ph.DCT)):
        got = ph_.get(key)
        if not _is_int(got) or got != want:
            probs.append(f"phash: {key} {got!r} ≠ {want}")
    fh = ph_.get("frames_hashed")
    if not isinstance(fh, dict):
        return [*probs, "phash: `frames_hashed` ausente o malformado"]
    for sp in sorted({c["split"] for c in man["clips"]}):
        n = fh.get(sp)
        if not _is_int(n) or n < 1:
            probs.append(f"phash: el split {sp} no tiene fotogramas hasheados")
    return probs


def verify(manifest_path: str | Path, spec_path: str | Path, root: str | Path) -> list[str]:
    """Discrepancias entre el manifiesto congelado y la spec + ficheros actuales (vacía = coincide)."""
    return verify_loaded(load_manifest(manifest_path), spec_path, root)


def verify_loaded(man: dict[str, Any], spec_path: str | Path, root: str | Path) -> list[str]:
    """`verify` sobre un manifiesto ya cargado (el que se evalúa; sin segunda lectura)."""
    root = Path(root)
    spec = load_spec(spec_path, root)
    probs: list[str] = check_leaks(man) + check_phash_block(man)
    for key, actual in (("set", spec.set), ("version", spec.version), ("split_unit", spec.split_unit)):
        if man.get(key) != actual:
            probs.append(f"{key}: manifiesto {man.get(key)!r} ≠ spec {actual!r}")
    ph_ = man.get("phash")
    if ph_ is not None and ph_.get("step") != spec.phash_step:
        probs.append(f"phash: step {ph_.get('step')!r} ≠ spec {spec.phash_step!r}")
    mclips = {c.get("id"): c for c in man["clips"] if isinstance(c, dict)}
    sclips = {c.id: c for c in spec.clips}
    for cid in sorted(set(sclips) - set(mclips), key=str):
        probs.append(f"clip {cid}: añadido (no está en el manifiesto)")
    for cid in sorted(set(mclips) - set(sclips), key=str):
        probs.append(f"clip {cid}: falta en la spec (está en el manifiesto)")
    for cid in sorted(set(sclips) & set(mclips)):
        c, m = sclips[cid], mclips[cid]
        for key, actual in (("unit", c.unit), ("split", c.split), ("frames", list(c.frames))):
            if m.get(key) != actual:
                probs.append(f"clip {cid}: {key} cambiado (manifiesto {m.get(key)!r}, spec {actual!r})")
        entries: list[tuple[str, Any]] = [("vídeo", m.get("video"))] if m.get("video") else []
        mlabels = m.get("labels") if isinstance(m.get("labels"), list) else []
        if sorted(e.get("path") for e in mlabels if isinstance(e, dict)) != sorted(c.labels):
            probs.append(f"clip {cid}: la lista de etiquetas cambió respecto al manifiesto")
        entries += [("etiquetas", e) for e in mlabels]
        paths = {**({c.video: "vídeo"} if c.video is not None else {}),
                 **dict.fromkeys(c.labels, "etiquetas")}
        if c.video is None and m.get("video") is not None:
            probs.append(f"clip {cid}: vídeo quitado (la spec no lo tiene y el manifiesto sí)")
        elif c.video is not None and m.get("video") is None:
            probs.append(f"clip {cid}: vídeo añadido (la spec lo tiene y el manifiesto no)")
        elif c.video is not None and (not isinstance(m.get("video"), dict)
                                      or m["video"].get("path") != c.video):
            probs.append(f"clip {cid}: la ruta del vídeo cambió respecto al manifiesto")
        for rel, kind in paths.items():
            full = check_rel_path(rel, root, f"clip {cid}")
            expected = next((e for _, e in entries if isinstance(e, dict) and e.get("path") == rel), None)
            if not full.is_file():
                probs.append(f"clip {cid}: falta {rel}")
            elif expected is not None and hash_file(full)[0] != expected.get("sha256"):
                probs.append(f"clip {cid}: SHA-256 de {rel} no coincide ({kind} modificado)")
    return probs + _verify_rule(man, spec, mclips, root)


def _verify_rule(man: dict[str, Any], spec: Spec, mclips: dict[str, Any], root: Path) -> list[str]:
    """Regla, `gap` y rangos del manifiesto frente a lo que dan hoy la spec y las etiquetas."""
    want = None if spec.label_rule is None else _rule_block()
    probs: list[str] = []
    if man.get("label_rule") != want:
        probs.append(f"label_rule: manifiesto {man.get('label_rule')!r} ≠ spec {want!r}")
    for c in spec.clips:
        m = mclips.get(c.id)
        if m is None:
            continue
        if want is None:
            if "labeled_range" in m:
                probs.append(f"clip {c.id}: `labeled_range` en un manifiesto sin regla en la spec")
            continue
        try:
            got = _labeled_range(c, root)
        except SpecError as e:
            probs.append(str(e))
            continue
        if m.get("labeled_range") != got:
            probs.append(f"clip {c.id}: labeled_range cambiado (manifiesto {m.get('labeled_range')!r}, ficheros {got!r})")
    return probs


def gt_in_manifest(manifest: dict[str, Any], split: str, gt_path: str | Path) -> bool:
    """¿El fichero GT es unas etiquetas de un clip del split dado?"""
    sha, _ = hash_file(Path(gt_path))
    return any(e.get("sha256") == sha for c in manifest["clips"] if c.get("split") == split
               for e in c.get("labels", []))


def status_checks(man: dict[str, Any], spec_path: str | Path, root: str | Path,
                  dataset: str) -> dict[str, list[str]]:
    """Motivos de estado del manifiesto (compartidos por `bench run` y `bench score`, ADR-019)."""
    leaks = check_leaks(man)
    probs = [p for p in verify_loaded(man, spec_path, root) if p not in leaks]
    if dataset != f"{man['set']}@{man['version']}":
        probs.append(f"dataset {dataset!r} ≠ manifiesto {man['set']}@{man['version']}")
    checks: dict[str, list[str]] = {"invalid_leak": leaks, "invalid_manifest": probs}
    reasons = []
    if man.get("phash") is None:
        reasons.append(REASON_NO_PHASH)
    nulls = [str(c.get("id")) for c in man.get("clips", []) if c.get("video") is None]
    if nulls and man.get("phash") is not None:  # sin phash, el primer motivo ya lo cubre
        reasons.append("clips sin vídeo (sin pHash): " + ", ".join(nulls))
    if reasons:
        checks["incomplete"] = reasons
    return checks
