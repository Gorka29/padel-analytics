"""B-03 con rango etiquetado (T-290): `gt_check` v2, coherencia de versiones y ficheros repartidos en varias carpetas.

Sólo biblioteca estándar y numpy: ni vídeo, ni torch ni OpenCV. Un manifiesto con `label_rule` (v2) sólo se puntúa con
`gt_check` v2 derivados de él; uno sin regla (v1), sólo con `gt_check` sin regla.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from padel.bench import manifest as manm
from padel.bench import pt100_ball

GTC_SCHEMA_V2 = "padel-b03-gt-check/v2"
DERIVED_NOTE = "medidas copiadas; el vídeo no se ha vuelto a leer"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_id(man: dict[str, Any]) -> str:
    return f"{man['set']}@{man['version']}"


def _clip_entry(man: dict[str, Any], clip: str) -> dict[str, Any]:
    for c in man["clips"]:
        if c["id"] == clip:
            return c
    raise ValueError(f"el clip {clip!r} no está en el manifiesto {manifest_id(man)}")


# --- gt_check v2 ---------------------------------------------------------------------------------------------------
def gt_check_range(gt_check: Path, gt_path: Path, manifest: Path, clip: str, out: Path) -> int:
    """Deriva `gt_check_<clip>_<versión>_v2.json` de un `gt_check` v1 aprobado, sin volver a abrir el vídeo."""
    v1_bytes = Path(gt_check).read_bytes()
    v1 = json.loads(v1_bytes.decode("utf-8"))
    if "label_rule" in v1 or "schema" in v1:
        raise ValueError("el gt_check de entrada no es v1 (ya lleva regla o esquema)")
    if not v1.get("passed"):
        raise ValueError("el gt_check v1 no está aprobado")
    if v1.get("clip") != clip:
        raise ValueError(f"el gt_check es del clip {v1.get('clip')!r}, no de {clip!r}")
    man_bytes = Path(manifest).read_bytes()
    man = manm.parse_manifest(man_bytes, manifest)
    rule = man.get("label_rule")
    if rule is None:
        raise ValueError(f"el manifiesto {manifest_id(man)} no tiene `label_rule`")
    entry = _clip_entry(man, clip)
    gt = pt100_ball.load_ball(gt_path)
    if gt.sha256 != v1.get("gt_sha256"):
        raise ValueError("la GT no es la del gt_check v1 (SHA-256 distinto)")
    balls = [e for e in entry["labels"] if e["path"].endswith("_ball.json")]
    if len(balls) != 1 or balls[0]["sha256"] != gt.sha256:
        raise ValueError(f"la GT no es la del manifiesto {manifest_id(man)} para {clip} (SHA-256 distinto)")
    n = v1.get("n_frames_gt")
    if n != entry["frames"][1] + 1:
        raise ValueError(f"n_frames_gt = {n} no casa con los frames del manifiesto ({entry['frames']})")
    lr = pt100_ball.labeled_range(gt, n)
    if [lr.start, lr.stop] != entry["labeled_range"] or lr.rule != rule["name"] or lr.gap != rule["gap"]:
        raise ValueError(f"la regla da [{lr.start}, {lr.stop}) y el manifiesto dice {entry['labeled_range']}")
    doc = {
        **v1, "schema": GTC_SCHEMA_V2, "label_rule": rule,
        "manifest": {"id": manifest_id(man), "sha256": hashlib.sha256(man_bytes).hexdigest()},
        "labeled_range": entry["labeled_range"], "counts_by_state": lr.counts_by_state(),
        "derived_from": {"file": Path(gt_check).name, "sha256": hashlib.sha256(v1_bytes).hexdigest(),
                         "note": DERIVED_NOTE},
    }
    text = json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    path = Path(out) / f"gt_check_{clip}_{v1['gt_version']}_v2.json"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"{path.name} ya existe y difiere: no se sobrescribe")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"gt-check-range {clip}: {path.name} [{lr.start}, {lr.stop}) {lr.counts_by_state()}")
    return 0


# --- coherencia de versiones en `score` ----------------------------------------------------------------------------
def _describe_check(doc: dict[str, Any]) -> str:
    rule = doc.get("label_rule")
    if rule is None:
        return "v1, sin label_rule"
    man = doc.get("manifest") or {}
    return f"{rule.get('name')} (gap {rule.get('gap')}) de {man.get('id')}, rango {doc.get('labeled_range')}"


def check_versions(man: dict[str, Any], man_sha: str, checks: dict[str, tuple[dict[str, Any], str]]) -> bool:
    """¿El manifiesto y los dos `gt_check` son de la misma versión? Devuelve si hay regla; si se mezclan, `ValueError`.

    `checks`: `{"val"|"test": (gt_check, clip de los candidatos)}`.
    """
    mid, rule = manifest_id(man), man.get("label_rule")
    for split, (doc, clip) in checks.items():
        mine = f"{mid} " + ("sin label_rule" if rule is None else f"con {rule['name']} (gap {rule['gap']})")
        mixed = f"mezcla de versiones: manifiesto {mine} y gt_check de {split} {_describe_check(doc)}"
        if rule is None:
            if "label_rule" in doc:
                raise ValueError(mixed)
            continue
        entry = _clip_entry(man, clip)
        if (doc.get("label_rule") != rule or doc.get("manifest") != {"id": mid, "sha256": man_sha}
                or doc.get("clip") != clip or doc.get("labeled_range") != entry["labeled_range"]):
            raise ValueError(mixed)
    return rule is not None


def ruled_range(man: dict[str, Any], header: dict[str, Any], gt: pt100_ball.BallGT) -> pt100_ball.LabeledRange:
    """Rango recalculado de la GT con el `n_frames` de los candidatos; tiene que ser el del manifiesto para ese clip."""
    entry = _clip_entry(man, header["clip"])
    n = int(header["n_frames"])
    lr = pt100_ball.labeled_range(gt, n)
    if n != entry["frames"][1] + 1 or [lr.start, lr.stop] != entry["labeled_range"]:
        raise ValueError(f"{header['clip']}: la regla da [{lr.start}, {lr.stop}) sobre {n} fotogramas y el manifiesto "
                         f"{manifest_id(man)} dice {entry['labeled_range']} sobre {entry['frames'][1] + 1}")
    return lr


# --- ficheros repartidos en varias carpetas ------------------------------------------------------------------------
def find_in_runs(runs: Sequence[Path], name: str) -> Path:
    """El fichero `name` de la primera carpeta que lo tenga. Dos con distinto SHA-256 → `ValueError`."""
    found = [Path(r) / name for r in runs if (Path(r) / name).is_file()]
    if not found:
        raise ValueError(f"no hay {name} en ninguna carpeta de --run-dir")
    if len({sha256_file(p) for p in found}) > 1:
        raise ValueError(f"{name}: distinto contenido en dos carpetas de --run-dir")
    return found[0]
