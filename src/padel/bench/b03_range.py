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

from padel.bench import b03_result, pt100_ball
from padel.bench import manifest as manm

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
    rule = man["label_rule"]
    if lr.rule != rule["name"] or lr.gap != rule["gap"]:
        raise ValueError(f"{manifest_id(man)} pide la regla {rule['name']} (gap {rule['gap']}) y el código aplica "
                         f"{lr.rule} (gap {lr.gap})")
    if n !=entry["frames"][1] + 1 or [lr.start, lr.stop] != entry["labeled_range"]:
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


# --- índice de predicciones guardadas -------------------------------------------------------------------------------
INDEX_SCHEMA = "padel-b03-candidates-index/v1"
INDEX_NAME = "candidates_index.json"


def _candidate_entry(path: Path) -> dict[str, Any]:
    job = path.parent
    out = job.parent
    entry: dict[str, Any] = {"run_id": out.parent.name, "job": job.name, "file": path.name,
                             "scores": sorted(p.name for p in job.glob("*_B-03-*.json"))}
    if (out / "batch_summary.json").is_file():
        entry["batch_summary_sha256"] = sha256_file(out / "batch_summary.json")
    try:
        header, cands, sha = b03_result.read_candidates(path)
        entry.update(sha256=sha, split=header.get("split"), model=header.get("model"), clip=header.get("clip"),
                     weights_sha256=header.get("weights_sha256"), n_frames=header.get("n_frames"), frames=len(cands),
                     fold=None, train_status_weights_sha256=None)
        status = job / "train_status.json"
        if status.is_file():
            doc = json.loads(status.read_text(encoding="utf-8"))
            entry.update(fold=doc.get("fold"), train_status_weights_sha256=doc.get("weights_sha256"))
    except Exception as e:  # noqa: BLE001 - un fichero ilegible se lista con su error, sin rutas
        entry["error"] = type(e).__name__
    return entry


CARDS_SCHEMA = "padel-b03-cards/v1"
CARDS_NAME = "cards.json"


def _card_entry(path: Path, root: Path) -> dict[str, Any]:
    rel = path.relative_to(root)  # <pliegue>/<modelo>/s<semilla>[/descartado-<n>]/<pesos>.card.json
    parts = rel.parts
    entry: dict[str, Any] = {"path": rel.as_posix(), "fold": parts[0] if len(parts) > 1 else None,
                             "model": parts[1].replace("-", "@", 1) if len(parts) > 2 else None,
                             "seed": int(parts[2][1:]) if len(parts) > 3 and parts[2][1:].isdigit() else None}
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
        entry.update({k: card[k] for k in ("name", "usage", "weights_sha256", "training_commit")})
    except Exception as e:  # noqa: BLE001 - una ficha rota se lista con su error, sin rutas
        entry["error"] = type(e).__name__
    return entry


def list_cards(data: Path, out: Path) -> int:
    """Escribe `{out}/cards.json` con cada ficha `*.card.json` de `data/b03` (T-289, SC-J8 y SC-C1). Sólo lee."""
    root = Path(data) / "b03"
    if not root.is_dir():
        raise ValueError("--data no tiene carpeta b03")
    entries = [_card_entry(p, root) for p in sorted(root.rglob("*.card.json"))]
    Path(out).mkdir(parents=True, exist_ok=True)
    doc = {"schema": CARDS_SCHEMA, "entries": entries}
    (Path(out) / CARDS_NAME).write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                        encoding="utf-8")
    for e in entries:
        print(f"{e['path']} {e.get('usage')} {str(e.get('weights_sha256'))[:12]} {e.get('error', '')}")
    print(f"list-cards: {len(entries)} fichas en {CARDS_NAME}")
    return 0


def list_candidates(runs: Path, out: Path) -> int:
    """Escribe `{out}/candidates_index.json` con lo que hay en `runs/<run_id>/out/<trabajo>/`. Sólo lee."""
    runs = Path(runs)
    if not runs.is_dir():
        raise ValueError("--runs no es una carpeta")
    entries = [_candidate_entry(p) for p in sorted(runs.glob("*/out/*/candidates_*.jsonl.gz"))]
    Path(out).mkdir(parents=True, exist_ok=True)
    doc = {"schema": INDEX_SCHEMA, "entries": entries}
    (Path(out) / INDEX_NAME).write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                        encoding="utf-8")
    for e in entries:
        print(f"{e['run_id']} {e['job']} {e['file']} {e.get('model')} {str(e.get('sha256'))[:12]} {e.get('error', '')}")
    print(f"list-candidates: {len(entries)} ficheros en {INDEX_NAME}")
    return 0


# --- comparación v1 / v2 --------------------------------------------------------------------------------------------
_COUNT_KEYS = ("tp", "fp", "fn", "frames")
_GROUPS = ("all", "with_ball", "no_ball")


def _int_counts(counts: dict[str, Any]) -> dict[str, tuple]:
    return {f"{k}/{g}": tuple(v[g][c] for c in _COUNT_KEYS) for k, v in counts.items() for g in _GROUPS}


def _dig(doc: dict[str, Any], keys: tuple[str, ...]):
    for k in keys:
        doc = (doc or {}).get(k)
    return doc


def _differences(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    if old.get("label_rule") is not None:
        diffs.append(f"--old lleva regla ({old.get('dataset')}): tiene que ser una fila sin labeled-range")
    if new.get("label_rule") is None:
        diffs.append(f"--new no lleva regla ({new.get('dataset')}): tiene que ser una fila con labeled-range")
    pairs = [("modelo", old["model"]["name"], new["model"]["name"]),
             ("selección", old["selection"]["mode"], new["selection"]["mode"]),
             ("pesos", old["model"].get("weights_sha256"), new["model"].get("weights_sha256"))]
    pairs += [(k, old.get(k), new.get(k)) for k in ("candidates_sha256", "candidates_val_sha256", "video_sha256")]
    pairs += [(f"umbral {v}", old["thresholds"][v].get("threshold"), new["thresholds"][v].get("threshold"))
              for v in b03_result.VARIANTS]
    diffs += [f"{name}: v1 {a!r} ≠ v2 {b!r}" for name, a, b in pairs if a != b]
    # la v1 real es `invalid_manifest` y se compara igual; una v2 inválida no
    if str(new.get("status")).startswith("invalid_"):
        diffs.append(f"--new tiene estado {new.get('status')}: no se compara")
    # condiciones de la evaluación: tienen que estar en las dos filas y ser iguales
    same = [("suite", ("suite",)), ("gt.test_sha256", ("gt", "test_sha256")), ("gt.val_sha256", ("gt", "val_sha256")),
            ("tolerances_px", ("tolerances_px",)), ("max_gap", ("selection", "max_gap")),
            ("gate_px", ("selection", "gate_px"))]
    for name, keys in same:
        a, b = _dig(old, keys), _dig(new, keys)
        if a is None or a != b:
            diffs.append(f"{name}: v1 {a!r} ≠ v2 {b!r}")
    if not diffs:
        a, b = _int_counts(old["counts"]), _int_counts(new.get("counts_full_clip", {}))
        diffs += [f"recuentos {k} (tp, fp, fn, fotogramas): v1 {a.get(k)} ≠ v2 clip completo {b.get(k)}"
                  for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return diffs


def _f4(x) -> str:
    return "—" if x is None else f"{x:.4f}"


def _ci(res: dict[str, Any], name: str) -> str:
    ci = (res["metrics"].get(name) or {}).get("ci95")
    return "—" if ci is None else f"{ci[0]:.4f}–{ci[1]:.4f}"


def _table_row(res: dict[str, Any], scope: str, counts: dict[str, Any], rule: str, with_ci: bool) -> str:
    e8, e4 = counts.get("f1opt@8"), counts.get("f1opt@4")
    a8 = e8["all"] if e8 else {}
    a4 = e4["all"] if e4 else {}
    empty = e8["no_ball"] if e8 else {}
    cells = [res["model"]["name"], res["dataset"], rule, scope, res["status"],
             _f4(res["thresholds"]["f1opt"].get("threshold")),
             _f4(a8.get("precision")), _f4(a8.get("recall")), _f4(a8.get("f1")),
             _ci(res, "ball_f1@8px[f1opt]") if with_ci else "—",
             _f4(a4.get("precision")), _f4(a4.get("recall")), _f4(a4.get("f1")),
             _f4(empty.get("fp_per_1000")), _ci(res, "ball_fp_per_1000[sin_pelota]") if with_ci else "—",
             *(str(a8.get(k, "—")) for k in ("tp", "fp", "fn")), str(empty.get("fp", "—")), str(empty.get("frames", "—"))]
    return "| " + " | ".join(cells) + " |"


_HEADER = ["modelo", "manifiesto", "regla", "alcance", "estado", "umbral", "P@8", "R@8", "F1@8", "IC95 F1@8", "P@4", "R@4",
           "F1@4", "FP/1000 vacíos", "IC95 FP/1000", "TP@8", "FP@8", "FN@8", "FP en vacíos", "vacíos"]


def compare(olds: Sequence[Path], news: Sequence[Path]) -> int:
    """Tabla v1 frente a v2 (nota `f1opt`). Si algo no casa: código 1 con la diferencia y sin tabla."""
    if len(olds) != len(news):
        raise ValueError(f"{len(olds)} --old y {len(news)} --new: van por parejas")
    rows, diffs = [], []
    for old_p, new_p in zip(olds, news, strict=True):
        old = json.loads(Path(old_p).read_text(encoding="utf-8"))
        new = json.loads(Path(new_p).read_text(encoding="utf-8"))
        bad = _differences(old, new)
        diffs += [f"{Path(old_p).name} / {Path(new_p).name}: {d}" for d in bad]
        if bad:
            continue
        rule = new["label_rule"]["name"]
        rows += [_table_row(old, "clip entero", old["counts"], "sin labeled-range", True),
                 _table_row(new, new["score_scope"], new["counts"], rule, True),
                 _table_row(new, "clip completo", new["counts_full_clip"], rule, False)]
    if diffs:
        for d in diffs:
            print(d)
        return 1
    print("| " + " | ".join(_HEADER) + " |")
    print("|" + "---|" * len(_HEADER))
    for r in rows:
        print(r)
    return 0
