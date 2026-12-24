"""B-03: puntuación de los candidatos guardados y fila de resultado (T-140, ADR-039). CPU: sin vídeo ni torch.

`predict` (GPU) escribe candidatos por fotograma; aquí se elige la pelota (cruda o con tracker), se fijan los umbrales en
la validación del partido de entrenamiento y se puntúa el partido de test. Estado del resultado con la misma taxonomía
que `bench score` (ADR-017/019), con el texto de la GT con ruta relativa.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import b03
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.detection import ball_select

CAND_SCHEMA = "padel-b03-candidates/v1"
TOLS = (4.0, 8.0, 15.0)
SELECTIONS = ("raw", "tracker")
VARIANTS = ("f1opt", "strict", "lax")
SUITE_PREFIX = "B-03"
GRID_DECIMALS = 2  # umbrales candidatos: los `score` redondeados a 0,01 (≤ 101 evaluaciones del tracker)


# --- candidatos en disco ------------------------------------------------------------------------------------------
def dump_candidates(header: dict[str, Any], cands: dict[int, list | None]) -> bytes:
    """`candidates.jsonl.gz` determinista: cabecera + una línea por fotograma `{"frame", "c": [[u, v, score]] | null}`.

    `c = null`: fotograma sin ventana (bordes y cortes); ausente: no evaluado (p. ej. fuera de los bloques de validación).
    """
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write((json.dumps({"schema": CAND_SCHEMA, "header": header}, sort_keys=True) + "\n").encode())
        for f in sorted(cands):
            c = None if cands[f] is None else [[round(float(v), 4) for v in x] for x in cands[f]]
            gz.write((json.dumps({"frame": int(f), "c": c}) + "\n").encode())
    return buf.getvalue()


def parse_candidates(data: bytes) -> tuple[dict[str, Any], dict[int, list | None]]:
    lines = gzip.decompress(data).decode("utf-8").splitlines()
    head = json.loads(lines[0]) if lines else {}
    if head.get("schema") != CAND_SCHEMA:
        raise ValueError(f"candidatos: schema desconocido {head.get('schema')!r}")
    out: dict[int, list | None] = {}
    for ln in lines[1:]:
        r = json.loads(ln)
        out[int(r["frame"])] = None if r["c"] is None else [(float(a), float(b), float(c)) for a, b, c in r["c"]]
    return head["header"], out


def read_candidates(path: str | Path) -> tuple[dict[str, Any], dict[int, list | None], str]:
    raw = Path(path).read_bytes()
    header, cands = parse_candidates(raw)
    return header, cands, hashlib.sha256(raw).hexdigest()


# --- comparar dos pasadas (T-292 (g)) -----------------------------------------------------------------------------
TOL_UNITS = 10  # 1e-3 en unidades de 1e-4: los ficheros guardan 4 decimales y así 0,001 exacto pasa


def _candidate_lines(data: bytes) -> tuple[dict[int, list | None], int]:
    """`{fotograma: candidatos}` y las líneas repetidas (`parse_candidates` se queda con la última sin avisar)."""
    lines = gzip.decompress(data).decode("utf-8").splitlines()
    head = json.loads(lines[0]) if lines else {}
    if head.get("schema") != CAND_SCHEMA:
        raise ValueError(f"candidatos: schema desconocido {head.get('schema')!r}")
    out: dict[int, list | None] = {}
    repeated = 0
    for ln in lines[1:]:
        r = json.loads(ln)
        frame = int(r["frame"])
        repeated += frame in out
        out[frame] = r["c"]
    return out, repeated


def compare_candidates(a: bytes, b: bytes, n: int) -> dict[str, Any]:
    """¿Los dos ficheros de candidatos dicen lo mismo de los fotogramas `0…n−1`? Sólo recuentos: líneas repetidas,
    ausentes y sobrantes (sumados los dos ficheros), `null` frente a lista, distinto número de candidatos, fotogramas
    con valores no finitos, fotogramas por encima de 1e-3 y diferencia máxima en `u`, `v` y `score`."""
    (ca, ra), (cb, rb) = _candidate_lines(a), _candidate_lines(b)
    want = set(range(n))
    out: dict[str, Any] = {
        "frames": n, "tolerance": TOL_UNITS / 1e4, "repeated": ra + rb,
        "missing": len(want - set(ca)) + len(want - set(cb)), "extra": len(set(ca) - want) + len(set(cb) - want),
        "null_mismatch": 0, "count_mismatch": 0, "nonfinite": 0, "over_tol": 0}
    worst = [0, 0, 0]
    for f in sorted(set(ca) | set(cb)):
        x, y = ca.get(f), cb.get(f)
        finite = all(math.isfinite(v) for c in (x, y) for cand in c or [] for v in cand)
        out["nonfinite"] += not finite
        if f not in ca or f not in cb:
            continue
        if (x is None) != (y is None):
            out["null_mismatch"] += 1
        elif x is not None and len(x) != len(y):
            out["count_mismatch"] += 1
        elif x is not None and finite:
            over = False
            for p, q in zip(x, y, strict=True):
                for k, (u, v) in enumerate(zip(p, q, strict=True)):
                    d = abs(round(u * 1e4) - round(v * 1e4))
                    worst[k] = max(worst[k], d)
                    over |= d > TOL_UNITS
            out["over_tol"] += over
    out["max_abs_diff"] = dict(zip(("u", "v", "score"), (w / 1e4 for w in worst), strict=True))
    out["ok"] = not any(out[k] for k in ("repeated", "missing", "extra", "null_mismatch", "count_mismatch", "nonfinite",
                                         "over_tol"))
    return out


# --- puntuación ---------------------------------------------------------------------------------------------------
@dataclass
class Split:
    """Un clip (o los bloques de validación de uno) listo para puntuar."""

    gt: list  # (n,) punto (x, y) o None
    usable: np.ndarray  # (n,) bool: sin ambiguos ni sin etiqueta
    cands: dict[int, list | None]
    segments: list[tuple[int, int]]  # intervalos [a, b) evaluados y, dentro de cada uno, selección continua
    height: int  # alto original (τ normalizada a 1080p)
    cuts: list[int] = field(default_factory=list)

    def frames(self) -> list[int]:
        return [f for a, b in self.segments for f in range(a, b)]


def run_selection(split: Split, mode: str, threshold: float) -> dict[int, tuple | None]:
    """Elección de la pelota por fotograma. No cruza segmentos ni cortes (el tracker se reinicia en cada tramo)."""
    out: dict[int, tuple | None] = {}
    for a, b in split.segments:
        seq = [split.cands.get(f) for f in range(a, b)]
        if mode == "raw":
            sel = ball_select.select_raw(seq, threshold)
        elif mode == "tracker":
            cuts = [c - a for c in split.cuts if a <= c < b]
            sel = ball_select.select_tracker(seq, threshold, image_height=split.height, cuts=cuts)
        else:
            raise ValueError(f"selección desconocida: {mode!r}")
        out.update(zip(range(a, b), sel, strict=True))
    return out


def _vectors(split: Split, picks: dict[int, tuple | None]):
    fr = split.frames()
    gt = [split.gt[f] for f in fr]
    pred = [None if picks[f] is None else (picks[f][0], picks[f][1]) for f in fr]
    use = np.array([bool(split.usable[f]) for f in fr])
    return gt, pred, use


def score_selection(val: Split, test: Split, mode: str, grid: list[float] | None = None,
                    full: Split | None = None) -> dict[str, Any]:
    """Umbrales (`f1opt`, `strict`, `lax`) elegidos en la validación y métricas del test con cada uno.

    Con `full` (T-290: `test` es el rango etiquetado y `full` el clip entero) se puntúa además el clip entero con los
    mismos umbrales (`variants[v]["full"]`).
    """
    if grid is None:
        scores = [c[2] for f in val.frames() for c in (val.cands.get(f) or [])]
        grid = b03.threshold_grid(scores, GRID_DECIMALS)
    if not grid:
        raise ValueError("la validación no tiene ningún candidato: no hay umbrales")

    def ev(t: float) -> dict[str, Any]:
        gt, pred, use = _vectors(val, run_selection(val, mode, t))
        return b03.split_counts(gt, pred, val.height, 8.0, use)["all"]

    thr = b03.choose_thresholds(grid, ev)
    variants: dict[str, Any] = {}
    for v in VARIANTS:
        t = thr[v]["threshold"]
        if t is None:
            variants[v] = {"threshold": thr[v], "test": None}
            continue
        gt, pred, use = _vectors(test, run_selection(test, mode, t))
        by_tol = {f"{tol:g}": b03.split_counts(gt, pred, test.height, tol, use) for tol in TOLS}
        variants[v] = {
            "threshold": thr[v],
            "test": by_tol,
            "ci8": b03.row_cis(gt, pred, test.height, 8.0, use),
            "ci4_f1": b03.row_cis(gt, pred, test.height, 4.0, use)["f1"],
        }
        if full is not None:
            gt, pred, use = _vectors(full, run_selection(full, mode, t))
            variants[v]["full"] = {f"{tol:g}": b03.split_counts(gt, pred, full.height, tol, use) for tol in TOLS}
    out = {"selection": mode, "variants": variants, "grid_size": len(grid)}
    if full is not None:
        out["ruled"] = True
    return out


def metrics_of(scored: dict[str, Any]) -> dict[str, Any]:
    """Métricas del resultado (`ball_f1@8px[f1opt]` es la principal y `@4px` la secundaria)."""
    m: dict[str, Any] = {}
    for v in VARIANTS:
        d = scored["variants"][v]
        t = d["test"]

        def put(name, value, ci=None):
            m[name] = resm.metric(None if value is None else float(value), tuple(ci) if ci else None)

        e8 = t["8"] if t else None
        put(f"ball_f1@8px[{v}]", e8 and e8["all"]["f1"], d["ci8"]["f1"] if t else None)
        put(f"ball_f1@4px[{v}]", t and t["4"]["all"]["f1"], d["ci4_f1"] if t else None)
        put(f"ball_precision@8px[{v}]", e8 and e8["all"]["precision"])
        put(f"ball_recall@8px[{v}]", e8 and e8["all"]["recall"])
        put(f"ball_precision@8px[con_pelota,{v}]", e8 and e8["with_ball"]["precision"])
        put(f"ball_recall@8px[con_pelota,{v}]", e8 and e8["with_ball"]["recall"], d["ci8"]["recall_with_ball"] if t else None)
        put(f"ball_f1@8px[con_pelota,{v}]", e8 and e8["with_ball"]["f1"])
        put(f"ball_fp_per_1000[sin_pelota,{v}]", e8 and e8["no_ball"]["fp_per_1000"], d["ci8"]["fp_per_1000"] if t else None)
        put(f"ball_specificity[sin_pelota,{v}]", e8 and e8["no_ball"]["specificity"])
        if v == "f1opt":  # alias de la fila principal
            put("ball_precision@8px[con_pelota]", e8 and e8["with_ball"]["precision"])
            put("ball_recall@8px[con_pelota]", e8 and e8["with_ball"]["recall"], d["ci8"]["recall_with_ball"] if t else None)
            put("ball_f1@8px[con_pelota]", e8 and e8["with_ball"]["f1"])
            put("ball_fp_per_1000[sin_pelota]", e8 and e8["no_ball"]["fp_per_1000"], d["ci8"]["fp_per_1000"] if t else None)
            put("ball_specificity[sin_pelota]", e8 and e8["no_ball"]["specificity"])
        if scored.get("ruled"):
            put(f"ball_precision@4px[{v}]", t and t["4"]["all"]["precision"])
            put(f"ball_recall@4px[{v}]", t and t["4"]["all"]["recall"])
            f = d.get("full")
            for tol in ("8", "4"):
                for k in ("f1", "precision", "recall"):
                    put(f"ball_{k}@{tol}px[clip_completo,{v}]", f and f[tol]["all"][k])
            put(f"ball_fp_per_1000[sin_pelota,clip_completo,{v}]", f and f["8"]["no_ball"]["fp_per_1000"])
    return m


# --- estado del resultado -----------------------------------------------------------------------------------------
def trained_on_entries(manifest_set_version: str, train_clips: list[dict[str, Any]]) -> list[str]:
    """`("<set>@v1:train", id de clip, unidad, sha256 del vídeo)` de los clips con los que se entrenó."""
    out = [f"{manifest_set_version}:train"]
    for c in train_clips:
        out += [c["id"], c["unit"], c["video_sha256"]]
    return out


def result_checks(
    man: dict[str, Any], spec_path, root, dataset: str, git: dict[str, Any], missing: list[str], *,
    gt_path, gt_rel: str, split: str = "test", trained_on: list[str] | None = None,
    weights_bad: list[str] | None = None, weights_incomplete: list[str] | None = None,
) -> dict[str, list[str]]:
    """Motivos de estado como `bench score` (ADR-019): manifiesto (con pHash), GT entre las etiquetas del split (con la
    ruta **relativa**), fuga declarada por `trained_on`, git, pesos frente a su ficha y entorno."""
    checks = manm.status_checks(man, spec_path, root, dataset)
    if not manm.gt_in_manifest(man, split, gt_path):
        checks["invalid_manifest"].append(
            f"el GT {gt_rel} no es unas etiquetas de un clip del split {split!r} del manifiesto")
    checks["invalid_leak"].extend(manm.trained_on_leaks(trained_on or [], man, split))
    for k, v in resm.git_checks(git).items():
        checks.setdefault(k, []).extend(v)
    checks.setdefault("invalid_environment", []).extend(weights_bad or [])
    inc = checks.setdefault("incomplete", [])
    inc.extend(weights_incomplete or [])
    inc.extend(f"falta {m} (campo de entorno obligatorio)" for m in missing)
    return checks


def model_name(model: str, selection: str, seed: int | None) -> str:
    """`model.name` de una fila (y con él el nombre del fichero). Con semilla 0 (o sin declarar) es el de siempre; con otra
    lleva `-s<semilla>` para no pisar el fichero de la semilla 0."""
    return f"{model}-s{seed}-{selection}" if seed else f"{model}-{selection}"


def require_gt_check(check: dict[str, Any], *, video_sha256: str, gt_sha256: str) -> None:
    """`cache`, `train`, `predict` y `score` exigen un `gt_check` aprobado para el mismo vídeo y la misma GT."""
    if not check.get("passed"):
        raise ValueError("gt_check no aprobado: " + "; ".join(check.get("failures", []) or ["sin veredicto"]))
    if check.get("video_sha256") != video_sha256 or check.get("gt_sha256") != gt_sha256:
        raise ValueError("el gt_check es de otro vídeo u otra GT (SHA-256 distinto)")


def build_row(
    *, conjunto: str, fold: str, selection: str, model: dict[str, Any], scored: dict[str, Any],
    dataset: str, manifest: dict[str, Any], checks: dict[str, list[str]], env: dict[str, Any],
    host: dict[str, Any], git: dict[str, Any], facts: dict[str, Any],
) -> dict[str, Any]:
    """Fila `B-03-<conjunto>-<pliegue>` de un modelo con una selección. `facts` lleva lo medido en otros pasos
    (entrenamiento, latencia, VRAM, recuentos de la GT, SHA-256 de candidatos, vídeo y gt_check, ficha...)."""
    extra = {
        "checks": {"baseline_eligible": False, "deterministic": True},
        "manifest": manifest,
        "env": env,
        "selection": {"mode": selection, "max_gap": ball_select.MAX_GAP, "gate_px": ball_select.GATE_PX},
        "thresholds": {v: scored["variants"][v]["threshold"] for v in VARIANTS},
        "grid_size": scored["grid_size"],
        "gt_noise_floor": facts.get("gt_noise_floor") or b03.GT_NOISE_FLOOR_FALLBACK,
        "gt_bias_note": b03.GT_BIAS_NOTE,
        "validation_note": b03.VALIDATION_NOTE,
        "tolerances_px": list(TOLS),
        "counts": {f"{v}@{k}": scored["variants"][v]["test"][k] for v in VARIANTS if scored["variants"][v]["test"]
                   for k in scored["variants"][v]["test"]},
        **facts,
    }
    if scored.get("ruled"):
        extra["counts_full_clip"] = {f"{v}@{k}": scored["variants"][v]["full"][k] for v in VARIANTS
                                     if scored["variants"][v].get("full") for k in scored["variants"][v]["full"]}
    return resm.build_result(
        suite=f"{SUITE_PREFIX}-{conjunto}-{fold}", dataset=dataset, split="test", model=model, host=host,
        metrics=metrics_of(scored), git=git, checks=checks, extra=extra,
        notes=f"B-03 {conjunto} {fold} {model['name']} selección {selection}: {b03.VALIDATION_NOTE}",
    )
