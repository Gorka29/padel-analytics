"""Fichero de resultado `padel-bench-result/v1` (protocolo §5) y reglas anti-fabricación (§6).

- Sin manifiesto verificado (T-131) el estado nunca es `valid`: queda `incomplete` y lo dice `notes`.
- Sin commit de git → `incomplete`; árbol con cambios sin commit → `invalid_environment` (ADR-017/019:
  mismos estados y textos en `bench run` y `bench score`).
  Los cambios en `benchmarks/results/` no cuentan como «sucio» (es donde se escriben los resultados).
- Las métricas no calculables (p. ej. AP sin predicciones) se guardan como `null`, nunca como 0.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

RESULT_SCHEMA = "padel-bench-result/v1"
STATUSES = {"valid", "invalid_manifest", "invalid_leak", "invalid_environment", "incomplete"}
CHECK_ORDER = ("invalid_leak", "invalid_manifest", "invalid_environment", "incomplete")
REASON_DIRTY = "árbol de git con cambios sin commit"
REASON_NO_GIT = "falta git.sha (campo de entorno obligatorio)"
REASON_NO_MANIFEST = "manifiesto no verificado (T-131)"
_REQUIRED = {"schema", "suite", "dataset", "split", "model", "host", "git", "metrics", "status",
             "notes"}


def split_reason(split: str) -> str:
    return f"split {split!r}: un resultado válido sólo se mide sobre test"


def git_checks(git: dict[str, Any]) -> dict[str, list[str]]:
    """Motivos de estado que da git, iguales para `bench run` y `bench score` (ADR-017/019)."""
    checks: dict[str, list[str]] = {}
    if git.get("dirty"):
        checks["invalid_environment"] = [REASON_DIRTY]
    if not git.get("sha"):
        checks["incomplete"] = [REASON_NO_GIT]
    return checks


def git_info(repo: str | Path | None = None) -> dict[str, Any]:
    """Commit actual y si hay cambios sin commit. Sin git → sha None (resultado incompleto)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                # pathspecs relativos a la RAÍZ: desde un subdirectorio no debe verse sólo ese trozo
                ["git", "status", "--porcelain", "--", ":/", ":(top,exclude)benchmarks/results"],
                cwd=repo, capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
        return {"sha": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"sha": None, "dirty": None}


def _clean(x: Any) -> Any:
    """NaN/Inf → None (JSON estricto) y escalares numpy → Python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def metric(value: float, ci95: tuple[float, float] | None = None) -> dict[str, Any]:
    return {"value": value, "ci95": list(ci95) if ci95 is not None else None}


def decide_status(checks: dict[str, list[str]]) -> tuple[str, list[str]]:
    """Estado por prioridad (ADR-017) y todos los motivos, en el orden de la prioridad.

    `invalid_*` = se ha COMPROBADO que el resultado no es reproducible o está contaminado;
    `incomplete` = falta algo para poder certificarlo.
    """
    unknown = set(checks) - set(CHECK_ORDER)
    if unknown:
        raise ValueError(f"checks desconocidos: {sorted(unknown)}")
    status = next((k for k in CHECK_ORDER if checks.get(k)), "valid")
    return status, [r for k in CHECK_ORDER for r in checks.get(k, [])]


def build_result(
    *,
    suite: str,
    dataset: str,
    split: str,
    model: dict[str, Any],
    host: dict[str, Any],
    metrics: dict[str, Any],
    git: dict[str, Any] | None = None,
    manifest_verified: bool = False,
    notes: str = "",
    checks: dict[str, list[str]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`checks` (T-137, `bench run`): las listas de motivos por estado; sin él, sólo los motivos de
    git y de manifiesto no verificado, por `decide_status`; con `checks`, `manifest_verified` se
    ignora. `extra`: campos aditivos del resultado."""
    git = git if git is not None else git_info()
    if checks is None:
        checks = git_checks(git)
        if not manifest_verified:
            checks.setdefault("incomplete", []).insert(0, REASON_NO_MANIFEST)
    status, reasons = decide_status(checks)
    for k, v in metrics.items():  # un IC por percentiles puede no contener un estadístico sesgado
        ci = v.get("ci95") if isinstance(v, dict) else None
        val = v.get("value") if isinstance(v, dict) else None
        if ci is not None and isinstance(val, float) and math.isfinite(val) and not (
            ci[0] - 1e-12 <= val <= ci[1] + 1e-12
        ):
            notes = "; ".join(filter(None, [notes, f"aviso: {k} fuera de su IC95"]))
    full_notes = "; ".join([n for n in [notes, *reasons] if n])
    res = {
        "schema": RESULT_SCHEMA,
        "suite": suite,
        "dataset": dataset,
        "split": split,
        "model": model,
        "host": host,
        "git": git,
        "metrics": metrics,
        "status": status,
        "notes": full_notes,
    }
    if extra:
        res.update(extra)
    res = _clean(res)
    validate_result(res)
    return res


def validate_result(res: dict[str, Any]) -> None:
    missing = _REQUIRED - set(res)
    if missing:
        raise ValueError(f"faltan campos en el resultado: {sorted(missing)}")
    if res["schema"] != RESULT_SCHEMA:
        raise ValueError(f"schema desconocido: {res['schema']}")
    if res["status"] not in STATUSES:
        raise ValueError(f"status inválido: {res['status']}")
    if res["status"] == "valid" and not res["git"].get("sha"):
        raise ValueError("un resultado `valid` necesita el commit de git")
    if res["status"] == "valid" and res["git"].get("dirty") is not False:
        raise ValueError("un resultado `valid` exige `git.dirty` falso")
    if res["status"] == "valid" and "manifest" in res:
        man = res["manifest"]
        if not isinstance(man, dict) or not man.get("sha256"):
            raise ValueError("un resultado `valid` con `manifest` exige `manifest.sha256`")
    if not isinstance(res["model"], dict) or "name" not in res["model"]:
        raise ValueError("`model.name` es obligatorio")
    if not isinstance(res["host"], dict) or "name" not in res["host"]:
        raise ValueError("`host.name` es obligatorio")
    chk = res.get("checks")
    if isinstance(chk, dict) and chk.get("baseline_eligible"):
        if res["model"].get("kind") == "reference":
            raise ValueError("un adaptador `kind = reference` no puede ser `baseline_eligible`")
        if res["status"] != "valid":
            raise ValueError("`baseline_eligible` exige `status` valid")
    for k, v in res["metrics"].items():
        if isinstance(v, dict) and "value" in v:
            ci = v.get("ci95")
            if ci is not None and (len(ci) != 2 or ci[0] > ci[1]):
                raise ValueError(f"IC95 incoherente en {k}: {v}")
    json.dumps(res, allow_nan=False)  # JSON estricto


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "-", s).strip("-") or "x"


def result_path(out_dir: str | Path, res: dict[str, Any], day: date | None = None) -> Path:
    day = day or date.today()
    name = (f"{day.isoformat()}_{_slug(res['suite'])}_{_slug(res['model']['name'])}_"
            f"{_slug(res['host']['name'])}.json")
    return Path(out_dir) / name


def write_result(out_dir: str | Path, res: dict[str, Any], day: date | None = None) -> Path:
    """Escribe el resultado; nunca sobrescribe uno existente (añade sufijo -2, -3…)."""
    validate_result(res)
    path = result_path(out_dir, res, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    base, n = path, 2
    while True:
        try:
            with open(path, "x", encoding="utf-8") as fh:  # "x": falla si ya existe (sin carreras)
                fh.write(text)
            return path
        except FileExistsError:
            path = base.with_name(f"{base.stem}-{n}{base.suffix}")
            n += 1
