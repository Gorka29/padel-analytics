"""Tandas de B-03 en `pc3080` (T-140): varios pasos de varios modelos en un único trabajo del runner, en serie.

Sólo biblioteca estándar (no importa torch). Cada paso es un subproceso `python -m padel.cli bench b03 <paso> …` lanzado y
esperado antes del siguiente: la VRAM se libera entre pasos y nunca hay dos procesos en la GPU. Ver «Ejecución en
tandas» de `docs/designs/T-140.md`.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

EXIT_OK, EXIT_FAILED, EXIT_BAD_PLAN, EXIT_PARTIAL = 0, 1, 2, 10
ALLOWED_STEPS = ("check-data", "check-gt", "cache", "probe", "train", "predict", "score", "diagnose")
RESUMABLE = ("cache", "train")
PARTIAL_OK = ("cache", "train", "predict")  # un código 10 de estos es «pendiente»; `predict` lo da si la pasada no cabe (T-286)
MIN_MINUTES = {"check-data": 15, "check-gt": 10, "cache": 10, "probe": 8, "train": 10, "predict": 10, "score": 2,
               "diagnose": 45}
SUMMARY_MARGIN_MIN = 2  # minutos que se reservan para escribir el resumen
WATCHDOG_EXTRA_MIN = 5  # un paso no reanudable que pasa de `restante + 5` min se mata
TAIL_LINES, TAIL_CHARS = 20, 200
_ID = re.compile(r"[a-z0-9-]{1,32}")
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")

RunStep = Callable[[list[str], Path, float], tuple[int, bool]]  # (args de b03, log, timeout en s) → (código, ¿timeout?)


class PlanError(ValueError):
    """Plan inválido: código 2, no se lanza ningún paso."""


# --- plan ----------------------------------------------------------------------------------------------------------
def _check_step(step: Any, where: str) -> list[str]:
    if not isinstance(step, list) or not step or not all(isinstance(t, str) for t in step):
        raise PlanError(f"{where}: un paso es una lista de textos no vacía")
    if step[0] == "batch":
        raise PlanError(f"{where}: `batch` no puede anidarse")
    if step[0] not in ALLOWED_STEPS:
        raise PlanError(f"{where}: subcomando desconocido {step[0]!r} (permitidos: {', '.join(ALLOWED_STEPS)})")
    for t in step[1:]:
        if t == "--resume" or t.startswith("--max-minutes"):
            raise PlanError(f"{where}: {t.split('=')[0]} lo pone la tanda, no el plan")
        for ph in _PLACEHOLDER.findall(t):
            if ph not in ("{data}", "{out}"):
                raise PlanError(f"{where}: comodín no permitido {ph} (sólo {{data}} y {{out}})")
    return list(step)


def load_plan(path: str | Path) -> dict[str, Any]:
    """Lee y valida un plan (ruta relativa al repo sin `..`). Falla cerrado con `PlanError`."""
    rel = str(path)
    p = PurePosixPath(rel.replace("\\", "/"))
    if p.is_absolute() or rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel) or ".." in p.parts:
        raise PlanError(f"ruta de plan no válida (relativa y sin ..): {rel}")
    try:
        raw = Path(path).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise PlanError(f"no se puede leer el plan {rel}: {e}") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("plan"), str) or not _ID.fullmatch(doc["plan"]):
        raise PlanError("plan: falta `plan` (nombre [a-z0-9-]{1,32})")
    shared = [_check_step(s, f"shared[{k}]") for k, s in enumerate(doc.get("shared", []))]
    jobs, seen = [], set()
    if not isinstance(doc.get("jobs"), list) or not doc["jobs"]:
        raise PlanError("plan: `jobs` debe ser una lista no vacía")
    for j in doc["jobs"]:
        jid = j.get("id") if isinstance(j, dict) else None
        if not isinstance(jid, str) or not _ID.fullmatch(jid):
            raise PlanError(f"plan: `id` de trabajo inválido {jid!r} ([a-z0-9-]{{1,32}})")
        if jid in seen or jid == "shared":
            raise PlanError(f"plan: `id` repetido o reservado: {jid!r}")
        seen.add(jid)
        steps = [_check_step(s, f"{jid}[{k}]") for k, s in enumerate(j.get("steps", []))]
        if not steps:
            raise PlanError(f"plan: el trabajo {jid!r} no tiene pasos")
        jobs.append({"id": jid, "steps": steps})
    return {"plan": doc["plan"], "shared": shared, "jobs": jobs, "sha256": hashlib.sha256(raw).hexdigest()}


# --- ejecución ----------------------------------------------------------------------------------------------------
def default_run_step(args: list[str], log: Path, timeout_s: float) -> tuple[int, bool]:
    """Subproceso del mismo intérprete; toda su salida va al log (nunca a la salida de la tanda)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "padel.cli", "bench", "b03", *args]
    with open(log, "wb") as fh:
        try:
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s, check=False).returncode, False
        except subprocess.TimeoutExpired:
            return -9, True


def _files_sha(folder: Path) -> dict[str, str]:
    out = {}
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    while chunk := fh.read(1 << 22):
                        h.update(chunk)
                out[p.relative_to(folder).as_posix()] = h.hexdigest()
    return out


def _redact(text: str, data: Path, out: Path, home: Path) -> str:
    for real, ph in ((out, "{out}"), (data, "{data}"), (home, "<home>")):
        for form in {str(real), real.as_posix(), str(real).replace("\\", "\\\\")}:
            if form:
                text = text.replace(form, ph)
    return text


def _tail(log: Path, data: Path, out: Path, home: Path) -> list[str]:
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[-TAIL_LINES:]
    except OSError:
        return []
    return [_redact(ln, data, out, home)[:TAIL_CHARS] for ln in lines]


def _marker_path(data: Path, plan: str, jid: str, k: int, step: str) -> Path:
    return data / "b03" / "batch_state" / plan / jid / f"{k}-{step}.json"


def _read_marker(marker: Path) -> dict[str, Any] | None:
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return saved if isinstance(saved, dict) else None


def step_states(plan: dict[str, Any], data: str | Path) -> list[dict[str, Any]]:
    """Estado de cada paso del plan según sus marcadores (función pura sobre ellos): `saltado` (marcador con esa clave: nunca
    cuenta como hecho), `already_done` (hecho con el mismo argv) o `pending`. `plan`: el que devuelve `load_plan`."""
    data = Path(data)
    jobs = [{"id": "shared", "steps": plan["shared"]}] if plan["shared"] else []
    jobs += plan["jobs"]
    out = []
    for job in jobs:
        for k, step in enumerate(job["steps"]):
            saved = _read_marker(_marker_path(data, plan["plan"], job["id"], k, step[0]))
            if saved and "saltado" in saved:
                status = "saltado"
            elif saved and saved.get("status") == "done" and saved.get("argv") == step:
                status = "already_done"
            else:
                status = "pending"
            out.append({"id": job["id"], "k": k, "step": step[0], "status": status})
    return out


def _arg(argv: list[str], flag: str, default: str | None = None) -> str | None:
    for i, t in enumerate(argv[:-1]):
        if t == flag:
            return argv[i + 1]
    return default


def reset_job(plan_path: str | Path, job_id: str, data: str | Path, out: str | Path, reason: str,
              echo: Callable[[str], None] = print) -> int:
    """`b03 reset-job` (T-286): aparta a `descartado-<n>/` lo que el trabajo entrenó (`ckpt`, `best`, `mid`, `weights` y su
    ficha; `probe.json` se queda) y borra **sólo** los marcadores del trabajo con la clave `saltado`. Nunca borra un fichero
    del modelo. Un trabajo sin paso `train` o un plan inválido → código 2 sin tocar nada."""
    try:
        plan = load_plan(plan_path)
    except PlanError as e:
        echo(f"b03 reset-job: plan inválido: {e}")
        return EXIT_BAD_PLAN
    job = next((j for j in plan["jobs"] if j["id"] == job_id), None)
    train = None if job is None else next((s for s in job["steps"] if s[0] == "train"), None)
    if train is None:
        echo(f"b03 reset-job: el trabajo {job_id!r} no existe en el plan o no tiene paso `train`")
        return EXIT_BAD_PLAN
    from padel.detection import ball_train as bt  # sin torch al importarse
    from padel.detection.ball_models import get_spec

    data, out = Path(data), Path(out)
    mdir = bt.model_dir(data, _arg(train, "--fold") or "", get_spec(_arg(train, "--model") or ""),
                        int(_arg(train, "--seed", "0") or 0))
    names = (bt.CKPT, bt.BEST, bt.MID, bt.WEIGHTS, bt.WEIGHTS + ".card.json", *bt.COPIES)
    moved_to = None
    if any((mdir / n).is_file() for n in names):
        state = bt.read_state(mdir / bt.CKPT) or {}
        moved_to = bt._discard(mdir, state, reason)
    removed = []
    folder = data / "b03" / "batch_state" / plan["plan"] / job_id
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        saved = _read_marker(p)
        if saved and "saltado" in saved:
            p.unlink()
            removed.append(p.name)
    doc = {"plan": plan["plan"], "job": job_id, "reason": reason,
           "discarded_to": None if moved_to is None else moved_to.name,
           "moved": json.loads((moved_to / "descartado.json").read_text(encoding="utf-8"))["moved"] if moved_to else [],
           "removed_markers": removed,
           "step_states": [r for r in step_states(plan, data) if r["id"] == job_id]}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"reset_{job_id}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                              encoding="utf-8")
    echo(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    return EXIT_OK


def run_batch(
    plan_path: str | Path, data: str | Path, out: str | Path, max_minutes: float = 90.0, *,
    run_step: RunStep = default_run_step, clock: Callable[[], float] = time.monotonic,
    now: Callable[[], datetime] = datetime.now, home: Path | None = None, commit: str | None = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Ejecuta el plan en serie y devuelve el código de salida (0, 1, 2 o 10). Escribe `{out}/batch_summary.json`."""
    try:
        plan = load_plan(plan_path)
    except PlanError as e:
        echo(f"b03 batch: plan inválido: {e}")
        return EXIT_BAD_PLAN
    data, out = Path(data), Path(out)
    home = home or Path.home()
    commit = commit if commit is not None else _git_head()
    stamp = now().strftime("%Y%m%dT%H%M%S")
    started = now().isoformat(timespec="seconds")
    t0 = clock()
    jobs = [{"id": "shared", "steps": plan["shared"]}] if plan["shared"] else []
    jobs += plan["jobs"]
    total = sum(len(j["steps"]) for j in jobs)
    rows: list[dict[str, Any]] = []
    n = 0
    stop = False  # tiempo agotado o tramo parcial: todo lo que sigue queda `pending`
    shared_failed = False
    for job in jobs:
        jid = job["id"]
        job_out = out / jid
        dead = shared_failed and jid != "shared"  # `skipped_dep` dentro del trabajo
        for k, step in enumerate(job["steps"]):
            n += 1
            name = step[0]
            row: dict[str, Any] = {"id": jid, "k": k, "step": name, "argv": step}
            rows.append(row)
            if stop:
                row["status"] = "pending"
                continue
            if dead:
                row["status"] = "skipped_dep"
                echo(f"b03 batch [{n}/{total}] {jid} {name}: skipped_dep")
                continue
            marker = _marker_path(data, plan["plan"], jid, k, name)
            saved = _read_marker(marker)
            if saved and "saltado" in saved:  # marcado a mano como saltado: nunca `already_done` ni se ejecuta (T-286)
                row.update(status="saltado", saltado=saved["saltado"])
                echo(f"b03 batch [{n}/{total}] {jid} {name}: saltado")
                continue
            if saved and saved.get("status") == "done" and saved.get("argv") == step:
                row.update(status="already_done", code=0, minutes=0.0, files=saved.get("files", {}),
                           commit=saved.get("commit"))
                echo(f"b03 batch [{n}/{total}] {jid} {name}: already_done")
                continue
            remaining = max_minutes - (clock() - t0) / 60.0 - SUMMARY_MARGIN_MIN
            if remaining < MIN_MINUTES[name]:
                row["status"] = "pending"
                stop = True
                continue
            args = [name, *[t.replace("{data}", str(data)).replace("{out}", str(job_out)) for t in step[1:]]]
            args += ["--max-minutes", str(int(remaining))]
            if name in RESUMABLE:
                args.append("--resume")
            log = data / "b03" / "logs" / plan["plan"] / stamp / jid / f"{k}-{name}.log"
            before = _files_sha(job_out)
            t_step = clock()
            code, timed_out = run_step(args, log, (remaining + WATCHDOG_EXTRA_MIN) * 60.0)
            minutes = (clock() - t_step) / 60.0
            after = _files_sha(job_out)
            files = {p: s for p, s in after.items() if before.get(p) != s}
            row.update(code=code, minutes=round(minutes, 2), files=files)
            if timed_out:
                row["status"] = "timeout"
            elif code == EXIT_OK:
                row["status"] = "done"
            elif code == EXIT_PARTIAL and name in PARTIAL_OK:
                row["status"] = "partial"
                stop = True
            else:
                row["status"] = "failed"
            if row["status"] in ("failed", "timeout"):
                row["tail"] = _tail(log, data, out, home)
                dead = True
                if jid == "shared":
                    shared_failed = True
            if row["status"] == "done":
                row["commit"] = commit
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps({"argv": step, "code": code, "status": "done", "commit": commit,
                                              "minutes": row["minutes"], "files": files}, sort_keys=True), encoding="utf-8")
            echo(f"b03 batch [{n}/{total}] {jid} {name}: {row['status']} ({round(minutes)} min)")
    statuses = {r["status"] for r in rows}
    if statuses & {"failed", "timeout", "skipped_dep"}:
        code_out = EXIT_FAILED
    elif statuses & {"partial", "pending"}:
        code_out = EXIT_PARTIAL
    else:
        code_out = EXIT_OK
    summary = {
        "plan": plan["plan"], "plan_sha256": plan["sha256"], "commit": commit, "started": started,
        "finished": now().isoformat(timespec="seconds"), "max_minutes": max_minutes,
        "minutes_used": round((clock() - t0) / 60.0, 2), "exit_code": code_out, "steps": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                            encoding="utf-8")
    echo(f"b03 batch: {plan['plan']} código {code_out} ({len(rows)} pasos, {round(summary['minutes_used'])} min)")
    return code_out


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
