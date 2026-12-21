"""`Queue`: envío, cancelación, reanudación y consulta. El estado vive en directorios."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import QueueConfig, fs_warning
from .ledger import Ledger, LedgerError, Spent, summarize
from .spec import JobError, iso, new_id, read_json, validate_spec, write_json

STATES = ("pending", "running", "done", "failed", "cancelled")
FINAL = ("done", "failed", "cancelled")


@dataclass(frozen=True)
class JobStatus:
    id: str
    state: str
    priority: int
    reason: str | None
    gpu_minutes: float | None
    eur: float | None


@dataclass(frozen=True)
class BudgetStatus:
    configured: bool
    missing: list[str]
    invalid: dict[str, str]
    spent_day_eur: float | None
    spent_week_eur: float | None
    daily_budget_eur: float | None
    weekly_budget_eur: float | None
    eur_per_gpu_hour: float | None
    spent_total_eur: float | None
    total_budget_eur: float | None
    fs_warning: str | None = None
    warnings: list[str] = field(default_factory=list)


def tail_lines(path: Path, n: int = 200) -> list[str]:
    """Últimas `n` líneas leyendo desde el final por bloques (sin cargar ficheros enormes)."""
    if not path.exists() or n <= 0:
        return []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        buf = b""
        while pos > 0 and buf.count(b"\n") <= n:
            step = min(65536, pos)
            pos -= step
            f.seek(pos)
            buf = f.read(step) + buf
    lines = buf.decode("utf-8", errors="replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines[-n:]


class Queue:
    def __init__(self, config: QueueConfig, now: Callable[[], float] = time.time):
        self.config = config
        self.now = now
        self.root = Path(config.root)
        for s in STATES:
            (self.root / s).mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.root / "ledger.csv")

    # -- utilidades -------------------------------------------------------
    def dir(self, state: str) -> Path:
        return self.root / state

    def find(self, job_id: str) -> tuple[str, Path] | None:
        if not job_id or "/" in job_id or job_id.startswith("."):
            return None
        for s in STATES:
            p = self.root / s / job_id
            if p.is_dir():
                return s, p
        return None

    def read_job(self, job_id: str) -> dict[str, Any]:
        found = self.find(job_id)
        if not found:
            raise JobError(f"{job_id}: trabajo inexistente")
        return read_json(found[1] / "job.json")

    def pending_sorted(self) -> list[tuple[str, dict[str, Any]]]:
        """Pendientes: mayor prioridad primero; empate → `submitted_ns` menor."""
        out = []
        for p in (self.root / "pending").iterdir():
            if p.name.startswith(".") or not (p / "job.json").exists():
                continue
            try:
                out.append((p.name, read_json(p / "job.json")))
            except (OSError, ValueError):
                continue
        def key(kv):
            pr, ns = kv[1].get("priority", 0), kv[1].get("submitted_ns", 0)
            return (-(pr if type(pr) is int else 0), ns if type(ns) is int else 0)

        out.sort(key=key)
        return out

    # -- API --------------------------------------------------------------
    def submit(self, spec: dict[str, Any]) -> str:
        job = validate_spec(spec)
        t = self.now()
        job_id = new_id(t)
        job.update(id=job_id, submitted_at=iso(t), submitted_ns=time.time_ns())
        pend = self.root / "pending"
        tmp = pend / f".tmp-{job_id}"
        tmp.mkdir()
        write_json(tmp / "job.json", job)
        os.rename(tmp, pend / job_id)
        return job_id

    def cancel(self, job_id: str) -> str:
        """Cancela. Devuelve el estado resultante (`cancelled`, `cancelling` o el final)."""
        found = self.find(job_id)
        if not found:
            raise JobError(f"{job_id}: trabajo inexistente")
        state, path = found
        if state == "pending":
            dest = self.root / "cancelled" / job_id
            try:
                os.rename(path, dest)
            except FileNotFoundError:
                return self.cancel(job_id)  # lo reclamó otro entre medias → reintenta
            t = iso(self.now())
            write_json(dest / "result.json", {
                "id": job_id, "status": "cancelled", "reason": "cancelled", "exit_code": None,
                "signal": None, "started_at": None, "ended_at": t, "gpu_minutes": 0,
                "eur_per_gpu_hour": None, "eur": 0, "attempt": 0, "retry_job": None,
                "log_tail": [], "suggestion": None, "gpu_monitor": "unavailable",
            })  # fmt: skip
            return "cancelled"
        if state == "running":
            try:
                (path / "cancel").touch()
            except FileNotFoundError:  # terminó entre medias
                again = self.find(job_id)
                return again[0] if again else "unknown"
            return "cancelling"
        raise JobError(f"{job_id}: ya terminado ({state})")

    def resume_origin(self, job_id: str) -> tuple[str, bool]:
        """Primer trabajo de la cadena resume_from/retry_of con `ckpt/` no vacío. (id, hay_ckpt)."""
        seen: set[str] = set()
        cur: str | None = job_id
        while cur and cur not in seen:
            seen.add(cur)
            ck = self.config.runs / cur / "ckpt"
            if ck.is_dir() and any(ck.iterdir()):
                return cur, True
            found = self.find(cur)
            if not found:
                break
            job = read_json(found[1] / "job.json")
            cur = job.get("resume_from") or job.get("retry_of")
        return job_id, False

    def resume(self, job_id: str) -> str:
        found = self.find(job_id)
        if not found:
            raise JobError(f"{job_id}: trabajo inexistente")
        state, path = found
        if state not in ("cancelled", "failed"):
            raise JobError(f"{job_id}: sólo se reanuda cancelled/failed (está en {state})")
        job = read_json(path / "job.json")
        spec = {k: v for k, v in job.items() if k not in ("id", "retry_of", "submitted_at",
                                                          "submitted_ns", "resume_from")}  # fmt: skip
        origin, has_ckpt = self.resume_origin(job_id)
        spec["resume_from"] = origin
        if not has_ckpt:
            import sys
            print(f"[gpuq] AVISO: {job_id} no tiene checkpoints; empezará de cero", file=sys.stderr)
        return self.submit(spec)

    def status(self) -> list[JobStatus]:
        out = []
        for s in STATES:
            for p in sorted((self.root / s).iterdir()):
                if p.name.startswith(".") or not (p / "job.json").exists():
                    continue
                try:
                    job = read_json(p / "job.json")
                except (OSError, ValueError):
                    continue
                reason = gm = eur = None
                if s == "pending" and (p / "blocked.json").exists():
                    reason = read_json(p / "blocked.json").get("reason")
                elif s in FINAL and (p / "result.json").exists():
                    res = read_json(p / "result.json")
                    reason, gm, eur = res.get("reason"), res.get("gpu_minutes"), res.get("eur")
                out.append(JobStatus(p.name, s, job.get("priority", 0), reason, gm, eur))
        out.sort(key=lambda j: (STATES.index(j.state), j.id))
        return out

    def unledgered_spend(self) -> list[str]:
        """Ids de `done/`, `failed/` y `cancelled/` que pudieron gastar (T-285): sin `result.json` legible
        o con `gpu_minutes` > 0 o no válido. Falla cerrado: lo dudoso cuenta como posible gasto.

        `gpu_minutes == 0` no gasta (cancelado en pendiente, `invalid_spec`, `spawn_error`).
        """
        out: list[str] = []
        for state in FINAL:
            base = self.root / state
            try:
                entries = sorted(base.iterdir())
            except OSError:
                continue
            for d in entries:
                if d.name.startswith(".") or not d.is_dir():
                    continue
                try:
                    res = read_json(d / "result.json")
                except (OSError, ValueError, RecursionError):
                    out.append(d.name)
                    continue
                gm = res.get("gpu_minutes") if isinstance(res, dict) else None
                try:
                    ok = (isinstance(res, dict) and isinstance(gm, int | float)
                          and not isinstance(gm, bool) and math.isfinite(gm) and gm >= 0)
                    spent = not ok or gm > 0
                except OverflowError:  # entero enorme: no cabe en float; falla cerrado
                    spent = True
                if spent:
                    out.append(d.name)
        return out

    def spent(self) -> Spent:
        """Gasto del día, la semana y total. Un ledger vacío con trabajos que pudieron gastar es un ledger
        perdido: `LedgerError` (el gasto no puede valer 0 porque se haya perdido el registro)."""
        rows = self.ledger.rows()
        if not rows:
            lost = self.unledgered_spend()
            if lost:
                shown = ", ".join(lost[:5]) + (", ..." if len(lost) > 5 else "")
                raise LedgerError(
                    f"ledger.csv ausente o vacío, pero hay {len(lost)} trabajo(s) terminado(s) que pudieron "
                    f"gastar ({shown}): restaura queue/ledger.csv (ADR-016)")
        return summarize(rows, self.now())

    def budget(self) -> BudgetStatus:
        cfg = self.config
        missing, invalid = cfg.budget_problems()
        sd = sw = st = None
        try:
            sp = self.spent()
            sd, sw, st = sp.day, sp.week, sp.total
        except LedgerError as e:
            invalid["ledger"] = str(e)
        return BudgetStatus(
            configured=not missing and not invalid, missing=missing, invalid=invalid,
            spent_day_eur=sd, spent_week_eur=sw, daily_budget_eur=cfg.daily_budget_eur,
            weekly_budget_eur=cfg.weekly_budget_eur, eur_per_gpu_hour=cfg.eur_per_gpu_hour,
            spent_total_eur=st, total_budget_eur=cfg.total_budget_eur,
            fs_warning=fs_warning(self.root),
        )  # fmt: skip

    def logs(self, job_id: str, n: int = 200) -> list[str]:
        found = self.find(job_id)
        if not found:
            raise JobError(f"{job_id}: trabajo inexistente")
        return tail_lines(found[1] / "log.txt", n)


def latest_finished(queue: Queue) -> JobStatus | None:
    """Terminado más reciente por (`ended_at`, mtime de `result.json`, id)."""
    best: tuple[tuple[float, int, str], JobStatus] | None = None
    for js in queue.status():
        if js.state not in FINAL:
            continue
        rj = queue.root / js.state / js.id / "result.json"
        try:
            res = read_json(rj)
            mtime = rj.stat().st_mtime_ns
        except (OSError, ValueError):
            continue
        ended = float("-inf")
        try:
            ended = datetime.strptime(res["ended_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=UTC).timestamp()
        except (KeyError, TypeError, ValueError):
            pass
        key = (ended, mtime, js.id)
        if best is None or key > best[0]:
            best = (key, js)
    return best[1] if best else None
