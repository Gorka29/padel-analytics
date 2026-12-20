"""`Worker`: un trabajo de GPU a la vez (flock), presupuesto en € que falla cerrado, grupos de
procesos, huérfanos, clasificación de errores y reintento. Sólo stdlib, POSIX.

Limitación: un trabajo que hace `setsid` por su cuenta escapa del grupo y no se mata.
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .config import BudgetNotConfigured
from .ledger import LedgerError, cost_eur, fits, make_row, reserved_minutes
from .monitor import start_monitor, stop_pid
from .procid import check_identity, proc_identity, spawn_gated
from .queue import Queue, tail_lines
from .spec import JobError, iso, read_json, validate_spec, write_json

OOM_MARKERS = ("CUDA out of memory", "torch.cuda.OutOfMemoryError")
SECRET_ENV = ("GPUQ_EUR_PER_GPU_HOUR", "GPUQ_DAILY_BUDGET_EUR", "GPUQ_WEEKLY_BUDGET_EUR",
              "GPUQ_TOTAL_BUDGET_EUR", "RUNPOD_API_KEY", "TS_AUTHKEY")  # el código de un trabajo (un commit) no los hereda
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
WORKTREE_SCRIPT = str(Path(__file__).with_name("_worktree.py"))
ORPHAN_MAX_AGE_S = 7 * 86400


def valid_pid(x: Any) -> bool:
    """PID/PGID utilizable: entero de verdad (no bool) y > 1 (0 y 1 son el grupo propio / init)."""
    return type(x) is int and x > 1


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


KILL_WAIT_S = 2.0  # espera tras SIGKILL a que el grupo quede vacío


def _signal_group(pgid: int, sig: int) -> bool:
    """Envía `sig` al grupo. `False` sólo si el grupo no existe (`ESRCH`).

    `EPERM` no prueba nada (en Darwin `killpg` sobre un grupo de zombis lo da; también un miembro de otro
    uid): se ignora y `group_alive` decide si el grupo sigue vivo. Otro `OSError` sube (falla cerrado).
    """
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def stop_group(pgid: int, proc: subprocess.Popen | None, grace_s: float) -> bool:
    """TERM al grupo, hasta `grace_s` de gracia, luego KILL; espera a que quede vacío.

    `EPERM` al señalar no aborta: se sigue esperando (el sondeo cosecha al líder zombi y `group_alive` ve el
    grupo vacío) y se escala a KILL tras la gracia. Devuelve `True` sólo si vio el grupo vacío; `False` si
    sigue vivo tras KILL y `KILL_WAIT_S` (no se da por parado).
    """
    if not _signal_group(pgid, signal.SIGTERM):
        return True
    for limit, kill in ((grace_s, True), (KILL_WAIT_S, False)):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            if proc is not None:
                proc.poll()
            if not group_alive(pgid):
                return True
            time.sleep(0.01)
        if kill and not _signal_group(pgid, signal.SIGKILL):
            return True
    return not group_alive(pgid)


def log_has_oom(log: Path) -> bool:
    if not log.exists():
        return False
    with open(log, "rb") as f:
        for raw in f:
            line = raw.decode("utf-8", errors="replace")
            if any(m in line for m in OOM_MARKERS):
                return True
    return False


class Worker:
    def __init__(self, queue: Queue):
        self.queue = queue
        self.cfg = queue.config
        self.interrupted = False

    # -- lock --------------------------------------------------------------
    def _acquire(self) -> int | None:
        fd = os.open(self.queue.root / "gpu.lock", os.O_RDWR | os.O_CREAT, 0o644)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if self.interrupted:
                    os.close(fd)
                    return None
                time.sleep(self.cfg.poll_s)

    # -- API ---------------------------------------------------------------
    def run_once(self) -> str | None:
        """Reclama y ejecuta como mucho un trabajo. Devuelve su id, o None si no hay ejecutable.
        Lanza `BudgetNotConfigured` si falta o es inválido el presupuesto."""
        fd = self._acquire()
        if fd is None:
            return None
        try:
            self._recover_orphans()
            return self._claim_and_run()
        finally:
            os.close(fd)  # suelta el flock

    def run(self, drain: bool = False) -> None:
        in_main = threading.current_thread() is threading.main_thread()
        old: dict[int, Any] = {}
        if in_main:
            def handler(signum, frame):
                self.interrupted = True
            for s in (signal.SIGTERM, signal.SIGINT):
                old[s] = signal.signal(s, handler)
        try:
            while not self.interrupted:
                if self.run_once() is None:
                    if drain:
                        return
                    time.sleep(self.cfg.poll_s)
        finally:
            for s, h in old.items():
                signal.signal(s, h)

    # -- huérfanos ---------------------------------------------------------
    def _recover_orphans(self) -> None:
        q = self.queue
        for d in sorted((q.root / "running").iterdir()):
            if d.name.startswith(".") or not d.is_dir():
                continue
            proc: dict[str, Any] = {}
            killed_at: float | None = None
            orphan_check = "dead"
            pj = d / "proc.json"
            if pj.exists():
                try:
                    proc = read_json(pj)
                except (OSError, ValueError):
                    proc = {}
                fresh = time.time() - pj.stat().st_mtime < ORPHAN_MAX_AGE_S
                pgid = proc.get("pgid")
                if pgid == os.getpgrp():
                    pgid = None  # nunca señalar el grupo del propio worker
                if fresh and valid_pid(pgid) and group_alive(pgid):
                    orphan_check = check_identity(pgid, proc.get("identity"))
                    if orphan_check == "match":
                        if not stop_group(pgid, None, self.cfg.grace_s):
                            print(f"[gpuq] AVISO: {d.name}: el grupo {pgid} sigue vivo tras SIGKILL; "
                                  "no se da por parado", file=sys.stderr)  # fmt: skip
                        killed_at = time.time()  # estaba vivo: se cobra hasta que se mata
                    else:
                        print(f"[gpuq] AVISO: {d.name}: pgid {pgid} no verificado "
                              f"({orphan_check}); no se señala", file=sys.stderr)  # fmt: skip
                mon = proc.get("monitor_pid")
                if (fresh and valid_pid(mon) and mon != os.getpid()
                        and check_identity(mon, proc.get("monitor_identity")) == "match"):  # fmt: skip
                    stop_pid(mon)
            started, rate = proc.get("started_at"), proc.get("eur_per_gpu_hour")
            minutes = 0.0
            ended = started
            source = "heartbeat"
            if isinstance(started, int | float) and killed_at is not None:
                ended, source = killed_at, "orphan_kill"
                minutes = round(max(0.0, (ended - started) / self.cfg.minute_s), 6)
            elif isinstance(started, int | float):
                # grupo ya muerto: lo último que se sabe de vida (heartbeat o salida del trabajo)
                marks = [p.stat().st_mtime for p in (d / "heartbeat", d / "log.txt",
                                                     self.cfg.runs / d.name / "log.txt")
                         if p.exists()]  # fmt: skip
                ended = max(marks) if marks else pj.stat().st_mtime if pj.exists() else started
                minutes = round(max(0.0, (ended - started) / self.cfg.minute_s), 6)
            eur = cost_eur(minutes, rate) if isinstance(rate, int | float) else 0.0
            try:
                ojob = read_json(d / "job.json")
            except (OSError, ValueError):
                ojob = {}
            cancelled = (d / "cancel").exists()
            status, why = ("cancelled", "cancelled") if cancelled else ("failed", "interrupted")
            res = self._result(d, status, why, None, None, started, ended, minutes, rate, eur,
                               ojob, 1, None, "unavailable", orphan_check=orphan_check)  # fmt: skip
            write_json(d / "result.json", res)
            if isinstance(started, int | float) and isinstance(rate, int | float):
                q.ledger.append(make_row(d.name, started, ended, minutes, rate, status,
                                         source, eur))  # fmt: skip
            os.rename(d, q.root / status / d.name)

    # -- presupuesto y reclamación ----------------------------------------
    def _block_all(self, missing: list[str], invalid: dict[str, str]) -> None:
        for jid, _ in self.queue.pending_sorted():
            p = self.queue.root / "pending" / jid
            try:
                write_json(p / "blocked.json", {"reason": "budget_not_configured",
                                                "missing": missing, "invalid": invalid})  # fmt: skip
            except OSError:  # cancelado/reclamado entre medias
                continue

    def _claim_and_run(self) -> str | None:
        q, cfg = self.queue, self.cfg
        missing, invalid = cfg.budget_problems()
        spent = None
        if not missing and not invalid:
            try:
                spent = q.ledger.spent(q.now())
            except LedgerError as e:
                invalid["ledger"] = str(e)
        if missing or invalid or spent is None:
            self._block_all(missing, invalid)
            raise BudgetNotConfigured(missing, invalid)
        rate = cfg.eur_per_gpu_hour
        assert rate is not None
        for jid, job in q.pending_sorted():
            src = q.root / "pending" / jid
            try:
                job = validate_spec({k: v for k, v in job.items()
                                     if k not in ("id", "submitted_at", "submitted_ns")}) | {
                    "id": jid}  # fmt: skip
            except JobError as e:
                self._reject(jid, src, str(e))
                continue
            if cfg.repo is not None and "commit" in job and not SHA_RE.match(job["commit"]):
                self._reject(jid, src, "commit: con repo configurado debe ser un SHA de 40 hex")
                continue
            reserved = reserved_minutes(job["max_gpu_minutes"], cfg)
            max_eur = reserved / 60 * rate
            blocked = fits(max_eur, spent, cfg)
            if blocked is not None:
                blocked = blocked | {"reserved_gpu_minutes": reserved, "grace_s": cfg.grace_s}
                try:
                    write_json(src / "blocked.json", blocked)
                except FileNotFoundError:
                    pass
                continue
            dst = q.root / "running" / jid
            try:
                os.rename(src, dst)
            except FileNotFoundError:
                continue
            (dst / "blocked.json").unlink(missing_ok=True)
            self._execute(jid, job, rate)
            return jid
        return None

    def _reject(self, jid: str, src, why: str) -> None:
        """Spec ilegible o inválida al reclamar: va a failed/ con `invalid_spec`, sin gasto."""
        dst = self.queue.root / "failed" / jid
        try:
            os.rename(src, dst)
        except OSError:
            return
        res = self._result(dst, "failed", "invalid_spec", None, None, None, None, 0.0, None, 0.0,
                           {}, 1, None, "unavailable", why)  # fmt: skip
        write_json(dst / "result.json", res)

    # -- ejecución ---------------------------------------------------------
    def _result(self, d, status, reason, exit_code, sig, started, ended, minutes, rate, eur,
                job, attempt, retry_job, monitor, suggestion=None,
                orphan_check=None) -> dict[str, Any]:  # fmt: skip
        return {
            "id": d.name, "status": status, "reason": reason, "exit_code": exit_code,
            "signal": sig,
            "started_at": iso(started) if isinstance(started, int | float) else None,
            "ended_at": iso(ended) if isinstance(ended, int | float) else None,
            "gpu_minutes": minutes, "eur_per_gpu_hour": rate, "eur": eur,
            "max_gpu_minutes": job.get("max_gpu_minutes"), "attempt": attempt,
            "retry_job": retry_job, "log_tail": tail_lines(d / "log.txt", 200),
            "suggestion": suggestion, "gpu_monitor": monitor, "orphan_check": orphan_check,
        }  # fmt: skip

    def _execute(self, jid: str, job: dict[str, Any], rate: float) -> None:
        q, cfg = self.queue, self.cfg
        d = q.root / "running" / jid
        run_dir = cfg.runs / jid
        ckpt, out = run_dir / "ckpt", run_dir / "out"
        ckpt.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        (d / "heartbeat").touch()
        attempt = 2 if job.get("retry_of") else 1

        env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
        env.update(job.get("env", {}))
        env.update(GPUQ_JOB_ID=jid, GPUQ_JOB_DIR=str(d), GPUQ_CKPT_DIR=str(ckpt),
                   GPUQ_OUTPUT_DIR=str(out), GPUQ_COMMIT=job.get("commit", ""))  # fmt: skip
        if job.get("resume_from"):
            env["GPUQ_RESUME_FROM"] = str(cfg.runs / job["resume_from"] / "ckpt")

        log = open(d / "log.txt", "ab")  # noqa: SIM115
        if shutil.which(cfg.nvidia_smi, path=env.get("PATH")) is None:
            msg = "[gpuq] AVISO: nvidia-smi no disponible, sin monitorización de GPU"
            print(msg, file=sys.stderr)
            log.write((msg + "\n").encode())
            log.flush()
        t_wall = q.now()
        t0 = time.monotonic()
        gate = None
        monitor = None
        err: str | None = None
        try:
            command = list(job["command"])
            if cfg.repo is not None and job.get("commit") and cfg.worktrees is not None:
                command = [sys.executable, "-I", "-S", WORKTREE_SCRIPT, str(cfg.repo),
                           str(cfg.worktrees), job["commit"], "--", *command]
            gate = spawn_gated(command, cwd=run_dir, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, env=env)  # fmt: skip
            popen = gate.popen
            monitor = start_monitor(cfg.nvidia_smi, env, d / "gpu.csv")
            ident = proc_identity(popen.pid)
            if ident is None:
                err = "no se pudo leer la identidad del proceso"
            else:
                mon_ident = proc_identity(monitor.pid) if monitor is not None else None
                if monitor is not None and mon_ident is None:
                    monitor.abort()
                    monitor = None
                write_json(d / "proc.json", {
                    "pid": popen.pid, "pgid": popen.pid, "identity": ident,
                    "monitor_pid": monitor.pid if monitor is not None else None,
                    "monitor_identity": mon_ident if monitor is not None else None,
                    "started_at": t_wall, "eur_per_gpu_hour": rate,
                })  # fmt: skip
                err = gate.release()
        except OSError as e:
            err = str(e)
        finally:
            if gate is None or err is not None or not gate.released:
                if monitor is not None:
                    monitor.abort()
                    monitor.popen.wait()
                if gate is not None:
                    gate.abort()
                    gate.popen.wait()
        if err is not None:
            log.write(f"[gpuq] no se pudo lanzar {job['command'][0]!r}: {err}\n".encode())
            log.close()
            res = self._result(d, "failed", "spawn_error", None, None, t_wall, t_wall, 0.0,
                               rate, 0.0, job, attempt, None, "unavailable")  # fmt: skip
            write_json(d / "result.json", res)
            os.rename(d, q.root / "failed" / jid)
            return
        assert gate is not None
        popen = gate.popen
        if monitor is not None:
            merr = monitor.release()
            if merr is not None:
                print(f"[gpuq] AVISO: monitor de GPU no arrancó: {merr}", file=sys.stderr)
                monitor.popen.wait()
                monitor = None
        pgid = popen.pid

        reason = None
        try:
            while popen.poll() is None:
                os.utime(d / "heartbeat")
                if self.interrupted:
                    reason = "interrupted"
                elif (d / "cancel").exists():
                    reason = "cancelled"
                elif (time.monotonic() - t0) / cfg.minute_s > job["max_gpu_minutes"]:
                    reason = "budget"
                if reason:
                    break
                time.sleep(cfg.poll_s)
            if (reason or group_alive(pgid)) and not stop_group(pgid, popen, cfg.grace_s):
                msg = f"[gpuq] AVISO: el grupo {pgid} sigue vivo tras SIGKILL; no se da por parado"
                print(msg, file=sys.stderr)
                log.write((msg + "\n").encode())
                log.flush()
            if popen.returncode is None:
                popen.wait()
        finally:
            t_end = time.monotonic()
            if monitor is not None:
                stop_pid(monitor.pid, 2.0, monitor.popen)
            log.close()

        minutes = round((t_end - t0) / cfg.minute_s, 6)
        eur = cost_eur(minutes, rate)
        rc = popen.returncode
        sig = signal.Signals(-rc).name if rc < 0 else None
        exit_code = rc if rc >= 0 else None
        suggestion = None
        if reason == "cancelled":
            status = final = "cancelled"
        elif reason in ("budget", "interrupted"):
            status, final = "failed", reason
        elif rc == 0:
            status, final = "done", "ok"
        elif log_has_oom(d / "log.txt"):
            status, final = "failed", "oom"
            suggestion = "reduce el batch (o la resolución) y vuelve a encolar"
        else:
            status, final = "failed", "exit_code"
        retry_job = None
        if final == "exit_code" and job.get("retries", 0) == 1:
            retry = {k: job[k] for k in ("command", "priority", "max_gpu_minutes", "commit",
                                         "dataset", "env", "resume_from") if k in job}  # fmt: skip
            retry.update(retries=0, retry_of=jid)
            retry_job = q.submit(retry)
        res = self._result(d, status, final, exit_code, sig, t_wall, t_wall + (t_end - t0),
                           minutes, rate, eur, job, attempt, retry_job,
                           "ok" if monitor is not None else "unavailable", suggestion)  # fmt: skip
        write_json(d / "result.json", res)
        q.ledger.append(make_row(jid, t_wall, t_wall + (t_end - t0), minutes, rate, status,
                                 "monotonic", eur))  # fmt: skip
        os.rename(d, q.root / status / jid)
