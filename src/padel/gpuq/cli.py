"""CLI `gpuq`: submit, status, logs, cancel, resume, worker, top."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from . import activity
from .autostop import AutoStop
from .config import BudgetNotConfigured, QueueConfig, sync_env_to_file
from .monitor import top
from .queue import Queue, latest_finished
from .retention import RetentionError, check_own_dir, guards, register, sweep_config
from .runpod import RunPodClient
from .spec import JobError, read_json
from .worker import Worker


def _root(arg: str | None) -> Path:
    return Path(arg or os.environ.get("GPUQ_ROOT") or Path.home() / "padel" / "queue")


def _budget_line(q: Queue) -> str:
    b = q.budget()
    if not b.configured:
        return f"presupuesto sin configurar (missing={b.missing} invalid={b.invalid})"
    line = f"presupuesto hoy: {b.spent_day_eur:.4f} / {b.daily_budget_eur:g} EUR"
    if b.weekly_budget_eur is not None:
        line += f" | semana: {b.spent_week_eur:.4f} / {b.weekly_budget_eur:g} EUR"
    if b.spent_total_eur is not None and b.total_budget_eur is not None:
        line += f" | total: {b.spent_total_eur:.4f} / {b.total_budget_eur:g} EUR"
    return line


def _autostop_file(q: Queue) -> dict:
    """`autostop.json` como objeto; ausente, ilegible, no objeto o hostil (muy anidado) = `{}`."""
    try:
        data = read_json(q.root / "autostop.json")
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _autostop_disabled(q: Queue) -> str | None:
    reason = _autostop_file(q).get("disabled")
    return reason if isinstance(reason, str) else None


def _clean(v: object, limit: int = 200) -> str:
    """Texto de la API a una línea: lo no imprimible pasa a espacio y se recorta (T-225)."""
    return "".join(c if c.isprintable() else " " for c in str(v))[:limit]


def _autostop_stop_line(q: Queue) -> str | None:
    d = _autostop_file(q)
    at = d.get("stop_requested_at")
    if not isinstance(at, str) or not at:
        return None
    reason, idle = d.get("reason"), d.get("idle_minutes")
    idle_ok = False
    if isinstance(idle, (int, float)) and not isinstance(idle, bool):
        try:
            idle_ok = math.isfinite(float(idle))
        except OverflowError:  # entero enorme
            idle_ok = False
    parts = [_clean(reason)] if isinstance(reason, str) and reason else []
    if idle_ok:
        parts.append(f"{idle:g} min sin actividad")
    tail = f" ({'; '.join(parts)})" if parts else ""
    err, done = d.get("last_error"), d.get("stopped_at")
    if isinstance(err, str) and err:
        why = f" ({_clean(reason)})" if isinstance(reason, str) and reason else ""
        return f"AVISO: parada solicitada {_clean(at)}{why}, con error: {_clean(err)}"
    if isinstance(done, str) and done:
        why = f" ({_clean(reason)})" if isinstance(reason, str) and reason else ""
        return f"parada confirmada: {_clean(done)}, solicitada {_clean(at)}{why}"
    return f"parada solicitada: {_clean(at)}{tail}"


def _autostop(q: Queue, once: bool, key_stdin: bool = False) -> None:
    import logging
    logging.basicConfig(level=logging.INFO, format="[gpuq autostop] %(message)s")
    if q.config.idle_stop_warning:
        print(f"[gpuq] AVISO: {q.config.idle_stop_warning}", file=sys.stderr)
    if q.config.activity_ttl_warning:
        print(f"[gpuq] AVISO: {q.config.activity_ttl_warning}", file=sys.stderr)
    pod = os.environ.get("RUNPOD_POD_ID", "")
    # T-218: con `--api-key-stdin` la clave llega por la primera línea de stdin y no se mira el entorno
    # (el script de arranque no la deja en ningún `environ`); vacía o EOF = falta.
    key = sys.stdin.readline().strip() if key_stdin else os.environ.get("RUNPOD_API_KEY", "")
    client = None
    why = None
    if not pod:
        why = "falta RUNPOD_POD_ID"
    elif not key:
        why = "falta RUNPOD_API_KEY"
    else:
        try:
            client = RunPodClient(key, pod)
        except ValueError as e:
            why = str(e)
    a = AutoStop(q, client, disabled_reason=why)
    if once:
        print(a.tick())
    else:
        a.run()


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", help="directorio de la cola (o $GPUQ_ROOT)")
    p = argparse.ArgumentParser(prog="gpuq", description="Cola de trabajos de GPU (ADR-016)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("submit", parents=[common]).add_argument("job")
    sub.add_parser("status", parents=[common]).add_argument("--json", action="store_true")
    s = sub.add_parser("logs", parents=[common])
    s.add_argument("id")
    s.add_argument("-n", type=int, default=200)
    s = sub.add_parser("cancel", parents=[common])
    s.add_argument("id")
    s.add_argument("--wait", action="store_true")
    sub.add_parser("resume", parents=[common]).add_argument("id")
    sub.add_parser("worker", parents=[common]).add_argument("--drain", action="store_true")
    sub.add_parser("top", parents=[common])
    s = sub.add_parser("autostop", parents=[common])
    s.add_argument("--once", action="store_true")
    s.add_argument("--api-key-stdin", action="store_true", help="lee RUNPOD_API_KEY de la primera línea de stdin")
    sub.add_parser("fscheck", parents=[common])  # flock/rename del sistema de ficheros de la cola (T-226)
    sub.add_parser("config-sync", parents=[common])  # entorno del pod -> config.json (T-214)
    s = sub.add_parser("activity", parents=[common])  # marcador de subida en curso (T-217)
    s.add_argument("action", choices=("start", "end"))
    s.add_argument("id")
    s = sub.add_parser("retention", parents=[common])
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--register", metavar="UPLOAD_ID")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "remote":  # transporte SSH/rsync al pod (T-214)
        from . import remote
        return remote.main(argv[1:])
    args = _parser().parse_args(argv)
    root = _root(args.root)
    if args.cmd == "fscheck":  # sin construir la cola (crearía directorios) ni tocar trabajos ni ledger
        from . import fscheck
        return fscheck.run(root)
    if args.cmd == "activity":  # sin construir la cola: no escribe ni borra nada si el id es inválido
        if not activity.valid_id(args.id):
            print(f"gpuq: ERROR id de actividad inválido: {args.id!r}", file=sys.stderr)
            return 1
        try:
            if args.action == "start":
                activity.start(root, args.id, time.time())
            else:
                activity.end(root, args.id)
        except OSError as e:
            print(f"gpuq: ERROR {e}", file=sys.stderr)
            return 1
        return 0
    q = Queue(QueueConfig.load(root))
    try:
        if args.cmd == "submit":
            spec = json.loads(sys.stdin.read()) if args.job == "-" else read_json(Path(args.job))
            print(q.submit(spec))
        elif args.cmd == "status":
            rows = q.status()
            if args.json:
                print(json.dumps({"jobs": [asdict(r) for r in rows],
                                  "budget": asdict(q.budget())}, indent=2))  # fmt: skip
            else:
                for r in rows:
                    print(f"{r.state:<9} {r.id}  prio={r.priority}  reason={r.reason}  "
                          f"min={r.gpu_minutes}  eur={r.eur}")  # fmt: skip
                print(_budget_line(q))
                w = q.budget().fs_warning
                if w:
                    print(f"AVISO: {w}")
                stop = _autostop_stop_line(q)
                if stop:
                    print(stop)
                off = _autostop_disabled(q)
                if off:
                    print(f"AVISO: parada por inactividad desactivada: {off}")
        elif args.cmd == "logs":
            print("\n".join(q.logs(args.id, args.n)))
        elif args.cmd == "cancel":
            state = q.cancel(args.id)
            if args.wait and state == "cancelling":
                while (q.find(args.id) or ("running", None))[0] == "running":
                    time.sleep(0.1)
                state = q.find(args.id)[0]  # type: ignore[index]
            print(state)
        elif args.cmd == "resume":
            print(q.resume(args.id))
        elif args.cmd == "worker":
            w = Worker(q)
            fs = q.budget().fs_warning
            if fs:
                print(f"[gpuq] AVISO: {fs}", file=sys.stderr)
            w.run(drain=args.drain)
            if args.drain:
                blocked = [s for s in q.status() if s.state == "pending" and s.reason]
                if blocked:
                    print(f"presupuesto agotado o trabajos bloqueados: {len(blocked)} pendientes")
        elif args.cmd == "top":
            running = [s for s in q.status() if s.state == "running"]
            target = running[0] if running else latest_finished(q)
            stats = top(q.dir(target.state) / target.id / "gpu.csv") if target else None
            if stats is None:
                print("sin datos de GPU")
            else:
                print(f"{target.id} ({target.state})")  # type: ignore[union-attr]
                for k, v in stats.items():
                    print(f"{k:<10} media={v['mean']:.1f} max={v['max']:.1f}")
        elif args.cmd == "config-sync":
            written = sync_env_to_file(q.root)
            print("config.json: " + (", ".join(written) if written else "sin cambios"))
        elif args.cmd == "autostop":
            _autostop(q, args.once, args.api_key_stdin)
        elif args.cmd == "retention":
            cfg = q.config
            if args.register:
                if cfg.own_data_dir is None:
                    raise RetentionError("own_data_dir sin configurar (GPUQ_OWN_DATA_DIR)")
                check_own_dir(cfg.own_data_dir, **guards(cfg))
                print(register(cfg.own_data_dir, args.register, time.time()))
            else:
                errs: list[str] = []
                for name in sweep_config(cfg, time.time(), args.dry_run, errs):
                    print(("borraría " if args.dry_run else "borrado ") + name)
                for e in errs:
                    print(f"gpuq: ERROR retención: {e}", file=sys.stderr)
                if errs:
                    return 1
    except RetentionError as e:
        print(f"gpuq: ERROR {e}", file=sys.stderr)
        return 2
    except BudgetNotConfigured as e:
        print(f"gpuq: ERROR {e}", file=sys.stderr)
        return 2
    except (JobError, ValueError, OSError) as e:
        print(f"gpuq: ERROR {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
