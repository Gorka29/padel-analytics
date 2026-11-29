#!/usr/bin/env python3
"""Registro de consumo del harness (`.harness/ledger.csv`) y suma de turnos en una ventana (T-170).

Una fila por paso de `dev_loop.sh`: fecha, paso, veredicto y las cifras del log del paso
(sumadas de todos sus eventos `result`: `num_turns`, `duration_ms` y los cuatro contadores de `usage`). Un campo ausente, nulo o no entero queda como
celda vacía: nunca se inventa un 0. Sólo stdlib.

Uso:
  ledger.py append --file F --step N --verdict V [--log L]
  ledger.py turns  --file F [--days 7] [--now ISO]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
NUMERIC = ("num_turns", "duration_ms", *USAGE_KEYS)
HEADER = ["timestamp", "step", "verdict", *NUMERIC]


def _as_int(value) -> int | None:
    """Entero estricto (bool y float no cuentan); cualquier otra cosa es un hueco."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_result(log_path) -> dict:
    """Cifras SUMADAS de todos los eventos `result` del log; claves de `NUMERIC` con `int` o `None`.

    Una sesión `claude -p` emite un `result` por tramo cuando quedan subagentes en segundo plano: contar sólo el
    último infravalora el consumo. Un campo queda `None` (celda vacía) si ningún evento lo trae como entero.
    """
    out = dict.fromkeys(NUMERIC)
    try:
        lines = Path(log_path).read_text(errors="ignore").splitlines()
    except OSError:
        return out

    def add(key, value):
        v = _as_int(value)
        if v is not None:
            out[key] = (out[key] or 0) + v

    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not (isinstance(ev, dict) and ev.get("type") == "result"):
            continue
        add("num_turns", ev.get("num_turns"))
        add("duration_ms", ev.get("duration_ms"))
        usage = ev.get("usage")
        if isinstance(usage, dict):
            for k in USAGE_KEYS:
                add(k, usage.get(k))
    return out


def append_row(path, step, verdict, log_path=None, now: datetime | None = None) -> None:
    """Añade una fila; crea el fichero con cabecera o rota uno con otra cabecera (nunca borra)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="") as fh:
            first = next(csv.reader(fh), [])
        if first != HEADER:
            path.rename(path.with_name(f"ledger-{int(time.time())}.csv"))
    new = not path.exists() or path.stat().st_size == 0
    vals = parse_result(log_path) if log_path else dict.fromkeys(NUMERIC)
    stamp = (now or datetime.now().astimezone()).isoformat(timespec="seconds")
    row = [stamp, step, verdict, *("" if vals[k] is None else vals[k] for k in NUMERIC)]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if new:
        w.writerow(HEADER)
    w.writerow(row)
    with path.open("a", newline="") as fh:
        fh.write(buf.getvalue())


def turns_since(path, cutoff: datetime) -> tuple[int, int]:
    """(suma de `num_turns` de filas con `timestamp > cutoff`, filas ignoradas por ilegibles)."""
    path = Path(path)
    if not path.exists():
        return 0, 0
    total = ignored = 0
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                ts = datetime.fromisoformat((row.get("timestamp") or "").strip())
                if ts.tzinfo is None:
                    ts = ts.astimezone()
                turns = int((row.get("num_turns") or "").strip())
            except (ValueError, TypeError):
                ignored += 1
                continue
            if ts > cutoff:
                total += turns
    return total, ignored


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("append")
    a.add_argument("--file", required=True)
    a.add_argument("--step", required=True)
    a.add_argument("--verdict", required=True)
    a.add_argument("--log", default=None)
    t = sub.add_parser("turns")
    t.add_argument("--file", required=True)
    t.add_argument("--days", type=float, default=7)
    t.add_argument("--now", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "append":
        append_row(args.file, args.step, args.verdict, args.log)
        return 0
    now = datetime.fromisoformat(args.now) if args.now else datetime.now().astimezone()
    if now.tzinfo is None:
        now = now.astimezone()
    total, ignored = turns_since(args.file, now - timedelta(days=args.days))
    if ignored:
        print(f"aviso: {ignored} filas ignoradas", file=sys.stderr)
    print(total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
