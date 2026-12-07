#!/usr/bin/env python3
"""Bloqueo de ejecución del sprint con latido (una ejecución a la vez; las cortadas se recuperan).

  sprint_lock.py acquire                    -> JSON {acquired, token, tookOver}; sale 3 si otra está viva
  sprint_lock.py heartbeat --token T        -> renueva; `FAIL not-owner` si otra lo ha tomado
  sprint_lock.py release --token T          -> libera; `FAIL not-owner` si no es tuyo

El fichero es `.harness/sprint.lock` y sólo se toca con este script y bajo `flock` de `sprint.lock.flock`
(que no se borra nunca); sólo cambia por temporal + `os.replace`. Excepción: el repartidor borra el de los carriles. Un bloqueo cuyo latido tiene
`sprint.lockStaleMinutes` o más es el resto de una ejecución cortada: `acquire` lo toma y lo dice.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import secrets
import time
from pathlib import Path

import harnesslib as hl

LOCK = hl.ROOT / ".harness" / "sprint.lock"


def read(path: Path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise hl.Refusal("lock-unreadable", f"{path} no se puede leer: bórralo a mano si no hay ejecuciones") from None


@contextlib.contextmanager
def exclusive(path: Path):
    """Exclusión sobre `<path>.flock` (nunca se borra: borrarlo reabriría la carrera). `flock` es por descripción
    de fichero abierto, así que también excluye dos `open()` del mismo proceso."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_name(path.name + ".flock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def write_atomic(path: Path, text: str) -> None:
    """Temporal + `os.replace`; sólo se llama con la exclusión tomada (basta un nombre de temporal)."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def acquire(path: Path, stale_minutes: int, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    with exclusive(path):
        cur = read(path)
        took_over = False
        if cur is not None:
            if now - cur.get("heartbeat", 0) < stale_minutes * 60:
                return {"acquired": False, "heldSinceMinutes": round((now - cur.get("started", now)) / 60, 1)}
            took_over = True
        token = secrets.token_hex(8)
        write_atomic(path, json.dumps({"token": token, "started": now, "heartbeat": now, "pid": os.getpid()}))
        return {"acquired": True, "token": token, "tookOver": took_over}


def heartbeat(path: Path, token: str, now: float | None = None) -> dict:
    with exclusive(path):
        cur = read(path)
        if cur is None:
            raise hl.Refusal("not-held", "no hay bloqueo")
        if cur.get("token") != token:
            raise hl.Refusal("not-owner", "otra ejecución tomó el bloqueo")
        cur["heartbeat"] = time.time() if now is None else now
        write_atomic(path, json.dumps(cur))
        return {"ok": True}


def release(path: Path, token: str) -> dict:
    with exclusive(path):
        cur = read(path)
        if cur is None:
            raise hl.Refusal("not-held", "no hay bloqueo")
        if cur.get("token") != token:
            raise hl.Refusal("not-owner", "el bloqueo no es tuyo")
        path.unlink()
        return {"released": True}


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["acquire", "heartbeat", "release"])
    ap.add_argument("--token")
    a = ap.parse_args()
    cfg = hl.load_config()
    if a.cmd == "acquire":
        res = acquire(LOCK, cfg["sprint"]["lockStaleMinutes"])
        hl.print_json(res)
        return 0 if res["acquired"] else 3
    if not a.token:
        raise hl.Refusal("usage", "falta --token")
    hl.print_json(heartbeat(LOCK, a.token) if a.cmd == "heartbeat" else release(LOCK, a.token))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
