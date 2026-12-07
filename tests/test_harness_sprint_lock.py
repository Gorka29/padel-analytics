"""Carrera de `sprint_lock` (T-231): latido, liberación y toma bajo exclusión, de forma determinista.

Sin `sleep`, hilos ni subprocesos: el «rival» (otra ejecución) se inyecta como gancho en `sprint_lock.read`,
justo entre la lectura y la escritura/borrado. Si el rival consigue el `flock` de `<lock>.flock` no hay exclusión
y escribe su bloqueo en la ventana; si no, queda pendiente y actúa cuando la operación ya ha terminado.
"""

from __future__ import annotations

import fcntl
import os
import sys

import pytest
from harness_fakes import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "harness"))
import harnesslib as hl
import sprint_lock

FOREIGN = b'{"pid": 1, "token":  "otro", "heartbeat": 9e9, "started": 9e9}'


class Rival:
    """Otra ejecución que quiere escribir `FOREIGN` en el bloqueo."""

    def __init__(self, lock):
        self.lock = lock
        self.state = "idle"

    def _write(self, fd):
        tmp = self.lock.with_name("rival.tmp")
        tmp.write_bytes(FOREIGN)
        os.replace(tmp, self.lock)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    def try_now(self):
        fd = os.open(self.lock.with_name(self.lock.name + ".flock"), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            self.state = "blocked"
            return
        self._write(fd)
        self.state = "wrote_in_window"

    def run_pending(self):
        assert self.state == "blocked"
        fd = os.open(self.lock.with_name(self.lock.name + ".flock"), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # ya no hay nadie dentro: no bloquea
        self._write(fd)
        self.state = "wrote_after"


def _hook(monkeypatch, rival):
    real = sprint_lock.read
    calls = []

    def hooked(path):
        cur = real(path)
        if not calls:
            calls.append(1)
            rival.try_now()
        return cur

    monkeypatch.setattr(sprint_lock, "read", hooked)


def _code(fn, *a, **kw):
    with pytest.raises(hl.Refusal) as e:
        fn(*a, **kw)
    return e.value.code


def test_sc1_heartbeat_with_rival_in_window(tmp_path, monkeypatch):
    lock = tmp_path / ".harness" / "sprint.lock"
    token = sprint_lock.acquire(lock, 90, now=1000.0)["token"]
    rival = Rival(lock)
    _hook(monkeypatch, rival)
    sprint_lock.heartbeat(lock, token)
    assert rival.state == "blocked"
    rival.run_pending()
    assert lock.read_bytes() == FOREIGN
    ino = lock.stat().st_ino
    assert _code(sprint_lock.heartbeat, lock, token) == "not-owner"
    assert lock.read_bytes() == FOREIGN
    assert lock.stat().st_ino == ino


def test_sc2_release_with_rival_in_window(tmp_path, monkeypatch):
    lock = tmp_path / ".harness" / "sprint.lock"
    token = sprint_lock.acquire(lock, 90, now=1000.0)["token"]
    rival = Rival(lock)
    _hook(monkeypatch, rival)
    sprint_lock.release(lock, token)
    assert rival.state == "blocked"
    rival.run_pending()
    assert lock.exists()
    assert lock.read_bytes() == FOREIGN
    assert _code(sprint_lock.release, lock, token) == "not-owner"
    assert lock.read_bytes() == FOREIGN


def test_sc3_foreign_lock_untouched(tmp_path):
    lock = tmp_path / ".harness" / "sprint.lock"
    lock.parent.mkdir()
    lock.write_bytes(FOREIGN)
    before = lock.stat()
    assert _code(sprint_lock.heartbeat, lock, "mio") == "not-owner"
    assert _code(sprint_lock.release, lock, "mio") == "not-owner"
    after = lock.stat()
    assert lock.read_bytes() == FOREIGN
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_sc4_acquire_with_rival_in_window(tmp_path, monkeypatch):
    lock = tmp_path / ".harness" / "sprint.lock"
    sprint_lock.acquire(lock, 90, now=1000.0)
    rival = Rival(lock)
    _hook(monkeypatch, rival)
    res = sprint_lock.acquire(lock, 90, now=1000.0 + 200 * 60)  # el propio, caducado
    assert rival.state == "blocked"
    assert res["acquired"] is True
    rival.run_pending()
    assert lock.read_bytes() == FOREIGN


def test_sc5_cycle_without_rival(tmp_path):
    lock = tmp_path / ".harness" / "sprint.lock"
    token = sprint_lock.acquire(lock, 90, now=1000.0)["token"]
    sprint_lock.heartbeat(lock, token, now=1234.5)
    assert sprint_lock.read(lock)["heartbeat"] == 1234.5
    sprint_lock.release(lock, token)
    assert not lock.exists()
    assert lock.with_name("sprint.lock.flock").exists()
    assert not lock.with_suffix(".tmp").exists()
