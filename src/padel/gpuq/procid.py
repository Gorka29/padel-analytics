"""Identidad de proceso y lanzamiento con compuerta (T-206, ADR-016). Sólo stdlib.

La identidad de un proceso es su hora de arranque (más el `boot_id` en Linux). `cmdline` se guarda
y se informa pero no decide: un `exec` propio (scripts envoltorio, el lanzador) la cambia sin
cambiar el proceso.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

LAUNCHER = str(Path(__file__).with_name("_launch.py"))
BOOT_ID = "/proc/sys/kernel/random/boot_id"


def default_backend() -> str:
    return "proc" if os.path.exists("/proc/self/stat") else "ps"


def _read(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return None


def _proc_identity(pid: int) -> dict[str, Any] | None:
    stat = _read(f"/proc/{pid}/stat")
    if not stat:
        return None
    rest = stat[stat.rfind(")") + 1:].split()  # tras el último ')': el nombre puede llevar de todo
    if len(rest) < 20:  # campo 22 (starttime) = rest[19]
        return None
    boot = _read(BOOT_ID)
    cmd = _read(f"/proc/{pid}/cmdline") or ""
    return {"backend": "proc", "start": rest[19],
            "boot_id": boot.strip() if boot else None,
            "cmdline": cmd.replace("\0", " ").strip()}  # fmt: skip


def _ps(field: str, pid: int) -> str | None:
    exe = shutil.which("ps", path="/bin:/usr/bin")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "-o", f"{field}=", "-p", str(pid)], capture_output=True,
                           text=True, timeout=5, check=False, stdin=subprocess.DEVNULL,
                           env={"LC_ALL": "C", "TZ": "UTC"})  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def _ps_identity(pid: int) -> dict[str, Any] | None:
    start = _ps("lstart", pid)
    if start is None:
        return None
    return {"backend": "ps", "start": " ".join(start.split()), "boot_id": None,
            "cmdline": _ps("command", pid) or ""}  # fmt: skip


def proc_identity(pid: int, backend: str | None = None) -> dict[str, Any] | None:
    """`{backend, start, boot_id, cmdline}` del proceso, o None si no existe o no es legible."""
    if type(pid) is not int or pid <= 0:
        return None
    backend = backend or default_backend()
    if backend == "proc":
        return _proc_identity(pid)
    if backend == "ps":
        return _ps_identity(pid)
    return None


def check_identity(pid: int, recorded: Any) -> str:
    """`"match"`, `"mismatch"` o `"unverifiable"` frente a la identidad grabada."""
    if not (isinstance(recorded, dict) and recorded.get("backend") in ("proc", "ps")
            and isinstance(recorded.get("start"), str)):  # fmt: skip
        return "unverifiable"
    now = proc_identity(pid, recorded["backend"])
    if now is None:
        return "unverifiable"
    b0, b1 = recorded.get("boot_id"), now.get("boot_id")
    if b0 is not None and b1 is not None and b0 != b1:
        return "mismatch"
    return "match" if now["start"] == recorded["start"] else "mismatch"


class Gated:
    """Proceso lanzado tras una compuerta: no ejecuta su comando hasta `release()`."""

    def __init__(self, popen: subprocess.Popen, go_w: int, st_r: int):
        self.popen = popen
        self._go_w: int | None = go_w
        self._st_r = st_r
        self.released = False

    @property
    def pid(self) -> int:
        return self.popen.pid

    def _close_go(self) -> None:
        if self._go_w is not None:
            try:
                os.close(self._go_w)
            finally:
                self._go_w = None

    def release(self) -> str | None:
        """Abre la compuerta. None = `exec` hecho; texto = error del `exec`."""
        if self._go_w is None:
            return "compuerta ya cerrada"
        try:
            os.write(self._go_w, b"1")
        except OSError as e:
            self.abort()
            return f"no se pudo abrir la compuerta: {e}"
        self._close_go()
        self.released = True
        data = b""
        try:
            while chunk := os.read(self._st_r, 4096):
                data += chunk
        except OSError:
            pass
        finally:
            os.close(self._st_r)
            self._st_r = -1
        return data.decode("utf-8", errors="replace") or None

    def abort(self) -> None:
        """Cierra la compuerta sin abrirla: el lanzador sale sin ejecutar nada."""
        self._close_go()
        if self._st_r >= 0:
            try:
                os.close(self._st_r)
            except OSError:
                pass
            self._st_r = -1


def spawn_gated(argv: list[str], **popen_kw: Any) -> Gated:
    """Lanza `argv` en su propia sesión tras una compuerta (ver `_launch.py`)."""
    go_r, go_w = os.pipe()
    st_r, st_w = os.pipe()
    try:
        popen = subprocess.Popen(
            [sys.executable, "-I", "-S", LAUNCHER, str(go_r), str(st_w), "--", *argv],
            pass_fds=(go_r, st_w), start_new_session=True, **popen_kw,
        )  # fmt: skip
    except BaseException:
        os.close(go_w)
        os.close(st_r)
        raise
    finally:
        os.close(go_r)
        os.close(st_w)
    return Gated(popen, go_w, st_r)
