"""Parada del pod por inactividad (ADR-020). La ejecuta el propio pod.

Inactiva ⇔ `running/` vacío y ningún pendiente reclamable (sin `blocked.json`). Al llegar a `idle_s` toma
`flock` NO bloqueante sobre `gpu.lock` (si no puede, el worker está reclamando o ejecutando: no para), vuelve a
comprobar y llama a la API CON el lock tomado y sólo da la parada por
buena si un `GET` confirma `EXITED`; si no, suelta el lock y reintenta (espera exponencial, sin abandonar). No mueve trabajos ni escribe en sus directorios.

Constancia (T-225): justo ANTES del `POST` escribe en `autostop.json` `stop_requested_at`, `reason` e
`idle_minutes` (escritura atómica), porque el pod puede morir antes de que el `GET` confirme. Cada solicitud
reemplaza el fichero; un rearranque (`disabled`) conserva esas claves. Un fallo al escribir no impide parar.
"""

from __future__ import annotations

import fcntl
import logging
import os
import time
from collections.abc import Callable

from . import activity
from .config import ACTIVITY_TTL_DEFAULT_MIN, IDLE_STOP_DEFAULT_MIN
from .queue import Queue
from .retention import RetentionError, sweep_config
from .runpod import RunPodClient, RunPodError
from .spec import iso, read_json, write_json

log = logging.getLogger("padel.gpuq.autostop")
TICK_S = 30.0
BACKOFF_FIRST_S = 60.0
BACKOFF_MAX_S = 900.0
_KEPT_KEYS = ("stop_requested_at", "reason", "idle_minutes", "stopped_at", "last_error", "failures")


class AutoStop:
    def __init__(self, queue: Queue, client: RunPodClient | None, idle_s: float | None = None,
                 now: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 disabled_reason: str | None = None, activity_ttl_s: float | None = None):
        self.queue = queue
        self.client = client
        self.idle_s = idle_s if idle_s is not None else (
            (queue.config.idle_stop_minutes or IDLE_STOP_DEFAULT_MIN) * 60)
        self.activity_ttl_s = activity_ttl_s if activity_ttl_s is not None else (
            (queue.config.activity_ttl_minutes or ACTIVITY_TTL_DEFAULT_MIN) * 60)
        self.now = now
        self.sleep = sleep
        self.disabled_reason = disabled_reason or (None if client else "falta RUNPOD_POD_ID o RUNPOD_API_KEY")
        self.idle_since: float | None = now()  # None = se vio actividad; empieza al ver inactividad
        self.failures = 0
        self.next_try = 0.0
        self.stopped = False
        self._lock_fd: int | None = None
        self._wrote_disabled = False

    # -- consulta (sólo lectura) -------------------------------------------
    def _active(self) -> bool:
        root = self.queue.root
        if any(not p.name.startswith(".") for p in (root / "running").iterdir()):
            return True
        for p in (root / "pending").iterdir():
            if not p.name.startswith(".") and (p / "job.json").exists() and not (
                    p / "blocked.json").exists():
                return True
        return activity.active(root, self.now(), self.activity_ttl_s)  # subidas en curso (T-217)

    def _write(self, **data) -> None:
        try:
            write_json(self.queue.root / "autostop.json", data)
        except (OSError, ValueError) as e:
            log.warning("no se pudo escribir autostop.json: %s", e)

    def _kept(self) -> dict:
        """Constancia de una parada anterior que sobrevive a un rearranque (T-225)."""
        try:
            data = read_json(self.queue.root / "autostop.json")
        except (OSError, ValueError, RecursionError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {k: data[k] for k in _KEPT_KEYS
                if k in data and isinstance(data[k], (str, int, float)) and not isinstance(data[k], bool)}

    def _clear_disabled(self) -> None:
        """Arranca habilitado: quita un `disabled` de una ejecución anterior (si no, `status` sigue avisando)."""
        path = self.queue.root / "autostop.json"
        try:
            data = read_json(path)
            if isinstance(data, dict) and "disabled" in data:
                data.pop("disabled")
                write_json(path, data)
        except (OSError, ValueError):
            pass
        except Exception:  # p. ej. RecursionError con un autostop.json hostil: nunca rompe el tick
            log.exception("autostop.json ilegible (se ignora)")

    def _sweep(self) -> None:
        if self.queue.config.own_data_dir is None:
            return
        errors: list[str] = []
        try:
            for name in sweep_config(self.queue.config, self.now(), errors=errors):
                log.info("retención: borrado %s", name)
            for e in errors:
                log.warning("retención: barrido incompleto: %s", e)
        except (RetentionError, OSError) as e:
            log.warning("retención: %s", e)
        except Exception:  # p. ej. RecursionError con un upload.json hostil: nunca impide parar
            log.exception("retención: fallo inesperado (se ignora; la parada sigue)")

    # -- un paso ------------------------------------------------------------
    def tick(self) -> str:
        t = self.now()
        self._sweep()
        if self.stopped:
            return "stopped"
        if self.client is not None and not self._wrote_disabled:
            self._clear_disabled()
            self._wrote_disabled = True
        if self.client is None:
            if not self._wrote_disabled:
                log.warning("parada por inactividad desactivada: %s", self.disabled_reason)
                self._write(**self._kept(), disabled=self.disabled_reason, updated_at=iso(t))
                self._wrote_disabled = True
            return "disabled"
        if self._active():
            self.idle_since = None
            return "active"
        if self.idle_since is None:
            self.idle_since = t
        if t - self.idle_since < self.idle_s or t < self.next_try:
            return "idle"
        fd = os.open(self.queue.root / "gpu.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)  # el worker reclama o ejecuta: no se para. No se toca `idle_since`: un worker
            return "busy"  # ocioso toma el lock cada 0,5 s; si hay trabajo real, el siguiente tick lo reinicia
        keep = False
        try:
            if self._active():  # segunda comprobación con el lock tomado
                self.idle_since = None
                return "active"
            now = self.now()
            req = {"stop_requested_at": iso(now), "reason": f"inactivo {self.idle_s / 60:g} min",
                   "idle_minutes": round((now - (self.idle_since if self.idle_since is not None else now))
                                         / 60, 1)}
            self._write(**req)  # constancia ANTES del POST: el pod puede morir sin que el GET confirme
            try:
                self.client.stop_pod()
            except RunPodError as e:
                self.failures += 1
                wait = min(BACKOFF_FIRST_S * 2 ** min(self.failures - 1, 10), BACKOFF_MAX_S)
                self.next_try = self.now() + wait  # desde que vuelven las llamadas (hasta 2 x 30 s)
                log.error("no se pudo parar el pod (intento %d, reintento en %.0f s): %s",
                          self.failures, wait, e)
                self._write(**req, last_error=str(e), failures=self.failures, updated_at=iso(t))
                return "retry"
            self.stopped = True
            keep = True  # se retiene el lock hasta que el pod muera
            self._lock_fd = fd
            self._write(**req, stopped_at=iso(t))
            log.info("pod parado por inactividad (parada confirmada)")
            return "stopped"
        finally:
            if not keep:
                os.close(fd)

    def run(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:  # un fallo inesperado no debe matar la parada por inactividad
                log.exception("fallo inesperado en el tick (se reintenta)")
            self.sleep(TICK_S)
