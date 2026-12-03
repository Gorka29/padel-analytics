"""Cliente mínimo de la API v2 de RunPod (parar el pod y confirmar que está parado). Sólo stdlib, transporte
inyectable.

La API key va en la cabecera `Authorization`, nunca en la URL, y nunca aparece en `repr`, logs ni mensajes de
error (`_redact`). El cuerpo de un `GET` 2xx (lleva `env`) nunca se registra. ADR-020.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable

BASE_URL = "https://api.runpod.io/v2"  # la v1 está retirada; T-162 verifica la clave del pod
TIMEOUT_S = 30.0
_POD_RE = re.compile(r"^[a-z0-9]+$")
_MAX_BODY = 200  # sólo para el texto registrado
_MAX_RESPONSE = 1 << 20  # tope de lectura del cuerpo (la página entera de un pod son ~40 KB)
# Estados de `status` (API v2) que cuentan como pod parado: sólo `EXITED` («container exited (stopped)»).
# ERROR y TERMINATED no; todo lo demás (incluido lo desconocido) es «en marcha».
STOPPED_STATUSES = frozenset({"EXITED"})

Transport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


class RunPodError(Exception):
    """Fallo de la API; el mensaje ya está redactado."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Ninguna redirección se sigue (llevaría la clave de `Authorization` a otro destino): urllib lanza `HTTPError`."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(req: urllib.request.Request, timeout: float):
    """`urlopen` sin redirecciones; el opener se construye por llamada (sin estado global) y con el TLS por defecto."""
    return urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout)


def _urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes | None,
                      timeout: float) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise RunPodError("la API de RunPod sólo se usa por https")
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with _open(req, timeout) as resp:
            return resp.status, resp.read(_MAX_RESPONSE + 1)
    except urllib.error.HTTPError as e:
        return e.code, e.read(_MAX_RESPONSE + 1)


class RunPodClient:
    def __init__(self, api_key: str, pod_id: str, transport: Transport | None = None,
                 base_url: str = BASE_URL):
        if not api_key:
            raise ValueError("falta la API key de RunPod")
        if not _POD_RE.match(pod_id or ""):
            raise ValueError("RUNPOD_POD_ID inválido (sólo [a-z0-9])")
        self._key = api_key
        self.pod_id = pod_id
        self._transport = transport or _urllib_transport
        self.base_url = base_url.rstrip("/")

    def __repr__(self) -> str:
        return f"RunPodClient(pod_id={self.pod_id!r}, api_key='***')"

    def _redact(self, text: object) -> str:
        return str(text).replace(self._key, "***")

    def _call(self, method: str, url: str, body: bytes | None, what: str) -> tuple[int, bytes]:
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            status, data = self._transport(method, url, headers, body, TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 — cualquier fallo de red se redacta y se re-lanza
            raise RunPodError(self._redact(f"{what}: {type(e).__name__}: {e}")[:_MAX_BODY]) from None
        if len(data) > _MAX_RESPONSE:
            raise RunPodError(f"{what}: respuesta demasiado grande")
        return status, data

    def _detail(self, data: bytes) -> str:
        return self._redact(data.decode("utf-8", errors="replace"))[:_MAX_BODY]  # redacta ANTES de recortar

    def _check_http(self, status: int, data: bytes, verb: str, what: str) -> None:
        if status == 403:
            raise RunPodError(f"sin permisos: la clave no puede {verb} el pod: HTTP 403: {self._detail(data)}")
        if not 200 <= status < 300:
            raise RunPodError(f"{what}: HTTP {status}: {self._detail(data)}")

    def stop_pod(self) -> None:
        """Para el pod y confirma la parada. Vuelve sin valor sólo con la parada confirmada.

        `POST /pods/{id}/action {"action": "stop"}`; con 2xx o 409 (acción no válida en el estado actual), un
        `GET /pods/{id}` que debe dar `status` en `STOPPED_STATUSES`. Un 2xx del `POST` no basta. Lanza
        `RunPodError` (ya redactado) en cualquier otro caso. El cuerpo de un `GET` 2xx no se registra.
        """
        url = f"{self.base_url}/pods/{self.pod_id}"
        what = "parar el pod"
        status, data = self._call("POST", f"{url}/action", b'{"action": "stop"}', what)
        if status != 409:
            self._check_http(status, data, "parar", what)
        what = "consultar el pod"
        status, data = self._call("GET", url, None, what)
        self._check_http(status, data, "consultar", what)
        try:
            obj = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            raise RunPodError(f"{what}: JSON ilegible") from None
        if not isinstance(obj, dict) or "status" not in obj:
            raise RunPodError(f"{what}: respuesta sin status")
        st = obj["status"]
        if isinstance(st, str) and st in STOPPED_STATUSES:
            return
        try:
            shown = self._redact(repr(st))[:40]
        except RecursionError:
            shown = "<ilegible>"
        raise RunPodError(f"el pod sigue en marcha: status={shown}")
