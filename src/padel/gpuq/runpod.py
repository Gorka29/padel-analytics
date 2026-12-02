"""Cliente mínimo de la API REST de RunPod (sólo parar el pod). Sólo stdlib, transporte inyectable.

La API key va en la cabecera `Authorization`, nunca en la URL, y nunca aparece en `repr`, logs ni mensajes de
error (`_redact`). ADR-020.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from collections.abc import Callable

BASE_URL = "https://rest.runpod.io/v1"  # T-162 verifica el endpoint en la prueba de humo
TIMEOUT_S = 30.0
_POD_RE = re.compile(r"^[a-z0-9]+$")
_MAX_BODY = 200

Transport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


class RunPodError(Exception):
    """Fallo de la API; el mensaje ya está redactado."""


def _urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes | None,
                      timeout: float) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise RunPodError("la API de RunPod sólo se usa por https")
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(_MAX_BODY + 1)
    except urllib.error.HTTPError as e:
        return e.code, e.read(_MAX_BODY + 1)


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

    def stop_pod(self) -> None:
        """`POST /pods/{id}/stop`. Lanza `RunPodError` (redactado) si no responde 2xx."""
        url = f"{self.base_url}/pods/{self.pod_id}/stop"
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json"}
        try:
            status, body = self._transport("POST", url, headers, None, TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 — cualquier fallo de red se redacta y se re-lanza
            raise RunPodError(self._redact(f"{type(e).__name__}: {e}")[:_MAX_BODY]) from None
        if not 200 <= status < 300:
            detail = self._redact(body.decode("utf-8", errors="replace"))[:_MAX_BODY]
            raise RunPodError(f"parar el pod: HTTP {status}: {detail}")
