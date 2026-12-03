"""T-220 SC11: cliente de RunPod por el transporte real (`urlopen` simulado, sin red)."""

import io
import json
import urllib.error
import urllib.request

import pytest

from padel.gpuq import runpod
from padel.gpuq.runpod import RunPodClient, RunPodError

KEY = "rpa_SENTINELKEY123456"
MAX = 1 << 20


class FakeResp:
    def __init__(self, status, data, log):
        self.status, self._buf, self.log = status, io.BytesIO(data), log

    def read(self, n=-1):
        out = self._buf.read(n)
        self.log.append(len(out))
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def install(monkeypatch, post, get):
    """`post`/`get`: (código, bytes). Devuelve el registro de bytes leídos por método."""
    read = {"POST": [], "GET": []}
    seen = []

    def urlopen(req, timeout=None):
        m = req.get_method()
        seen.append((m, req.full_url, req.data, dict(req.header_items())))
        code, data = post if m == "POST" else get
        if code >= 300:
            raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(data))
        return FakeResp(code, data, read[m])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return read, seen


def big_pod(status, size=6000):
    return json.dumps({"id": "abc123", "env": {"X": "y" * size}, "status": status}).encode()


def test_sc11_get_grande_con_status_al_final_confirma(monkeypatch):
    read, seen = install(monkeypatch, (200, b"{}"), (200, big_pod("EXITED")))
    assert len(big_pod("EXITED")) > 5 * 1024
    RunPodClient(KEY, "abc123").stop_pod()
    assert [s[0] for s in seen] == ["POST", "GET"]
    assert sum(read["GET"]) == len(big_pod("EXITED"))


def test_sc11_get_grande_en_marcha_lanza_error(monkeypatch):
    install(monkeypatch, (200, b"{}"), (200, big_pod("RUNNING")))
    with pytest.raises(RunPodError):
        RunPodClient(KEY, "abc123").stop_pod()


def test_sc11_cuerpo_de_mas_de_1_mib_se_corta_y_se_rechaza(monkeypatch):
    read, _ = install(monkeypatch, (200, b"{}"), (200, b"{" + b" " * (3 * MAX)))
    with pytest.raises(RunPodError, match="demasiado grande"):
        RunPodClient(KEY, "abc123").stop_pod()
    assert sum(read["GET"]) <= MAX + 1


def test_sc11_http_error_grande_se_lee_con_tope_y_el_detalle_se_recorta(monkeypatch):
    install(monkeypatch, (500, b"Z" * 5120), (200, b"{}"))
    with pytest.raises(RunPodError) as ei:
        RunPodClient(KEY, "abc123").stop_pod()
    assert str(ei.value).count("Z") == 200


def test_sc11_http_error_de_mas_de_1_mib_se_rechaza(monkeypatch):
    install(monkeypatch, (500, b"Z" * (MAX + 10)), (200, b"{}"))
    with pytest.raises(RunPodError, match="demasiado grande"):
        RunPodClient(KEY, "abc123").stop_pod()


def test_transporte_real_envia_cabeceras_y_cuerpo_de_la_v2(monkeypatch):
    _, seen = install(monkeypatch, (200, b"{}"), (200, big_pod("EXITED", 10)))
    RunPodClient(KEY, "abc123").stop_pod()
    (m1, u1, b1, h1), (m2, u2, b2, h2) = seen
    assert (m1, u1, b1) == ("POST", "https://api.runpod.io/v2/pods/abc123/action", b'{"action": "stop"}')
    assert (m2, u2, b2) == ("GET", "https://api.runpod.io/v2/pods/abc123", None)
    assert h1["Authorization"] == f"Bearer {KEY}" and h2["Authorization"] == f"Bearer {KEY}"
    assert runpod.BASE_URL == "https://api.runpod.io/v2"
