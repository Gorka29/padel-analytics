"""T-218 (d), SC9-SC11: el transporte real de RunPod no sigue redirecciones.

Dos servidores en 127.0.0.1: el primero por HTTPS con un certificado de prueba (autofirmado, generado con el
`openssl` del sistema en `tmp_path` y aceptado sólo vía `SSL_CERT_FILE`), el segundo HTTP plano y alcanzable.
Ninguna clave versionada; no se relaja ni la comprobación de `https://` ni la verificación TLS.
"""

from __future__ import annotations

import http.server
import json
import shutil
import ssl
import subprocess
import threading
import urllib.request
from http.client import HTTPConnection

import pytest

from padel.gpuq.runpod import RunPodClient, RunPodError

KEY = "rpa_SENTINELKEY123456"
CODES = [301, 302, 303, 307, 308]
EXITED = json.dumps({"id": "abc123", "status": "EXITED"}).encode()


class _Server:
    """Servidor en un hilo. `handler(method, path) -> (código, cabeceras, cuerpo)`; registra lo recibido."""

    def __init__(self, handler, context=None):
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def _serve(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                outer.requests.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}))
                code, headers, body = handler(self.command, self.path)
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _serve

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        if context is not None:
            self.httpd.socket = context.wrap_socket(self.httpd.socket, server_side=True)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02},
                                       daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _make_cert(tmp_path):
    openssl = shutil.which("openssl")
    assert openssl, "falta `openssl` en el sistema (el test de redirecciones lo necesita)"
    conf = tmp_path / "cert.cnf"
    conf.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n[dn]\nCN=127.0.0.1\n"
        "[ext]\nsubjectAltName=IP:127.0.0.1\nbasicConstraints=critical,CA:TRUE\n"
        "keyUsage=critical,keyCertSign,digitalSignature\nsubjectKeyIdentifier=hash\n",
        encoding="utf-8",
    )
    crt, key = tmp_path / "test.crt", tmp_path / "test.key"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-config", str(conf),
         "-keyout", str(key), "-out", str(crt)],
        check=True, capture_output=True, timeout=60,
    )
    return crt, key


@pytest.fixture(scope="module")
def cert(tmp_path_factory):
    return _make_cert(tmp_path_factory.mktemp("cert"))


@pytest.fixture
def env(cert, monkeypatch):
    crt, key = cert
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(crt), str(key))
    monkeypatch.setenv("SSL_CERT_FILE", str(crt))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("NO_PROXY", "*")
    for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(urllib.request, "_opener", None, raising=False)  # control con el código antiguo
    servers: list[_Server] = []

    def make(first_handler):
        second = _Server(lambda m, p: (200, {"Content-Type": "application/json"}, EXITED))
        first = _Server(first_handler, ctx)
        servers.extend([first, second])
        return first, second

    yield make, ctx
    for s in servers:
        s.close()


def _probe(second: _Server) -> None:
    """El segundo es alcanzable sin certificado; la petición se descuenta del registro."""
    c = HTTPConnection("127.0.0.1", second.port, timeout=10)
    c.request("GET", "/probe")
    r = c.getresponse()
    assert r.status == 200
    r.read()
    c.close()
    assert second.requests.pop()[1] == "/probe"


def _client(first: _Server) -> RunPodClient:
    return RunPodClient(KEY, "abc123", base_url=f"https://127.0.0.1:{first.port}/v2")


@pytest.mark.parametrize("verb", ["POST", "GET"])
@pytest.mark.parametrize("code", CODES)
def test_sc9_redireccion_da_error_sin_tocar_el_segundo(env, code, verb):
    make, _ = env
    holder: dict[str, _Server] = {}

    def first_handler(method, path):
        if method == verb:
            return code, {"Location": f"http://127.0.0.1:{holder['second'].port}/x"}, b""
        return 200, {"Content-Type": "application/json"}, b"{}"

    first, second = make(first_handler)
    holder["second"] = second
    _probe(second)
    with pytest.raises(RunPodError) as ei:
        _client(first).stop_pod()
    assert KEY not in str(ei.value)
    assert [r[0] for r in first.requests] == (["POST"] if verb == "POST" else ["POST", "GET"])
    assert second.requests == []


def test_sc11_sin_redireccion_confirma_por_https_local(env):
    make, _ = env
    first, second = make(lambda m, p: (200, {"Content-Type": "application/json"}, EXITED if m == "GET" else b"{}"))
    _client(first).stop_pod()
    assert [r[0] for r in first.requests] == ["POST", "GET"]
    assert first.requests[0][2]["authorization"] == f"Bearer {KEY}"
    assert second.requests == []


def test_sc11_sin_certificado_de_confianza_no_hay_peticion(env, monkeypatch):
    make, _ = env
    first, second = make(lambda m, p: (200, {}, EXITED))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    with pytest.raises(RunPodError):
        _client(first).stop_pod()
    assert first.requests == [] and second.requests == []
