"""T-039 SC1 y SC2: descarga y verificación del mocap de PadelVic, sin red (`_raw_open` simulado)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fetch = _load("padelvic_fetch")

URL = "https://www.dropbox.com/scl/fi/abc/bvh.zip?rlkey=KEY123&dl=0"
BVH_A = b"HIERARCHY\nROOT Hips\n{\n}\nMOTION\nFrames: 0\nFrame Time: 0.0166667\n"
BVH_B = b"HIERARCHY\nROOT Pelvis\n{\n}\nMOTION\nFrames: 0\nFrame Time: 0.0083333\n"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class FakeResponse:
    def __init__(self, body: bytes, content_type: str = "application/zip", url: str | None = None):
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": content_type}
        self._url = url or URL

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_zip(path_or_buf=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("take1.bvh", BVH_A)
        z.writestr("take2.bvh", BVH_B)
        z.writestr("notes.txt", b"no es un bvh")
    return buf.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Devuelve (out, datasets_json, calls); `_raw_open` se sustituye por lo que fije el test."""
    out = tmp_path / "out"
    dj = tmp_path / "datasets.json"
    dj.write_text(json.dumps({"datasets": [{"id": "padelvic"}]}))
    calls: list[str] = []

    def set_response(resp=None, exc=None):
        def raw(url):
            calls.append(url)
            if exc is not None:
                raise exc
            return resp

        monkeypatch.setattr(fetch, "_raw_open", raw)

    return out, dj, calls, set_response


def run(out, dj, **kw):
    return fetch.run(out, dj, url=URL, **kw)


def listing(out: Path) -> list[str]:
    d = out / "mocap"
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def annotate(dj: Path, sha256: str):
    dj.write_text(
        json.dumps({"datasets": [{"id": "padelvic", "files": [{"name": "bvh.zip", "role": "mocap", "sha256": sha256}]}]})
    )


def test_sc2_normalize_url():
    for src in (
        "https://www.dropbox.com/scl/fi/x/bvh.zip?rlkey=K&dl=0",
        "https://www.dropbox.com/scl/fi/x/bvh.zip?dl=0&rlkey=K",
    ):
        got = urllib.parse.urlparse(fetch.normalize_url(src))
        q = dict(urllib.parse.parse_qsl(got.query))
        assert q == {"rlkey": "K", "dl": "1"}
    only = fetch.normalize_url("https://www.dropbox.com/s/x/bvh.zip?dl=0")
    assert only.endswith("?dl=1")
    bare = fetch.normalize_url("https://www.dropbox.com/s/x/bvh.zip")
    assert bare.endswith("bvh.zip?dl=1")
    mid = fetch.normalize_url("https://www.dropbox.com/scl/fi/x/bvh.zip?rlkey=K&dl=0")
    assert mid.endswith("rlkey=K&dl=1")


def test_sc1a_html_gives_2(env):
    out, dj, _, setr = env
    setr(FakeResponse(b"<html>login</html>", "text/html; charset=utf-8"))
    assert run(out, dj) == 2
    assert listing(out) == []


def test_sc1b_not_bvh_nor_zip_gives_2(env):
    out, dj, _, setr = env
    setr(FakeResponse(b"\x89PNG....", "application/octet-stream"))
    assert run(out, dj) == 2
    assert listing(out) == []


def test_sc1c_no_network_and_403_give_4(env):
    out, dj, _, setr = env
    setr(exc=urllib.error.URLError("sin red"))
    assert run(out, dj) == 4
    assert listing(out) == []
    setr(exc=urllib.error.HTTPError(URL, 403, "Forbidden", {}, None))
    assert run(out, dj) == 4
    assert listing(out) == []


def test_sc1d_redirect_outside_list_gives_4(env):
    out, dj, _, setr = env
    setr(FakeResponse(make_zip(), url="https://evil.example.com/bvh.zip"))
    assert run(out, dj) == 4
    assert listing(out) == []
    # el manejador real de redirecciones rechaza el destino fuera de la lista
    h = fetch._NoRedirect()
    req = urllib.request.Request(URL)
    with pytest.raises(fetch.NoNetwork):
        h.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/x")
    with pytest.raises(fetch.NoNetwork):
        h.redirect_request(req, None, 302, "Found", {}, "http://www.dropbox.com/x")


def test_allowed_hosts():
    ok = [
        "https://www.dropbox.com/a",
        "https://dropbox.com/a",
        "https://dl.dropboxusercontent.com/a",
        "https://uc123.dl.dropboxusercontent.com/a",
    ]
    bad = [
        "http://www.dropbox.com/a",
        "https://evildropbox.com/a",
        "https://dropbox.com.evil.org/a",
        "https://evil.dl.dropboxusercontent.com.x.org/a",
        "https://dropboxusercontent.com/a",
    ]
    for u in ok:
        fetch._check_url(u)
    for u in bad:
        with pytest.raises(fetch.NoNetwork):
            fetch._check_url(u)


def test_sc1e_first_run_writes_fetch_json_and_does_not_touch_datasets(env, capsys):
    out, dj, _, setr = env
    data = make_zip()
    before = dj.read_bytes()
    setr(FakeResponse(data))
    assert run(out, dj) == 0
    assert dj.read_bytes() == before
    rep = json.loads((out / "mocap" / "fetch.json").read_text())
    assert rep["sha256"] == sha(data) and rep["bytes"] == len(data) and rep["name"] == "bvh.zip"
    assert f"{sha(data)}  {len(data)}  bvh.zip" in capsys.readouterr().out


def test_sc1f_second_run_with_other_sha_gives_3_and_deletes(env):
    out, dj, _, setr = env
    annotate(dj, sha(b"otra cosa"))
    setr(FakeResponse(make_zip()))
    assert run(out, dj) == 3
    assert "bvh.zip" not in listing(out)
    assert not any(n.endswith(".part") for n in listing(out))


def test_sc1g_second_run_with_same_sha_gives_0(env):
    out, dj, _, setr = env
    data = make_zip()
    annotate(dj, sha(data))
    setr(FakeResponse(data))
    assert run(out, dj) == 0
    assert (out / "mocap" / "bvh.zip").read_bytes() == data


def test_sc1h_zip_members_listed_and_nothing_extracted(env, tmp_path):
    out, dj, _, setr = env
    data = make_zip()
    setr(FakeResponse(data))
    before = {p for p in tmp_path.rglob("*")}
    assert run(out, dj) == 0
    rep = json.loads((out / "mocap" / "fetch.json").read_text())
    assert rep["members"] == [
        {"name": "take1.bvh", "bytes": len(BVH_A), "sha256": sha(BVH_A)},
        {"name": "take2.bvh", "bytes": len(BVH_B), "sha256": sha(BVH_B)},
    ]
    new = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p not in before and p.is_file()}
    assert new == {"out/mocap/bvh.zip", "out/mocap/fetch.json"}


def test_sc1i_verify_only_never_calls_network(env, monkeypatch):
    out, dj, calls, _setr = env

    def boom(url):
        raise AssertionError("verify-only no puede usar la red")

    monkeypatch.setattr(fetch, "_raw_open", boom)
    d = out / "mocap"
    d.mkdir(parents=True)
    data = make_zip()
    (d / "bvh.zip").write_bytes(data)
    # primera ejecución, sin SHA anotado: 0 y fetch.json
    assert run(out, dj, verify_only=True) == 0
    assert json.loads((d / "fetch.json").read_text())["sha256"] == sha(data)
    # SHA distinto (f): 3 y fichero borrado
    annotate(dj, sha(b"x"))
    assert run(out, dj, verify_only=True) == 3
    assert not (d / "bvh.zip").exists()
    # SHA igual (g): 0
    (d / "bvh.zip").write_bytes(data)
    annotate(dj, sha(data))
    assert run(out, dj, verify_only=True) == 0
    # cabecera que no es BVH ni zip: 2 y borrado
    (d / "bvh.zip").write_bytes(b"<html>")
    assert run(out, dj, verify_only=True) == 2
    assert not (d / "bvh.zip").exists()
    # sin fichero: 4
    assert run(out, dj, verify_only=True) == 4
    assert calls == []


def test_plain_bvh_accepted(env):
    out, dj, _, setr = env
    setr(FakeResponse(BVH_A, "application/octet-stream"))
    assert run(out, dj) == 0
    rep = json.loads((out / "mocap" / "fetch.json").read_text())
    assert rep["sha256"] == sha(BVH_A) and "members" not in rep


def test_size_cap_gives_4_and_deletes(env, monkeypatch):
    out, dj, _, setr = env
    monkeypatch.setattr(fetch, "MAX_BYTES", 100)
    setr(FakeResponse(BVH_A + b"x" * 500))
    assert run(out, dj) == 4
    assert listing(out) == []
