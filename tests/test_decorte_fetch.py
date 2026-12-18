"""T-141 SC12: descarga y verificación de Decorte, sin red (`_raw_open` sustituido por un share falso)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fetch = _load("decorte_fetch")

RALLIES_CSV = b"rally,start,end\nr1,10.0,20.0\n"
HITS_CSV = b"rally,start,end\nr1,10.5,10.9\n"
README_MD = b"# Decorte\n"
MP4S = {
    f"rallies/2023052{i}_VIGO_0{i}.mp4": b"\x00\x00\x00\x18ftypmp42" + bytes([i]) * (50 + i) for i in range(1, 4)
}
FILES = {
    "metadata/rallies.csv": RALLIES_CSV,
    "metadata/hits.csv": HITS_CSV,
    "README.md": README_MD,
    **MP4S,
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class FakeResponse:
    def __init__(self, body: bytes, content_type: str = "application/octet-stream", url: str | None = None):
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": content_type}
        self._url = url

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def propfind_xml(names_sizes: dict[str, int], folder: str, extra: str = "") -> bytes:
    rows = [
        (
            f"<d:response><d:href>/public.php/webdav/{folder}/</d:href><d:propstat><d:prop>"
            "<d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat></d:response>"
        )
    ]
    for n, s in names_sizes.items():
        rows.append(
            f"<d:response><d:href>/public.php/webdav/{folder}/{urllib.parse.quote(n)}</d:href><d:propstat><d:prop>"
            f"<d:getcontentlength>{s}</d:getcontentlength><d:resourcetype/></d:prop></d:propstat></d:response>"
        )
    return f'<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">{"".join(rows)}{extra}</d:multistatus>'.encode()


class Share:
    """Simula el WebDAV: guarda las peticiones y deja que el test sustituya respuestas por ruta."""

    def __init__(self):
        self.files = dict(FILES)
        self.requests: list[tuple[str, str]] = []
        self.override: dict[str, object] = {}  # ruta relativa -> FakeResponse | Exception
        self.listing_override: bytes | None = None

    def __call__(self, url, method="GET", extra_headers=None):
        self.requests.append((method, url))
        assert url.startswith(fetch.BASE_URL)
        rel = urllib.parse.unquote(url[len(fetch.BASE_URL):])
        if method == "PROPFIND":
            assert (extra_headers or {}).get("Depth") == "1"
            if self.listing_override is not None:
                return FakeResponse(self.listing_override, "application/xml", url)
            folder = rel.rstrip("/")
            items = {k.split("/", 1)[1]: len(v) for k, v in self.files.items() if k.startswith(folder + "/")}
            return FakeResponse(propfind_xml(items, folder), "application/xml", url)
        ov = self.override.get(rel)
        if isinstance(ov, Exception):
            raise ov
        if ov is not None:
            return ov
        return FakeResponse(self.files[rel], url=url)

    def downloads(self, prefix: str = "") -> list[str]:
        return [u for m, u in self.requests if m == "GET" and urllib.parse.unquote(u).startswith(fetch.BASE_URL + prefix)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    out = tmp_path / "out"
    dj = tmp_path / "datasets.json"
    dj.write_text(json.dumps({"datasets": [{"id": fetch.DATASET_ID, "files": []}]}))
    share = Share()
    monkeypatch.setattr(fetch, "_raw_open", share)
    monkeypatch.setattr(fetch, "EXPECTED_MP4", len(MP4S))
    monkeypatch.setattr(fetch, "EXPECTED_BYTES", sum(len(v) for v in MP4S.values()))
    return out, dj, share


def annotate(dj: Path, **by_name: str):
    files = [{"name": n, "sha256": s} for n, s in by_name.items()]
    dj.write_text(json.dumps({"datasets": [{"id": fetch.DATASET_ID, "files": files}]}))


def tree(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) if out.exists() else []


def test_sc12_first_run_downloads_everything_and_prints_inventory(env, capsys):
    out, dj, share = env
    before = dj.read_bytes()
    assert fetch.run(out, dj, inventory=True) == 0
    assert dj.read_bytes() == before  # el script nunca escribe datasets.json
    rep = json.loads((out / "fetch.json").read_text())
    names = [f["name"] for f in rep["files"]]
    assert names == sorted(FILES)
    for f in rep["files"]:
        assert f["sha256"] == sha(FILES[f["name"]]) and f["bytes"] == len(FILES[f["name"]])
    text = capsys.readouterr().out
    block = json.loads(text[text.index("[\n"):])
    assert block == [
        {"bytes": len(v), "name": k, "role": "rally", "sha256": sha(v)} for k, v in sorted(MP4S.items())
    ]
    assert tree(out) == sorted([*FILES, "fetch.json"])
    # metadatos primero, luego los vídeos
    got = share.downloads()
    assert [urllib.parse.unquote(u)[len(fetch.BASE_URL):] for u in got][:3] == [
        "metadata/rallies.csv", "metadata/hits.csv", "README.md",
    ]


def test_sc12_wrong_csv_sha_gives_3_deletes_and_never_requests_videos(env):
    out, dj, share = env
    annotate(dj, **{"metadata/rallies.csv": sha(RALLIES_CSV), "metadata/hits.csv": sha(b"otra cosa")})
    assert fetch.run(out, dj) == 3
    assert not (out / "metadata" / "hits.csv").exists()
    assert not any(n.endswith(".part") for n in tree(out))
    assert share.downloads("rallies/") == []
    assert not [r for r in share.requests if "/rallies/" in r[1] or r[0] == "PROPFIND"]  # ni siquiera el listado
    saved = json.loads((out / "fetch.json").read_text())
    assert "metadata/hits.csv" not in [f["name"] for f in saved["files"]]


def test_sc12_redirect_to_other_host_gives_4(env):
    out, dj, share = env
    share.override["metadata/rallies.csv"] = FakeResponse(RALLIES_CSV, url="https://evil.example.com/rallies.csv")
    assert fetch.run(out, dj) == 4
    assert tree(out) in ([], ["fetch.json"]) and not any(".part" in n for n in tree(out))
    # el manejador real también rechaza hosts ajenos, http y destinos con el mismo prefijo
    h = fetch._NoRedirect()
    req = urllib.request.Request(fetch.BASE_URL)
    for bad in ("https://evil.example.com/x", "http://cloud.ilabt.imec.be/x", "https://cloud.ilabt.imec.be.evil.org/x"):
        with pytest.raises(fetch.NoNetwork):
            h.redirect_request(req, None, 302, "Found", {}, bad)


def test_sc12_html_gives_2_and_leaves_no_video(env):
    out, dj, share = env
    name = next(iter(MP4S))
    share.override[name] = FakeResponse(b"<html>login</html>", "text/html; charset=utf-8", fetch.BASE_URL + name)
    assert fetch.run(out, dj) == 2
    assert not any(n.startswith("rallies/") for n in tree(out))


def test_sc12_missing_ftyp_gives_2_and_deletes(env):
    out, dj, share = env
    name = sorted(MP4S)[1]
    share.override[name] = FakeResponse(b"\x00\x00\x00\x18XXXXmp42" + b"a" * 60, url=fetch.BASE_URL + name)
    assert fetch.run(out, dj) == 2
    assert not (out / name).exists() and not any(n.endswith(".part") for n in tree(out))


def test_sc12_byte_cap_per_file_gives_4(env, monkeypatch):
    out, dj, _share = env
    monkeypatch.setattr(fetch, "MAX_FILE_BYTES", 55)
    assert fetch.run(out, dj) == 4
    assert not any(n.endswith(".part") for n in tree(out))


def test_sc12_total_cap_gives_4(env, monkeypatch):
    out, dj, _share = env
    monkeypatch.setattr(fetch, "MAX_TOTAL_BYTES", sum(len(v) for v in FILES.values()) - 10)
    assert fetch.run(out, dj) == 4
    assert not any(n.endswith(".part") for n in tree(out))


def test_sc12_already_downloaded_with_matching_sha_is_not_requested_again(env):
    out, dj, share = env
    assert fetch.run(out, dj) == 0
    n_first = len(share.downloads())
    share.requests.clear()
    assert fetch.run(out, dj) == 0
    assert share.downloads() == []  # ni CSV ni MP4 vuelven a pedirse
    assert n_first == len(FILES)
    # un MP4 corrupto en disco sí se vuelve a pedir, y sólo ése
    name = min(MP4S)
    (out / name).write_bytes(b"\x00\x00\x00\x18ftypXXXX")
    share.requests.clear()
    assert fetch.run(out, dj) == 0
    assert [urllib.parse.unquote(u)[len(fetch.BASE_URL):] for u in share.downloads()] == [name]
    assert (out / name).read_bytes() == MP4S[name]


def test_sc12_video_sha_in_datasets_json_is_enforced(env):
    out, dj, _share = env
    name = sorted(MP4S)[2]
    annotate(dj, **{name: sha(b"no es")})
    assert fetch.run(out, dj) == 3
    assert not (out / name).exists()


def test_sc12_wrong_count_or_total_gives_2_before_any_video(env, monkeypatch):
    out, dj, share = env
    monkeypatch.setattr(fetch, "EXPECTED_MP4", 99)
    assert fetch.run(out, dj) == 2
    assert share.downloads("rallies/") == []
    monkeypatch.setattr(fetch, "EXPECTED_MP4", len(MP4S))
    monkeypatch.setattr(fetch, "EXPECTED_BYTES", sum(len(v) for v in MP4S.values()) * 2)
    assert fetch.run(out, dj) == 2
    assert share.downloads("rallies/") == []


def test_sc12_no_network_and_http_errors_give_4(env):
    out, dj, share = env
    share.override["metadata/rallies.csv"] = urllib.error.URLError("sin red")
    assert fetch.run(out, dj) == 4
    share.override["metadata/rallies.csv"] = urllib.error.HTTPError(fetch.BASE_URL, 403, "Forbidden", {}, None)
    assert fetch.run(out, dj) == 4
    assert not any(n.startswith("rallies/") for n in tree(out))


def test_sc12_listing_over_1_mib_gives_4(env):
    out, dj, share = env
    share.listing_override = b"<x/>" + b" " * (fetch.MAX_LISTING_BYTES + 10)
    assert fetch.run(out, dj) == 4


def test_sc12_unsafe_name_in_listing_gives_2(env):
    out, dj, share = env
    share.listing_override = propfind_xml({"..%2Fevil.mp4": 10}, "rallies")
    assert fetch.run(out, dj) == 2
    assert share.downloads("rallies/") == []


def test_sc12_paths_outside_the_two_folders_are_rejected():
    for bad in ("../x.mp4", "rallies/../x.mp4", "other/x.mp4", "/etc/passwd", "rallies/sub/x.mp4", "rallies/.hidden"):
        with pytest.raises(fetch.BadContent):
            fetch.check_rel(bad)
    for ok in ("README.md", "metadata/hits.csv", "rallies/20230528_VIGO_13.mp4"):
        fetch.check_rel(ok)


def test_sc12_host_must_be_the_allowed_one():
    fetch._check_url("https://cloud.ilabt.imec.be/public.php/webdav/")
    for bad in ("http://cloud.ilabt.imec.be/", "https://imec.be/", "https://cloud.ilabt.imec.be.evil.org/"):
        with pytest.raises(fetch.NoNetwork):
            fetch._check_url(bad)
