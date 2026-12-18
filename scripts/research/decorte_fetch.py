"""Descarga y verificación de Decorte (Play Sports, 99 rallies + metadatos) para T-141 (único script de T-141 con red).

Licencia (ADR-006, T-153): Decorte no declara licencia; sólo evaluación e investigación sin redistribuir, y lo
entrenado con él es `research_only`. Todo baja a `datasets/decorte/` (ignorado por git). En el repo sólo van
agregados: nombre, bytes y SHA-256 de cada fichero en `research/inventory/datasets.json`.

Origen: share público de Nextcloud `https://cloud.ilabt.imec.be/index.php/s/TFimLDWno6W9ED3`, por su WebDAV público
(`/public.php/webdav/`, usuario = token del share, sin contraseña); el listado es un `PROPFIND Depth: 1`.

- Sólo `https` y sólo `cloud.ilabt.imec.be`, también tras redirecciones. Respuesta de listado con tope de 1 MiB.
- Nombres con `SAFE_NAME`; nada fuera de `rallies/` y `metadata/` (más `README.md`).
- Orden: `metadata/rallies.csv`, `metadata/hits.csv` y `README.md` primero. Si el SHA-256 de un CSV no coincide con
  `datasets.json` se borra, código 3 y **no se baja ningún vídeo**.
- Luego los MP4, en bloques de 1 MiB a `<destino>.part` (tope de 300 MB por fichero y 3 GiB en total). Un MP4 sin
  `ftyp` en los bytes 4-8, o una respuesta `text/html` -> se borra, código 2. Un MP4 con SHA anotado en
  `datasets.json` (`"role": "rally"`) que no coincide -> se borra, código 3.
- Un fichero ya presente cuyo SHA-256 local coincide con el de `fetch.json` no se vuelve a bajar.
- Se comprueba que hay 99 MP4 y que los bytes totales están a +-5 % de 2,236 GB; si no, código 2.
- Sin red, HTTP >= 400 o host ajeno -> código 4.
- `datasets/decorte/fetch.json` lleva nombre, bytes y SHA-256 por fichero; `--inventory` imprime el bloque que se
  copia a `datasets.json` (`decorte-playsports-hits.files`, una entrada `"role": "rally"` por MP4).

Uso: `python scripts/research/decorte_fetch.py [--out datasets/decorte] [--inventory]`
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_ID = "decorte-playsports-hits"
HOST = "cloud.ilabt.imec.be"
TOKEN = "TFimLDWno6W9ED3"
BASE_URL = f"https://{HOST}/public.php/webdav/"
EXIT_OK, EXIT_SESSION, EXIT_HASH, EXIT_NET = 0, 2, 3, 4
MAX_FILE_BYTES = 300_000_000  # tope por MP4
MAX_TOTAL_BYTES = 3 << 30  # tope de la descarga completa
MAX_LISTING_BYTES = 1 << 20  # tope de la respuesta de un listado
CHUNK = 1 << 20
EXPECTED_MP4 = 99
EXPECTED_BYTES = 2_236_000_000
BYTES_TOL = 0.05
META_FILES = ("metadata/rallies.csv", "metadata/hits.csv")
README = "README.md"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
DAV = "{DAV:}"


class NoNetwork(Exception):
    pass


class BadContent(Exception):
    pass


class HashMismatch(Exception):
    pass


def _check_url(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" or p.hostname != HOST:
        raise NoNetwork(f"host no permitido: {p.hostname}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Sigue redirecciones sólo si el destino sigue en https y en el host permitido."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _auth_headers() -> dict[str, str]:
    cred = base64.b64encode(f"{TOKEN}:".encode()).decode()
    return {"Authorization": f"Basic {cred}", "X-Requested-With": "XMLHttpRequest", "User-Agent": "research-client"}


def _raw_open(url: str, method: str = "GET", extra_headers: dict[str, str] | None = None):
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={**_auth_headers(), **(extra_headers or {})}, method=method)
    return opener.open(req, timeout=60)


def _open(url: str, method: str = "GET", extra_headers: dict[str, str] | None = None):
    _check_url(url)
    try:
        r = _raw_open(url, method, extra_headers)
    except NoNetwork:
        raise
    except (urllib.error.URLError, OSError) as e:  # incluye HTTPError (>= 400), timeouts y DNS
        raise NoNetwork(f"sin red o respuesta de error: {type(e).__name__}") from e
    try:
        _check_url(r.geturl())
    except NoNetwork:
        r.__exit__(None, None, None)
        raise
    return r


def remote_url(rel: str) -> str:
    return BASE_URL + urllib.parse.quote(rel)


def check_rel(rel: str) -> None:
    """Sólo `README.md` y `metadata|rallies/<nombre seguro>`; nada de `..` ni rutas absolutas."""
    parts = rel.split("/")
    if rel == README:
        return
    if len(parts) != 2 or parts[0] not in ("metadata", "rallies") or not SAFE_NAME.match(parts[1]):
        raise BadContent(f"ruta no permitida: {rel!r}")


def list_dir(rel_dir: str) -> list[tuple[str, int]]:
    """(nombre, bytes) de los ficheros de `rel_dir` con un PROPFIND Depth 1; respuesta de hasta 1 MiB."""
    url = remote_url(rel_dir.rstrip("/") + "/")
    with _open(url, "PROPFIND", {"Depth": "1"}) as r:
        body = r.read(MAX_LISTING_BYTES + 1)
    if len(body) > MAX_LISTING_BYTES:
        raise NoNetwork("el listado supera el tope de 1 MiB")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as e:
        raise BadContent("el listado no es XML válido") from e
    out: list[tuple[str, int]] = []
    for resp in root.iter(f"{DAV}response"):
        href = resp.findtext(f"{DAV}href") or ""
        if resp.find(f".//{DAV}collection") is not None:
            continue
        name = urllib.parse.unquote(href.rstrip("/").rsplit("/", 1)[-1])
        if not SAFE_NAME.match(name):
            raise BadContent(f"nombre no seguro en el listado: {name!r}")
        size = resp.findtext(f".//{DAV}getcontentlength")
        if size is None or not size.isdigit():
            raise BadContent(f"el listado no trae el tamaño de {name!r}")
        out.append((name, int(size)))
    return sorted(out)


def _is_valid_mp4(head: bytes) -> bool:
    return len(head) >= 8 and head[4:8] == b"ftyp"


def _is_valid_csv(head: bytes) -> bool:
    return bool(head) and b"\x00" not in head[:1024]


def download(rel: str, dest: Path, *, kind: str, limit: int, budget: int) -> tuple[str, int]:
    """Baja `rel` a `dest` (vía `.part`); devuelve (sha256, bytes). `limit`: tope del fichero; `budget`: bytes que quedan."""
    check_rel(rel)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, n = hashlib.sha256(), 0
    try:
        with _open(remote_url(rel)) as r, part.open("wb") as f:
            ctype = str(r.headers.get("Content-Type", "")).lower()
            if ctype.startswith("text/html"):
                raise BadContent("la respuesta es HTML (página intermedia o pide sesión)")
            first = True
            while True:
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                if first:
                    first = False
                    if kind == "mp4" and not _is_valid_mp4(chunk):
                        raise BadContent(f"{rel}: los bytes 4-8 no son 'ftyp' (no es un MP4)")
                    if kind == "csv" and not _is_valid_csv(chunk):
                        raise BadContent(f"{rel}: no parece texto")
                n += len(chunk)
                if n > limit:
                    raise NoNetwork(f"{rel}: supera el tope de {limit} bytes por fichero")
                if n > budget:
                    raise NoNetwork(f"{rel}: supera el tope total de la descarga")
                h.update(chunk)
                f.write(chunk)
            if first:
                raise BadContent(f"{rel}: respuesta vacía")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)
    return h.hexdigest(), n


def local_digest(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def expected_entries(datasets_json: Path) -> dict[str, str]:
    """`{nombre: sha256}` de `decorte-playsports-hits.files` con SHA anotado."""
    data = json.loads(datasets_json.read_text())
    for d in data["datasets"]:
        if d["id"] == DATASET_ID:
            return {f["name"]: f["sha256"] for f in d.get("files", []) if f.get("sha256")}
    return {}


def _load_fetch(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        return {e["name"]: e for e in json.loads(path.read_text())["files"]}
    except (ValueError, KeyError, TypeError):
        return {}


def _write_fetch(path: Path, entries: dict[str, dict]) -> None:
    files = [entries[k] for k in sorted(entries)]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"files": files}, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def inventory_block(entries: dict[str, dict]) -> list[dict]:
    """Entradas de `datasets.json` para los MP4: sólo nombre, bytes y SHA-256 (nada más de Decorte)."""
    return [
        {"bytes": e["bytes"], "name": e["name"], "role": "rally", "sha256": e["sha256"]}
        for _, e in sorted(entries.items())
        if e["name"].startswith("rallies/")
    ]


def _within(total: int) -> bool:
    return abs(total - EXPECTED_BYTES) <= BYTES_TOL * EXPECTED_BYTES


def _fetch_one(out: Path, rel: str, kind: str, want: str | None, entries: dict[str, dict], budget: int) -> int:
    """Baja (o reaprovecha) un fichero y lo verifica contra `want`. Devuelve los bytes nuevos descargados."""
    dest = out / rel
    prev = entries.get(rel)
    if dest.is_file() and prev is not None and local_digest(dest)[0] == prev["sha256"]:
        digest, size, fresh = prev["sha256"], prev["bytes"], 0
    else:
        limit = MAX_FILE_BYTES if kind == "mp4" else MAX_LISTING_BYTES * 8
        digest, size = download(rel, dest, kind=kind, limit=limit, budget=budget)
        fresh = size
    if want is not None and want != digest:
        dest.unlink(missing_ok=True)
        entries.pop(rel, None)
        raise HashMismatch(f"{rel}: SHA-256 {digest} != anotado {want}")
    entries[rel] = {"bytes": size, "name": rel, "sha256": digest}
    return fresh


def run(out: Path, datasets_json: Path, inventory: bool = False) -> int:
    want = expected_entries(datasets_json)
    fetch_json = out / "fetch.json"
    entries = _load_fetch(fetch_json)
    out.mkdir(parents=True, exist_ok=True)
    spent = 0
    try:
        for rel in (*META_FILES, README):
            try:
                spent += _fetch_one(out, rel, "csv", want.get(rel), entries, MAX_TOTAL_BYTES - spent)
            except NoNetwork as e:
                if rel != README:
                    raise
                print(f"aviso: no se pudo bajar {README}: {e}", file=sys.stderr)
            _write_fetch(fetch_json, entries)
        listing = list_dir("rallies")
        mp4 = [(n, s) for n, s in listing if n.lower().endswith(".mp4")]
        if len(mp4) != EXPECTED_MP4 or not _within(sum(s for _, s in mp4)):
            raise BadContent(
                f"el listado trae {len(mp4)} MP4 y {sum(s for _, s in mp4)} bytes; "
                f"se esperaban {EXPECTED_MP4} y {EXPECTED_BYTES} +-{BYTES_TOL:.0%}"
            )
        for name, _size in mp4:
            rel = f"rallies/{name}"
            spent += _fetch_one(out, rel, "mp4", want.get(rel), entries, MAX_TOTAL_BYTES - spent)
            _write_fetch(fetch_json, entries)
        total = sum(e["bytes"] for k, e in entries.items() if k.startswith("rallies/"))
        n_mp4 = sum(1 for k in entries if k.startswith("rallies/"))
        if n_mp4 != EXPECTED_MP4 or not _within(total):
            raise BadContent(f"{n_mp4} MP4 y {total} bytes descargados; se esperaban {EXPECTED_MP4} y {EXPECTED_BYTES}")
    except HashMismatch as e:
        _write_fetch(fetch_json, entries)
        print(f"FAIL: {e}; fichero borrado", file=sys.stderr)
        return EXIT_HASH
    except BadContent as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return EXIT_SESSION
    except NoNetwork as e:
        print(f"sin red: {e}", file=sys.stderr)
        return EXIT_NET
    _write_fetch(fetch_json, entries)
    for rel in (*META_FILES, README):
        if rel in entries:
            e = entries[rel]
            print(f"{e['sha256']}  {e['bytes']}  {rel}")
    print(f"{n_mp4} MP4, {total} bytes")
    if inventory:
        print(json.dumps(inventory_block(entries), indent=1, sort_keys=True))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "decorte")
    ap.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    ap.add_argument("--inventory", action="store_true", help="imprime el bloque `files` de los MP4 para datasets.json")
    a = ap.parse_args(argv)
    return run(a.out, a.datasets_json, inventory=a.inventory)


if __name__ == "__main__":
    sys.exit(main())
