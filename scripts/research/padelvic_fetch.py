"""Descarga y verificación del mocap BVH de PadelVic para T-039 (único script de T-039 con red).

Licencia: PadelVic es «research only» (`docs/research/LICENSE_AUDIT.md`). El fichero baja a `datasets/padelvic/`
(ignorado por git); en el repo sólo van agregados (SHA-256, tamaños, cifras derivadas).

Origen: README de UPC-ViRVIG/PadelVic, commit `7ab7f482f3f4ea10c8c7b7f60f5195411ee4eb6e` (2024-01-27; es el auditado),
fila «Motion Capture ... One player, all games, 183 MB». `MOCAP_URL` es ese enlace tal cual; `normalize_url` lo pasa a
descarga directa (`dl=1`) conservando el resto de la consulta (`rlkey`).

- Sólo `https` y sólo `www.dropbox.com`, `dropbox.com`, `dl.dropboxusercontent.com` y `*.dl.dropboxusercontent.com`,
  también tras redirecciones.
- Descarga en bloques de 1 MiB a `<destino>.part` con SHA-256 y bytes al vuelo, tope 1 GiB; luego se renombra.
- Contenido que no es BVH (`HIERARCHY`) ni zip (`PK\\x03\\x04`), o `Content-Type: text/html` -> se borra, código 2.
- Sin red, HTTP >= 400 o host no permitido -> código 4.
- Un zip nunca se extrae: se lista con `zipfile` y de cada miembro `.bvh` se calculan nombre, tamaño y SHA-256 en memoria.
- SHA esperado: `research/inventory/datasets.json` (`padelvic.files`, entrada con `"role": "mocap"`). Sin él (primera
  ejecución) se escribe `fetch.json` y se imprime `<sha256>  <bytes>  <nombre>` (código 0); si no coincide, se borra el
  fichero y código 3.
- `--verify-only` no usa la red: hashea el fichero local y aplica la misma comparación.

Uso: `python scripts/research/padelvic_fetch.py [--verify-only] [--out datasets/padelvic]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOCAP_URL = "https://www.dropbox.com/scl/fi/sl5hdlr6bal69v2acdbei/bvh.zip?rlkey=13ttllqg65ayoujhozpy75yzd&dl=0"
EXIT_OK, EXIT_SESSION, EXIT_HASH, EXIT_NET = 0, 2, 3, 4
MAX_BYTES = 1 << 30  # tope de la descarga: 1 GiB
MAX_UNZIPPED = 2 << 30  # tope de lo descomprimido en memoria al listar un zip: 2 GiB
CHUNK = 1 << 20
HOSTS = ("www.dropbox.com", "dropbox.com", "dl.dropboxusercontent.com")
HOST_SUFFIX = ".dl.dropboxusercontent.com"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class NoNetwork(Exception):
    pass


class BadContent(Exception):
    pass


def normalize_url(url: str) -> str:
    """Fija `dl=1` conservando el resto de la consulta (`rlkey`...) y su orden."""
    p = urllib.parse.urlparse(url)
    q = urllib.parse.parse_qsl(p.query, keep_blank_values=True)
    out, seen = [], False
    for k, v in q:
        if k == "dl":
            if not seen:
                out.append(("dl", "1"))
            seen = True
        else:
            out.append((k, v))
    if not seen:
        out.append(("dl", "1"))
    return urllib.parse.urlunparse(p._replace(query=urllib.parse.urlencode(out)))


def _check_url(url: str) -> None:
    p = urllib.parse.urlparse(url)
    host = p.hostname or ""
    ok = host in HOSTS or (host.endswith(HOST_SUFFIX) and len(host) > len(HOST_SUFFIX))
    if p.scheme != "https" or not ok:
        raise NoNetwork(f"host no permitido: {p.hostname}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Sigue redirecciones sólo si el destino sigue en https y en la lista de hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _raw_open(url: str):
    opener = urllib.request.build_opener(_NoRedirect)
    return opener.open(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60)


def _open(url: str):
    _check_url(url)
    try:
        r = _raw_open(url)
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


def _is_valid_head(head: bytes) -> bool:
    return head.startswith((b"HIERARCHY", b"PK\x03\x04"))


def file_name(url: str) -> str:
    name = Path(urllib.parse.urlparse(url).path).name
    if not SAFE_NAME.match(name):
        raise SystemExit(f"nombre de fichero no seguro en la URL: {name!r}")
    return name


def download(url: str, part: Path) -> tuple[str, int]:
    """Baja a `part`; devuelve (sha256, bytes). Lanza BadContent o NoNetwork (y borra `part`)."""
    h, n = hashlib.sha256(), 0
    try:
        with _open(url) as r, part.open("wb") as f:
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
                    if not _is_valid_head(chunk):
                        raise BadContent("los primeros bytes no son BVH (HIERARCHY) ni zip (PK)")
                n += len(chunk)
                if n > MAX_BYTES:
                    raise NoNetwork(f"supera el tope de {MAX_BYTES} bytes")
                h.update(chunk)
                f.write(chunk)
            if first:
                raise BadContent("respuesta vacía")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return h.hexdigest(), n


def local_digest(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def zip_members(path: Path) -> list[dict]:
    """Lista los `.bvh` de un zip sin extraerlo: nombre (sólo dato), tamaño y SHA-256 leyendo en memoria."""
    out: list[dict] = []
    try:
        with zipfile.ZipFile(path) as z:
            infos = sorted((i for i in z.infolist() if i.filename.lower().endswith(".bvh")), key=lambda i: i.filename)
            if sum(i.file_size for i in infos) > MAX_UNZIPPED:
                raise BadContent("el zip descomprimido supera el tope")
            for i in infos:
                h, n = hashlib.sha256(), 0
                with z.open(i) as f:
                    for chunk in iter(lambda: f.read(CHUNK), b""):
                        h.update(chunk)
                        n += len(chunk)
                out.append({"name": i.filename, "bytes": n, "sha256": h.hexdigest()})
    except zipfile.BadZipFile as e:
        raise BadContent("zip corrupto") from e
    return out


def expected_sha(datasets_json: Path) -> str | None:
    data = json.loads(datasets_json.read_text())
    for d in data["datasets"]:
        if d["id"] == "padelvic":
            for f in d.get("files", []):
                if f.get("role") == "mocap":
                    return f["sha256"]
    return None


def run(out: Path, datasets_json: Path, url: str = MOCAP_URL, verify_only: bool = False) -> int:
    url = normalize_url(url)
    mocap = out / "mocap"
    name = file_name(url)
    dest = mocap / name
    if verify_only:
        if not dest.is_file():
            print(f"no existe {dest}", file=sys.stderr)
            return EXIT_NET
        with dest.open("rb") as f:
            head = f.read(16)
        if not _is_valid_head(head):
            dest.unlink()
            print("FAIL: el fichero no es BVH ni zip; borrado", file=sys.stderr)
            return EXIT_SESSION
    else:
        mocap.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        try:
            digest, size = download(url, part)
        except BadContent as e:
            print(f"FAIL: {e}", file=sys.stderr)
            return EXIT_SESSION
        except NoNetwork as e:
            print(f"sin red: {e}", file=sys.stderr)
            return EXIT_NET
        os.replace(part, dest)
    digest, size = local_digest(dest)
    report: dict = {"bytes": size, "name": name, "sha256": digest}
    try:
        if dest.read_bytes()[:2] == b"PK":
            report["members"] = zip_members(dest)
    except BadContent as e:
        dest.unlink()
        print(f"FAIL: {e}; fichero borrado", file=sys.stderr)
        return EXIT_SESSION
    want = expected_sha(datasets_json)
    if want is not None and want != digest:
        dest.unlink()
        print(f"FAIL {name}: SHA-256 {digest} != anotado {want}; fichero borrado", file=sys.stderr)
        return EXIT_HASH
    (mocap / "fetch.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"{digest}  {size}  {name}")
    if want is None:
        print("primera ejecución: copia estas cifras a research/inventory/datasets.json (padelvic.files)")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "padelvic")
    ap.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    ap.add_argument("--verify-only", action="store_true", help="sin red: hashea el fichero local")
    a = ap.parse_args(argv)
    return run(a.out, a.datasets_json, verify_only=a.verify_only)


if __name__ == "__main__":
    sys.exit(main())
