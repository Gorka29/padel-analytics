"""Descarga y verificación de los ficheros de PadelTracker100 necesarios para T-234 (único script con red).

- Guarda las respuestas de la API de Zenodo de las versiones 17020011 y 14653706 tal cual.
- Descarga de 17020011 sólo `labels.zip`, `scripts.zip` y los ficheros que no sean vídeo ni
  `padel-data-labels` (el notebook, si es un fichero aparte). De 14653706 nunca se descarga nada.
- `labels.zip` con SHA-256 distinto del de `research/inventory/datasets.json` -> se borra y código 3.
- Sin red / rate limit / 404 -> código 4.
- No extrae ningún zip.

Uso: `python scripts/research/pt100_fetch.py [--out datasets/pt100]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ("17020011", "14653706")
API = "https://zenodo.org/api/records/{}"
ALLOWED_HOST = "zenodo.org"
EXIT_OK, EXIT_HASH, EXIT_NET = 0, 3, 4
# Se descargan de 17020011 sólo estos (no vídeo; mismo registro y licencia). Cualquier otro nombre se omite.
WANTED_SUFFIXES = (".zip", ".ipynb")
SKIP_NAMES = ("padel-data-labels.zip",)


class NoNetwork(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Sigue redirecciones sólo si el destino sigue siendo https://zenodo.org."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" or p.hostname != ALLOWED_HOST:
        raise NoNetwork(f"host no permitido: {p.hostname}")


def _open(url: str):
    _check_url(url)
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        return opener.open(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60)
    except (urllib.error.URLError, OSError) as e:  # incluye HTTPError, timeouts, DNS
        raise NoNetwork(f"sin red o respuesta de error: {type(e).__name__}") from e


def get_json(url: str) -> bytes:
    with _open(url) as r:
        return r.read()


def download(url: str, dest: Path) -> None:
    with _open(url) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_of(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_labels_sha(datasets_json: Path) -> str:
    data = json.loads(datasets_json.read_text())
    for d in data["datasets"]:
        if d["id"] == "padeltracker100":
            for f in d["files"]:
                if f["name"] == "labels.zip":
                    return f["sha256"]
    raise SystemExit("labels.zip no figura en datasets.json")


def _file_url(rec: dict, f: dict) -> str:
    return f.get("links", {}).get("self") or f"https://zenodo.org/api/records/{rec['id']}/files/{f['key']}/content"


def run(out: Path, datasets_json: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "zenodo").mkdir(exist_ok=True)
    want = expected_labels_sha(datasets_json)
    try:
        recs: dict[str, dict] = {}
        for rid in RECORDS:
            raw = get_json(API.format(rid))
            (out / "zenodo" / f"{rid}.json").write_bytes(raw)
            recs[rid] = json.loads(raw)
        current = recs[RECORDS[0]]
        report: dict = {"record": RECORDS[0], "files": []}
        for f in sorted(current.get("files", []), key=lambda x: x["key"]):
            name = f["key"]
            if name in SKIP_NAMES or not name.endswith(WANTED_SUFFIXES):
                continue
            if "/" in name or name.startswith("."):
                continue  # nombre sospechoso: nunca se escribe fuera de `out`
            dest = out / name
            download(_file_url(current, f), dest)
            sha, md5 = sha256_of(dest), md5_of(dest)
            api_md5 = str(f.get("checksum", "")).removeprefix("md5:")
            entry = {
                "name": name,
                "bytes": dest.stat().st_size,
                "api_bytes": f.get("size"),
                "sha256": sha,
                "md5": md5,
                "md5_api": api_md5,
                "md5_ok": md5 == api_md5,
                "url": _file_url(current, f),
            }
            report["files"].append(entry)
            if name == "labels.zip" and sha != want:
                dest.unlink()
                print(f"FAIL labels.zip: SHA-256 {sha} != esperado {want}; fichero borrado", file=sys.stderr)
                return EXIT_HASH
            if not entry["md5_ok"]:
                dest.unlink()
                print(f"FAIL {name}: md5 {md5} != el de la API {api_md5}; fichero borrado", file=sys.stderr)
                return EXIT_NET
    except NoNetwork as e:
        print(f"sin red: {e}", file=sys.stderr)
        return EXIT_NET
    if not any(e["name"] == "labels.zip" for e in report["files"]):
        print("labels.zip no figura en el registro", file=sys.stderr)
        return EXIT_NET
    (out / "fetch.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "pt100")
    ap.add_argument("--datasets-json", type=Path, default=ROOT / "research" / "inventory" / "datasets.json")
    a = ap.parse_args(argv)
    return run(a.out, a.datasets_json)


if __name__ == "__main__":
    sys.exit(main())
