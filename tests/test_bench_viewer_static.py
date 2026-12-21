"""T-273: comprobaciones sin navegador de la página `web/bench_viewer/` (SC7 página, SC13)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from padel.bench import viewer

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "web" / "bench_viewer"
PAGE_FILES = ("index.html", "viewer.js", "viewer.css")
FORBIDDEN = ("<img", "data:image", "<canvas", "getimagedata", "todataurl", "toblob", "new blob", "download",
             "http://", "https://", "fetch(", "xmlhttprequest", "websocket", "eventsource", "sendbeacon", "import(",
             'type="module"', "<base")
PROTOCOL_RELATIVE = re.compile(r"""(?:\bsrc|\bhref)\s*=\s*["']?\s*//|url\(\s*["']?\s*//""")


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.refs += [v for k, v in attrs if k in ("src", "href") and v is not None]


def test_sc7_pagina_sin_pixeles_ni_red():
    files = sorted(p for p in PAGE.rglob("*") if p.is_file())
    assert [p.name for p in files] == sorted(PAGE_FILES)  # nada más en la carpeta (ni imágenes)
    for p in files:
        txt = p.read_text(encoding="utf-8").lower()
        for bad in FORBIDDEN:
            assert bad not in txt, (p.name, bad)
        assert not PROTOCOL_RELATIVE.search(txt), p.name
    parser = _Refs()
    parser.feed((PAGE / "index.html").read_text(encoding="utf-8"))
    assert "viewer.css" in parser.refs and "viewer.js" in parser.refs
    for ref in parser.refs:
        assert ref == "data:," or (not ref.startswith(("/", "data:", "blob:")) and ":" not in ref
                                   and (PAGE / ref).is_file()), ref


def viewer_constants() -> dict:
    js = (PAGE / "viewer.js").read_text(encoding="utf-8")
    block = js[js.index("// <viewer-constants>"):js.index("// </viewer-constants>")]
    return json.loads(block[block.index("const VIEWER =") + len("const VIEWER ="):block.rindex(";")])


def test_sc13_constantes_iguales_a_las_de_python():
    c = viewer_constants()
    assert c["SCHEMA"] == viewer.SCHEMA
    assert c["CLASS_LABELS"] == viewer.CLASS_LABELS
    assert c["CODE_LABELS"] == viewer.CODE_LABELS
    assert set(c["CODE_LABELS"]) == set(viewer.CODES)
    assert set(c["CLASS_LABELS"]) == set(viewer.FAILURE_KINDS)
    assert isinstance(c["TIME_DECIMALS"], int) and isinstance(c["DIST_DECIMALS"], int)
    assert 0 < c["RATIO_TOLERANCE"] < 0.1


def test_la_pagina_no_clasifica():
    """La regla vive en Python: ni `viewer.js` compara con τ ni calcula distancias (sólo posiciones de dibujo)."""
    js = (PAGE / "viewer.js").read_text(encoding="utf-8")
    for bad in ("hypot", "Math.sqrt", "<= tau", "> tau", "d_px <", "d_px >"):
        assert bad not in js, bad
