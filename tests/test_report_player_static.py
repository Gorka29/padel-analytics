"""T-053: comprobaciones sin navegador del reproductor web del informe (`web/report_player/`) y del extra `e2e`."""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import tomllib
from html.parser import HTMLParser
from pathlib import Path

from report_scenarios import report_text
from webm import write_webm

from padel import court
from padel.analytics import play_map, report, report_md, report_view
from padel.analytics.report_md import report_markdown

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("license_gate", ROOT / "scripts/harness/license_gate.py")
license_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(license_gate)


def test_sc_g5_playwright_only_in_e2e_extra():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = meta["optional-dependencies"]
    assert any(r.lower().startswith("playwright") for r in extras["e2e"])
    assert not any(r.lower().startswith("playwright") for r in meta["dependencies"])
    assert not any(r.lower().startswith("playwright") for r in extras["dev"])
    assert "e2e" in license_gate.EXTRAS


# --------------------------------------------------------------------------------------------------------------
# SC-G4: escritor WebM leído con un lector EBML mínimo e independiente
# --------------------------------------------------------------------------------------------------------------

MASTERS = {"18538067", "114D9B74", "4DBB", "1549A966", "1654AE6B", "AE", "E0", "1C53BB6B", "BB", "B7", "1F43B675",
           "1A45DFA3"}


def _read_id(buf: bytes, p: int) -> tuple[str, int]:
    first = buf[p]
    n = 1
    while not first & (0x80 >> (n - 1)):
        n += 1
    return buf[p:p + n].hex().upper(), p + n


def _read_size(buf: bytes, p: int) -> tuple[int, int]:
    first = buf[p]
    n = 1
    while not first & (0x80 >> (n - 1)):
        n += 1
    v = first & (0xFF >> n)
    for b in buf[p + 1:p + n]:
        v = (v << 8) | b
    return v, p + n


def parse_ebml(buf: bytes, start: int = 0, end: int | None = None) -> list[dict]:
    """Lista de `{id, offset, data|children}` con el desplazamiento absoluto del ID de cada elemento."""
    end = len(buf) if end is None else end
    out, p = [], start
    while p < end:
        off = p
        eid, p = _read_id(buf, p)
        size, p = _read_size(buf, p)
        node = {"id": eid, "offset": off}
        if eid in MASTERS:
            node["children"] = parse_ebml(buf, p, p + size)
        else:
            node["data"] = buf[p:p + size]
        out.append(node)
        p += size
    assert p == end
    return out


def find(nodes, eid):
    return [n for n in nodes if n["id"] == eid]


def _uint_of(node) -> int:
    return int.from_bytes(node["data"], "big")


def test_sc_g4_webm_writer_roundtrip(tmp_path):
    n = 60
    chunks = [(bytes([i]) * 7, i % 25 == 0) for i in range(n)]
    f1, f2 = tmp_path / "a.webm", tmp_path / "b.webm"
    write_webm(f1, chunks, 64, 48, 25.0, n)
    write_webm(f2, chunks, 64, 48, 25.0, n)
    raw = f1.read_bytes()
    assert raw == f2.read_bytes()

    top = parse_ebml(raw)
    assert [t["id"] for t in top] == ["1A45DFA3", "18538067"]
    assert find(find(top, "1A45DFA3")[0]["children"], "4282")[0]["data"] == b"webm"
    seg = find(top, "18538067")[0]
    kids = seg["children"]
    seg_data0 = seg["offset"] + 4 + 8  # ID de 4 bytes + tamaño de 8 bytes

    info = find(kids, "1549A966")[0]["children"]
    assert struct.unpack(">d", find(info, "4489")[0]["data"])[0] == 2400.0
    assert _uint_of(find(info, "2AD7B1")[0]) == 1_000_000

    entry = find(find(kids, "1654AE6B")[0]["children"], "AE")[0]["children"]
    assert find(entry, "86")[0]["data"] == b"V_VP8"
    video = find(entry, "E0")[0]["children"]
    assert (_uint_of(find(video, "B0")[0]), _uint_of(find(video, "BA")[0])) == (64, 48)
    assert _uint_of(find(entry, "23E383")[0]) == 40_000_000

    clusters = find(kids, "1F43B675")
    assert [_uint_of(find(c["children"], "E7")[0]) for c in clusters] == [0, 1000, 2000]
    frame = 0
    for ci, c in enumerate(clusters):
        blocks = find(c["children"], "A3")
        assert len(blocks) == (25 if ci < 2 else 10)
        for k, b in enumerate(blocks):
            d = b["data"]
            assert d[0] == 0x81
            assert struct.unpack(">h", d[1:3])[0] == 40 * k
            assert d[3] == (0x80 if k == 0 else 0x00)
            assert d[4:] == bytes([frame]) * 7
            frame += 1
    assert frame == n

    # Cada posición (relativa a los datos de Segment) cae en el ID esperado.
    targets = {}
    for seek in find(find(kids, "114D9B74")[0]["children"], "4DBB"):
        sid = find(seek["children"], "53AB")[0]["data"].hex().upper()
        pos = _uint_of(find(seek["children"], "53AC")[0])
        assert len(find(seek["children"], "53AC")[0]["data"]) == 8
        targets[sid] = pos
    assert set(targets) == {"1549A966", "1654AE6B", "1C53BB6B"}
    for sid, pos in targets.items():
        assert raw[seg_data0 + pos:seg_data0 + pos + 4].hex().upper() == sid

    cues = find(find(kids, "1C53BB6B")[0]["children"], "BB")
    assert len(cues) == 3
    for cue, cl in zip(cues, clusters, strict=True):
        assert _uint_of(find(cue["children"], "B3")[0]) == _uint_of(find(cl["children"], "E7")[0])
        tp = find(cue["children"], "B7")[0]["children"]
        assert _uint_of(find(tp, "F7")[0]) == 1
        pos = _uint_of(find(tp, "F1")[0])
        assert seg_data0 + pos == cl["offset"]
        assert raw[seg_data0 + pos:seg_data0 + pos + 4].hex().upper() == "1F43B675"


# --------------------------------------------------------------------------------------------------------------
# SC-G1…SC-G3: los ficheros de la página (sin navegador)
# --------------------------------------------------------------------------------------------------------------

PAGE = ROOT / "web" / "report_player"
PAGE_FILES = ("index.html", "player.js", "player.css")


def page_files(base: Path) -> list[Path]:
    return sorted(p for p in base.rglob("*") if p.is_file())


def count_urls(base: Path) -> int:
    n = 0
    for p in page_files(base):
        txt = p.read_text(encoding="utf-8", errors="replace").lower()
        n += txt.count("http://") + txt.count("https://")
    return n


def test_sc_g1_no_http_urls_in_page_files():
    assert all((PAGE / f).is_file() for f in PAGE_FILES)
    assert count_urls(PAGE) == 0


def test_sc_g1_scanner_detects_urls(tmp_path):
    (tmp_path / "x.svg").write_text('<svg xmlns="HTTPS://x"/>', encoding="utf-8")
    assert count_urls(tmp_path) == 1


FORBIDDEN = ("fetch(", "xmlhttprequest", "websocket", "eventsource", "sendbeacon", "import(", 'type="module"',
             "<base")
PROTOCOL_RELATIVE = re.compile(r"""(?:\bsrc|\bhref)\s*=\s*["']?\s*//|url\(\s*["']?\s*//""")


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.refs += [v for k, v in attrs if k in ("src", "href") and v is not None]


def test_sc_g2_no_network_apis_and_only_local_references():
    for p in page_files(PAGE):
        txt = p.read_text(encoding="utf-8").lower()
        for bad in FORBIDDEN:
            assert bad not in txt, (p.name, bad)
        assert not PROTOCOL_RELATIVE.search(txt), p.name
    parser = _Refs()
    parser.feed((PAGE / "index.html").read_text(encoding="utf-8"))
    assert parser.refs, "index.html debe cargar player.css y player.js"
    for ref in parser.refs:
        assert ref == "data:," or (not ref.startswith(("/", "data:", "blob:")) and ":" not in ref
                                   and (PAGE / ref).is_file()), ref
    assert "player.css" in parser.refs and "player.js" in parser.refs


def _md_constants() -> dict:
    js = (PAGE / "player.js").read_text(encoding="utf-8")
    start = js.index("// <md-constants>")
    end = js.index("// </md-constants>")
    block = js[start:end]
    body = block[block.index("const MD =") + len("const MD ="):block.rindex(";")]
    return json.loads(body)


def map_constants() -> dict:
    """Bloque `<map-constants>` de `player.js` (T-284) leído como JSON."""
    js = (PAGE / "player.js").read_text(encoding="utf-8")
    block = js[js.index("// <map-constants>"):js.index("// </map-constants>")]
    return json.loads(block[block.index("const MAP =") + len("const MAP ="):block.rindex(";")])


def test_sc9_map_constants():
    m = map_constants()
    # T-305: la frase de un jugador sin mapa sale de `PLAY_UNAVAILABLE` (constantes del Markdown)
    assert "UNAVAILABLE" not in m
    assert "player_absent" in report_md.PLAY_UNAVAILABLE
    assert set(report_md.PLAY_UNAVAILABLE) <= set(report.REASONS)
    # el único motivo que `match_report` pone en /players/P/occupancy
    miss = {e["path"]: e["reason"] for e in json.loads(report_text("R3"))["missing"]}
    assert miss["/players/P2/occupancy"] == "player_absent"
    low, high = m["COLOR_LOW"], m["COLOR_HIGH"]
    assert len(low) == len(high) == 3
    assert all(isinstance(c, int) and 0 <= c <= 255 for c in low + high)
    assert all(h <= lo for h, lo in zip(high, low, strict=True))  # a más segundos, nunca más claro
    assert low != high
    assert isinstance(m["GRID_DECIMALS"], int) and not isinstance(m["GRID_DECIMALS"], bool)
    assert m["GRID_DECIMALS"] >= 0
    assert m["SCOPE"] and m["NOTE"] and m["EMPTY"] and m["TITLE"]
    assert (m["LEGEND_STEPS"], m["LEGEND_MIN_GAP"]) == (5, 0.18)  # T-310
    assert m["SCOPE"] == "Segundos en cada celda (misma escala para los cuatro):"


def test_sc18_page_court_lines_are_court_lines():
    page = map_constants()["COURT"]
    assert abs(page["WIDTH"] - court.COURT_WIDTH) <= 1e-9 and abs(page["LENGTH"] - court.COURT_LENGTH) <= 1e-9
    assert len(page["LINES"]) == len(court.COURT_LINES) == 8
    for got, want in zip(page["LINES"], court.COURT_LINES, strict=True):
        worst = max(abs(g - w) for gp, wp in zip(got, want, strict=True) for g, w in zip(gp, wp, strict=True))
        assert worst <= 1e-9, (got, want)


def test_sc_g3_md_constants_equal_report_md():
    md = _md_constants()
    assert md["DASH"] == report_md.DASH
    assert md["DECIMALS"] == report_md.DECIMALS
    assert md["PLAYER_HEADER"] == list(report_md.PLAYER_HEADER)
    assert md["TEAM_HEADER"] == list(report_md.TEAM_HEADER)
    assert md["SHOT_HEADER"] == list(report_md.SHOT_HEADER)
    assert md["ZONES_HEADER"] == list(report_md.ZONES_HEADER)
    assert md["ZONES_KEYS"] == [list(k) for k in report_md.ZONES_KEYS]
    assert md["ZONES_CAPTION"] == report_md.ZONES_CAPTION
    assert md["PLAY_CAPTION"] == report_md.PLAY_CAPTION
    assert md["PLAY_SOURCE_LABELS"] == report_md.PLAY_SOURCE_LABELS
    assert tuple(md["PLAY_SOURCE_LABELS"]) == play_map.PLAY_SOURCES
    assert md["PLAY_AUTO"] == report_md.PLAY_AUTO
    assert md["PLAY_UNAVAILABLE"] == report_md.PLAY_UNAVAILABLE
    assert md["PLAY_HEADER"] == list(report_md.PLAY_HEADER)
    assert md["PLAY_OLD_SCHEMA"] == report_md.PLAY_OLD_SCHEMA
    r2 = report_markdown(json.loads(report_text("R2"))).splitlines()
    r5 = report_markdown(json.loads(report_text("R5"))).splitlines()
    assert md["WE_TITLE"] == report_md.WE_TITLE
    assert md["WE_HEADER"] == list(report_md.WE_HEADER)
    assert md["UNATTRIBUTED_LABELS"] == [[k, v] for k, v in report_md.UNATTRIBUTED_LABELS.items()]
    assert md["WE_NOTE_TAIL"] == report_md.WE_NOTE_TAIL
    assert md["WE_UNAVAILABLE"] == report_md.WE_UNAVAILABLE
    assert list(md["WE_UNAVAILABLE"]) == list(report_md.WE_UNAVAILABLE)
    assert md["WE_SCHEMA_10"] == report_md.WE_SCHEMA_10
    assert md["BALL_NONE"] == report_view.BALL_NONE and md["BALL_NONE"] in r2
    assert md["BALL_WHOLE"] == report_view.BALL_WHOLE
    assert md["WINNERS_NOT_MARKS"] == report_view.WINNERS_NOT_MARKS
    assert md["LOW"] == report_view.LOW
    assert md["NO_PRESENCE"] == report_md.NO_PRESENCE and md["NO_PRESENCE"] in r5


SUMMARY_NAMES = (
    "SUMMARY_TITLE", "SUMMARY_PLAY", "SUMMARY_WHOLE", "DISTANCE_ONE", "DISTANCE_SOME", "DISTANCE_ALL",
    "DISTANCE_ITEM", "ATTACK_ONE", "ATTACK_SIMILAR", "NO_DISTANCE", "NO_ATTACK", "NO_SUMMARY", "WHY_OLD", "WHY_MIXED",
    "WHY_NO_DISTANCE", "WHY_NO_ATTACK", "WHY_UNRELIABLE", "SIMILAR_DISTANCE", "SIMILAR_ATTACK", "ROUNDING",
)


def test_t321_tactics_texts_versions_and_phrases_equal_python():
    md = _md_constants()
    for name in ("TACTICS_TITLE", "TACTICS_PLAYERS_NOTE", "TACTICS_TEAMS_NOTE", "TACTICS_WINDOW_NOTE"):
        assert md[name] == getattr(report_md, name), name
    assert md["TACTICS_PLAYER_HEADER"] == list(report_md.TACTICS_PLAYER_HEADER)
    assert md["TACTICS_TEAM_HEADER"] == list(report_md.TACTICS_TEAM_HEADER)
    for name in ("TACTICS_PLAYER_KEYS", "TACTICS_TEAM_KEYS"):
        assert md[name] == json.loads(json.dumps(getattr(report_md, name))), name
    assert md["OLD_LISTS"] == report_view.OLD_LISTS
    assert md["BASIC_VERSIONS"] == list(report_view.BASIC_VERSIONS)
    assert md["NO_DATA_PHRASES"] == report_view.NO_DATA_PHRASES
    assert md["TEAM_NO_DATA_PHRASES"] == report_view.TEAM_NO_DATA_PHRASES


def test_t310_summary_texts_and_limits_equal_report_view():
    md = _md_constants()
    assert {k: md[k] for k in SUMMARY_NAMES} == {k: getattr(report_view, k) for k in SUMMARY_NAMES}
    assert (report_view.SIMILAR_DISTANCE, report_view.SIMILAR_ATTACK) == (0.05, 5.0)
