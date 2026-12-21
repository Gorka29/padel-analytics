"""T-053: tests de navegador (Playwright, Chromium sin cabeza) del reproductor web del informe.

Fuera del gate (`@pytest.mark.e2e`): `.venv/bin/pytest -m e2e` (necesita el extra `e2e` y
`.venv/bin/playwright install chromium`). Sin Chromium o sin VP8 por WebCodecs los fixtures fallan; nunca se saltan.

La página se abre desde `file://` sin servidor. El vídeo de prueba se genera aquí: fotogramas sintéticos codificados
con `VideoEncoder` (VP8, WebCodecs) en el propio Chromium y empaquetados en WebM con `tests/webm.py` (sin binarios
versionados, sin ffmpeg y sin GPU). El oráculo de las tablas es `report_markdown` del mismo texto JSON que recibe la
página.
"""

from __future__ import annotations

import base64
import itertools
import json
import re
import time
from pathlib import Path

import pytest
from report_scenarios import REPORT_NAMES, WE_REPORT_NAMES, report_text
from test_report_player_static import map_constants
from webm import write_webm

from padel.analytics.report_md import (
    WE_SCHEMA_10,
    WE_TITLE,
    WE_UNAVAILABLE,
    ZONES_HEADER,
    ZONES_KEYS,
    report_markdown,
)

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "web" / "report_player" / "index.html"
VIDEO_W, VIDEO_H, VIDEO_FPS, GOP = 64, 48, 25, 25
FRAME_US = 40_000

# Codificación de los fotogramas en el propio Chromium (WebCodecs, VP8 por software).
ENCODE_JS = """
async ({n, w, h, fps, gop, frameUs}) => {
  if (typeof VideoEncoder === "undefined") return {error: "sin VideoEncoder"};
  const cfg = {codec: "vp8", width: w, height: h, framerate: fps, bitrate: 300000,
               hardwareAcceleration: "prefer-software"};
  const sup = await VideoEncoder.isConfigSupported(cfg);
  if (!sup.supported) return {error: "configuración no soportada"};
  const chunks = [];
  let failure = null;
  const enc = new VideoEncoder({
    output: (c) => {
      const b = new Uint8Array(c.byteLength);
      c.copyTo(b);
      chunks.push({b: b, ts: c.timestamp, key: c.type === "key"});
    },
    error: (e) => { failure = String(e); },
  });
  enc.configure(cfg);
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d");
  for (let i = 0; i < n; i++) {
    const g = (5 * i) % 256;
    ctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")";
    ctx.fillRect(0, 0, w, h);
    const frame = new VideoFrame(canvas, {timestamp: i * frameUs, duration: frameUs});
    enc.encode(frame, {keyFrame: i % gop === 0});
    frame.close();
    while (enc.encodeQueueSize > 50) {
      await new Promise((r) => enc.addEventListener("dequeue", r, {once: true}));
    }
    if (failure) return {error: failure};
  }
  await enc.flush();
  enc.close();
  if (failure) return {error: failure};
  let total = 0;
  for (const c of chunks) total += c.b.length;
  const all = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { all.set(c.b, off); off += c.b.length; }
  let bin = "";
  for (let i = 0; i < all.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, all.subarray(i, i + 0x8000));
  }
  return {b64: btoa(bin), sizes: chunks.map((c) => c.b.length), ts: chunks.map((c) => c.ts),
          keys: chunks.map((c) => c.key)};
}
"""


@pytest.fixture(scope="session")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        try:
            yield b
        finally:
            b.close()


@pytest.fixture(scope="session")
def report_files(tmp_path_factory) -> dict[str, Path]:
    """R1…R6 y W* escritos con `report_json` (ver `tests/report_scenarios.py`)."""
    base = tmp_path_factory.mktemp("reports")
    out = {}
    for name in (*REPORT_NAMES, *WE_REPORT_NAMES):
        out[name] = base / f"{name}.json"
        out[name].write_text(report_text(name), encoding="utf-8")
    return out


class VideoInfo:
    def __init__(self, path: Path, n_frames: int, encode_seconds: float):
        self.path = path
        self.n_frames = n_frames
        self.encode_seconds = encode_seconds


@pytest.fixture(scope="session")
def video(browser, tmp_path_factory) -> VideoInfo:
    """WebM de 64x48 a 25 fps con `meta.n_frames` de R1 (7748 -> 309,92 s), clave cada 25 fotogramas."""
    meta = json.loads(report_text("R1"))["meta"]
    assert abs(meta["fps"] - VIDEO_FPS) <= 1e-9, meta["fps"]
    assert meta["t_start_s"] == 0, meta["t_start_s"]
    n = meta["n_frames"]
    base = tmp_path_factory.mktemp("video")
    blank = base / "blank.html"
    blank.write_text("<!DOCTYPE html><title>encode</title>", encoding="utf-8")
    t0 = time.perf_counter()
    context = browser.new_context()
    try:
        page = context.new_page()
        page.goto(blank.as_uri())
        res = page.evaluate(ENCODE_JS, {"n": n, "w": VIDEO_W, "h": VIDEO_H, "fps": VIDEO_FPS, "gop": GOP,
                                        "frameUs": FRAME_US})
    finally:
        context.close()
    if "error" in res:
        pytest.fail(f"VP8 por WebCodecs no disponible en este Chromium: {res['error']}")
    sizes, ts, keys = res["sizes"], res["ts"], res["keys"]
    assert len(sizes) == n and len(ts) == n and len(keys) == n
    assert ts == [i * FRAME_US for i in range(n)]
    assert keys == [i % GOP == 0 for i in range(n)]
    raw = base64.b64decode(res["b64"])
    assert sum(sizes) == len(raw)
    chunks, off = [], 0
    for size, key in zip(sizes, keys, strict=True):
        chunks.append((raw[off:off + size], key))
        off += size
    path = base / "match.webm"
    write_webm(path, chunks, VIDEO_W, VIDEO_H, float(VIDEO_FPS), n)
    return VideoInfo(path, n, time.perf_counter() - t0)


class Probe:
    """Contexto de navegador nuevo con la página abierta y los contadores de §7 del diseño."""

    def __init__(self, browser, files: dict[str, Path]):
        self.files = files
        self.requests: list[str] = []
        self.aborted: list[str] = []
        self.websockets: list[str] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.context = browser.new_context()
        self.context.on("request", self._on_request)
        self.context.route(lambda url: not url.startswith(("file:", "blob:", "data:")), self._on_route)
        self.page = self.context.new_page()
        self.page.on("websocket", lambda ws: self.websockets.append(ws.url))
        self.page.on("console", self._on_console)
        self.page.on("pageerror", lambda e: self.page_errors.append(str(e)))

    def _on_request(self, request):
        if not request.url.startswith(("file:", "blob:", "data:")):
            self.requests.append(request.url)

    def _on_route(self, route):
        self.aborted.append(route.request.url)
        route.abort()

    def _on_console(self, msg):
        if msg.type == "error":
            self.console_errors.append(msg.text)

    def open(self, path: Path = PAGE) -> Probe:
        self.page.goto(path.as_uri())
        return self

    def close(self):
        self.context.close()

    def assert_clean(self):
        assert self.requests == [], self.requests
        assert self.aborted == [], self.aborted
        assert self.websockets == [], self.websockets
        assert self.console_errors == [], self.console_errors
        assert self.page_errors == [], self.page_errors

    # --- cargas -----------------------------------------------------------------------------------------------
    def _count(self, key: str) -> int:
        return int(self.page.evaluate(f"document.body.dataset.{key}"))

    def _load(self, selector: str, key: str, path: Path):
        n = self._count(key)
        self.page.set_input_files(selector, str(path))
        self.page.wait_for_function(f"n => Number(document.body.dataset.{key}) === n", arg=n + 1)

    def load_report(self, path: Path):
        self._load("#report-file", "reportLoads", Path(path))

    def load_video(self, path: Path):
        self._load("#video-file", "videoLoads", Path(path))

    # --- vídeo ------------------------------------------------------------------------------------------------
    def seek(self, t: float) -> float:
        """Busca `t` y devuelve `currentTime` leído tras `seeked` (el DOM de la página ya está al día)."""
        return self.page.evaluate(
            """t => new Promise((resolve, reject) => {
                 const v = document.getElementById("video");
                 const timer = setTimeout(() => reject(new Error("sin seeked")), 20000);
                 v.addEventListener("seeked", () => { clearTimeout(timer); resolve(v.currentTime); }, {once: true});
                 v.currentTime = t;
               })""",
            t,
        )

    def click_rally(self, i: int) -> float:
        """Pulsa la fila `i` de rallies y devuelve `currentTime` tras `seeked`."""
        self.page.evaluate(
            """() => {
                 const v = document.getElementById("video");
                 window.__seeked = new Promise((resolve, reject) => {
                   const timer = setTimeout(() => reject(new Error("sin seeked")), 20000);
                   v.addEventListener("seeked", () => { clearTimeout(timer); resolve(v.currentTime); },
                                      {once: true});
                 });
               }"""
        )
        self.page.locator("#rallies-table tbody tr").nth(i).click()
        return self.page.evaluate("window.__seeked")

    # --- lectura del DOM --------------------------------------------------------------------------------------
    def table(self, selector: str) -> tuple[list[str], list[list[str]]]:
        return tuple(self.page.evaluate(
            """sel => {
                 const t = document.querySelector(sel);
                 return [[...t.tHead.rows[0].cells].map(c => c.textContent),
                         [...t.tBodies[0].rows].map(r => [...r.cells].map(c => c.textContent))];
               }""",
            selector,
        ))

    def text(self, selector: str) -> str:
        return self.page.locator(selector).text_content()

    def count(self, selector: str) -> int:
        return self.page.locator(selector).count()

    def active_rows(self) -> list[int]:
        return self.page.evaluate(
            """[...document.querySelectorAll("#rallies-table tbody tr")]
                 .flatMap((r, i) => r.getAttribute("aria-current") === "true" ? [i] : [])"""
        )


@pytest.fixture
def probe(browser, report_files):
    p = Probe(browser, report_files)
    try:
        yield p.open()
    finally:
        p.close()


@pytest.fixture
def other_probe(browser, report_files):
    """Segundo contexto del mismo test (p. ej. vídeo antes que informe)."""
    p = Probe(browser, report_files)
    try:
        yield p.open()
    finally:
        p.close()


def rallies_of(name: str) -> list[dict]:
    return json.loads(report_text(name))["ball"]["rallies"]["rallies"]


# --------------------------------------------------------------------------------------------------------------
# SC-E0: autoprueba de los contadores
# --------------------------------------------------------------------------------------------------------------


def test_sc_e0_counters_are_not_vacuous(browser, report_files, tmp_path):
    blank = tmp_path / "blank.html"
    blank.write_text("<!DOCTYPE html><title>e0</title>", encoding="utf-8")
    p = Probe(browser, report_files).open(blank)
    try:
        p.page.evaluate(
            """async () => {
                 try { await fetch("https://example.invalid/x"); } catch (e) { /* esperado: abortada */ }
                 console.error("x");
               }"""
        )
        p.page.wait_for_timeout(200)
        assert len(p.requests) == 1 and "example.invalid" in p.requests[0]
        assert p.aborted == p.requests
        assert "x" in p.console_errors
        with pytest.raises(AssertionError):
            p.assert_clean()
    finally:
        p.close()


# --------------------------------------------------------------------------------------------------------------
# SC-B0: el vídeo de prueba cubre los rallies del informe
# --------------------------------------------------------------------------------------------------------------


def test_sc_b0_video_fixture_covers_report(probe, report_files, video):
    probe.load_report(report_files["R1"])
    probe.load_video(video.path)
    info = probe.page.evaluate(
        """() => { const v = document.getElementById("video");
                   return {w: v.videoWidth, d: v.duration, s: v.seekable.end(0)}; }"""
    )
    rep = json.loads(report_text("R1"))
    last_end = rep["ball"]["rallies"]["rallies"][-1]["end"]
    assert info["w"] == VIDEO_W
    assert abs(info["d"] - rep["meta"]["duration_s"]) <= 0.04, info
    assert info["s"] >= last_end, info
    assert last_end <= rep["meta"]["duration_s"]
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# (a) Tablas y notas frente a `report_markdown`
# --------------------------------------------------------------------------------------------------------------


def md_sections(md: str) -> dict[str, list[str]]:
    """Líneas de cada sección `## ` (clave `""` para lo anterior al primer `## `)."""
    out: dict[str, list[str]] = {"": []}
    cur = ""
    for line in md.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        else:
            out[cur].append(line)
    return out


def md_table(lines: list[str], k: int = 0) -> tuple[list[str], list[list[str]]]:
    """Tabla `k`-ésima (0 = la primera) de la sección: bloque contiguo de líneas `|`."""
    blocks: list[list[str]] = []
    prev = False
    for ln in lines:
        if ln.startswith("|"):
            if not prev:
                blocks.append([])
            blocks[-1].append(ln)
        prev = ln.startswith("|")
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in blocks[k]]
    return rows[0], rows[2:]


def md_paragraphs(lines: list[str]) -> list[str]:
    return [ln for ln in lines if ln.strip() and not ln.startswith("|")]


def oracle(name: str) -> dict[str, list[str]]:
    return md_sections(report_markdown(json.loads(report_text(name))))


@pytest.mark.parametrize("name", (*REPORT_NAMES, *WE_REPORT_NAMES))
def test_sc_a1_tables_equal_markdown(probe, report_files, name):
    probe.load_report(report_files[name])
    sec = oracle(name)
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    assert probe.text("#report-meta") == sec[""][2]
    h2 = probe.page.evaluate('[...document.querySelectorAll("#report h2")].map(h => h.textContent)')
    # Sin eventos el Markdown no tiene «Rallies» (la página enseña esa sección con su frase de no disponible).
    assert h2 == ["Jugadores", "Parejas", "Golpes", "Rallies", WE_TITLE], (name, h2)
    it = iter(h2)
    assert all(t in it for t in sec if t), (name, [t for t in sec if t], h2)  # subsecuencia en orden
    for title, sel in (("Jugadores", "#players-table"), ("Parejas", "#teams-table"), ("Golpes", "#shots-table"),
                       (WE_TITLE, "#we-table")):
        table_lines = [ln for ln in sec[title] if ln.startswith("|")]
        if not table_lines:
            assert probe.count(sel) == 0, (name, sel)
            continue
        head, rows = md_table(sec[title])
        got_head, got_rows = probe.table(sel)
        assert rows and head, (name, sel)
        assert got_head == head, (name, sel)
        assert got_rows == rows, (name, sel)
    probe.assert_clean()


def test_sc_a1_blank_player_rows_show_dashes(probe, report_files):
    for name in ("R3", "R4"):
        probe.load_report(report_files[name])
        _, rows = probe.table("#players-table")
        p2 = next(r for r in rows if r[0] == "P2")
        assert p2[2:] == ["—"] * 6, (name, p2)
    probe.load_report(report_files["R6"])
    assert any("—" in r[3:] for r in probe.table("#shots-table")[1])
    probe.assert_clean()


@pytest.mark.parametrize("name", ("R2", "R3"))
def test_sc_a1b_no_events_section_unavailable(probe, report_files, name):
    probe.load_report(report_files[name])
    sec = oracle(name)
    phrase = md_paragraphs(sec["Golpes"])[0]
    assert phrase == "Sin eventos de pelota: golpes y rallies no disponibles."
    assert probe.text("#shots-unavailable") == phrase
    assert probe.text("#rallies-unavailable") == phrase
    assert probe.count("#shots-table") == 0 and probe.count("#shots-note") == 0
    assert probe.count("#rallies-table") == 0
    probe.assert_clean()


def test_sc_a1b_no_presence_rallies_unavailable(probe, report_files):
    probe.load_report(report_files["R5"])
    sec = oracle("R5")
    phrase = md_paragraphs(sec["Rallies"])[0]
    assert phrase == "No disponibles: falta la presencia de pelota por fotograma."
    assert probe.text("#rallies-unavailable") == phrase
    assert probe.count("#rallies-table") == 0
    assert probe.count("#shots-table") == 1 and probe.count("#shots-unavailable") == 0
    probe.assert_clean()


@pytest.mark.parametrize("name", ("R1", "R2", "R4"))
def test_sc_a2_notes_equal_markdown(probe, report_files, name):
    probe.load_report(report_files[name])
    sec = oracle(name)
    players_note = md_paragraphs(sec["Jugadores"])
    teams_note = md_paragraphs(sec["Parejas"])
    assert len(players_note) == 1 and len(teams_note) == 1
    assert probe.text("#players-note") == players_note[0]
    assert probe.text("#teams-note") == teams_note[0]
    assert "en el suelo" in players_note[0] and "sobrestima" in teams_note[0]
    assert "aproximada" in teams_note[0]
    if probe.count("#shots-note"):
        shots_note = md_paragraphs(sec["Golpes"])
        assert len(shots_note) == 1
        assert probe.text("#shots-note") == shots_note[0]
        assert "horizontal media estimada" in shots_note[0]
    else:
        assert name == "R2"
    probe.assert_clean()


@pytest.mark.parametrize("name", ("W0", "W0D", "W0P2", "W0E"))
def test_sc_e2_winners_errors_table_and_note_equal_markdown(probe, report_files, name):
    probe.load_report(report_files[name])
    sec = oracle(name)[WE_TITLE]
    head, rows = md_table(sec)
    got_head, got_rows = probe.table("#we-table")
    assert head == ["Jugador o pareja", "Winners", "Errores"] and len(rows) == 6
    assert got_head == head and got_rows == rows, (name, got_rows, rows)
    notes = md_paragraphs(sec)
    assert len(notes) == 1 and probe.text("#we-note") == notes[0]
    assert probe.count("#we-unavailable") == 0
    if name == "W0P2":
        assert {r[0]: r[1:] for r in got_rows}["P2"] == ["—", "—"]
        assert {r[0]: r[1:] for r in got_rows}["T1"] == ["—", "—"]
    probe.assert_clean()


@pytest.mark.parametrize(
    ("name", "phrase"),
    [("R2", WE_UNAVAILABLE["no_ball_events"]), ("R1", WE_UNAVAILABLE["no_sides"]),
     ("R5", WE_UNAVAILABLE["no_ball_presence"]), ("W10", WE_SCHEMA_10)],
)
def test_sc_e2_winners_errors_unavailable_phrase(probe, report_files, name, phrase):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    assert md_paragraphs(oracle(name)[WE_TITLE]) == [phrase]
    assert probe.text("#we-unavailable") == phrase
    assert probe.count("#we-table") == 0 and probe.count("#we-note") == 0
    probe.assert_clean()


def _all_floats(node) -> list[float]:
    if isinstance(node, float):
        return [node]
    if isinstance(node, dict):
        return [x for v in node.values() for x in _all_floats(v)]
    if isinstance(node, list):
        return [x for v in node for x in _all_floats(v)]
    return []


def test_sc_a3_format_number_equals_python(probe):
    import numpy as np

    fixed = [0.0, -0.0, 0.125, 0.375, 2.5, 0.5, 1.5, 0.05, 0.25, 1.005, 2.675, 0.045, 99.95, 100.0, 1e-7, -1e-9,
             123456.785, 8.645, -1.25, -0.04]
    r1 = _all_floats(json.loads(report_text("R1")))
    rng = np.random.default_rng(53)
    rand = [float(x) for x in rng.uniform(0.0, 400.0, 2000)]
    ties = [k / 8 for k in range(250)] + [k / 16 for k in range(250)] + [-k / 8 for k in range(1, 40)]
    values = fixed + r1 + rand + ties
    assert len(r1) > 100
    texts = [repr(v) for v in values]
    for d in (1, 2):
        got = probe.page.evaluate(
            "([vals, d]) => vals.map(s => window.PadelReportPlayer.formatNumber(Number(s), d))", [texts, d]
        )
        want = [f"{v:.{d}f}".replace(".", ",") for v in values]
        bad = [(v, g, w) for v, g, w in zip(values, got, want, strict=True) if g != w]
        assert not bad, bad[:10]
    assert probe.page.evaluate("window.PadelReportPlayer.formatNumber(null, 1)") == "—"
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# (b) Rallies y sincronía con el vídeo
# --------------------------------------------------------------------------------------------------------------

TOL = 0.04  # 1 fotograma a 25 fps


def f2(v: float) -> str:
    return f"{v:.2f}".replace(".", ",")


def expected_rows(rallies: list[dict]) -> list[list[str]]:
    return [[str(i + 1), f2(r["start"]), f2(r["end"]), str(r["n_hits"])] for i, r in enumerate(rallies)]


def test_sc_b1_rally_rows_equal_report(probe, report_files):
    probe.load_report(report_files["R1"])
    rallies = rallies_of("R1")
    assert len(rallies) >= 3
    head, rows = probe.table("#rallies-table")
    assert head == ["#", "Inicio (s)", "Fin (s)", "Golpes"]
    assert len(rows) == len(rallies) == 10
    assert rows == expected_rows(rallies)
    # Con 0 rallies (R6: events=[]), la tabla sale con su cabecera y sin filas.
    probe.load_report(report_files["R6"])
    head, rows = probe.table("#rallies-table")
    assert head == ["#", "Inicio (s)", "Fin (s)", "Golpes"] and rows == []
    probe.assert_clean()


def test_sc_b2_click_row_seeks_to_start(probe, report_files, video):
    probe.load_report(report_files["R1"])
    probe.load_video(video.path)
    for i, r in enumerate(rallies_of("R1")):
        t = probe.click_rally(i)
        assert abs(t - r["start"]) <= TOL, (i, t, r["start"])
    probe.assert_clean()


def test_sc_b3_active_row_is_the_rally_containing_current_time(probe, report_files, video):
    probe.load_report(report_files["R1"])
    probe.load_video(video.path)
    rallies = rallies_of("R1")

    def check(t: float, exactly: int | None):
        got_t = probe.seek(t)
        assert abs(got_t - t) <= TOL, (t, got_t)
        expected = [i for i, r in enumerate(rallies) if r["start"] <= got_t < r["end"]]
        assert len(expected) <= 1
        assert probe.active_rows() == expected, (t, got_t, expected)
        classed = probe.page.evaluate(
            """[...document.querySelectorAll("#rallies-table tbody tr")]
                 .flatMap((r, i) => r.classList.contains("active") ? [i] : [])"""
        )
        assert classed == expected, (t, got_t)
        assert expected == ([] if exactly is None else [exactly]), (t, got_t, expected, exactly)

    check(1.0, None)
    for i, r in enumerate(rallies):
        check(r["start"], i)
        check((r["start"] + r["end"]) / 2, i)
        check(r["end"] - 0.1, i)
        got_t = probe.seek(r["end"])
        assert abs(got_t - r["end"]) <= TOL
        assert probe.active_rows() == [j for j, q in enumerate(rallies) if q["start"] <= got_t < q["end"]]
        if i + 1 < len(rallies):
            check((r["end"] + rallies[i + 1]["start"]) / 2, None)
    probe.assert_clean()


def test_sc_b4_without_video_and_video_first(probe, other_probe, report_files, video):
    probe.load_report(report_files["R1"])
    rallies = rallies_of("R1")
    before = probe.table("#rallies-table")
    for i in range(len(rallies)):
        probe.page.locator("#rallies-table tbody tr").nth(i).click()
    assert probe.active_rows() == []
    assert probe.page.locator("#video").evaluate("v => v.currentTime") == 0
    probe.load_video(video.path)
    assert probe.table("#rallies-table") == before
    probe.assert_clean()

    other_probe.load_video(video.path)
    other_probe.load_report(report_files["R1"])
    t = other_probe.click_rally(0)
    assert abs(t - rallies[0]["start"]) <= TOL, t
    assert other_probe.active_rows() == [0]
    other_probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# (c) Robustez: informe no válido -> mensaje visible y ninguna tabla
# --------------------------------------------------------------------------------------------------------------


def write_text(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def delete_pointer(doc, pointer: str):
    toks = pointer.strip("/").split("/")
    node = doc
    for tok in toks[:-1]:
        node = node[int(tok)] if isinstance(node, list) else node[tok]
    del node[toks[-1]]


def assert_error_state(probe: Probe, *needles: str):
    assert probe.page.locator("#error").is_visible()
    msg = probe.text("#error")
    for needle in needles:
        assert needle.lower() in msg.lower(), (needle, msg)
    assert not probe.page.locator("#report").is_visible()
    assert probe.count("table") == 0
    assert probe.count("#rallies-table tbody tr") == 0
    assert probe.page.evaluate("document.body.dataset.reportState") == "error"


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ('{"schema_version": "1.0",', "JSON"),
        ("", "JSON"),
        ("[]", "objeto"),
        ("null", "objeto"),
        ('"x"', "objeto"),
    ],
)
def test_sc_c1_malformed_json(probe, tmp_path, text, needle):
    probe.load_report(write_text(tmp_path, "bad.json", text))
    assert_error_state(probe, needle)
    probe.assert_clean()


def test_sc_c2_schema_version(probe, report_files, tmp_path):
    base = json.loads(report_text("R1"))
    cases = [("2.0", "2.0"), ("10.0", "10.0"), ("0.9", "0.9"), ("1", "1"), ("1.0.0", "1.0.0"), (1.0, "1"),
             (None, "")]
    for i, (version, shown) in enumerate(cases):
        probe.load_report(report_files["R1"])
        doc = dict(base)
        if version is None:
            del doc["schema_version"]
        else:
            doc["schema_version"] = version
        probe.load_report(write_text(tmp_path, f"v{i}.json", json.dumps(doc)))
        assert_error_state(probe, "versión", shown)
    doc = dict(base, schema_version="1.7")
    probe.load_report(write_text(tmp_path, "v17.json", json.dumps(doc)))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    assert not probe.page.locator("#error").is_visible()
    head, rows = md_table(oracle("R1")["Jugadores"])
    assert probe.table("#players-table") == (head, rows)
    probe.assert_clean()


MISSING_POINTERS = [
    "/kind", "/meta", "/meta/fps", "/meta/duration_s", "/meta/n_frames", "/meta/params/movement/gate_speed",
    "/players", "/players/P3", "/players/P1/movement", "/players/P4/shots", "/teams", "/teams/T2",
    "/teams/T1/positioning", "/ball", "/ball/shots", "/ball/rallies", "/ball/rallies/rallies/0/start", "/missing",
    "/points", "/players/P2/winners_errors", "/teams/T1/winners_errors",
]


def test_sc_c3_missing_sections(probe, report_files, tmp_path):
    base = report_text("R1")
    for i, pointer in enumerate(MISSING_POINTERS):
        probe.load_report(report_files["R1"])
        doc = json.loads(base)
        delete_pointer(doc, pointer)
        probe.load_report(write_text(tmp_path, f"m{i}.json", json.dumps(doc)))
        assert_error_state(probe, pointer)
    doc = json.loads(base)
    doc["players"] = []
    probe.load_report(report_files["R1"])
    probe.load_report(write_text(tmp_path, "players_list.json", json.dumps(doc)))
    assert_error_state(probe, "/players", "Tipo no válido")
    probe.assert_clean()


def test_sc_e3_winners_errors_validation(probe, report_files, tmp_path):
    # Sin la entrada /points en missing no hay motivo que enseñar.
    doc = json.loads(report_text("R1"))
    doc["missing"] = [e for e in doc["missing"] if e["path"] != "/points"]
    probe.load_report(write_text(tmp_path, "no_reason.json", json.dumps(doc)))
    assert_error_state(probe, "Falta el motivo de /points en missing.")
    # Un motivo de /points sin frase tampoco se inventa.
    doc = json.loads(report_text("R1"))
    for e in doc["missing"]:
        if e["path"] == "/points":
            e["reason"] = "no_time"
    probe.load_report(write_text(tmp_path, "no_phrase.json", json.dumps(doc)))
    assert_error_state(probe, "no_time")
    # Un motivo desconocido de «sin atribuir» no se esconde.
    doc = json.loads(report_text("W0"))
    doc["points"]["unattributed"]["foo"] = 1
    probe.load_report(write_text(tmp_path, "foo.json", json.dumps(doc)))
    assert_error_state(probe, "/points/unattributed/foo")
    # En un esquema 1.0 la ausencia de points es lo normal.
    probe.load_report(report_files["W10"])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    probe.assert_clean()


def test_sc_c4_error_clears_previous_report_and_recovers(probe, report_files, video, tmp_path):
    probe.load_report(report_files["R1"])
    probe.load_video(video.path)
    probe.click_rally(0)
    assert probe.active_rows() == [0]
    probe.load_report(write_text(tmp_path, "broken.json", '{"schema_version": "1.0",'))
    assert_error_state(probe, "JSON")
    assert probe.active_rows() == []
    probe.load_report(report_files["R2"])
    assert not probe.page.locator("#error").is_visible()
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    head, rows = md_table(oracle("R2")["Jugadores"])
    assert probe.table("#players-table") == (head, rows)
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# T-284: tiempos por mitad y zona y mapa de calor de cada jugador
# --------------------------------------------------------------------------------------------------------------

PIDS = ("P1", "P2", "P3", "P4")
NX, NY = 20, 40


def f1(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


@pytest.mark.parametrize("name", ["W0", "R1", "W10", "R3", "W0P2"])
def test_sc1b_zones_table_equals_markdown_and_json(probe, report_files, name):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    head, rows = md_table(oracle(name)["Jugadores"], 1)
    got_head, got_rows = probe.table("#zones-table")
    assert head == list(ZONES_HEADER) and got_head == head
    assert got_rows == rows and len(rows) == 4
    rep = json.loads(report_text(name))
    for pid, row in zip(PIDS, got_rows, strict=True):
        occ = rep["players"][pid]["occupancy"]
        want = ["—"] * 6 if occ is None else [f1(occ["zones_s"][s][z]) for s, z in ZONES_KEYS]
        assert row == [pid, *want], (name, pid)
    probe.assert_clean()


def _set(doc: dict, pointer: str, value):
    node = doc
    toks = pointer.strip("/").split("/")
    for tok in toks[:-1]:
        node = node[int(tok)] if isinstance(node, list) else node[tok]
    last = toks[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def _occ_cases() -> list[tuple[str, object, list[str]]]:
    """(id, mutación `doc -> None`, textos que debe llevar el error)."""
    def g(pid: str) -> str:
        return f"/players/{pid}/occupancy/grid_s"

    def drop_row(doc):
        doc["players"]["P1"]["occupancy"]["grid_s"].pop()

    def short_row(doc):
        doc["players"]["P3"]["occupancy"]["grid_s"][10].pop()

    def no_missing(doc):
        doc["players"]["P1"]["occupancy"] = None

    def other_reason(doc):
        doc["players"]["P1"]["occupancy"] = None
        doc["missing"].append({"path": "/players/P1/occupancy", "reason": "no_time"})

    return [
        ("39 filas", drop_row, [g("P1"), "40 × 20"]),
        ("fila corta", short_row, [g("P3"), "40 × 20"]),
        ("cadena", lambda d: _set(d, g("P1") + "/0/0", "1.0"), [g("P1") + "/0/0"]),
        ("negativo", lambda d: _set(d, g("P1") + "/0/0", -0.5), [g("P1") + "/0/0"]),
        ("null", lambda d: _set(d, g("P1") + "/0/0", None), [g("P1") + "/0/0"]),
        ("objeto", lambda d: _set(d, g("P1"), {}), [g("P1"), "Tipo no válido"]),
        ("sin params", lambda d: delete_pointer(d, "/meta/params/occupancy"), ["/meta/params/occupancy"]),
        ("nx 0", lambda d: _set(d, "/meta/params/occupancy/nx", 0), ["/meta/params/occupancy/nx"]),
        ("sin occupancy", lambda d: delete_pointer(d, "/players/P1/occupancy"), ["/players/P1/occupancy"]),
        ("sin zona", lambda d: delete_pointer(d, "/players/P1/occupancy/zones_s/far/net"),
         ["/players/P1/occupancy/zones_s/far/net"]),
        ("null sin missing", no_missing, ["Falta el motivo de /players/P1/occupancy en missing."]),
        ("null con no_time", other_reason, ["Motivo de /players/P1/occupancy sin frase: no_time."]),
    ]


@pytest.mark.parametrize("case", _occ_cases(), ids=lambda c: c[0])
def test_sc6b_invalid_occupancy_is_an_error(probe, report_files, tmp_path, case):
    _, mutate, needles = case
    probe.load_report(report_files["W0"])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    doc = json.loads(report_text("W0"))
    mutate(doc)
    probe.load_report(write_text(tmp_path, "bad.json", json.dumps(doc)))
    assert_error_state(probe, *needles)
    assert probe.count(".heatmap-cell") == 0
    probe.load_report(report_files["W0"])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    probe.assert_clean()


@pytest.mark.parametrize("name", [*REPORT_NAMES, *WE_REPORT_NAMES])
def test_sc6c_every_valid_report_still_opens(probe, report_files, name):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready", name
    assert not probe.page.locator("#error").is_visible()
    probe.assert_clean()


def f2s(v: float) -> str:
    return f"{v:.2f}".replace(".", ",") + " s"


def grid_of(rep: dict, pid: str) -> list[list[float]]:
    return rep["players"][pid]["occupancy"]["grid_s"]


def hand_report(cells: dict[str, dict[tuple[int, int], float]], zones: dict[str, dict] | None = None) -> dict:
    """`W0` con las rejillas a 0 salvo las celdas `{pid: {(ix, iy): segundos}}` (y `zones_s` si se da)."""
    doc = json.loads(report_text("W0"))
    for pid in PIDS:
        g = [[0.0] * NX for _ in range(NY)]
        for (ix, iy), v in cells.get(pid, {}).items():
            g[iy][ix] = v
        doc["players"][pid]["occupancy"]["grid_s"] = g
        if zones and pid in zones:
            doc["players"][pid]["occupancy"]["zones_s"] = zones[pid]
    return doc


def read_cells(probe: Probe, pid: str) -> list[dict]:
    return probe.page.evaluate(
        """pid => [...document.querySelectorAll("#heatmap-" + pid + " .heatmap-cell")].map(c => ({
             ix: Number(c.dataset.ix), iy: Number(c.dataset.iy), s: c.dataset.s, title: c.title,
             bg: getComputedStyle(c).backgroundColor}))""",
        pid,
    )


def rgb(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.fullmatch(r"rgba?\(([^)]*)\)", text).group(1).split(",")[:3])


def is_painted(bg: str) -> bool:
    return bg != "rgba(0, 0, 0, 0)"


@pytest.mark.parametrize("name", ["W0", "R1", "W10"])
def test_sc1_cells_equal_grid(probe, report_files, name):
    probe.load_report(report_files[name])
    rep = json.loads(report_text(name))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    for pid in PIDS:
        cells = read_cells(probe, pid)
        grid = grid_of(rep, pid)
        assert len(cells) == NX * NY == 800, (name, pid)
        assert {(c["ix"], c["iy"]) for c in cells} == {(x, y) for x in range(NX) for y in range(NY)}
        bad_value = [c for c in cells if float(c["s"]) != grid[c["iy"]][c["ix"]]]
        bad_paint = [c for c in cells if is_painted(c["bg"]) != (grid[c["iy"]][c["ix"]] > 0)]
        bad_title = [c for c in cells if c["title"] != f2s(grid[c["iy"]][c["ix"]])]
        assert not bad_value and not bad_paint and not bad_title, (name, pid, bad_value[:2], bad_paint[:2])
        assert any(is_painted(c["bg"]) for c in cells), (name, pid)  # no es un mapa vacío
    probe.assert_clean()


def boxes(probe: Probe, pid: str) -> dict:
    return probe.page.evaluate(
        """pid => {
             const rect = e => { const r = e.getBoundingClientRect();
                                 return {left: r.left, top: r.top, width: r.width, height: r.height}; };
             const fig = document.getElementById("heatmap-" + pid);
             const painted = [...fig.querySelectorAll(".heatmap-cell")]
               .filter(c => getComputedStyle(c).backgroundColor !== "rgba(0, 0, 0, 0)")
               .map(c => ({ix: Number(c.dataset.ix), iy: Number(c.dataset.iy), ...rect(c)}));
             return {court: rect(fig.querySelector(".court")), net: rect(fig.querySelector(".court .net")),
                     painted};
           }""",
        pid,
    )


def assert_orientation(probe: Probe, cells: dict[tuple[int, int], float]):
    b = boxes(probe, "P1")
    court, net = b["court"], b["net"]
    w, h = court["width"], court["height"]
    assert abs(w - NX * 8) <= 1 and abs(h - NY * 8) <= 1, court
    assert abs((net["top"] + net["height"] / 2) - (court["top"] + h / 2)) <= 1, (net, court)
    assert len(b["painted"]) == len(cells)
    by = {(c["ix"], c["iy"]): c for c in b["painted"]}
    assert set(by) == set(cells)
    for (ix, iy), c in by.items():
        want_left = court["left"] + ix * w / NX
        want_top = court["top"] + (NY - 1 - iy) * h / NY
        assert abs(c["left"] - want_left) <= 1 and abs(c["top"] - want_top) <= 1, ((ix, iy), c, want_left, want_top)
        assert abs(c["width"] - w / NX) <= 1 and abs(c["height"] - h / NY) <= 1
        centre = c["top"] + c["height"] / 2
        net_c = net["top"] + net["height"] / 2
        assert (centre > net_c) == (iy < NY // 2), ((ix, iy), centre, net_c)  # mitad cercana (y < 10) abajo
    return by


def test_sc3_orientation_one_cell_per_quadrant(probe, tmp_path):
    cells = {(1, 2): 10.0, (18, 5): 20.0, (2, 37): 30.0, (17, 30): 40.0}
    probe.load_report(write_text(tmp_path, "quad.json", json.dumps(hand_report({"P1": cells}))))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    by = assert_orientation(probe, cells)
    assert by[(1, 2)]["left"] < by[(18, 5)]["left"] and by[(2, 37)]["left"] < by[(17, 30)]["left"]
    assert by[(1, 2)]["top"] > by[(2, 37)]["top"] and by[(18, 5)]["top"] > by[(17, 30)]["top"]
    probe.assert_clean()


def test_sc4_side_change_shows_both_halves_and_the_note(probe, tmp_path):
    zero = {s: {z: 0.0 for z in ("net", "transition", "defense")} for s in ("near", "far")}
    zones = {"P1": {"near": {**zero["near"], "defense": 60.0}, "far": {**zero["far"], "defense": 40.0}}}
    cells = {(5, 2): 60.0, (5, 37): 40.0}
    probe.load_report(write_text(tmp_path, "side.json", json.dumps(hand_report({"P1": cells}, zones))))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    b = boxes(probe, "P1")
    assert len(b["painted"]) == 2
    net_c = b["net"]["top"] + b["net"]["height"] / 2
    by = {(c["ix"], c["iy"]): c for c in b["painted"]}
    assert by[(5, 2)]["top"] > net_c and by[(5, 37)]["top"] + by[(5, 37)]["height"] < net_c
    _, rows = probe.table("#zones-table")
    assert rows[0] == ["P1", "0,0", "0,0", "60,0", "0,0", "0,0", "40,0"]
    assert probe.text("#heatmap-note") == map_constants()["NOTE"]
    probe.assert_clean()


def parse_legend(probe: Probe) -> dict:
    return probe.page.evaluate(
        """() => { const f = id => { const e = document.getElementById(id); if (!e) return null;
                     return {s: e.dataset.s, text: e.textContent,
                             bg: getComputedStyle(e.querySelector(".swatch")).backgroundColor}; };
                   return {text: document.getElementById("heatmap-legend").textContent,
                           min: f("heatmap-min"), max: f("heatmap-max")}; }"""
    )


def test_sc5_scale_legend_and_monotone_colours(probe, report_files):
    probe.load_report(report_files["W0"])
    rep = json.loads(report_text("W0"))
    values = [v for pid in PIDS for row in grid_of(rep, pid) for v in row]
    pos = [v for v in values if v > 0]
    leg = parse_legend(probe)
    assert float(leg["min"]["s"]) == min(pos) and float(leg["max"]["s"]) == max(values)
    assert leg["min"]["text"].endswith(f2s(min(pos))) and leg["max"]["text"].endswith(f2s(max(values)))
    assert map_constants()["SCOPE"] in leg["text"]
    pairs = []
    for pid in PIDS:
        grid = grid_of(rep, pid)
        pairs += [(grid[c["iy"]][c["ix"]], rgb(c["bg"])) for c in read_cells(probe, pid) if is_painted(c["bg"])]
    assert len(pairs) == len(pos)
    by_value: dict[float, set] = {}
    for v, col in pairs:
        by_value.setdefault(v, set()).add(col)
    assert all(len(cols) == 1 for cols in by_value.values())  # mismo valor, mismo color
    ordered = [next(iter(by_value[v])) for v in sorted(by_value)]
    for a, b in itertools.pairwise(ordered):
        assert all(x >= y for x, y in zip(a, b, strict=True)), (a, b)  # más segundos, nunca más claro
    assert rgb(leg["min"]["bg"]) == next(iter(by_value[min(pos)]))
    assert rgb(leg["max"]["bg"]) == next(iter(by_value[max(values)]))
    probe.assert_clean()


def test_sc5b_common_scale_between_players(probe, tmp_path):
    cells = {"P1": {(3, 3): 40.0}, "P2": {(4, 4): 10.0}, "P3": {(5, 5): 10.0}}
    probe.load_report(write_text(tmp_path, "scale.json", json.dumps(hand_report(cells))))
    col = {pid: [rgb(c["bg"]) for c in read_cells(probe, pid) if is_painted(c["bg"])] for pid in PIDS}
    assert [len(col[p]) for p in PIDS] == [1, 1, 1, 0]
    assert col["P2"] == col["P3"]
    p1, p2 = col["P1"][0], col["P2"][0]
    assert all(b >= a for a, b in zip(p1, p2, strict=True)) and p1 != p2  # P2 más claro que P1
    assert len(read_cells(probe, "P4")) == 800
    leg = parse_legend(probe)
    assert float(leg["min"]["s"]) == 10.0 and float(leg["max"]["s"]) == 40.0
    probe.assert_clean()


def test_sc5c_all_zero_has_no_scale(probe, tmp_path):
    probe.load_report(write_text(tmp_path, "zero.json", json.dumps(hand_report({}))))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    assert probe.text("#heatmap-legend") == map_constants()["EMPTY"]
    assert probe.count("#heatmap-min") == 0 and probe.count("#heatmap-max") == 0
    assert probe.count(".court") == 4
    assert sum(is_painted(c["bg"]) for pid in PIDS for c in read_cells(probe, pid)) == 0
    probe.assert_clean()


@pytest.mark.parametrize("name", ["W0P2", "R3", "R4"])
def test_sc6_absent_player_has_no_court(probe, report_files, name):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    assert probe.text("#heatmap-P2 .heatmap-unavailable") == map_constants()["UNAVAILABLE"]["player_absent"]
    assert probe.count("#heatmap-P2 .court") == 0 and probe.count("#heatmap-P2 .heatmap-cell") == 0
    for pid in ("P1", "P3", "P4"):
        assert len(read_cells(probe, pid)) == 800
    _, rows = probe.table("#zones-table")
    assert rows[1] == ["P2"] + ["—"] * 6
    assert md_table(oracle(name)["Jugadores"], 1)[1][1] == rows[1]
    probe.assert_clean()
