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
import math
import re
import time
import zlib
from pathlib import Path

import pytest
from clear_report_scenarios import (
    LONG_NAMES,
    MATCHES,
    NAMES,
    OLD_SUMMARY,
    SUMMARY_CASES,
    VIEW_CASES,
    marks_report,
    match_views,
    never_together_report,
    summary_truth,
    view_report,
)
from report_scenarios import (
    PLAY_REPORT_NAMES,
    REPORT_NAMES,
    WE_REPORT_NAMES,
    report_text,
    to_v10,
    to_v11,
    to_v12,
    to_v13,
)
from test_report_player_static import map_constants
from test_report_tactics import (
    FOLDED as TACTICS_FOLDED,
)
from test_report_tactics import (
    MAIN as TACTICS_MAIN,
)
from test_report_tactics import (
    PLAYER_HEADER as TACTICS_PLAYER_HEADER,
)
from test_report_tactics import (
    TEAM_HEADER as TACTICS_TEAM_HEADER,
)
from test_report_tactics import (
    absent_report,
    isolated_frames_report,
    players_note,
    teams_note,
    warning_of,
)
from test_report_view import BALL_WHOLE, WINNERS_NOT_MARKS, unescape
from webm import write_webm

import padel.analytics.report_view as rv
from padel.analytics.report_md import (
    DECIMALS,
    NO_PRESENCE,
    PLAY_AUTO,
    PLAY_HEADER,
    PLAY_OLD_SCHEMA,
    PLAY_SOURCE_LABELS,
    PLAY_UNAVAILABLE,
    WE_SCHEMA_10,
    WE_TITLE,
    WE_UNAVAILABLE,
    ZONES_CAPTION,
    ZONES_HEADER,
    ZONES_KEYS,
    escape_name,
    report_markdown,
)
from padel.analytics.report_view import BALL_NONE, NO_DATA
from padel.court import COURT_LENGTH, COURT_LINES, COURT_WIDTH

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
    """R1…R6, W* y J* escritos con `report_json` (ver `tests/report_scenarios.py`)."""
    base = tmp_path_factory.mktemp("reports")
    out = {}
    for name in (*REPORT_NAMES, *WE_REPORT_NAMES, *PLAY_REPORT_NAMES):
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

    def __init__(self, browser, files: dict[str, Path], **context_options):
        self.files = files
        self.requests: list[str] = []
        self.aborted: list[str] = []
        self.websockets: list[str] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.context = browser.new_context(**context_options)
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


def md_subsections(lines: list[str]) -> dict[str, list[str]]:
    """Líneas de cada `### ` (clave `""` para lo anterior al primero)."""
    out: dict[str, list[str]] = {"": []}
    cur = ""
    for line in lines:
        if line.startswith("### "):
            cur = line[4:].strip()
            out[cur] = []
        else:
            out[cur].append(line)
    return out


def details_of(rep: dict) -> dict[str, list[str]]:
    return md_subsections(md_sections(report_markdown(rep))["Detalles técnicos"])


def whole_players(name: str) -> tuple[list[str], list[list[str]]]:
    return md_table(details_of(json.loads(report_text(name)))["Jugadores, partido entero"])


def paragraphs_of(probe: Probe, selector: str) -> list[str]:
    return probe.page.evaluate("s => [...document.querySelectorAll(s)].map(e => e.textContent)", selector)


def cards(probe: Probe, ids: tuple[str, ...], prefix: str) -> tuple[list[str], list[list[str]]]:
    """Las tarjetas como tabla: (rótulos, una fila por tarjeta con su nombre, marca y cifras)."""
    got = probe.page.evaluate(
        """ids => ids.map(id => {
             const c = document.getElementById(id);
             const mark = c.querySelector("h3 .mark");
             const head = c.querySelector("h3 .name").textContent + (mark ? " (" + mark.textContent + ")" : "");
             return {labels: [...c.querySelectorAll("dt")].map(e => e.textContent),
                     row: [head, ...[...c.querySelectorAll("dd")].map(e => e.textContent)]};
           })""",
        [prefix + i for i in ids],
    )
    assert all(g["labels"] == got[0]["labels"] for g in got)
    return got[0]["labels"], [g["row"] for g in got]


def check_tactics(probe: Probe, rep: dict, sec: dict, det: dict) -> None:
    """La sección «Táctica» y sus tablas plegadas son, texto a texto, las del Markdown (T-321)."""
    title = TACTICS_MAIN[3:]
    if not rv.has_tactics(rep):
        assert title not in sec
        assert probe.count("#tactics") + probe.count("#tactics-players-table") + probe.count("#tactics-window") == 0
        return
    assert probe.text("#tactics h2") == title
    lines = [ln for ln in md_paragraphs(sec[title]) if ln != BALL_NONE]
    got_lines = []
    for k, (ids, box) in enumerate(((PIDS, "players"), (("T1", "T2"), "teams"))):
        head, rows = md_table(sec[title], k)
        labels, got = cards(probe, ids, "tactics-")
        assert labels == head[1:], box
        assert got == rows, box
        got_lines += paragraphs_of(probe, f"#tactics-{box}-missing p") + [probe.text(f"#tactics-{box}-note")]
    assert got_lines == lines
    folded = det[TACTICS_FOLDED[4:]]
    assert probe.table("#tactics-players-table") == md_table(folded, 0)
    assert probe.table("#tactics-teams-table") == md_table(folded, 1)
    assert [probe.text("#tactics-window")] == md_paragraphs(folded)


def check_page_equals_markdown(probe: Probe, rep: dict) -> None:
    """Todo lo que enseña la página (parte principal y plegada) es, texto a texto, lo del Markdown del mismo informe."""
    sec = md_sections(report_markdown(rep))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    assert not probe.page.locator("#error").is_visible()
    assert paragraphs_of(probe, "#warnings p") == md_paragraphs(sec[""])[1:]
    shown = paragraphs_of(probe, "#summary p")  # T-310; el Markdown lleva barras delante de los signos de un nombre
    assert shown == [unescape(line) for line in md_paragraphs(sec[rv.SUMMARY_TITLE])]

    for title, ids, prefix, box in (("Jugadores", PIDS, "card-", "players"), ("Parejas", ("T1", "T2"), "team-",
                                                                             "teams")):
        head, rows = md_table(sec[title])
        labels, got = cards(probe, ids, prefix)
        assert labels == head[1:], title
        assert got == rows, title
        lines = md_paragraphs(sec[title])
        if BALL_NONE in lines:  # sin pelota, la frase cierra la sección de parejas
            lines.remove(BALL_NONE)
        got_lines = paragraphs_of(probe, f"#{box}-missing p") + [probe.text(f"#{box}-main-note")]
        got_lines += paragraphs_of(probe, "#team-members") if box == "teams" else []
        assert got_lines == lines, title

    check_tactics(probe, rep, sec, details_of(rep))
    tactics = [TACTICS_MAIN[3:]] if rv.has_tactics(rep) else []
    closes = TACTICS_MAIN[3:] if tactics else "Parejas"  # la sección que cierra la frase de que no hay pelota

    # SC4b: cada frase está en la página si y sólo si está en el Markdown, antes de su tabla
    notes = {}
    for ident, note, title, table in (("ball-whole", BALL_WHOLE, "Golpes", "shots-table"),
                                      ("winners-not-marks", WINNERS_NOT_MARKS, WE_TITLE, "we-table")):
        on = note in sec.get(title, [])
        assert paragraphs_of(probe, f"#{ident}") == ([note] if on else []), ident
        notes[title] = [note] if on else []
        if on:
            assert probe.page.evaluate(
                "([a, b]) => !!(document.getElementById(a).compareDocumentPosition(document.getElementById(b))"
                " & Node.DOCUMENT_POSITION_FOLLOWING)", [ident, table]), ident

    h2 = paragraphs_of(probe, "#report h2")
    if rep["ball"]["shots"] is None:
        assert h2 == ["Resumen", "Jugadores", "Parejas", *tactics]
        assert probe.text("#ball-none") == BALL_NONE and BALL_NONE in sec[closes]
        assert probe.count("#shots-table") + probe.count("#rallies-table") + probe.count("#we-table") == 0
    else:
        assert h2 == ["Resumen", "Jugadores", "Parejas", *tactics, "Golpes", "Rallies", WE_TITLE]
        assert probe.count("#ball-none") == 0
        assert probe.table("#shots-table") == md_table(sec["Golpes"])
        assert (notes["Golpes"] + paragraphs_of(probe, "#shots-missing p") + [probe.text("#shots-note")]
                == md_paragraphs(sec["Golpes"]))
        if rep["ball"]["rallies"] is None:
            assert md_paragraphs(sec["Rallies"]) == [probe.text("#rallies-unavailable")] == [NO_PRESENCE]
        else:
            assert md_table(sec["Rallies"])[1] == [[str(probe.count("#rallies-table tbody tr"))]]
        if probe.count("#we-table"):
            assert probe.table("#we-table") == md_table(sec[WE_TITLE])
            assert (notes[WE_TITLE] + paragraphs_of(probe, "#we-missing p") + [probe.text("#we-note")]
                    == md_paragraphs(sec[WE_TITLE]))
        else:
            assert [probe.text("#we-unavailable")] == md_paragraphs(sec[WE_TITLE])

    det = details_of(rep)
    assert probe.text("#technical summary") == "Detalles técnicos"
    assert probe.text("#report-meta") == md_paragraphs(det[""])[0]
    for sub, table, note in (("Jugadores, partido entero", "#players-table", "#players-note"),
                             ("Parejas, partido entero", "#teams-table", "#teams-note")):
        assert probe.table(table) == md_table(det[sub]), sub
        assert [probe.text(note)] == md_paragraphs(det[sub]), sub
    zones = det["Tiempo por mitad y zona"]
    assert md_paragraphs(zones) == [probe.text("#zones-caption")] == [ZONES_CAPTION]
    assert probe.table("#zones-table") == md_table(zones)
    check_play_texts(probe, rep)
    if "Fiabilidad" in det:
        assert md_paragraphs(det["Fiabilidad"]) == [probe.text("#reliability-note")]
    else:
        assert probe.count("#reliability-note") == 0


@pytest.mark.parametrize("name", (*REPORT_NAMES, *WE_REPORT_NAMES))
def test_sc_a1_tables_equal_markdown(probe, report_files, name):
    probe.load_report(report_files[name])
    check_page_equals_markdown(probe, json.loads(report_text(name)))
    probe.assert_clean()


def test_sc_a1_blank_player_rows_show_dashes(probe, report_files):
    for name in ("R3", "R4"):
        probe.load_report(report_files[name])
        _, rows = probe.table("#players-table")
        p2 = next(r for r in rows if r[0].split()[0] == "P2")
        assert p2[2:] == ["—"] * 6, (name, p2)
        _, got = cards(probe, ("P2",), "card-")
        assert got[0][1:] == [NO_DATA] * 6, (name, got)  # en la parte principal, «Sin dato» y su motivo
        assert any(t.startswith(f"{NO_DATA} de P2: ") for t in paragraphs_of(probe, "#players-missing p")), name
    probe.load_report(report_files["R6"])
    assert any(NO_DATA in r[1:] for r in probe.table("#shots-table")[1])
    probe.assert_clean()


@pytest.mark.parametrize("name", ("R2", "R3"))
def test_sc_a1b_no_events_section_unavailable(probe, report_files, name):
    probe.load_report(report_files[name])
    assert BALL_NONE in oracle(name)["Táctica"]
    assert probe.text("#ball-none") == BALL_NONE
    assert probe.count("#shots-table") == 0 and probe.count("#shots-note") == 0
    assert probe.count("#rallies-table") == 0 and probe.count("#we-table") == 0
    probe.assert_clean()


def test_sc_a1b_no_presence_rallies_unavailable(probe, report_files):
    probe.load_report(report_files["R5"])
    sec = oracle("R5")
    phrase = md_paragraphs(sec["Rallies"])[0]
    assert phrase == NO_PRESENCE
    assert probe.text("#rallies-unavailable") == phrase
    assert probe.count("#rallies-table") == 0
    assert probe.count("#shots-table") == 1 and probe.count("#ball-none") == 0
    probe.assert_clean()


@pytest.mark.parametrize("name", ("R1", "R2", "R4"))
def test_sc_a2_notes_equal_markdown(probe, report_files, name):
    probe.load_report(report_files[name])
    check_page_equals_markdown(probe, json.loads(report_text(name)))
    players_note, teams_note = probe.text("#players-note"), probe.text("#teams-note")
    assert "en el suelo" in players_note and "sobrestima" in teams_note and "aproximada" in teams_note
    assert "en el suelo" in probe.text("#players-main-note")
    assert "aproximada" in probe.text("#teams-main-note")
    if probe.count("#shots-note"):
        assert "horizontal media estimada" in probe.text("#shots-note")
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
    assert paragraphs_of(probe, "#we-missing p") + [probe.text("#we-note")] == notes
    assert len(notes) == (3 if name == "W0P2" else 1)  # W0P2: el porqué de P2 y de T1
    assert probe.count("#we-unavailable") == 0
    if name == "W0P2":
        by_id = {r[0].split()[0]: r[1:] for r in got_rows}
        assert by_id["P2"] == [NO_DATA, NO_DATA] and by_id["T1"] == [NO_DATA, NO_DATA]
    probe.assert_clean()


@pytest.mark.parametrize(
    ("name", "phrase"),
    [("R2", BALL_NONE), ("R1", WE_UNAVAILABLE["no_sides"]),
     ("R5", WE_UNAVAILABLE["no_ball_presence"]), ("W10", WE_SCHEMA_10)],
)
def test_sc_e2_winners_errors_unavailable_phrase(probe, report_files, name, phrase):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    if phrase == BALL_NONE:  # sin pelota no hay sección de winners: una sola frase para todo
        assert probe.text("#ball-none") == phrase and probe.count("#we-unavailable") == 0
    else:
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
    assert probe.table("#players-table") == whole_players("R1")
    probe.assert_clean()


MISSING_POINTERS = [
    "/kind", "/meta", "/meta/fps", "/meta/duration_s", "/meta/n_frames", "/meta/params/movement/gate_speed",
    "/players", "/players/P3", "/players/P1/movement", "/players/P4/shots", "/teams", "/teams/T2",
    "/teams/T1/positioning", "/ball", "/ball/shots", "/ball/rallies", "/ball/rallies/rallies/0/start", "/missing",
    "/points", "/players/P2/winners_errors", "/teams/T1/winners_errors",
    "/play", "/play/source", "/play/n_points", "/players/P1/play", "/meta/params/play", "/meta/params/play/ny",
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
    assert probe.table("#players-table") == whole_players("R2")
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# T-284 y T-305: tiempos por mitad y zona, tiempo de juego y mapa de calor plegado sobre la pista entera
# --------------------------------------------------------------------------------------------------------------

PIDS = ("P1", "P2", "P3", "P4")
NX, NY = 20, 40  # rejilla de `occupancy` (pista entera)
HNY = 20  # filas del mapa de juego (media pista)
NET_LINE = 4  # índice de la red en COURT_LINES


def f1(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


@pytest.mark.parametrize("name", ["W0", "R1", "W10", "R3", "R4", "W0P2"])
def test_sc1b_zones_table_equals_markdown_and_json(probe, report_files, name):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    head, rows = md_table(details_of(json.loads(report_text(name)))["Tiempo por mitad y zona"])
    got_head, got_rows = probe.table("#zones-table")
    assert head == list(ZONES_HEADER) and got_head == head
    assert got_rows == rows and len(rows) == 4
    assert probe.text("#zones-caption") == ZONES_CAPTION
    rep = json.loads(report_text(name))
    for pid, row in zip(PIDS, got_rows, strict=True):
        occ = rep["players"][pid]["occupancy"]
        want = ["—"] * 6 if occ is None else [f1(occ["zones_s"][s][z]) for s, z in ZONES_KEYS]
        assert row[0].split()[0] == pid and row[1:] == want, (name, pid)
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


def _play_cases() -> list[tuple[str, object, list[str]]]:
    """SC15: `W0` con la parte de juego rota."""
    grid = "/players/P1/play/map/grid_s"

    def drop_row(doc):
        doc["players"]["P1"]["play"]["map"]["grid_s"].pop()

    def null_map(reason):
        def mutate(doc):
            doc["players"]["P1"]["play"]["map"] = None
            if reason:
                doc["missing"].append({"path": "/players/P1/play/map", "reason": reason})

        return mutate

    return [
        ("sin play", lambda d: delete_pointer(d, "/play"), ["/play"]),
        ("sin play del jugador", lambda d: delete_pointer(d, "/players/P2/play"), ["/players/P2/play"]),
        ("sin params play", lambda d: delete_pointer(d, "/meta/params/play"), ["/meta/params/play"]),
        ("rejilla 19 filas", drop_row, [grid, "20 × 20"]),
        ("negativo", lambda d: _set(d, grid + "/0/0", -1.0), [grid + "/0/0"]),
        ("dentro negativo", lambda d: _set(d, "/players/P1/play/inside_s", -1.0), ["/players/P1/play/inside_s"]),
        ("zona negativa", lambda d: _set(d, "/players/P1/play/map/zones_s/net", -1.0),
         ["/players/P1/play/map/zones_s/net"]),
        ("fuente desconocida", lambda d: _set(d, "/play/source", "otra"), ["/play/source", "otra"]),
        ("null sin motivo", null_map(None), ["Falta el motivo de /players/P1/play/map en missing."]),
        ("motivo sin frase", null_map("no_time"), ["Motivo de /players/P1/play/map sin frase: no_time."]),
        ("n_points null sin motivo", lambda d: _set(d, "/play/n_points", None),
         ["Falta el motivo de /play/n_points en missing."]),
        ("celdas que no cubren media pista", lambda d: _set(d, "/meta/params/play/cell_m", 0.25),
         ["/meta/params/play", "media pista"]),
    ]


@pytest.mark.parametrize("case", [*_occ_cases(), *_play_cases()], ids=lambda c: c[0])
def test_sc15_invalid_report_is_an_error(probe, report_files, tmp_path, case):
    _, mutate, needles = case
    probe.load_report(report_files["W0"])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    doc = json.loads(report_text("W0"))
    mutate(doc)
    probe.load_report(write_text(tmp_path, "bad.json", json.dumps(doc)))
    assert_error_state(probe, *needles)
    assert probe.count(".heatmap-cell") == 0 and probe.count(".court") == 0
    probe.load_report(report_files["W0"])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    probe.assert_clean()


@pytest.mark.parametrize("name", [*REPORT_NAMES, *WE_REPORT_NAMES, *PLAY_REPORT_NAMES])
def test_sc6c_every_valid_report_still_opens(probe, report_files, name):
    probe.load_report(report_files[name])
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready", name
    assert not probe.page.locator("#error").is_visible()
    probe.assert_clean()


def f2s(v: float) -> str:
    return f"{v:.2f}".replace(".", ",") + " s"


def play_grid(rep: dict, pid: str) -> list[list[float]]:
    return rep["players"][pid]["play"]["map"]["grid_s"]


def hand_report(cells: dict[str, dict[tuple[int, int], float]], zones: dict[str, dict] | None = None,
                fill: dict[str, float] | None = None) -> dict:
    """`W0` con los mapas de juego a 0 (o a `fill[pid]` en todas las celdas) salvo `{pid: {(ix, iy): segundos}}`;
    `zones` cambia `occupancy.zones_s`."""
    doc = json.loads(report_text("W0"))
    for pid in PIDS:
        g = [[(fill or {}).get(pid, 0.0)] * NX for _ in range(HNY)]
        for (ix, iy), v in cells.get(pid, {}).items():
            g[iy][ix] = v
        doc["players"][pid]["play"]["map"]["grid_s"] = g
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


def boxes(probe: Probe, pid: str) -> dict:
    """Cajas de la pista, de todas las celdas y de las 8 líneas de la figura de `pid`."""
    return probe.page.evaluate(
        """pid => {
             const rect = e => { const r = e.getBoundingClientRect();
                                 return {left: r.left, top: r.top, width: r.width, height: r.height}; };
             const fig = document.getElementById("heatmap-" + pid);
             const cells = [...fig.querySelectorAll(".heatmap-cell")].map(c => ({
                 ix: Number(c.dataset.ix), iy: Number(c.dataset.iy),
                 painted: getComputedStyle(c).backgroundColor !== "rgba(0, 0, 0, 0)", ...rect(c)}));
             const lines = [...fig.querySelectorAll(".court .court-line")].map(l => ({
                 i: Number(l.dataset.line), ...rect(l)}));
             return {court: rect(fig.querySelector(".court")), cells, lines};
           }""",
        pid,
    )


def net_centre(b: dict) -> float:
    net = next(x for x in b["lines"] if x["i"] == NET_LINE)
    return net["top"] + net["height"] / 2


@pytest.mark.parametrize("name", ["W0", "J0"])
def test_sc10_cells_equal_play_grid_below_the_net(probe, report_files, name):
    probe.load_report(report_files[name])
    rep = json.loads(report_text(name))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    total = 0
    for pid in PIDS:
        cells = read_cells(probe, pid)
        grid = play_grid(rep, pid)
        assert len(cells) == NX * HNY == 400, (name, pid)
        assert {(c["ix"], c["iy"]) for c in cells} == {(x, y) for x in range(NX) for y in range(HNY)}
        total += sum(float(c["s"]) == grid[c["iy"]][c["ix"]] for c in cells)
        bad_paint = [c for c in cells if is_painted(c["bg"]) != (grid[c["iy"]][c["ix"]] > 0)]
        bad_title = [c for c in cells if c["title"] != f2s(grid[c["iy"]][c["ix"]])]
        assert not bad_paint and not bad_title, (name, pid, bad_paint[:2], bad_title[:2])
        assert any(is_painted(c["bg"]) for c in cells), (name, pid)  # no es un mapa vacío
        b = boxes(probe, pid)
        net = net_centre(b)
        assert len(b["cells"]) == 400
        assert all(c["top"] + c["height"] / 2 > net for c in b["cells"]), (name, pid)  # 0 celdas sobre la red
    assert total == 1600
    probe.assert_clean()


def cell_px(viewport_width: int) -> int:
    """T-310: lado de una celda del mapa según el ancho de la pantalla."""
    return 15 if viewport_width >= 900 else 14 if viewport_width >= 360 else 12


def assert_orientation(probe: Probe, cells: dict[tuple[int, int], float]) -> dict:
    b = boxes(probe, "P1")
    court = b["court"]
    w, h = court["width"], court["height"]
    cell = cell_px(probe.page.viewport_size["width"])
    assert abs(w - NX * cell) <= 1 and abs(h - NY * cell) <= 1, court  # pista entera de 20 x 40 celdas
    assert abs(net_centre(b) - (court["top"] + h / 2)) <= 1
    by = {(c["ix"], c["iy"]): c for c in b["cells"] if c["painted"]}
    assert set(by) == set(cells)
    for (ix, iy), c in by.items():
        want_left = court["left"] + ix * w / NX
        want_top = court["top"] + (NY - 1 - iy) * h / NY
        assert abs(c["left"] - want_left) <= 1 and abs(c["top"] - want_top) <= 1, ((ix, iy), c, want_left, want_top)
        assert abs(c["width"] - w / NX) <= 1 and abs(c["height"] - h / NY) <= 1
        assert c["top"] + c["height"] / 2 > net_centre(b)
    return by


def test_sc11_orientation_one_cell_per_quadrant(probe, tmp_path):
    cells = {(1, 2): 10.0, (18, 5): 20.0, (2, 17): 30.0, (17, 12): 40.0}
    probe.load_report(write_text(tmp_path, "quad.json", json.dumps(hand_report({"P1": cells}))))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    by = assert_orientation(probe, cells)
    assert by[(1, 2)]["left"] < by[(18, 5)]["left"] and by[(2, 17)]["left"] < by[(17, 12)]["left"]
    assert by[(1, 2)]["top"] > by[(2, 17)]["top"] and by[(18, 5)]["top"] > by[(17, 12)]["top"]
    probe.assert_clean()


def test_sc4_side_change_is_folded_below_and_the_table_keeps_both_halves(probe, tmp_path):
    zero = {s: {z: 0.0 for z in ("net", "transition", "defense")} for s in ("near", "far")}
    zones = {"P1": {"near": {**zero["near"], "defense": 60.0}, "far": {**zero["far"], "defense": 40.0}}}
    cells = {(5, 2): 100.0}
    probe.load_report(write_text(tmp_path, "side.json", json.dumps(hand_report({"P1": cells}, zones))))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    b = boxes(probe, "P1")
    painted = [c for c in b["cells"] if c["painted"]]
    assert len(painted) == 1 and painted[0]["top"] > net_centre(b)
    _, rows = probe.table("#zones-table")
    assert rows[0] == ["P1", "0,0", "0,0", "60,0", "0,0", "0,0", "40,0"]
    assert probe.text("#heatmap-note") == map_constants()["NOTE"] + " Origen de los puntos: rallies detectados."
    probe.assert_clean()


def parse_legend(probe: Probe) -> dict:
    return probe.page.evaluate(
        """() => { const f = id => { const e = document.getElementById(id); if (!e) return null;
                     return {s: e.dataset.s, text: e.textContent,
                             bg: getComputedStyle(e.querySelector(".swatch")).backgroundColor}; };
                   return {text: document.getElementById("heatmap-legend").textContent,
                           min: f("heatmap-min"), max: f("heatmap-max")}; }"""
    )


def check_legend_extremes(probe: Probe, rep: dict) -> tuple[float, float]:
    values = [v for pid in PIDS if rep["players"][pid]["play"] and rep["players"][pid]["play"]["map"]
              for row in play_grid(rep, pid) for v in row]
    lo, hi = min(v for v in values if v > 0), max(values)
    leg = parse_legend(probe)
    assert float(leg["min"]["s"]) == lo and float(leg["max"]["s"]) == hi
    assert leg["min"]["text"].endswith(f2s(lo)) and leg["max"]["text"].endswith(f2s(hi))
    assert map_constants()["SCOPE"] in leg["text"]
    return lo, hi


def test_sc5_scale_legend_and_monotone_colours(probe, report_files):
    probe.load_report(report_files["W0"])
    rep = json.loads(report_text("W0"))
    lo, hi = check_legend_extremes(probe, rep)
    pos = [v for pid in PIDS for row in play_grid(rep, pid) for v in row if v > 0]
    pairs = []
    for pid in PIDS:
        grid = play_grid(rep, pid)
        pairs += [(grid[c["iy"]][c["ix"]], rgb(c["bg"])) for c in read_cells(probe, pid) if is_painted(c["bg"])]
    assert len(pairs) == len(pos)
    by_value: dict[float, set] = {}
    for v, col in pairs:
        by_value.setdefault(v, set()).add(col)
    assert all(len(cols) == 1 for cols in by_value.values())  # mismo valor, mismo color
    ordered = [next(iter(by_value[v])) for v in sorted(by_value)]
    for a, b in itertools.pairwise(ordered):
        assert all(x >= y for x, y in zip(a, b, strict=True)), (a, b)  # más segundos, nunca más claro
    leg = parse_legend(probe)
    assert rgb(leg["min"]["bg"]) == next(iter(by_value[lo]))
    assert rgb(leg["max"]["bg"]) == next(iter(by_value[hi]))
    probe.assert_clean()


def test_sc5b_common_scale_between_players(probe, tmp_path):
    cells = {"P1": {(3, 3): 40.0}, "P2": {(4, 4): 10.0}, "P3": {(5, 5): 10.0}}
    probe.load_report(write_text(tmp_path, "scale.json", json.dumps(hand_report(cells))))
    col = {pid: [rgb(c["bg"]) for c in read_cells(probe, pid) if is_painted(c["bg"])] for pid in PIDS}
    assert [len(col[p]) for p in PIDS] == [1, 1, 1, 0]
    assert col["P2"] == col["P3"]
    p1, p2 = col["P1"][0], col["P2"][0]
    assert all(b >= a for a, b in zip(p1, p2, strict=True)) and p1 != p2  # P2 más claro que P1
    assert len(read_cells(probe, "P4")) == 400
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


def play_oracle(rep: dict) -> tuple[str, list, list[str]]:
    """Del Markdown del mismo informe: nota de juego, filas de la tabla y líneas de jugadores sin mapa."""
    lines = details_of(rep)["Tiempo de juego"]
    paragraphs = md_paragraphs(lines)
    rows = md_table(lines)[1] if any(ln.startswith("|") for ln in lines) else []
    return paragraphs[0], rows, [p.removeprefix("- ") for p in paragraphs[1:]]


def check_play_texts(probe: Probe, rep: dict):
    note, rows, missing = play_oracle(rep)
    assert probe.text("#zones-caption") == ZONES_CAPTION
    old = rep["schema_version"] in ("1.0", "1.1")
    assert probe.text("#play-old" if old else "#play-note") == note
    if rows:
        head, got = probe.table("#play-table")
        assert head == list(PLAY_HEADER) and got == rows and len(got) == 4
    else:
        assert probe.count("#play-table") == 0
    lines = probe.page.evaluate('[...document.querySelectorAll("#play-missing p")].map(p => p.textContent)')
    assert lines == missing
    return note


@pytest.mark.parametrize(("name", "source"), [("J0", "marks"), ("W0", "rallies"), ("W0", "serves")])
def test_sc12_play_texts_and_legend_equal_markdown(probe, report_files, tmp_path, name, source):
    rep = json.loads(report_text(name))
    path = report_files[name]
    if rep["play"]["source"] != source:
        rep["play"]["source"] = source
        path = write_text(tmp_path, "serves.json", json.dumps(rep))
    probe.load_report(path)
    note = check_play_texts(probe, rep)
    assert PLAY_SOURCE_LABELS[source] in note and (PLAY_AUTO in note) == (source != "marks")
    check_legend_extremes(probe, rep)
    order = probe.page.evaluate(
        """[...document.querySelectorAll(
             "#zones-caption, #zones-table, #play-note, #play-table, #heatmap-legend, #map-short, #map-help, "
             + "#heatmap-note, #heatmaps")].map(e => e.id)""")
    assert order == ["heatmaps", "heatmap-legend", "map-short", "map-help", "heatmap-note", "zones-caption",
                     "zones-table", "play-note", "play-table"]
    probe.assert_clean()


@pytest.mark.parametrize("name", ["R1", "R2", "R3", "R4", "W0E", "J0P2", "W0P2"])
def test_sc13_players_without_map_have_no_court(probe, report_files, name):
    probe.load_report(report_files[name])
    rep = json.loads(report_text(name))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    check_play_texts(probe, rep)
    missing = {e["path"]: e["reason"] for e in rep["missing"]}
    without = 0
    for pid in PIDS:
        play = rep["players"][pid]["play"]
        if play is not None and play["map"] is not None:
            assert probe.count(f"#heatmap-{pid} .court") == 1
            assert probe.count(f"#heatmap-{pid} .heatmap-cell") == 400
            continue
        without += 1
        reason = missing[f"/players/{pid}/play" + ("" if play is None else "/map")]
        assert probe.text(f"#heatmap-{pid} .heatmap-unavailable") == PLAY_UNAVAILABLE[reason]
        assert probe.count(f"#heatmap-{pid} .court") == 0 and probe.count(f"#heatmap-{pid} .heatmap-cell") == 0
    assert without >= 1
    probe.assert_clean()


@pytest.mark.parametrize("name", ["W10", "W11"])
def test_sc14_old_schemas_keep_their_tables_and_ask_to_generate_again(probe, report_files, name):
    probe.load_report(report_files[name])
    assert probe.text("#play-old") == PLAY_OLD_SCHEMA
    assert probe.count(".heatmap-cell") == 0 and probe.count(".court") == 0 and probe.count(".heatmap") == 0
    assert probe.count("#heatmap-legend") == 0 and probe.count("#play-note") == 0
    assert probe.count("#play-table") == 0
    rep = json.loads(report_text(name))
    assert PLAY_OLD_SCHEMA in md_paragraphs(details_of(rep)["Tiempo de juego"])
    check_page_equals_markdown(probe, rep)
    probe.assert_clean()


def test_sc22_note_and_no_controls(probe, report_files):
    probe.load_report(report_files["J0"])
    want = map_constants()["NOTE"] + " Origen de los puntos: " + PLAY_SOURCE_LABELS["marks"] + "."
    assert probe.text("#heatmap-note") == want
    for word in ("girada 180°", "no significa 0 s", "juego"):
        assert word in want
    assert probe.count("#report button, #report input, #report select") == 0
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# T-305 (h): líneas de la pista
# --------------------------------------------------------------------------------------------------------------


def line_ends(box: dict) -> list[tuple[float, float]]:
    """Extremos de una línea sobre el eje de su caja (arriba-izquierda primero)."""
    if box["width"] >= box["height"]:
        y = box["top"] + box["height"] / 2
        return [(box["left"], y), (box["left"] + box["width"], y)]
    x = box["left"] + box["width"] / 2
    return [(x, box["top"]), (x, box["top"] + box["height"])]


def to_px(court: dict, x: float, y: float) -> tuple[float, float]:
    """(0, 0) abajo a la izquierda de la caja de `.court` y (10, 20) arriba a la derecha."""
    return (court["left"] + x / COURT_WIDTH * court["width"],
            court["top"] + court["height"] - y / COURT_LENGTH * court["height"])


@pytest.mark.parametrize("size", [(360, 740), (390, 844), (1280, 800)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_sc19_the_eight_lines_are_in_place(probe, report_files, size):
    probe.page.set_viewport_size({"width": size[0], "height": size[1]})
    probe.load_report(report_files["W0"])
    assert probe.count(".court") == 4
    for pid in PIDS:
        b = boxes(probe, pid)
        court = b["court"]
        assert abs(court["width"] / COURT_WIDTH - court["height"] / COURT_LENGTH) <= 0.05, court  # misma escala
        assert [x["i"] for x in b["lines"]] == list(range(8)), pid
        for box, segment in zip(b["lines"], COURT_LINES, strict=True):
            want = sorted((to_px(court, *p) for p in segment), key=lambda p: (p[1], p[0]))
            for (gx, gy), (wx, wy) in zip(line_ends(box), want, strict=True):
                assert abs(gx - wx) <= 1 and abs(gy - wy) <= 1, (pid, box["i"], (gx, gy), (wx, wy))
    probe.assert_clean()


def test_sc19_wide_caption_does_not_stretch_the_court(probe, report_files):
    """Un pie de figura más ancho que la pista (letra grande, texto largo) no estira `.court` ni descoloca las líneas."""
    probe.load_report(report_files["W0"])
    cell = cell_px(probe.page.viewport_size["width"])
    probe.page.evaluate(
        """() => document.querySelectorAll(".heatmap figcaption").forEach((e) => {
               e.style.fontSize = "32px"; e.style.whiteSpace = "nowrap"; e.textContent = "Jugador con un nombre largo"; })""")
    for pid in PIDS:
        b = boxes(probe, pid)
        court = b["court"]
        assert probe.page.locator(f"#heatmap-{pid} figcaption").bounding_box()["width"] > NX * cell + 20
        assert abs(court["width"] - NX * cell) <= 1 and abs(court["height"] - NY * cell) <= 1, (pid, court)
        for box, segment in zip(b["lines"], COURT_LINES, strict=True):
            want = sorted((to_px(court, *p) for p in segment), key=lambda p: (p[1], p[0]))
            for (gx, gy), (wx, wy) in zip(line_ends(box), want, strict=True):
                assert abs(gx - wx) <= 1 and abs(gy - wy) <= 1, (pid, box["i"], (gx, gy), (wx, wy))
        right = max(c["left"] + c["width"] for c in b["cells"])
        assert abs(right - (court["left"] + court["width"])) <= 1, (pid, right, court)
    probe.assert_clean()


def decode_png(data: bytes) -> tuple[int, int, list[bytes]]:
    """`(ancho, alto, filas RGB)` de un PNG de 8 bits RGB o RGBA sin entrelazar (lo que devuelve Chromium)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, bytearray(), None
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + size]
        if kind == b"IHDR":
            header = body
        elif kind == b"IDAT":
            idat += body
        pos += 12 + size
    w, h = int.from_bytes(header[:4], "big"), int.from_bytes(header[4:8], "big")
    assert header[8] == 8 and header[9] in (2, 6) and header[12] == 0
    bpp = 3 if header[9] == 2 else 4
    raw, stride = zlib.decompress(bytes(idat)), w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        start = y * (stride + 1)
        kind, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if kind == 1:
                line[i] = (line[i] + a) & 255
            elif kind == 2:
                line[i] = (line[i] + b) & 255
            elif kind == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = line
        rows.append(bytes(line) if bpp == 3 else bytes(v for i, v in enumerate(line) if i % 4 != 3))
    return w, h, rows


def luminance(colour: tuple[int, ...]) -> float:
    def channel(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in colour)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    lo, hi = sorted((luminance(a), luminance(b)))
    return (hi + 0.05) / (lo + 0.05)


FILL = {"P1": 0.0001, "P2": 0.1, "P3": 100.0, "P4": 0.0}  # en la escala logarítmica: t = 0, 0,5 y 1
# (línea, punto de la línea en metros lejos de los cruces): las que cruzan las dos mitades se miden en las dos
PROBES = ((0, (2.25, 0.0)), (1, (10.0, 7.25)), (1, (10.0, 13.25)), (2, (2.25, 20.0)), (3, (0.0, 7.25)),
          (3, (0.0, 13.25)), (4, (2.25, 10.0)), (5, (2.25, 3.05)), (6, (2.25, 16.95)), (7, (5.0, 7.25)),
          (7, (5.0, 13.25)))


def ramp(t: float) -> tuple[int, ...]:
    """Color de la rampa en `t` ∈ [0, 1], redondeado como `Math.round`."""
    m = map_constants()
    return tuple(math.floor(lo + (hi - lo) * t + 0.5) for lo, hi in zip(m["COLOR_LOW"], m["COLOR_HIGH"], strict=True))


def expected_colour(v: float) -> tuple[int, ...]:
    """T-310: escala logarítmica entre el menor valor > 0 y el mayor de los cuatro."""
    lo = min(x for x in FILL.values() if x > 0)
    return ramp(math.log(v / lo) / math.log(max(FILL.values()) / lo))


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("size", [(360, 740), (390, 844), (1280, 800)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_sc20_lines_contrast_with_every_colour_of_the_scale(probe, tmp_path, size, scheme):
    probe.page.set_viewport_size({"width": size[0], "height": size[1]})
    probe.page.emulate_media(color_scheme=scheme)
    probe.load_report(write_text(tmp_path, "fill.json", json.dumps(hand_report({}, fill=FILL))))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    clip = probe.page.evaluate(
        """() => { const r = document.getElementById("heatmaps").getBoundingClientRect();
                   return {x: Math.floor(r.left + scrollX) - 10, y: Math.floor(r.top + scrollY) - 10,
                           width: Math.ceil(r.width) + 20, height: Math.ceil(r.height) + 20}; }""")
    scroll = probe.page.evaluate("[scrollX, scrollY]")
    png = probe.page.screenshot(full_page=True, clip=clip, scale="css")
    width, height, rows = decode_png(png)
    assert (width, height) == (clip["width"], clip["height"])

    def pixel(x: int, y: int) -> tuple[int, ...]:
        return tuple(rows[y][3 * x:3 * x + 3])

    background = pixel(1, 1)
    assert (luminance(background) < 0.1) == (scheme == "dark"), background
    worst: dict[tuple[str, int], float] = {}
    for pid in PIDS:
        court = boxes(probe, pid)["court"]
        court = {**court, "left": court["left"] + scroll[0] - clip["x"], "top": court["top"] + scroll[1] - clip["y"]}
        for line, (x, y) in PROBES:
            (ax, ay), (_bx, by) = COURT_LINES[line]
            horizontal = ay == by
            assert (y == ay) if horizontal else (x == ax)
            px, py = to_px(court, x, y)
            centre = py if horizontal else px
            for side in (-1, 1):
                far = int(centre + side * 5)
                path = range(min(far, int(centre)), max(far, int(centre)) + 1)
                sample = [pixel(int(px), i) if horizontal else pixel(i, int(py)) for i in path]
                neighbour = pixel(int(px), far) if horizontal else pixel(far, int(py))
                # qué debe haber al lado: el calor dentro de la pista y bajo la red; el fondo de la página si no
                mx = x + (0 if horizontal else side * 0.3)
                my = y + (-side * 0.3 if horizontal else 0)
                inside = 0 < mx < COURT_WIDTH and 0 < my < COURT_LENGTH / 2 and FILL[pid] > 0
                want = expected_colour(FILL[pid]) if inside else background
                assert max(abs(a - b) for a, b in zip(neighbour, want, strict=True)) <= 2, (
                    pid, line, side, neighbour, want)
                best = max(contrast(neighbour, p) for p in sample)
                worst[pid, line] = min(best, worst.get((pid, line), best))
    bad = {k: round(v, 2) for k, v in worst.items() if v < 3.0}
    assert not bad, bad
    assert len(worst) == 4 * 8
    print(f"SC20 {scheme}: contraste mínimo {min(worst.values()):.2f}")
    probe.assert_clean()


def test_sc21_lines_do_not_capture_the_pointer(probe, tmp_path):
    probe.load_report(write_text(tmp_path, "fill.json", json.dumps(hand_report({}, fill=FILL))))
    probe.page.locator("#heatmap-P2 .court").scroll_into_view_if_needed()
    court = boxes(probe, "P2")["court"]
    one_px = COURT_WIDTH / court["width"]
    # sobre la línea de saque (cruza la fila iy = 6) y a 1 px de la central, sobre la celda de su izquierda
    for (x, y), (ix, iy) in (((2.25, 3.05), (4, 6)), ((5.0 - one_px, 7.25), (9, 14))):
        px, py = to_px(court, x, y)
        got = probe.page.evaluate(
            """([x, y]) => { const e = document.elementFromPoint(x, y);
                             return {cls: e.className, ix: e.dataset.ix, iy: e.dataset.iy, s: e.dataset.s,
                                     title: e.title, fig: e.closest("figure").id}; }""", [px, py])
        assert got == {"cls": "heatmap-cell", "ix": str(ix), "iy": str(iy), "s": "0.1", "title": f2s(FILL["P2"]),
                       "fig": "heatmap-P2"}, got
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# T-308: ámbito, avisos, marcas, nombres, móvil y aspecto
# --------------------------------------------------------------------------------------------------------------

IDENTIFIERS = re.compile(r"(?<![A-Za-z0-9_])(?:P[1-4]|T[12])(?![A-Za-z0-9_])")
VETOED = ("esquema", "fotograma", "fps", "casco convexo", "puerta de parada", "punto de apoyo", "suavizado",
          "interpolado", "percentil", "homografía", "píxel", "parámetro", "tracker", "json")
VIEWPORTS = ((360, 740), (390, 844), (1280, 800))


def main_texts(probe: Probe) -> str:
    """Texto visible con lo técnico cerrado, más los `title` y `aria-label` de fuera de lo plegado."""
    return probe.page.evaluate(
        """() => {
             const attrs = [...document.querySelectorAll("[title], [aria-label]")]
               .filter(e => !e.closest("#technical"))
               .map(e => (e.getAttribute("title") || "") + " " + (e.getAttribute("aria-label") || ""));
             return document.body.innerText + " " + attrs.join(" ");
           }""")


def load_case(probe: Probe, tmp_path: Path, case: str, named: str) -> dict:
    raw = view_report(case, named)
    probe.load_report(write_text(tmp_path, f"{named}.json", raw))
    return json.loads(raw)


@pytest.mark.parametrize("named", ["short", "long", "none"])
@pytest.mark.parametrize("case", VIEW_CASES)
def test_t308_page_equals_markdown_in_every_case(probe, tmp_path, case, named):
    rep = load_case(probe, tmp_path, case, named)
    md = report_markdown(rep)
    if named == "long":  # el Markdown lleva barras delante de los signos; la página enseña el nombre tal cual
        labels = [probe.text(f"#card-{p} h3 .name") for p in PIDS]
        assert labels == [LONG_NAMES[p] for p in PIDS]
        assert all(escape_name(n) in md for n in labels)
    else:
        check_page_equals_markdown(probe, rep)
    probe.assert_clean()


@pytest.mark.parametrize("case", ["marks", "mezcla", "perdido", "marks sin pelota"])
def test_t308_sc11_no_identifiers_with_names(probe, tmp_path, case):
    load_case(probe, tmp_path, case, "short")
    shown = main_texts(probe)
    assert not IDENTIFIERS.search(shown), IDENTIFIERS.findall(shown)
    assert all(n in shown for n in NAMES.values()) and "Ana y Bea" in shown and "Carla y Dani" in shown
    aria = probe.page.evaluate('[...document.querySelectorAll(".court")].map(c => c.getAttribute("aria-label"))')
    assert aria == [f"Mapa de calor de juego de {NAMES[p]}" for p in PIDS][:len(aria)]
    probe.assert_clean()


def test_t308_sc15_report_1_2_opens_and_says_what_it_lacks(probe, tmp_path):
    rep = to_v12(json.loads(report_text("W0")))
    probe.load_report(write_text(tmp_path, "v12.json", json.dumps(rep)))
    check_page_equals_markdown(probe, rep)
    warnings = paragraphs_of(probe, "#warnings p")
    assert warnings[0].startswith("Este informe es de una versión anterior: no trae ")
    assert probe.count(".court") == 4
    probe.assert_clean()


@pytest.mark.parametrize("case", [
    ("nombre repetido", lambda d: _set(d, "/names/P2", "Ana"), "/names/P2"),
    ("nombre vacío", lambda d: _set(d, "/names/P1", ""), "/names/P1"),
    ("nombre con barra", lambda d: _set(d, "/names/P3", "a|b"), "/names/P3"),
    ("nombre con U+FEFF", lambda d: _set(d, "/names/P4", "\ufeffDani"), "/names/P4"),
    ("nombre con sustituto", lambda d: _set(d, "/names/P4", "Da\udcffni"), "/names/P4"),
    ("sin names", lambda d: delete_pointer(d, "/names"), "/names"),
    ("sin reliability", lambda d: delete_pointer(d, "/reliability"), "/reliability"),
    ("low no booleano", lambda d: _set(d, "/reliability/play/players/P1/low", "no"),
     "/reliability/play/players/P1/low"),
    ("sin params", lambda d: delete_pointer(d, "/meta/params/reliability"), "/meta/params/reliability"),
    ("sin juego de pareja", lambda d: delete_pointer(d, "/teams/T1/play"), "/teams/T1/play"),
    ("null sin motivo", lambda d: _set(d, "/players/P1/play/movement", None), "/players/P1/play/movement"),
], ids=lambda c: c[0])
def test_t308_invalid_1_3_report_is_an_error(probe, tmp_path, case):
    _, mutate, needle = case
    doc = json.loads(view_report("marks", "short"))
    mutate(doc)
    probe.load_report(write_text(tmp_path, "bad.json", json.dumps(doc)))
    assert_error_state(probe, needle)
    probe.assert_clean()


def test_t308_pair_never_together_says_no_data_in_transitions(probe, tmp_path):
    raw = never_together_report()
    probe.load_report(write_text(tmp_path, "apart.json", raw))
    check_page_equals_markdown(probe, json.loads(raw))
    assert probe.page.locator("#team-T1 dd").all_text_contents()[-1] == NO_DATA
    probe.assert_clean()


def test_t308_pair_never_together_in_the_whole_match_has_a_dash_in_transitions(probe, tmp_path):
    doc = json.loads(never_together_report())
    positioning = doc["teams"]["T1"]["positioning"]
    positioning["pct"] = dict.fromkeys(positioning["pct"])
    positioning["time_s"], positioning["transitions"] = dict.fromkeys(positioning["time_s"], 0.0), []
    doc["missing"] = sorted(
        [*doc["missing"], *({"path": f"/teams/T1/positioning/pct/{s}", "reason": "no_pair_data"}
                            for s in ("attack", "mixed", "defense"))], key=lambda e: e["path"])
    probe.load_report(write_text(tmp_path, "never.json", json.dumps(doc)))
    check_page_equals_markdown(probe, doc)
    _, rows = probe.table("#teams-table")
    assert rows[0][-1] == "—" and rows[1][-1].isdigit()
    probe.assert_clean()


@pytest.mark.parametrize("decimals", [28, 60])
def test_t308_a_name_that_looks_like_a_long_number_wraps(probe, tmp_path, decimals):
    name = "1," + "1" * decimals
    doc = json.loads(view_report("marks", "short"))
    doc["names"]["P1"] = name
    probe.page.set_viewport_size({"width": 360, "height": 740})
    probe.load_report(write_text(tmp_path, "num.json", json.dumps(doc)))
    probe.page.evaluate("document.getElementById('technical').open = true")
    cells = probe.page.evaluate(
        """n => [...document.querySelectorAll("td, dd")].filter(c => c.textContent === n)
                  .map(c => c.classList.contains("num"))""", name)
    assert probe.page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 0
    assert cells and not any(cells), cells
    # ninguna cifra del informe lleva más decimales que los que `keepWhole` deja sin partir
    assert max(*DECIMALS.values(), rv.PCT_DECIMALS) <= 3
    probe.assert_clean()


@pytest.mark.parametrize(("events", "sides"), [("none", True), ("all", False)])
def test_t308_sc4b_page_with_marks(probe, tmp_path, events, sides):
    raw = marks_report(events, sides)
    probe.load_report(write_text(tmp_path, "marks.json", raw))
    check_page_equals_markdown(probe, json.loads(raw))
    assert (probe.count("#ball-whole"), probe.count("#winners-not-marks")) == (1, int(sides))
    probe.assert_clean()


@pytest.mark.parametrize("name", ["x{no_position_pct}y", "x{pareja}y", "x{nombre}y"])
def test_t308_a_name_with_a_placeholder_is_not_replaced(probe, tmp_path, name):
    doc = json.loads(view_report("perdido", "short"))
    doc["names"]["P1"] = name
    probe.load_report(write_text(tmp_path, "ph.json", json.dumps(doc)))
    shown = paragraphs_of(probe, "#warnings p")
    assert shown == list(rv.view(doc).warnings)  # sin las barras del Markdown
    assert any(f"{name} durante el " in w and f"de la pareja {name} y Bea son" in w for w in shown)
    probe.assert_clean()


CHECK_LAYOUT_JS = r"""
() => {
  const out = {clipped: [], covered: [], small: [], faint: [], low: [], split: []};
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const cell = n.parentElement.closest("td, dd");
    if (!cell || !n.parentElement.checkVisibility() || !/^-?\d+(,\d+)?$/.test(n.textContent)) continue;
    const digits = document.createRange();
    digits.selectNodeContents(n);
    if (new Set([...digits.getClientRects()].map(r => Math.round(r.top))).size > 1) out.split.push(n.textContent);
  }
  const root = document.documentElement;
  out.wide = root.scrollWidth - root.clientWidth;
  const lum = c => {
    const [r, g, b] = c.map(v => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const parse = s => s.match(/[\d.]+/g).map(Number);
  const background = e => {
    for (; e; e = e.parentElement) {
      const c = parse(getComputedStyle(e).backgroundColor);
      if (c.length < 4 || c[3] === 1) return c.slice(0, 3);
    }
    return [255, 255, 255];
  };
  for (const e of document.querySelectorAll("body *")) {
    const own = [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim() !== "");
    if (!own || !e.checkVisibility() || e.closest("thead")) continue;
    const name = e.tagName + " " + e.textContent.slice(0, 30);
    const style = getComputedStyle(e);
    if (parseFloat(style.fontSize) < 14) out.small.push(name);
    const a = lum(parse(style.color).slice(0, 3)), b = lum(background(e));
    if ((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05) < 4.5) out.faint.push(name);
    e.scrollIntoView({block: "center"});
    const range = document.createRange();
    range.selectNodeContents(e);
    for (const r of range.getClientRects()) {
      if (r.left < -0.5 || r.right > root.clientWidth + 0.5) out.clipped.push(name);
    }
    const first = range.getClientRects()[0];
    if (first) {
      const top = document.elementFromPoint(first.left + first.width / 2, first.top + first.height / 2);
      if (!top || !(e === top || e.contains(top) || top.contains(e))) out.covered.push(name);
    }
  }
  for (const c of document.querySelectorAll('button, input[type="file"], summary, #rallies-table tbody tr')) {
    if (c.checkVisibility() && c.getBoundingClientRect().height < 44) out.low.push(c.tagName + " " + c.id);
  }
  out.courts = [...document.querySelectorAll(".court")].map(c => {
    const r = c.getBoundingClientRect();
    return [r.width, r.height, r.left, r.right - root.clientWidth];
  });
  return out;
}
"""


@pytest.mark.parametrize("case", ["marks", "mezcla", "marks sin pelota"])
@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("size", VIEWPORTS, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t308_sc13_fits_the_screen(probe, tmp_path, size, scheme, case):
    probe.page.set_viewport_size({"width": size[0], "height": size[1]})
    probe.page.emulate_media(color_scheme=scheme)
    load_case(probe, tmp_path, case, "long")
    for opened in (False, True):
        probe.page.evaluate(
            "o => { for (const id of ['technical', 'map-help']) document.getElementById(id).open = o; }", opened)
        if opened:  # T-310: los selectores, recogidos en la primera vuelta, se miden en la segunda
            probe.page.click("#change-files")
        assert probe.page.locator("#report-file").is_visible() is opened
        got = probe.page.evaluate(CHECK_LAYOUT_JS)
        assert got["wide"] <= 0, (opened, got["wide"])
        for key in ("clipped", "covered", "small", "faint", "low", "split"):
            assert got[key] == [], (opened, key, got[key][:5])
        assert len(got["courts"]) == 4
        for width, height, left, past in got["courts"]:
            assert abs(width - NX * cell_px(size[0])) <= 1 and abs(height - 2 * width) <= 1 and left >= 0 and past <= 0
    body = probe.page.evaluate("getComputedStyle(document.body).backgroundColor")
    assert (luminance(rgb(body)) < 0.1) == (scheme == "dark"), body
    per_row = probe.page.evaluate(
        """() => { const tops = [...document.querySelectorAll("#heatmaps .card")]
                     .map(c => Math.round(c.getBoundingClientRect().top));
                   return tops.filter(t => t === tops[0]).length; }""")
    assert per_row == (2 if size[0] >= 700 else 1)
    probe.assert_clean()


@pytest.mark.parametrize("case", ["marks", "mezcla", "perdido sin puntos", "marks sin pelota", "serves"])
def test_t308_sc16_readable_on_a_phone(probe, tmp_path, case):
    probe.page.set_viewport_size({"width": 390, "height": 844})
    assert not probe.page.locator("#video").is_visible()  # no ocupa sitio hasta que se elige uno
    load_case(probe, tmp_path, case, "short")
    pairs = probe.page.evaluate(
        """[...document.querySelectorAll(".card dl div")]
             .map(d => [d.querySelector("dt").textContent, d.querySelector("dd").textContent])""")
    assert len(pairs) == 4 * 6 + 2 * 6 + 4 * 3 + 2 * 5
    for label, value in pairs:
        assert value and (label.endswith(")") or label == "Transiciones"), (label, value)
    shown = main_texts(probe).lower()
    assert [w for w in VETOED if re.search(rf"(?<![a-záéíóúñ]){w}", shown)] == []
    assert probe.page.evaluate("document.getElementById('technical').open") is False
    assert probe.page.evaluate("document.getElementById('report').lastElementChild.id") == "technical"
    order = probe.page.evaluate(
        """[...document.querySelectorAll("#heatmaps .card, #teams-cards, #ball-none, #shots-table")]
             .map(e => e.id)""")
    assert order[:5] == [f"card-{p}" for p in PIDS] + ["teams-cards"] and len(order) == 6
    probe.assert_clean()


def test_t308_video_shows_once_chosen(probe, video):
    assert not probe.page.locator("#video").is_visible()
    probe.load_video(video.path)
    assert probe.page.locator("#video").is_visible()
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# T-310: resumen, escala de color, tamaño, texto plegado y selectores (SC1–SC18 del diseño)
# --------------------------------------------------------------------------------------------------------------


def summary_shown(probe: Probe, tmp_path: Path, rep: dict) -> list[str]:
    """Carga `rep`, comprueba dónde está el resumen y devuelve sus frases."""
    probe.load_report(write_text(tmp_path, "summary.json", json.dumps(rep)))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    order = probe.page.evaluate('[...document.querySelectorAll("#warnings, #summary, #heatmaps")].map(e => e.id)')
    assert order == ["warnings", "summary", "heatmaps"]
    assert probe.text("#summary h2") == "Resumen"
    assert paragraphs_of(probe, "#report h2")[:2] == ["Resumen", "Jugadores"]
    return paragraphs_of(probe, "#summary p")


@pytest.mark.parametrize("scope", ["marks", "sin puntos"])
def test_t310_sc10_page_summary_of_the_matches(probe, tmp_path, scope):
    for m in MATCHES:
        rep = json.loads(match_views(m)[scope])
        shown = summary_shown(probe, tmp_path, rep)
        assert shown == summary_truth(rep), m
        assert shown == md_paragraphs(md_sections(report_markdown(rep))["Resumen"]), m
    probe.assert_clean()


def test_t310_sc11_page_summary_by_hand(probe, tmp_path):
    for case, (mutate, want) in SUMMARY_CASES.items():
        rep = mutate(json.loads(view_report("marks")))
        assert summary_shown(probe, tmp_path, rep) == want, case
    for older in (to_v10, to_v11, to_v12):
        rep = older(json.loads(view_report("marks")))
        assert summary_shown(probe, tmp_path, rep) == OLD_SUMMARY, rep["schema_version"]
    probe.assert_clean()


@pytest.mark.parametrize("named", ["short", "long", "none", "{nombre}", "{lista} {metros}", "*x*", "<b>"])
def test_t310_sc12_page_summary_equals_markdown_with_any_name(probe, tmp_path, named):
    for case, (mutate, _) in SUMMARY_CASES.items():
        rep = mutate(json.loads(view_report("marks", named if named in ("short", "long", "none") else "short")))
        if named not in ("short", "long", "none"):
            rep["names"] = {"P1": named, "P2": named + "2", "P3": named + "3", "P4": named + "4"}
        md = md_paragraphs(md_sections(report_markdown(rep))["Resumen"])
        shown = summary_shown(probe, tmp_path, rep)
        assert shown == [unescape(line) for line in md], case
        if rep["names"]:
            assert not any(line.startswith(tuple(rep["names"].values())) for line in shown), case
    assert probe.count("#summary b") == 0
    probe.assert_clean()


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("size", VIEWPORTS, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t310_sc13_summary_is_seen_without_scrolling(probe, tmp_path, size, scheme):
    probe.page.set_viewport_size({"width": size[0], "height": size[1]})
    probe.page.emulate_media(color_scheme=scheme)
    rep = load_case(probe, tmp_path, "marks", "short")
    assert not rv.view(rep).reliability_warnings
    bottom = probe.page.evaluate('document.getElementById("summary").getBoundingClientRect().bottom')
    assert probe.page.evaluate("window.scrollY") == 0
    assert bottom <= size[1], bottom
    print(f"SC13 {size} {scheme}: fin del resumen {bottom:.0f} px")
    probe.assert_clean()


# --- escala logarítmica y leyenda (SC4–SC9) ---------------------------------------------------------------------


def lstar(colour: tuple[int, ...]) -> float:
    """Claridad L* (CIELAB, D65) de un color sRGB."""
    y = luminance(colour)
    return 116 * y ** (1 / 3) - 16 if y > 216 / 24389 else y * 24389 / 27


def lab(colour: tuple[int, ...]) -> tuple[float, float, float]:
    def linear(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(v) for v in colour)
    xyz = (0.4124 * r + 0.3576 * g + 0.1805 * b, 0.2126 * r + 0.7152 * g + 0.0722 * b,
           0.0193 * r + 0.1192 * g + 0.9505 * b)
    fx, fy, fz = (v ** (1 / 3) if v > 216 / 24389 else (24389 / 27 * v + 16) / 116
                  for v, white in zip(xyz, (0.95047, 1.0, 1.08883), strict=True) for v in (v / white,))
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def spread(lightness: list[float]) -> tuple[float, float]:
    """`(P90 − P10 de L*, mayor fracción de celdas en una ventana móvil de 10 puntos, extremos incluidos)`."""
    import numpy as np

    values = np.sort(np.array(lightness))
    p10, p90 = np.percentile(values, [10, 90])
    share = max(np.searchsorted(values, v + 10.0, side="right") - i for i, v in enumerate(values)) / len(values)
    return float(p90 - p10), float(share)


def painted(probe: Probe) -> list[tuple[float, tuple[int, ...]]]:
    """`(segundos del DOM, color)` de las celdas pintadas de los cuatro mapas."""
    return [(float(c["s"]), rgb(c["bg"])) for pid in PIDS for c in read_cells(probe, pid) if is_painted(c["bg"])]


def legend_items(probe: Probe) -> list[dict]:
    return probe.page.evaluate(
        """[...document.querySelectorAll("#heatmap-legend .legend-item")].map(e => ({
             id: e.id, s: e.dataset.s, text: e.textContent,
             lines: new Set([...e.getClientRects()].map(r => Math.round(r.top))).size,
             bg: getComputedStyle(e.querySelector(".swatch")).backgroundColor}))""")


def check_legend(probe: Probe, values: list[float]) -> list[dict]:
    """Lo que toda leyenda cumple: segundos del informe, de menos a más, con el color de su celda, el mínimo y el máximo
    de ids `heatmap-min` y `heatmap-max` y ≥ 8 puntos de L* entre vecinas. Devuelve las muestras."""
    items = legend_items(probe)
    seconds = [float(i["s"]) for i in items]
    colour = {v: c for v, c in painted(probe)}
    assert seconds == sorted(set(seconds)) and set(seconds) <= set(values), seconds
    assert seconds[-1] == max(values)
    assert [i["id"] for i in items] == (["heatmap-min"] + [""] * (len(items) - 2) + ["heatmap-max"]
                                        if len(items) > 1 else ["heatmap-max"])
    for item, v in zip(items, seconds, strict=True):
        assert rgb(item["bg"]) == colour[v] and item["text"] == f2s(v) and item["lines"] == 1, item
    jumps = [lstar(rgb(a["bg"])) - lstar(rgb(b["bg"])) for a, b in itertools.pairwise(items)]
    assert all(j >= 8.0 for j in jumps), jumps
    return items


def json_values(rep: dict) -> list[float]:
    return [v for pid in PIDS for row in play_grid(rep, pid) for v in row if v > 0]


def test_t310_sc4_to_sc8_scale_and_legend_in_the_matches(probe, tmp_path):
    spreads, control, jumps, counts = [], [], [], []
    for m in MATCHES:
        raw = match_views(m)["marks"]
        rep = json.loads(raw)
        probe.load_report(write_text(tmp_path, f"{m}.json", raw))
        cells, colours = [], {}
        for pid in PIDS:
            grid = play_grid(rep, pid)
            for c in read_cells(probe, pid):
                v = float(c["s"])
                assert v == grid[c["iy"]][c["ix"]] and is_painted(c["bg"]) == (v > 0), (m, pid, c)  # SC7
                if v > 0:
                    cells.append((v, rgb(c["bg"])))
                    colours.setdefault(v, set()).add(rgb(c["bg"]))
        values = json_values(rep)
        assert sorted(v for v, _ in cells) == sorted(values)
        assert all(len(c) == 1 for c in colours.values()), m  # los mismos segundos, el mismo color
        ramp_l = [lstar(next(iter(colours[v]))) for v in sorted(colours)]
        assert all(a >= b for a, b in itertools.pairwise(ramp_l)), m  # más segundos, la claridad nunca sube
        spreads.append(spread([lstar(c) for _, c in cells]))  # SC4
        control.append(spread([lstar(ramp(v / max(values))) for v in values]))  # SC5
        items = check_legend(probe, values)  # SC8
        assert len(items) >= 5 and float(items[0]["s"]) == min(values), (m, items)
        counts.append(len(items))
        jumps.append(min(lstar(rgb(a["bg"])) - lstar(rgb(b["bg"])) for a, b in itertools.pairwise(items)))
        if m == 0:
            print("SC8 partido 0:", [i["text"] for i in items])
    print(f"SC4 P90-P10 {min(s for s, _ in spreads):.1f}-{max(s for s, _ in spreads):.1f}, mayor ventana "
          f"{100 * min(w for _, w in spreads):.1f}-{100 * max(w for _, w in spreads):.1f} %")
    print(f"SC5 control P90-P10 {min(s for s, _ in control):.1f}-{max(s for s, _ in control):.1f}, mayor ventana "
          f"{100 * min(w for _, w in control):.1f}-{100 * max(w for _, w in control):.1f} %")
    print(f"SC8 muestras {min(counts)}-{max(counts)}, salto mínimo de L* {min(jumps):.1f}-{max(jumps):.1f}")
    assert all(s >= 30.0 and w <= 0.5 for s, w in spreads), spreads
    assert not any(s >= 30.0 and w <= 0.5 for s, w in control), control
    probe.assert_clean()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_t310_sc6_least_time_differs_from_the_card_background(probe, report_files, scheme):
    probe.page.emulate_media(color_scheme=scheme)
    probe.load_report(report_files["J0"])
    background = rgb(probe.page.evaluate(
        """() => { let e = document.getElementById("card-P1");
                   while (getComputedStyle(e).backgroundColor === "rgba(0, 0, 0, 0)") e = e.parentElement;
                   return getComputedStyle(e).backgroundColor; }"""))
    assert (luminance(background) < 0.1) == (scheme == "dark"), background
    least = min(painted(probe))[1]
    delta = math.dist(lab(least), lab(background))
    print(f"SC6 {scheme}: ΔE*ab {delta:.1f}")
    assert delta >= 10.0
    probe.assert_clean()


def filled(value: float, cells: dict[tuple[int, int], float]) -> dict:
    """Los cuatro mapas llenos de `value` salvo las celdas `cells` de P1."""
    doc = hand_report({}, fill=dict.fromkeys(PIDS, value))
    for (ix, iy), v in cells.items():
        doc["players"]["P1"]["play"]["map"]["grid_s"][iy][ix] = v
    return doc


@pytest.mark.parametrize(
    ("value", "cells", "legend"),
    [
        (3.0, {}, [3.0]),  # todas iguales
        (0.3, {(0, 0): 0.1 + 0.2}, [0.1 + 0.2]),  # iguales salvo el último bit
        (10.0, {(0, 0): 40.0}, [10.0, 40.0]),  # dos valores
        (1.0, {(0, 0): 4.0, (1, 0): 16.0}, [1.0, 4.0, 16.0]),  # tres valores
        (0.04, {(0, 0): 0.0401, (1, 0): 20.0}, [0.04, 20.0]),  # dos casi iguales: no entran los dos
    ],
    ids=["iguales", "un bit", "dos", "tres", "pegados"],
)
def test_t310_sc9_degenerate_maps(probe, tmp_path, value, cells, legend):
    assert 0.1 + 0.2 != 0.3
    rep = filled(value, cells)
    probe.load_report(write_text(tmp_path, "hand.json", json.dumps(rep)))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    items = check_legend(probe, json_values(rep))
    assert [float(i["s"]) for i in items] == legend
    if len(legend) == 1:
        assert {c for _, c in painted(probe)} == {tuple(map_constants()["COLOR_HIGH"])}
    probe.assert_clean()


def test_t310_sc9_three_values_close_together_only_show_what_exists(probe, tmp_path):
    rep = filled(10.0, {(0, 0): 10.00002, (1, 0): 10.00004})
    probe.load_report(write_text(tmp_path, "close.json", json.dumps(rep)))
    items = check_legend(probe, json_values(rep))
    assert 1 <= len(items) <= 3
    probe.assert_clean()


# --- tamaño (SC1, SC3) -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("size", VIEWPORTS, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t310_sc1_courts_are_big_and_fit_the_screen(probe, tmp_path, size, scheme):
    probe.page.set_viewport_size({"width": size[0], "height": size[1]})
    probe.page.emulate_media(color_scheme=scheme)
    probe.load_report(write_text(tmp_path, "m0.json", match_views(0)["marks"]))
    for pid in PIDS:
        b = boxes(probe, pid)
        width, height = b["court"]["width"], b["court"]["height"]
        assert width >= (300 if size[0] == 1280 else 240), (pid, width)
        assert abs(height - 2 * width) <= 1 and width <= size[0] and height <= size[1], (pid, width, height)
        assert all(c["top"] + c["height"] / 2 > net_centre(b) for c in b["cells"]), pid
    print(f"SC1 {size} {scheme}: pista de {width:.0f} x {height:.0f} px")
    probe.assert_clean()


@pytest.mark.parametrize("width", [320, 700, 899, 900])
def test_t310_sc3_no_horizontal_scroll_at_the_breakpoints(probe, tmp_path, width):
    probe.page.set_viewport_size({"width": width, "height": 800})
    probe.load_report(write_text(tmp_path, "m0.json", match_views(0)["marks"]))
    for opened in (False, True):
        probe.page.evaluate(
            "o => { for (const id of ['technical', 'map-help']) document.getElementById(id).open = o; }", opened)
        extra = probe.page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert extra <= 0, (opened, extra)
    probe.assert_clean()


# --- menos texto, nada perdido (SC14–SC16) -----------------------------------------------------------------------

# Palabras visibles (con alguna letra) entre la última tarjeta y «Parejas», sin la leyenda ni «Sin dato de…»
WORDS_JS = r"""
() => {
  const heading = [...document.querySelectorAll("#report h2")].find(h => h.textContent === "Parejas");
  const range = document.createRange();
  range.setStartAfter(document.getElementById("heatmaps"));
  range.setEndBefore(heading);
  const words = [];
  const walker = document.createTreeWalker(document.getElementById("report"), NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const e = n.parentElement;
    if (!range.intersectsNode(n) || e.closest(".legend-item, #players-missing") || !e.checkVisibility()) continue;
    if (e.closest("details:not([open])") && !e.closest("summary")) continue;
    words.push(...n.textContent.split(/\s+/).filter(w => /\p{L}/u.test(w)));
  }
  return words;
}
"""


def test_t310_sc14_few_words_under_the_maps(probe, report_files, tmp_path):
    raws = [match_views(m)["marks"] for m in MATCHES]
    paths = [write_text(tmp_path, f"{m}.json", raw) for m, raw in zip(MATCHES, raws, strict=True)]
    counts = {}
    for path in [*paths, report_files["J0"], report_files["W10"], report_files["W11"]]:
        probe.load_report(path)
        counts[path.name] = len(probe.page.evaluate(WORDS_JS))
    print("SC14 palabras:", counts)
    assert max(counts.values()) <= 45 and min(counts.values()) >= 8, counts
    probe.assert_clean()


HELP_PHRASES = (
    "Distancia y velocidades en el suelo, estimadas. Red, transición y fondo: % del tiempo localizado en cada zona.",
    ("Lo jugado en las dos mitades de la pista va junto en la mitad de abajo, con la mitad lejana girada 180° (la "
     "derecha del jugador sigue siendo su derecha). La mitad de arriba sólo lleva las líneas: que esté vacía no "
     "significa 0 s. Sólo cuenta el tiempo de juego, el de dentro de los puntos. Origen de los puntos: marcas del "
     "usuario."),
    "Menos tiempo, color más claro; más tiempo, color más oscuro.",
    "El doble de oscuro no es el doble de tiempo: mira los segundos de la leyenda.",
    "La escala es común a los cuatro jugadores.",
    "Celda sin color de la mitad de abajo: 0 s.",
    "Cada celda enseña sus segundos al pasar el puntero.",
)
SHORT_HALVES = "Las dos mitades de la pista van juntas en la de abajo."
SHORT_ESTIMATED = "Distancia y velocidades en el suelo, estimadas."


def test_t310_sc15_map_help_keeps_everything_and_starts_closed(probe, report_files):
    probe.load_report(report_files["J0"])
    help_box = probe.page.locator("#map-help")
    summary = probe.page.locator("#map-help summary")
    assert help_box.evaluate("d => d.open") is False
    assert summary.text_content() == "Cómo se leen los mapas y las cifras"
    assert probe.text("#map-short") == f"{SHORT_HALVES} {SHORT_ESTIMATED}"
    for ident in ("players-main-note", "heatmap-note", "legend-help"):
        assert probe.page.locator(f"#map-help #{ident}").count() == 1
        assert not probe.page.locator(f"#{ident}").is_visible(), ident
    inside = probe.text("#map-help")
    assert [p for p in HELP_PHRASES if p not in inside] == []
    assert [w for w in VETOED if re.search(rf"(?<![a-záéíóúñ]){w}", inside.lower())] == []
    for press in (summary.click, lambda: summary.press("Enter"), lambda: summary.press(" ")):
        press()
        assert help_box.evaluate("d => d.open") is True
        assert probe.page.locator("#legend-help").is_visible()
        press()
        assert help_box.evaluate("d => d.open") is False
    probe.assert_clean()


def test_t310_sc15_map_help_opens_with_a_finger(browser, report_files):
    p = Probe(browser, report_files, has_touch=True, viewport={"width": 390, "height": 844}).open()
    try:
        p.load_report(report_files["J0"])
        p.page.locator("#map-help summary").tap()
        assert p.page.locator("#map-help").evaluate("d => d.open") is True
        p.assert_clean()
    finally:
        p.close()


def test_t310_sc15_without_maps_or_without_time(probe, report_files, tmp_path):
    probe.load_report(report_files["W10"])  # 1.0: sin mapa
    assert probe.text("#map-short") == SHORT_ESTIMATED
    assert probe.count("#map-help #players-main-note") == 1
    assert probe.count("#heatmap-note") + probe.count("#legend-help") + probe.count("#heatmap-legend") == 0
    probe.load_report(write_text(tmp_path, "zero.json", json.dumps(hand_report({}))))
    assert probe.count("#legend-help") == 0 and probe.count("#heatmap-note") == 1
    assert probe.text("#map-short") == f"{SHORT_HALVES} {SHORT_ESTIMATED}"
    probe.assert_clean()


@pytest.mark.parametrize("case", VIEW_CASES)
def test_t310_sc16_warnings_and_marks_are_never_folded(probe, tmp_path, case):
    rep = load_case(probe, tmp_path, case, "short")
    view = rv.view(rep)
    warnings = probe.page.locator("#warnings p")
    assert warnings.all_text_contents() == list(view.warnings)
    assert all(warnings.nth(i).is_visible() for i in range(warnings.count()))
    marked = probe.page.evaluate(
        """[...document.querySelectorAll(".card h3 .mark")].filter(e => e.checkVisibility())
             .map(e => e.closest(".card").id.replace(/^(card|team|tactics)-/, ""))""")
    assert set(marked) == set(view.marked)
    if view.mixed:
        for tid in ("T1", "T2"):
            for ident, n in ((f"#team-{tid}", 6), (f"#tactics-{tid}", 5)):
                figures = probe.page.locator(f"{ident} dd")
                assert figures.all_text_contents() == ["No fiable"] * n
                assert all(figures.nth(i).is_visible() for i in range(n))
    assert probe.page.evaluate("document.querySelectorAll('#report details[open]').length") == 0
    probe.assert_clean()


# --- selectores recogidos (SC17, SC18) ---------------------------------------------------------------------------


def pickers_state(probe: Probe) -> tuple[bool, bool, str, str]:
    """`(selectores a la vista, botón a la vista, aria-expanded, id del foco)`; el foco nunca está en algo oculto."""
    page = probe.page
    assert page.evaluate("document.activeElement === document.body || document.activeElement.checkVisibility()")
    shown = {page.locator("#report-file").is_visible(), page.locator("#video-file").is_visible()}
    assert len(shown) == 1, shown
    button = page.locator("#change-files")
    if button.is_visible():
        assert button.bounding_box()["height"] >= 44
    return shown.pop(), button.is_visible(), button.get_attribute("aria-expanded"), page.evaluate(
        "document.activeElement.id")


HIDDEN_BUTTON = (True, False, "true")
FOLDED = (False, True, "false")
UNFOLDED = (True, True, "true")


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_t310_sc17_pickers_fold_behind_one_button(probe, report_files, video, tmp_path, scheme):
    probe.page.emulate_media(color_scheme=scheme)
    assert pickers_state(probe)[:3] == HIDDEN_BUTTON
    probe.load_video(video.path)  # vídeo sin informe: nada cambia
    assert pickers_state(probe)[:3] == HIDDEN_BUTTON

    probe.page.focus("#report-file")
    probe.load_report(report_files["J0"])
    assert pickers_state(probe) == (*FOLDED, "change-files")  # el foco no se pierde al recoger
    button = probe.page.locator("#change-files")
    assert button.text_content() == "Cambiar informe o vídeo" and button.get_attribute("aria-controls") == "pickers"
    assert probe.page.locator("#pickers label").count() == 2

    for press in (button.click, lambda: button.press("Enter"), lambda: button.press(" ")):
        press()
        assert pickers_state(probe)[:3] == UNFOLDED
        press()
        assert pickers_state(probe)[:3] == FOLDED

    button.click()  # cancelar la elección: nada cambia
    before = probe.text("#report")
    with probe.page.expect_file_chooser():
        probe.page.click("#report-file")
    probe.page.set_input_files("#report-file", [])
    assert pickers_state(probe)[:3] == UNFOLDED and probe.text("#report") == before

    probe.page.focus("#video-file")  # elegir un vídeo con informe recoge
    probe.load_video(video.path)
    assert pickers_state(probe) == (*FOLDED, "change-files")

    button.click()  # un vídeo que no se puede reproducir enseña los selectores y su aviso
    probe.page.set_input_files("#video-file", str(write_text(tmp_path, "bad.webm", "no es un vídeo")))
    probe.page.wait_for_selector("#video-error", state="visible")
    assert pickers_state(probe)[:3] == UNFOLDED

    probe.load_report(write_text(tmp_path, "bad.json", "{"))
    assert pickers_state(probe)[:3] == HIDDEN_BUTTON and probe.page.locator("#error").is_visible()
    probe.assert_clean()


def test_t310_sc17_the_button_works_with_a_finger(browser, report_files):
    p = Probe(browser, report_files, has_touch=True, viewport={"width": 390, "height": 844}).open()
    try:
        p.load_report(report_files["J0"])
        p.page.locator("#change-files").tap()
        assert pickers_state(p)[:3] == UNFOLDED
        p.page.locator("#change-files").tap()
        assert pickers_state(p)[:3] == FOLDED
        p.assert_clean()
    finally:
        p.close()


def test_t310_sc18_another_report_leaves_nothing_of_the_first(probe, video, tmp_path):
    first = json.loads(view_report("marks"))
    second = json.loads(view_report("marks sin pelota"))
    second["names"] = {"P1": "Eva", "P2": "Fabi", "P3": "Gala", "P4": "Hugo"}
    probe.load_report(write_text(tmp_path, "a.json", json.dumps(first)))
    assert probe.count("#shots-table") == 1
    probe.page.click("#change-files")
    probe.load_report(write_text(tmp_path, "b.json", json.dumps(second)))
    assert pickers_state(probe)[:3] == FOLDED
    check_page_equals_markdown(probe, second)
    shown = main_texts(probe) + probe.page.evaluate("document.getElementById('report').textContent")
    assert [n for n in NAMES.values() if re.search(rf"\b{n}\b", shown)] == []
    assert probe.count("#shots-table") + probe.count("#rallies-table") + probe.count("#we-table") == 0
    assert probe.count("#summary") == 1 and probe.count(".court") == 4

    probe.page.click("#change-files")
    probe.load_video(video.path)
    assert pickers_state(probe)[:3] == FOLDED and probe.page.locator("#video").is_visible()

    probe.page.click("#change-files")
    probe.load_report(write_text(tmp_path, "broken.json", '{"schema_version": "1.3",'))
    assert_error_state(probe, "JSON")
    assert pickers_state(probe)[:3] == HIDDEN_BUTTON
    assert probe.page.evaluate("document.getElementById('report').childElementCount") == 0
    probe.assert_clean()


# --------------------------------------------------------------------------------------------------------------
# T-321: la táctica en la página (SC9–SC16, SC18 y SC19 del diseño)
# --------------------------------------------------------------------------------------------------------------


def load_text(probe: Probe, tmp_path: Path, raw: str) -> dict:
    probe.load_report(write_text(tmp_path, "tactics.json", raw))
    assert probe.page.evaluate("document.body.dataset.reportState") == "ready"
    return json.loads(raw)


def tactics_cards(probe: Probe) -> dict[str, list[str]]:
    """`{id: cifras}` de las seis tarjetas de la sección."""
    return {key: probe.page.locator(f"#tactics-{key} dd").all_text_contents() for key in (*PIDS, "T1", "T2")}


@pytest.mark.parametrize("case", VIEW_CASES)
def test_t321_sc9_with_long_names_figures_and_notes_are_the_markdown_ones(probe, tmp_path, case):
    rep = load_text(probe, tmp_path, view_report(case, "long"))
    md = report_markdown(rep)
    sec, det = md_sections(md), details_of(rep)
    title = TACTICS_MAIN[3:]
    for k, (ids, box) in enumerate(((PIDS, "players"), (("T1", "T2"), "teams"))):
        labels, got = cards(probe, ids, "tactics-")
        head, rows = md_table(sec[title], k)
        assert labels == head[1:] and [g[1:] for g in got] == [r[1:] for r in rows], box
        _, cells = probe.table(f"#tactics-{box}-table")
        assert [c[1:] for c in cells] == [r[1:] for r in md_table(det[TACTICS_FOLDED[4:]], k)[1]], box
        missing = paragraphs_of(probe, f"#tactics-{box}-missing p")
        assert all(ln in [unescape(x) for x in md_paragraphs(sec[title])] for ln in missing), box
    assert probe.text("#tactics-players-note") == players_note()
    assert probe.text("#tactics-teams-note") == teams_note()
    probe.assert_clean()


def test_t321_sc10_page_limits_come_from_the_report(probe, tmp_path):
    doc = json.loads(view_report("marks"))
    doc["meta"]["params"]["tactics"] = {"near_m": 1.5, "far_m": 6.25, "rope_min_m": 3.0, "rope_max_m": 4.125,
                                        "joint_speed": 0.75, "vel_window_s": 0.6}
    rep = load_text(probe, tmp_path, json.dumps(doc))
    assert probe.text("#tactics-players-note") == players_note("1,50", "6,25")
    assert probe.text("#tactics-teams-note") == teams_note("3,00", "4,12", "0,75")
    check_page_equals_markdown(probe, rep)
    probe.assert_clean()


@pytest.mark.parametrize("case", ["perdido", "perdido sin puntos", "mezcla", "mezcla sin puntos"])
def test_t321_sc11_sc12_page_marks_and_mixed_pairs(probe, tmp_path, case):
    rep = load_text(probe, tmp_path, view_report(case))
    view = rv.view(rep)
    marked = probe.page.evaluate(
        """[...document.querySelectorAll("#tactics .card h3 .mark")].map(e => e.closest(".card").id.slice(8))""")
    probe.page.evaluate("document.getElementById('technical').open = true")
    folded = [row for t in ("#tactics-players-table", "#tactics-teams-table") for row in probe.table(t)[1]]
    folded_marked = {r[0].removesuffix(" (Poco fiable)") for r in folded if r[0].endswith("(Poco fiable)")}
    assert folded_marked == {view.labels[k] for k in view.marked}
    assert set(marked) == set(view.marked)
    if case.startswith("perdido"):
        assert set(marked) == {"P1", "T1"}
    else:
        figures = tactics_cards(probe)
        assert figures["T1"] == figures["T2"] == ["No fiable"] * 5
        assert [r[1:] for r in probe.table("#tactics-teams-table")[1]] == [["No fiable"] * 5] * 2
        assert all("No fiable" not in figures[p] for p in PIDS)
    probe.assert_clean()


@pytest.mark.parametrize("raw", [absent_report, lambda: report_text("J0P2"), never_together_report,
                                 isolated_frames_report],
                         ids=["ausente", "J0P2", "nunca juntos", "fotogramas sueltos"])
def test_t321_sc13_page_no_data_says_why_and_is_never_zero(probe, tmp_path, raw):
    rep = load_text(probe, tmp_path, raw())
    check_page_equals_markdown(probe, rep)
    figures = tactics_cards(probe)
    assert any("Sin dato" in v for v in figures.values())
    lines = paragraphs_of(probe, "#tactics-players-missing p, #tactics-teams-missing p")
    assert lines and all(ln.startswith("Sin dato de ") for ln in lines)
    if raw is isolated_frames_report:
        assert figures["T1"][-1] == "Sin dato"
        assert "Sin dato de T1: los dos nunca están localizados a la vez el tiempo suficiente." in lines
    else:
        assert any(set(v) == {"Sin dato"} for v in figures.values())
    probe.assert_clean()


def test_t321_sc14_page_labels_without_fondo_and_note_with_4_and_7(probe, tmp_path):
    load_text(probe, tmp_path, view_report("marks"))
    probe.page.evaluate("document.getElementById('technical').open = true")
    labels = probe.page.evaluate(
        """[...document.querySelectorAll("#tactics dt, #tactics h2, #tactics-players-table th, "
             + "#tactics-teams-table th")].map(e => e.textContent)""")
    assert set(TACTICS_PLAYER_HEADER[1:]) | set(TACTICS_TEAM_HEADER[1:]) <= set(labels)
    assert [x for x in labels if "fondo" in x.lower()] == []
    note = probe.text("#tactics-players-note")
    assert "cambian a 4 y 7 m" in note and "orientativas" in note
    probe.assert_clean()


@pytest.mark.parametrize("case", ["marks", "mezcla", "perdido sin puntos", "marks sin pelota", "serves"])
def test_t321_sc16_section_on_a_phone(probe, tmp_path, case):
    probe.page.set_viewport_size({"width": 390, "height": 844})
    load_text(probe, tmp_path, view_report(case))
    got = probe.page.evaluate(
        """() => { const s = document.getElementById("tactics");
             return {pairs: [...s.querySelectorAll("dl div")].map(d => ({
                        label: d.querySelector("dt").textContent, value: d.querySelector("dd").textContent,
                        seen: d.querySelector("dt").checkVisibility() && d.querySelector("dd").checkVisibility()})),
                     folds: s.querySelectorAll("details").length, inside: !!s.closest("details"), text: s.innerText}; }""")
    assert len(got["pairs"]) == 4 * 3 + 2 * 5
    for pair in got["pairs"]:
        assert pair["seen"] and pair["value"] and pair["label"].endswith((" (%)", " (m)")), pair
    assert got["folds"] == 0 and got["inside"] is False
    assert [w for w in VETOED if re.search(rf"(?<![a-záéíóúñ]){w}", got["text"].lower())] == []
    assert probe.page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 0
    probe.assert_clean()


@pytest.mark.parametrize("case", ["marks", "sin puntos", "marks sin pelota"])
@pytest.mark.parametrize(("down", "version"), [(to_v10, "1.0"), (to_v11, "1.1"), (to_v12, "1.2"), (to_v13, "1.3")],
                         ids=["1.0", "1.1", "1.2", "1.3"])
def test_t321_sc18_older_reports_open_and_say_what_they_lack(probe, tmp_path, down, version, case):
    rep = load_text(probe, tmp_path, json.dumps(down(json.loads(view_report(case)))))
    assert rep["schema_version"] == version
    assert paragraphs_of(probe, "#warnings p")[0] == warning_of(version)
    assert probe.count("#tactics") == 0
    check_page_equals_markdown(probe, rep)
    if version == "1.3":  # conserva todo lo que enseñaba
        assert probe.text("#card-P1 h3 .name") == NAMES["P1"] and probe.count("#reliability-note") == 1
        assert paragraphs_of(probe, "#summary p") != OLD_SUMMARY
    probe.assert_clean()


def test_t321_sc18_a_1_3_with_marks_keeps_them(probe, tmp_path):
    rep = load_text(probe, tmp_path, json.dumps(to_v13(json.loads(view_report("perdido")))))
    assert probe.page.locator("#card-P1 h3 .mark").text_content() == "Poco fiable"
    assert probe.page.locator("#team-T1 h3 .mark").count() == 1
    check_page_equals_markdown(probe, rep)
    probe.assert_clean()


def _null_without_reason(doc):
    doc["players"]["P1"]["play"]["tactics"]["pct"]["ideal"] = None


def _phrase_missing(doc):
    doc["teams"]["T1"]["play"]["tactics"]["joint"]["pct"] = None
    doc["missing"] = sorted([*doc["missing"], {"path": "/teams/T1/play/tactics/joint/pct", "reason": "no_names"}],
                            key=lambda e: e["path"])


@pytest.mark.parametrize(("mutate", "needle"), [
    (lambda d: delete_pointer(d, "/players/P1/tactics"), "/players/P1/tactics"),
    (lambda d: delete_pointer(d, "/players/P3/play/tactics"), "/players/P3/play/tactics"),
    (lambda d: delete_pointer(d, "/teams/T2/tactics"), "/teams/T2/tactics"),
    (lambda d: delete_pointer(d, "/teams/T2/play/tactics"), "/teams/T2/play/tactics"),
    (lambda d: delete_pointer(d, "/teams/T1/tactics/rope/pct"), "/teams/T1/tactics/rope/pct"),
    (lambda d: _set(d, "/players/P2/tactics", None), "/players/P2/tactics"),
    (_null_without_reason, "/players/P1/play/tactics/pct/ideal"),
    (_phrase_missing, "/teams/T1/play/tactics/joint/pct"),
    (lambda d: delete_pointer(d, "/meta/params/tactics"), "/meta/params/tactics"),
    (lambda d: _set(d, "/meta/params/tactics/near_m", "2"), "/meta/params/tactics/near_m"),
], ids=["sin tactics", "sin tactics de juego", "sin tactics de pareja", "sin tactics de juego de pareja", "sin pct",
        "null sin motivo", "null de campo sin motivo", "motivo sin frase", "sin params", "limite no numero"])
def test_t321_sc19_broken_1_4_is_an_error_with_its_path(probe, tmp_path, mutate, needle):
    doc = json.loads(view_report("marks"))
    probe.load_report(write_text(tmp_path, "good.json", json.dumps(doc)))
    mutate(doc)
    probe.page.click("#change-files")
    probe.load_report(write_text(tmp_path, "bad.json", json.dumps(doc)))
    assert_error_state(probe, needle)
    assert probe.count("#report table") == 0
    probe.assert_clean()
