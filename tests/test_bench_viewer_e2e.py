"""T-273: tests de navegador (Playwright, Chromium sin cabeza) del visor de benchmark `web/bench_viewer/`.

Fuera del gate (`@pytest.mark.e2e`): `.venv/bin/pytest -m e2e` (extra `e2e` y `.venv/bin/playwright install chromium`).
Sin Chromium o sin VP8 por WebCodecs fallan; nunca se saltan. La página se abre desde `file://` y el vídeo es un WebM de
fotogramas numerados (`tests/numbered_video.py`): el oráculo de «qué fotograma se ve» es el número decodificado del
propio vídeo, no `currentTime`.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from bench_viewer_scenarios import camera_1080, degrade_ball
from numbered_video import BITS, BLOCK, DECODE_JS, write_numbered_webm
from test_report_player_e2e import Probe

from padel.bench import viewer
from padel.detections_io import DetectionsHeader
from padel.sim import simulate_rally
from padel.types import BallDetection, FrameDetections, PlayerDetection

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "web" / "bench_viewer" / "index.html"
N, FPS = 150, 30.0
SRC = {"gt": {"format": "detections", "name": "gt.jsonl", "sha256": "0" * 64},
       "pred": {"format": "detections", "name": "pred.jsonl", "sha256": "1" * 64}}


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
def video_169(browser, tmp_path_factory) -> Path:
    return write_numbered_webm(browser, tmp_path_factory.mktemp("v169") / "n.webm", N, 320, 180)


@pytest.fixture(scope="session")
def video_43(browser, tmp_path_factory) -> Path:
    return write_numbered_webm(browser, tmp_path_factory.mktemp("v43") / "n43.webm", 10, 320, 240)


def _gt_1080() -> list[FrameDetections]:
    """Primera semilla cuya GT de `padel.sim` (1920x1080) tiene ≥ 150 fotogramas y pelota en el 0."""
    cam = camera_1080()
    for seed in range(1, 40):
        r = simulate_rally(seed, cam=cam, noise_px=0.0, drop=0.0)
        if len(r.frames) >= N and r.frames[0].ball is not None:
            out = []
            for i, f in enumerate(r.frames[:N]):
                pl = [PlayerDetection(p.bbox, 1.0, track_id=j + 1) for j, p in enumerate(f.players)]
                hidden = 40 <= i < 50 or i == N - 1  # el último, sin pelota en la GT: falso positivo forzado
                ball = None if f.ball is None or hidden else BallDetection(f.ball.u, f.ball.v, 1.0)
                out.append(FrameDetections(i, i / FPS, pl, ball))
            return out
    raise AssertionError("ninguna semilla de padel.sim da 150 fotogramas")


def _scale(frames: list[FrameDetections], k: float) -> list[FrameDetections]:
    out = []
    for f in frames:
        pl = [replace(p, bbox=tuple(v * k for v in p.bbox)) for p in f.players]
        b = None if f.ball is None else BallDetection(f.ball.u * k, f.ball.v * k, f.ball.conf)
        out.append(FrameDetections(f.frame, f.t, pl, b))
    return out


def make_doc(scale: float) -> dict:
    gt = _gt_1080()
    pred = degrade_ball(gt, 1080, extra_forced=True)
    size = (round(1920 * scale), round(1080 * scale))
    head = DetectionsHeader(FPS, size)
    g, p = (_scale(x, scale) for x in (gt, pred)) if scale != 1 else (gt, pred)
    return viewer.build(viewer.GtData.from_detections(head, g), head, p, sources=SRC)


@pytest.fixture(scope="session")
def docs(tmp_path_factory) -> dict[str, tuple[dict, Path]]:
    base = tmp_path_factory.mktemp("docs")
    out = {}
    for name, scale in (("A", 1 / 6), ("B", 1.0)):
        doc = make_doc(scale)
        path = viewer.write_viewer(doc, base / f"{name}.json")
        out[name] = (doc, path)
    return out


class BenchProbe(Probe):
    def load_data(self, path: Path):
        self._load("#data-file", "dataLoads", Path(path))

    def decoded(self) -> int:
        return self.page.evaluate(DECODE_JS, {"bits": BITS, "block": BLOCK})

    def wait_seeked_then(self, action) -> None:
        self.page.evaluate("""() => {
            const v = document.getElementById("video");
            window.__seeked = new Promise((resolve, reject) => {
              const timer = setTimeout(() => reject(new Error("sin seeked")), 20000);
              v.addEventListener("seeked", () => { clearTimeout(timer); resolve(v.currentTime); }, {once: true});
            });
        }""")
        action()
        self.page.evaluate("window.__seeked")

    def visible_frame_by_time(self) -> int:
        return self.page.evaluate("""fps => {
            const v = document.getElementById("video");
            return Math.floor(v.currentTime * fps + 1e-6);
        }""", FPS)

    def snapshot(self) -> dict:
        return self.page.evaluate("""() => {
            const v = document.getElementById("video");
            const r = (el) => { const b = el.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
            const layer = document.getElementById("layer");
            return {
              frame: layer.dataset.frame, video: r(v), vw: v.videoWidth, vh: v.videoHeight,
              balls: [...layer.querySelectorAll("div.ball")].map(e => ({
                  kind: e.classList.contains("gt") ? "gt" : "pred", rect: r(e), u: e.dataset.u, v: e.dataset.v})),
              boxes: [...layer.querySelectorAll("div.box")].map(e => ({
                  kind: e.classList.contains("gt") ? "gt" : "pred", rect: r(e)})),
            };
        }""")


def content_box(s: dict) -> tuple[float, float, float, float]:
    """Caja de contenido de `object-fit: contain`, calculada aquí (no con el código de la página)."""
    left, top, right, bottom = s["video"]
    cw, ch = right - left, bottom - top
    k = min(cw / s["vw"], ch / s["vh"])
    w, h = s["vw"] * k, s["vh"] * k
    return left + (cw - w) / 2, top + (ch - h) / 2, w, h


def to_input(s: dict, doc: dict, x: float, y: float) -> tuple[float, float]:
    left, top, w, h = content_box(s)
    W, H = doc["image_size"]
    return (x - left) / (w / W) - 0.5, (y - top) / (h / H) - 0.5


def check_row(p: BenchProbe, doc: dict, key: str, row: dict, case: str) -> None:
    i = doc["frames"]["frame"].index(row["frame"])
    fr = doc["frames"]
    decoded = p.decoded()
    s = p.snapshot()
    assert decoded == row["frame"], (case, key, row, decoded)
    assert int(s["frame"]) == decoded == row["frame"]
    gt, pr = fr["gt"][i], fr["pred"][i]
    kinds = sorted(b["kind"] for b in s["balls"])
    assert kinds == sorted(k for k, v in (("gt", gt), ("pred", pr)) if v is not None)
    if row["kind"] == "missed":
        assert kinds == ["gt"]
    elif row["kind"] == "false_positive":
        assert kinds == ["pred"]
    else:
        assert kinds == ["gt", "pred"]
    for b in s["balls"]:
        want = gt if b["kind"] == "gt" else pr
        assert (float(b["u"]), float(b["v"])) == tuple(want)
        cx, cy = (b["rect"][0] + b["rect"][2]) / 2, (b["rect"][1] + b["rect"][3]) / 2
        u, v = to_input(s, doc, cx, cy)
        assert abs(u - want[0]) <= 1 and abs(v - want[1]) <= 1, (case, row, b, u, v)
    for kind, boxes in (("gt", fr["gt_boxes"][i]), ("pred", fr["pred_boxes"][i])):
        got = [b for b in s["boxes"] if b["kind"] == kind]
        assert len(got) == len(boxes) == 4
        for g, want in zip(got, boxes, strict=True):
            x1, y1 = to_input(s, doc, g["rect"][0], g["rect"][1])
            x2, y2 = to_input(s, doc, g["rect"][2], g["rect"][3])
            assert all(abs(a - b) <= 1 for a, b in zip((x1, y1, x2, y2), want, strict=True)), (case, row, g, want)


def click_row(p: BenchProbe, frame: int) -> None:
    if p.visible_frame_by_time() == frame:  # un salto al mismo instante podría no emitir `seeked`
        p.seek(((frame + 75) % N + 0.5) / FPS)
    p.wait_seeked_then(lambda: p.page.locator(f'#failures tbody tr[data-frame="{frame}"]').click())


@pytest.mark.parametrize("case", ["A", "B"])
def test_sc10_saltar_a_cada_entrada(browser, video_169, docs, case):
    doc, path = docs[case]
    p = BenchProbe(browser, {})
    try:
        p.open(PAGE)
        # A: detecciones 320x180 y vídeo mostrado a 960x540. B: detecciones 1920x1080 y <video> de 900x600 (bandas).
        w, h = (960, 540) if case == "A" else (900, 600)
        p.page.add_style_tag(content=f"#video {{ width: {w}px !important; height: {h}px !important; }}")
        p.load_data(path)
        p.load_video(video_169)
        assert float(p.page.evaluate("document.getElementById('tau').value")) == doc["default_tau_px"]
        for tau in doc["taus_px"]:
            key = f"{tau:g}"
            p.page.select_option("#tau", value=key)
            rows = doc["failures"][key]
            assert {r["kind"] for r in rows} == set(viewer.FAILURE_KINDS)
            assert any(r["frame"] == 0 for r in rows) and any(r["frame"] == N - 1 for r in rows)
            for row in rows:
                click_row(p, row["frame"])
                check_row(p, doc, key, row, case)
        rng = random.Random(273)
        for _ in range(10):
            k = rng.randrange(N)
            p.seek((k + rng.uniform(0.15, 0.85)) / FPS)
            assert int(p.snapshot()["frame"]) == p.decoded() == k
        p.assert_clean()
    finally:
        p.close()


def test_sc12_tabla_errores_y_proporcion(browser, video_169, video_43, docs, tmp_path):
    doc, path = docs["B"]
    p = BenchProbe(browser, {})
    try:
        p.open(PAGE)
        p.load_data(path)
        for tau in doc["taus_px"]:
            key = f"{tau:g}"
            p.page.select_option("#tau", value=key)
            head, rows = p.table("#failures")
            assert head == ["Clase", "Fotograma", "Tiempo (s)", "Distancia (px 1080p)"]
            fails = doc["failures"][key]
            assert len(rows) == len(fails)
            for r, f in zip(rows, fails, strict=True):
                assert r[0] == viewer.CLASS_LABELS[f["kind"]] and int(r[1]) == f["frame"]
                assert abs(float(r[2]) - f["t_s"]) <= 0.0005
                if f["d_px"] is None:
                    assert r[3] == "—"
                else:
                    assert abs(float(r[3]) - f["d_px"]) <= 0.05
            c = doc["counts"][key]
            txt = p.text("#counts")
            assert f"no vista {c['missed']}" in txt and f"error grande {c['large_error']}" in txt
            assert f"FN {c['fn']}" in txt and f"FP {c['fp']}" in txt
        # JSON roto, schema distinto, longitudes distintas
        bad = {"roto": "{", "schema": json.dumps({**doc, "schema": "otro/v9"}),
               "longitudes": json.dumps({**doc, "frames": {**doc["frames"], "d_px": doc["frames"]["d_px"][:-1]}})}
        for name, text in bad.items():
            f = tmp_path / f"{name}.json"
            f.write_text(text, encoding="utf-8")
            p.page.set_input_files("#data-file", str(f))
            p.page.wait_for_function("document.getElementById('error').textContent.length > 0")
            assert p.page.locator("#error").is_visible()
            assert p.page.locator("#failures").is_hidden() and p.count("#layer > *") == 0
        # vídeo 4:3 con detecciones 16:9: mensaje y ninguna marca
        p.load_data(path)
        p.load_video(video_43)
        p.page.wait_for_function("document.getElementById('error').textContent.includes('proporción')")
        p.page.locator("#failures tbody tr").first.click()
        assert p.count("#layer > *") == 0
        p.assert_clean()
    finally:
        p.close()
