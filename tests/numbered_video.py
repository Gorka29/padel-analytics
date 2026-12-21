"""Vídeo WebM de fotogramas numerados para los e2e del visor de benchmark (T-273).

Cada fotograma `i` lleva su número en binario (10 bits, bit 0 el primero) en bloques de 16x16 px arriba a la izquierda
(blanco = 1, negro = 0); los bloques coinciden con los macrobloques de VP8, así que la media de cada bloque aguanta la
compresión. Se codifica con `VideoEncoder` (WebCodecs) en el propio Chromium y se empaqueta con `tests/webm.py`: sin
binarios versionados, sin ffmpeg y sin GPU. El número se lee de vuelta con `DECODE_JS`, que dibuja el `<video>` en un
canvas creado por el test (el oráculo de «qué fotograma se ve»).
"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from webm import write_webm

BITS = 10
BLOCK = 16

ENCODE_JS = """
async ({n, w, h, fps, gop, bits, block}) => {
  if (typeof VideoEncoder === "undefined") return {error: "sin VideoEncoder"};
  const cfg = {codec: "vp8", width: w, height: h, framerate: fps, bitrate: 600000,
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
  const us = 1e6 / fps;
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = "rgb(40,40,40)";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgb(0,0,0)";
    ctx.fillRect(0, 0, bits * block, block);
    ctx.fillStyle = "rgb(255,255,255)";
    for (let b = 0; b < bits; b++) {
      if ((i >> b) & 1) ctx.fillRect(b * block, 0, block, block);
    }
    const frame = new VideoFrame(canvas, {timestamp: Math.round(i * us), duration: Math.round(us)});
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
  return {b64: btoa(bin), sizes: chunks.map((c) => c.b.length), keys: chunks.map((c) => c.key)};
}
"""

# Número del fotograma visible: dibuja el <video> en un canvas del test y promedia cada bloque.
DECODE_JS = """
({bits, block}) => {
  const v = document.getElementById("video");
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  const g = c.getContext("2d", {willReadFrequently: true});
  g.drawImage(v, 0, 0);
  let n = 0;
  for (let b = 0; b < bits; b++) {
    const d = g.getImageData(b * block + 3, 3, block - 6, block - 6).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i];
    if (s / (d.length / 4) > 128) n |= (1 << b);
  }
  return n;
}
"""


def write_numbered_webm(browser, path: Path, n: int, w: int, h: int, fps: int = 30, gop: int = 30) -> Path:
    """Escribe en `path` un WebM de `n` fotogramas `w`x`h`; falla (nunca salta) si no hay VP8 por WebCodecs."""
    blank = path.parent / "blank.html"
    blank.write_text("<!DOCTYPE html><title>encode</title>", encoding="utf-8")
    context = browser.new_context()
    try:
        page = context.new_page()
        page.goto(blank.as_uri())
        res = page.evaluate(ENCODE_JS, {"n": n, "w": w, "h": h, "fps": fps, "gop": gop, "bits": BITS,
                                        "block": BLOCK})
    finally:
        context.close()
    if "error" in res:
        pytest.fail(f"VP8 por WebCodecs no disponible en este Chromium: {res['error']}")
    sizes, keys = res["sizes"], res["keys"]
    assert len(sizes) == n and keys == [i % gop == 0 for i in range(n)]
    raw = base64.b64decode(res["b64"])
    assert sum(sizes) == len(raw)
    chunks, off = [], 0
    for size, key in zip(sizes, keys, strict=True):
        chunks.append((raw[off:off + size], key))
        off += size
    write_webm(path, chunks, w, h, float(fps), n)
    return path
