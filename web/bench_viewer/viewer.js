/* Visor de benchmark de detección (T-273, ADR-037). Sólo presenta el JSON de `padel.bench.viewer`:
 * no clasifica ni calcula distancias; JS calcula posiciones de dibujo y el fotograma visible. Sin red. */
(function () {
  "use strict";

  // <viewer-constants>
  const VIEWER = {
    "SCHEMA": "padel-bench-viewer/v1",
    "CLASS_LABELS": {"missed": "no vista", "false_positive": "falso positivo", "large_error": "error grande"},
    "CODE_LABELS": {"tp": "acierto", "tn": "sin pelota", "missed": "no vista", "false_positive": "falso positivo",
                    "large_error": "error grande", "not_evaluated": "no evaluado"},
    "STATE_LABELS": {"ambiguous": "GT ambigua", "unlabeled": "GT sin etiqueta", "absent": "sin GT"},
    "TIME_DECIMALS": 3,
    "DIST_DECIMALS": 1,
    "RATIO_TOLERANCE": 0.01,
    "DASH": "—",
    "NOTE": "Un falso positivo puede ser una pelota que falta en la GT."
  };
  // </viewer-constants>

  const BALL_SIZE = 14;
  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const layer = $("layer");
  const body = document.body;
  body.dataset.dataLoads = "0";
  body.dataset.videoLoads = "0";

  let data = null; // JSON cargado y validado
  let index = null; // fotograma -> posición en las columnas
  let tauKey = null; // clave de la τ elegida (de `classes`)
  let currentFrame = null;
  let ratioBad = false;
  let videoUrl = null;

  function showError(msg) {
    const el = $("error");
    el.textContent = msg;
    el.hidden = !msg;
  }

  function clearData() {
    data = null;
    index = null;
    tauKey = null;
    layer.replaceChildren();
    layer.dataset.frame = "";
    $("summary").hidden = true;
    $("failures").hidden = true;
    $("failures").tBodies[0].replaceChildren();
    $("status").textContent = "";
    const sel = $("tau");
    sel.replaceChildren();
    sel.disabled = true;
  }

  function isList(x, n) {
    return Array.isArray(x) && (n === undefined || x.length === n);
  }

  function validate(d) {
    if (!d || typeof d !== "object" || Array.isArray(d)) return "el JSON no es un objeto";
    if (d.schema !== VIEWER.SCHEMA) return "schema distinto de " + VIEWER.SCHEMA + " (" + String(d.schema) + ")";
    if (!(typeof d.fps === "number" && d.fps > 0)) return "fps no válido";
    if (!isList(d.image_size, 2) || !(d.image_size[0] > 0 && d.image_size[1] > 0)) return "image_size no válido";
    if (!isList(d.taus_px) || d.taus_px.length === 0) return "taus_px no válido";
    const f = d.frames;
    if (!f || !isList(f.frame)) return "falta frames.frame";
    const n = f.frame.length;
    for (const col of ["gt", "pred", "gt_state", "gt_boxes", "pred_boxes", "d_px"]) {
      if (!isList(f[col], n)) return "la columna frames." + col + " tiene otra longitud que frames.frame";
    }
    if (!d.classes || !d.failures || !d.counts) return "faltan classes, failures o counts";
    for (const t of d.taus_px) {
      const k = keyOf(d, t);
      if (k === null) return "falta la τ " + t + " en classes, failures o counts";
      if (!isList(d.classes[k], n)) return "classes[" + k + "] tiene otra longitud que frames.frame";
      if (!isList(d.failures[k])) return "failures[" + k + "] no es una lista";
      if (!d.counts[k]) return "falta counts[" + k + "]";
    }
    if (!d.not_evaluated) return "falta not_evaluated";
    return "";
  }

  function keyOf(d, tau) {
    for (const k of Object.keys(d.classes || {})) {
      if (Number(k) === tau && d.failures && k in d.failures && d.counts && k in d.counts) return k;
    }
    return null;
  }

  function loadData(text) {
    clearData();
    showError("");
    let d;
    try {
      d = JSON.parse(text);
    } catch (e) {
      showError("El fichero no es JSON válido: " + e.message);
      return;
    }
    const why = validate(d);
    if (why) {
      showError("JSON no válido para el visor: " + why);
      return;
    }
    data = d;
    index = new Map();
    d.frames.frame.forEach((k, i) => index.set(k, i));
    const sel = $("tau");
    for (const t of d.taus_px) {
      const o = document.createElement("option");
      o.value = keyOf(d, t);
      o.textContent = String(t);
      if (t === d.default_tau_px) o.selected = true;
      sel.appendChild(o);
    }
    sel.disabled = false;
    tauKey = sel.value;
    body.dataset.dataLoads = String(Number(body.dataset.dataLoads) + 1);
    renderTau();
    update(currentFrame === null ? 0 : currentFrame);
  }

  function renderTau() {
    if (!data) return;
    const c = data.counts[tauKey];
    $("counts").textContent = "τ = " + tauKey + " px de 1080p · acierto " + c.tp + " · no vista " + c.missed +
      " · falso positivo " + c.false_positive + " · error grande " + c.large_error + " · FN " + c.fn + " · FP " + c.fp;
    const n = data.not_evaluated;
    $("not-evaluated").textContent = "No evaluados: GT ambigua " + n.gt_ambiguous + " · GT sin etiqueta " +
      n.gt_unlabeled + " · sólo en la predicción " + n.pred_without_gt + " · fuera del rango " + n.outside_range;
    $("note").textContent = VIEWER.NOTE;
    $("summary").hidden = false;
    const tbody = $("failures").tBodies[0];
    tbody.replaceChildren();
    const frag = document.createDocumentFragment();
    for (const f of data.failures[tauKey]) {
      const tr = document.createElement("tr");
      tr.dataset.frame = String(f.frame);
      tr.dataset.kind = f.kind;
      tr.tabIndex = 0;
      const cells = [
        VIEWER.CLASS_LABELS[f.kind],
        String(f.frame),
        f.t_s.toFixed(VIEWER.TIME_DECIMALS),
        f.d_px === null ? VIEWER.DASH : f.d_px.toFixed(VIEWER.DIST_DECIMALS)
      ];
      for (const text of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      frag.appendChild(tr);
    }
    tbody.appendChild(frag);
    $("failures").hidden = false;
  }

  function seekTo(frame) {
    if (!data) return;
    if (video.readyState >= 1) video.currentTime = (frame + 0.5) / data.fps;
    update(frame);
  }

  function onRow(ev) {
    const tr = ev.target.closest("tr");
    if (!tr || tr.dataset.frame === undefined) return;
    for (const s of $("failures").querySelectorAll("tr.selected")) s.classList.remove("selected");
    tr.classList.add("selected");
    seekTo(Number(tr.dataset.frame));
  }

  // Caja de contenido del <video> (object-fit: contain) respecto de #stage.
  function contentBox() {
    const vw = video.videoWidth, vh = video.videoHeight;
    const cw = video.clientWidth, ch = video.clientHeight;
    if (!vw || !vh || !cw || !ch) return null;
    const s = Math.min(cw / vw, ch / vh);
    const w = vw * s, h = vh * s;
    return {left: video.offsetLeft + (cw - w) / 2, top: video.offsetTop + (ch - h) / 2, w: w, h: h, vw: vw, vh: vh};
  }

  function mark(kind, x, y) {
    const el = document.createElement("div");
    el.className = "ball " + kind;
    el.style.left = (x - BALL_SIZE / 2) + "px";
    el.style.top = (y - BALL_SIZE / 2) + "px";
    return el;
  }

  function update(frame) {
    currentFrame = frame;
    layer.replaceChildren();
    layer.dataset.frame = String(frame);
    if (!data) return;
    const i = index.get(frame);
    const t = frame / data.fps;
    let line = "Fotograma " + frame + " · " + t.toFixed(VIEWER.TIME_DECIMALS) + " s";
    if (i === undefined) {
      line += " · sin datos";
    } else {
      line += " · " + VIEWER.CODE_LABELS[data.classes[tauKey][i]] + " (τ = " + tauKey + " px)";
      const st = data.frames.gt_state[i];
      if (VIEWER.STATE_LABELS[st]) line += " · " + VIEWER.STATE_LABELS[st];
    }
    $("status").textContent = line;
    const box = contentBox();
    if (!box) return;
    const W = data.image_size[0], H = data.image_size[1];
    const ratio = (box.vw / box.vh) / (W / H);
    ratioBad = Math.abs(ratio - 1) > VIEWER.RATIO_TOLERANCE;
    if (ratioBad) {
      showError("La proporción del vídeo (" + box.vw + "×" + box.vh + ") no coincide con la de las detecciones (" +
        W + "×" + H + "): no se dibuja nada.");
      return;
    }
    if ($("error").textContent.indexOf("proporción") >= 0) showError("");
    layer.style.left = box.left + "px";
    layer.style.top = box.top + "px";
    layer.style.width = box.w + "px";
    layer.style.height = box.h + "px";
    if (i === undefined) return;
    const sx = box.w / W, sy = box.h / H;
    const f = data.frames;
    const frag = document.createDocumentFragment();
    for (const [kind, pt, boxes] of [["gt", f.gt[i], f.gt_boxes[i]], ["pred", f.pred[i], f.pred_boxes[i]]]) {
      for (const b of boxes) {
        const el = document.createElement("div");
        el.className = "box " + kind;
        const x1 = (b[0] + 0.5) * sx, y1 = (b[1] + 0.5) * sy, x2 = (b[2] + 0.5) * sx, y2 = (b[3] + 0.5) * sy;
        el.style.left = x1 + "px";
        el.style.top = y1 + "px";
        el.style.width = (x2 - x1) + "px";
        el.style.height = (y2 - y1) + "px";
        el.dataset.x1 = String(b[0]);
        el.dataset.y1 = String(b[1]);
        el.dataset.x2 = String(b[2]);
        el.dataset.y2 = String(b[3]);
        frag.appendChild(el);
      }
      if (pt !== null) {
        const el = mark(kind, (pt[0] + 0.5) * sx, (pt[1] + 0.5) * sy);
        el.dataset.u = String(pt[0]);
        el.dataset.v = String(pt[1]);
        frag.appendChild(el);
      }
    }
    layer.appendChild(frag);
  }

  function frameFromTime() {
    return data ? Math.floor(video.currentTime * data.fps + 1e-6) : 0;
  }

  function loadVideo(file) {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    $("video-error").hidden = true;
    videoUrl = URL.createObjectURL(file);
    video.src = videoUrl;
  }

  function watchPlayback() {
    if (typeof video.requestVideoFrameCallback !== "function") return;
    const cb = (now, meta) => {
      if (data && !video.paused) update(Math.round(meta.mediaTime * data.fps));
      video.requestVideoFrameCallback(cb);
    };
    video.requestVideoFrameCallback(cb);
  }

  $("data-file").addEventListener("change", (ev) => {
    const f = ev.target.files[0];
    if (f) f.text().then(loadData, () => showError("No se puede leer el fichero"));
  });
  $("video-file").addEventListener("change", (ev) => {
    const f = ev.target.files[0];
    if (f) loadVideo(f);
  });
  $("tau").addEventListener("change", (ev) => {
    tauKey = ev.target.value;
    renderTau();
    update(currentFrame === null ? 0 : currentFrame);
  });
  $("failures").addEventListener("click", onRow);
  $("failures").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") onRow(ev);
  });
  video.addEventListener("loadedmetadata", () => {
    body.dataset.videoLoads = String(Number(body.dataset.videoLoads) + 1);
    update(currentFrame === null ? 0 : currentFrame);
  });
  video.addEventListener("error", () => {
    if (video.getAttribute("src")) $("video-error").hidden = false;
  });
  video.addEventListener("seeked", () => update(frameFromTime()));
  video.addEventListener("timeupdate", () => {
    if (data && !video.paused && typeof video.requestVideoFrameCallback !== "function") update(frameFromTime());
  });
  video.addEventListener("pause", () => update(frameFromTime()));
  window.addEventListener("resize", () => update(currentFrame === null ? 0 : currentFrame));
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => update(currentFrame === null ? 0 : currentFrame)).observe(video);
  }
  watchPlayback();
})();
