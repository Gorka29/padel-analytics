"""T-307: medidas de la ropa tras un cambio de lado y evaluador de la prueba con clips (h).

    .venv/bin/python scripts/experiments/clothing_eval.py dev         # semillas 0–19 (tablas del diario)
    .venv/bin/python scripts/experiments/clothing_eval.py reserve     # semillas 500–519: SÓLO QA, una vez
    .venv/bin/python scripts/experiments/clothing_eval.py descriptor  # (e) sobre imágenes sintéticas y vecino que tapa
    .venv/bin/python scripts/experiments/clothing_eval.py cpu         # coste (ejecutar sin nada más en marcha)
    .venv/bin/python scripts/experiments/clothing_eval.py clips --detections D --calib C --clips J --key K --expected E

`clips` (h): `D` son las detecciones ya con descriptores; `J` = `[{"clip": 1, "start": f, "end": f}]` (números de
fotograma); `K` = `{"1": {"P1": "P3", …}}`: para cada nombre del final del clip SIN ropa, qué nombre del principio
tenía esa persona, o null; `E` = `[{"frame": f, "pids": ["P2", "P3"], "sure": true}]`, las correcciones que `team_fix`
sin ropa tiene que dar (si no las da, para sin evaluar). Sólo imprime: nunca escribe ficheros, minutos, rutas ni
nombres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from clothing_scenarios import (
    FLOOR,
    Light,
    describe_frames,
    false_claims,
    isolated_crops,
    noisy_box,
    render,
    shared_latents,
    tracked,
)
from player_scenarios import (
    LEGIT_KINDS,
    detections,
    gate_side_change,
    legit_visit,
    mix_scores,
    origin_frames,
    rally,
    rivals_lost,
)

from padel.court import CourtCalibration
from padel.detection.clothing import (
    EDGE_PX,
    FLOOR_GAP,
    FLOOR_IQR_MAX,
    FLOOR_REACH,
    FLOOR_TOP,
    LOG_OFFSET,
    MIN_PIXELS,
    PANTS,
    TORSO,
    describe,
)
from padel.detections_io import DetectionsHeader, read_detection_columns, write_detections
from padel.sim import Camera, player_bbox
from padel.tracking.clothing import CONSTANTS, DESCRIPTOR_SIZE, review_clothing
from padel.tracking.lens_input import prepare
from padel.tracking.players import PlayerTracker, track_players
from padel.types import PLAYER_IDS

DEV_SEEDS = range(20)
RESERVE_SEEDS = range(500, 520)
NOISES = (0.0, 2.0)
MIN_S = 5.0  # `side_change_min_s` por defecto del tracker
CHANGED_SIDES = [("T1", "far"), ("T2", "near")]
BLIND = ("ninguno", "no_informativos", "no_informativos_ruido")
RESULTS = ("bien", "parejas cambiadas", "compañeros cambiados", "sin poder decidir")


# ------------------------------------------------------------------------------------------------ dev y reserve


def _scenario(name: str, seed: int):
    return rivals_lost(seed) if name == "b" else gate_side_change(seed, name)


def _verdict(t, meta, track, frames) -> str:
    s = mix_scores(t, origin_frames(track, frames), meta["t_last"] + 1.0)
    if s["missing"]:
        return "faltan"
    return "parejas" if s["other_team"] else "compañeros" if s["wrong"] else "bien"


def _same(a, b) -> bool:
    return a.side_changes == b.side_changes and all(
        np.array_equal(getattr(a, attr)[p], getattr(b, attr)[p], equal_nan=True)
        for attr in ("positions", "bboxes") for p in PLAYER_IDS)


def measure_seed(job: tuple[int, float]) -> dict:
    """Todas las medidas de SC1–SC7, SC17 y SC18 de una semilla y un ruido."""
    seed, noise = job
    row: dict = {"seed": seed, "noise": noise, "false": 0, "blind_changed": 0, "legit_corrections": 0,
                 "side_changes_bad": 0, "ref_after_gap": 0}

    def review(track, frames, described):
        out, decisions = review_clothing(track, described, MIN_S)
        row["false"] += len(false_claims(out, frames, decisions))
        row["ref_after_gap"] += sum(d.ref_after_gap for d in decisions)
        return out, decisions

    for name in ("a1", "a2", "b"):
        t, truth, observed, meta = _scenario(name, seed)
        frames, track, _ = tracked(t, observed, seed, noise)
        out, _ = review(track, frames, describe_frames(frames, truth, seed, "contaminado"))
        row[name] = {"main": _verdict(t, meta, track, frames), "ropa": _verdict(t, meta, out, frames)}
        sides = sorted((c.team, c.new_side) for c in out.side_changes)
        if row[name]["ropa"] not in ("parejas", "faltan"):
            row["side_changes_bad"] += sides != ([] if name == "b" else CHANGED_SIDES)
        for mode in BLIND:
            blind, _ = review(track, frames, describe_frames(frames, truth, seed, mode))
            row["blind_changed"] += not _same(blind, track)
        if name == "a2":
            out, decisions = review(track, frames,
                                    describe_frames(frames, truth, seed, "ruidosos", shared_latents("p1p2")))
            origin = origin_frames(out, frames)
            tail = t >= meta["t_last"] + 1.0
            row["p1p2"] = {
                "pair": not mix_scores(t, origin, meta["t_last"] + 1.0)["other_team"],
                "t1_secured": any(d.mates["T1"] for d in decisions),
                "p3p4": not any(((origin[p][tail] >= 0) & (origin[p][tail] != i)).any()
                                for i, p in ((2, "P3"), (3, "P4"))),
            }
            out, decisions = review(track, frames,
                                    describe_frames(frames, truth, seed, "ruidosos", shared_latents("all")))
            row["all"] = {"identical": _same(out, track),
                          "unknown": all(not d.pair and not any(d.mates.values()) for d in decisions)}
    for kind in LEGIT_KINDS:
        t, truth, observed, _ = legit_visit(seed, kind)
        frames, track, fixes = tracked(t, observed, seed, noise)
        row["legit_corrections"] += len(fixes)
        for mode in (*BLIND, "contaminado"):
            out, decisions = review(track, frames, describe_frames(frames, truth, seed, mode))
            row["legit_corrections"] += any(d.names != PLAYER_IDS for d in decisions)
            row["blind_changed"] += not _same(out, track)
    return row


def measure(seeds) -> list[dict]:
    with ProcessPoolExecutor() as pool:
        return list(pool.map(measure_seed, [(s, n) for n in NOISES for s in seeds]))


def _print_measures(rows: list[dict], seeds, *, per_seed: bool) -> bool:
    """Imprime las tablas y devuelve si se cumplen SC1–SC4."""
    n = len(seeds)
    ok = True
    print(f"semillas {seeds[0]}–{seeds[-1]}; `main` = team_fix=True sin ropa; descriptores `contaminado`")
    print("| Escenario, ruido | Salida | Pareja correcta | Los cuatro | Parejas cambiadas | Compañeros cambiados |")
    print("|---|---|---|---|---|---|")
    for name in ("a2", "a1", "b"):
        for noise in NOISES:
            sel = [r for r in rows if r["noise"] == noise]
            for who in ("main", "ropa"):
                pairs = [r["seed"] for r in sel if r[name][who] in ("parejas", "faltan")]
                mates = [r["seed"] for r in sel if r[name][who] == "compañeros"]
                print(f"| ({name}) {noise:g} px | {who} | {n - len(pairs)}/{n} | {n - len(pairs) - len(mates)}/{n} | "
                      f"{pairs or '-'} | {mates or '-'} |")
                if who == "ropa" and name == "a2":
                    ok &= not pairs and len(mates) <= 2
                if who == "ropa" and name == "a1":
                    ok &= len(pairs) + len(mates) <= 2
    if per_seed:
        print("\nPor semilla, con ropa (b=bien, p=parejas, c=compañeros); entre paréntesis, `main`:")
        for name, sc in (("a2", "SC1"), ("a1", "SC2")):
            for noise in NOISES:
                cells = [f"{r['seed']}:{r[name]['ropa'][0]}({r[name]['main'][0]})" for r in rows
                         if r["noise"] == noise]
                print(f"  {sc} ({name}) {noise:g} px: {' '.join(cells)}")
    print("\n| Ruido | SC3 pareja | SC3 T1 asegurado | SC3 P3 y P4 | SC3b idénticas y «no se sabe» |")
    print("|---|---|---|---|---|")
    for noise in NOISES:
        sel = [r for r in rows if r["noise"] == noise]
        pair = sum(r["p1p2"]["pair"] for r in sel)
        secured = sum(r["p1p2"]["t1_secured"] for r in sel)
        p34 = sum(r["p1p2"]["p3p4"] for r in sel)
        same = sum(r["all"]["identical"] and r["all"]["unknown"] for r in sel)
        ok &= pair == n and not secured and p34 >= n - 2 and same == n
        print(f"| {noise:g} px | {pair}/{n} | {secured} | {p34}/{n} | {same}/{n} |")
    totals = {k: sum(r[k] for r in rows) for k in
              ("false", "blind_changed", "legit_corrections", "side_changes_bad", "ref_after_gap")}
    ok &= totals["false"] == 0
    print(f"\nSC4 aseguradas falsas: {totals['false']}")
    print(f"SC6 salidas distintas de `main` sin información: {totals['blind_changed']} "
          "(cuenta también cualquier cambio en las jugadas legítimas)")
    print(f"SC7 correcciones (geometría o ropa) en las jugadas legítimas: {totals['legit_corrections']}")
    print(f"SC17 ejecuciones con `side_changes` mal (pareja correcta): {totals['side_changes_bad']}")
    print(f"SC18 decisiones con ref_after_gap: {totals['ref_after_gap']}")
    return ok


# ------------------------------------------------------------------------------------------------ descriptor


def _neighbor_case(covered: float, detected: bool, n: int = 150):
    """P1..P4 sueltos y, delante de cada uno por turno, otra persona que tapa `covered` del ancho de su caja."""
    rng = np.random.default_rng((307, round(covered * 100)))
    light = Light(near=1.0, far=0.8)
    nones = right = measured = 0
    refs = []
    for image, boxes in isolated_crops("near", light, 40, seed=1):
        refs.append([describe(image, boxes, i) for i in range(4)])
    ref = np.array([np.mean([r[i] for r in refs if r[i] is not None], axis=0) for i in range(4)])
    for k in range(n):
        i = k % 4
        j = (i + 2) % 4  # alguien de la otra pareja
        y = float(rng.uniform(4.0, 9.0))
        x = float(rng.uniform(3.0, 7.0))
        box = player_bbox(Camera.default(), (x, y))
        edge = box[2] - covered * (box[2] - box[0])  # la caja del vecino empieza aquí: tapa `covered` de la nuestra
        other = [x + 0.7, y - 0.05]
        for _ in range(4):
            here = player_bbox(Camera.default(), other)
            other[0] += (edge - here[0]) * 0.7 / (here[2] - here[0])
        other = tuple(other)
        image = render([(PLAYER_IDS[i], (x, y)), (PLAYER_IDS[j], other)], light, k)
        boxes = [noisy_box((x, y), rng)] + ([noisy_box(other, rng)] if detected else [])
        d = describe(image, boxes, 0)
        if d is None:
            nones += 1
            continue
        measured += 1
        right += int(np.argmin(np.linalg.norm(ref - np.array(d), axis=1))) // 2 == i // 2
    return nones / n, right / measured if measured else float("nan")


def cmd_descriptor() -> int:
    worst_pair = worst_34 = 1.0
    crops = 210
    for near, far in ((0.6, 1.0), (1.0, 0.6)):
        for warm in ("near", "far"):
            data = {}
            for half in ("near", "far"):
                out = np.full((crops, 4, 6), np.nan)
                for k, (image, boxes) in enumerate(isolated_crops(half, Light(near, far, warm), crops)):
                    for i in range(4):
                        d = describe(image, boxes, i)
                        if d is not None:
                            out[k, i] = d
                data[half] = out
            for ref_half, test_half in (("near", "far"), ("far", "near")):
                ref = np.nanmean(data[ref_half], axis=0)
                seen = data[test_half]
                pair, m34, count = [], [], []
                for i in range(4):
                    v = seen[np.isfinite(seen[:, i, 0]), i]
                    dist = np.linalg.norm(v[:, None, :] - ref[None], axis=2)
                    count.append(len(v))
                    pair.append((np.argmin(dist, axis=1) // 2 == i // 2).mean())
                    if i >= 2:
                        m34.append((dist[:, i] < dist[:, 5 - i]).mean())
                worst_pair, worst_34 = min(worst_pair, *pair), min(worst_34, *m34)
                print(f"ganancias {near:g}/{far:g}, tinte {warm}, referencia {ref_half}: recortes >= {min(count)}, "
                      f"pareja >= {min(pair):.1%}, P3 frente a P4 >= {min(m34):.1%}")
    print(f"SC9 peor combinación: pareja {worst_pair:.1%}, P3 frente a P4 {worst_34:.1%}")
    print("\nVecino que tapa parte de la caja (150 recortes por fila):")
    print("| Ancho tapado | Vecino | Sin medida (None) | Pareja correcta entre los medidos |")
    print("|---|---|---|---|")
    for covered in (0.25, 0.4, 0.55, 0.7):
        for detected in (True, False):
            none, right = _neighbor_case(covered, detected)
            print(f"| {covered:.0%} | {'detectado' if detected else 'sin detectar'} | {none:.0%} | {right:.1%} |")
    return 0


# ------------------------------------------------------------------------------------------------ coste


def _rally_frames(seconds: float):
    cam = Camera.default()
    truth = dict(zip(PLAYER_IDS, rally(seconds).values(), strict=True))
    t = np.arange(len(truth["P1"])) / 30
    frames = detections(cam, t, truth, tag_origin=True)
    calib = CourtCalibration.from_points(cam.reference_image_points(), image_size=(cam.width, cam.height))
    return calib, frames, truth


def cpu_ratio(seconds: float = 60.0, repetitions: int = 5) -> tuple[float, float, float]:
    """(g): medianas de CPU (s) de `track_players(team_fix=True)` y de la revisión, y el cociente de (g)."""
    calib, frames, truth = _rally_frames(seconds)
    described = describe_frames(frames, truth, 0, "contaminado")
    tracker_s, review_s = [], []
    for _ in range(repetitions):
        start = time.process_time()
        track = track_players(calib, described, team_fix=True)
        mid = time.process_time()
        review_clothing(track, described, MIN_S)
        tracker_s.append(mid - start)
        review_s.append(time.process_time() - mid)
    a, b = statistics.median(tracker_s), statistics.median(review_s)
    return a, b, (a + b) / a


def descriptor_ms(frames: int = 300) -> tuple[float, float]:
    """(g): ms por fotograma (mediana, p95) de `describe` para 4 personas cercanas a 1920×1080."""
    cam = Camera.default()
    k = cam.K * np.array([[1.5], [1.5], [1.0]])
    cam = Camera(K=k, R=cam.R, C=cam.C, width=1920, height=1080)
    spots = [(1.5, 3.0), (3.8, 3.5), (6.2, 3.0), (8.5, 3.5)]
    boxes = [player_bbox(cam, xy) for xy in spots]
    rng = np.random.default_rng(307)
    image = np.clip(np.array(FLOOR, float) + rng.normal(0, 6, (1080, 1920, 3)), 0, 255).astype(np.uint8)
    times = []
    for _ in range(frames):
        start = time.perf_counter()
        found = [describe(image, boxes, i) for i in range(4)]
        times.append(1000 * (time.perf_counter() - start))
        if any(d is None for d in found):
            raise RuntimeError("alguna persona se queda sin descriptor: la medida no vale")
    return float(np.median(times)), float(np.percentile(times, 95))


def megabytes_per_hour(seconds: float = 60.0) -> tuple[float, float]:
    """(g): MB de `detections.jsonl` (4 personas con 17 puntos, 30 fps) por hora, sin y con descriptor."""
    _, frames, _ = _rally_frames(seconds)
    rng = np.random.default_rng(307)
    sizes = []
    with tempfile.TemporaryDirectory() as tmp:
        for with_clothing in (False, True):
            for fd in frames:
                for det in fd.players:
                    det.embedding = rng.uniform(-1.5, 1.5, 6).tolist() if with_clothing else None
                    det.track_id = None
            path = Path(tmp) / "d.jsonl"
            write_detections(path, DetectionsHeader(30.0, (1280, 720)), frames)
            sizes.append(path.stat().st_size / 1e6 * 3600 / (len(frames) / 30))
    return sizes[0], sizes[1]


def cmd_cpu() -> int:
    print(f"máquina: {platform.machine()} {platform.processor()} {platform.system()} {platform.release()}, "
          f"Python {platform.python_version()}, numpy {np.__version__}")
    a, b, ratio = cpu_ratio()
    print(f"SC14 rally de 60 s, mediana de 5 (CPU): tracker {a:.3f} s, revisión {b:.3f} s, cociente {ratio:.3f}")
    median, p95 = descriptor_ms()
    print(f"SC15 descriptor, 4 personas a 1920x1080: mediana {median:.2f} ms, p95 {p95:.2f} ms por fotograma")
    without, with_ = megabytes_per_hour()
    print(f"SC15 detections.jsonl por hora: sin descriptor {without:.0f} MB, con descriptor {with_:.0f} MB "
          f"(+{with_ - without:.1f} MB)")
    return 0


# ------------------------------------------------------------------------------------------------ clips (h)


def _detection(track, pid: str, start: int, end: int, last: bool):
    """`(índice, caja)` de la primera (o última) detección de `pid` en los fotogramas `[start, end]`, o None."""
    inside = (track.frames >= start) & (track.frames <= end) & np.isfinite(track.bboxes[pid][:, 0])
    ks = np.flatnonzero(inside)
    if not len(ks):
        return None
    k = int(ks[-1] if last else ks[0])
    return k, track.bboxes[pid][k]


def _name_in(track, found) -> str | None:
    """Nombre que da `track` a la detección `found` (por fotograma y caja)."""
    if found is None:
        return None
    k, box = found
    names = [p for p in PLAYER_IDS if np.array_equal(track.bboxes[p][k], box)]
    return names[0] if len(names) == 1 else None


def _resolve(clip_key: dict) -> dict[str, str]:
    """`{nombre al final: nombre al principio}` de la misma persona, completando la cuarta por descarte."""
    if not isinstance(clip_key, dict):
        raise TypeError("clave no válida")
    known = {end: start for end, start in clip_key.items() if start is not None}
    if (set(known) - set(PLAYER_IDS) or any(v not in PLAYER_IDS for v in known.values())
            or len(set(known.values())) != len(known)):
        raise ValueError("clave no válida")
    if len(known) == 3:
        (end,), (start,) = set(PLAYER_IDS) - set(known), set(PLAYER_IDS) - set(known.values())
        known[end] = start
    return known


def _clip_result(without, output, clip: dict, known: dict[str, str]) -> tuple[str, list[tuple[str, str]]]:
    """`(resultado, [(nombre al principio con `output`, nombre al final con `output`)])`, un par por persona. Son
    pares y no un diccionario: dos personas pueden tener el mismo nombre al principio si una aún no se veía."""
    if len(known) < 4:
        return "sin poder decidir", []
    moved = []
    for end_name, start_name in known.items():
        first = _name_in(output, _detection(without, start_name, clip["start"], clip["end"], last=False))
        final = _name_in(output, _detection(without, end_name, clip["start"], clip["end"], last=True))
        if first is None or final is None:
            return "sin poder decidir", []
        moved.append((first, final))
    if any((a in ("P1", "P2")) != (b in ("P1", "P2")) for a, b in moved):
        return "parejas cambiadas", moved
    if any(a != b for a, b in moved):
        return "compañeros cambiados", moved
    return "bien", moved


def judge(without, with_, decisions, clips: list[dict], key: dict) -> list[dict]:
    """Regla de (h), por clip y no por corrección: función pura sobre las dos salidas del tracker."""
    if not isinstance(clips, list) or not all(
            isinstance(c, dict) and all(type(c.get(k)) is int for k in ("clip", "start", "end")) for c in clips):
        raise ValueError("clips no válidos")
    if not isinstance(key, dict):
        raise TypeError("clave no válida")
    rows = []
    for clip in clips:
        clip_key = key.get(str(clip["clip"]))
        if clip_key is None:
            raise ValueError("falta un clip en la clave")
        known = _resolve(clip_key)
        number = without.frames
        touching = [d for d in decisions if d.cut_frame <= clip["end"] and d.end_frame >= clip["start"]
                    and d.cut_frame <= number[-1]]
        before, _ = _clip_result(without, without, clip, known)
        after, moved = _clip_result(without, with_, clip, known)

        def said(flag, some=touching):
            if not some:
                return "sin decisión"
            return "asegurada" if any(flag(d) for d in some) else "no se sabe"

        contradicts = any(
            (d.pair and after == "parejas cambiadas")
            or any(d.mates[team] and any(a != b and b in pids for a, b in moved)
                   for team, pids in (("T1", ("P1", "P2")), ("T2", ("P3", "P4"))))
            for d in touching)
        rows.append({"clip": clip["clip"], "sin": before, "con": after, "pareja": said(lambda d: d.pair),
                     "T1": said(lambda d: d.mates["T1"]), "T2": said(lambda d: d.mates["T2"]),
                     "contradice": contradicts})
    return rows


def report(rows: list[dict], key_sha256: str) -> str:
    worse = [str(r["clip"]) for r in rows if r["sin"] == "bien" and r["con"] != "bien"]
    false = [str(r["clip"]) for r in rows if r["contradice"]]
    lines = [f"Estaban bien y dejan de estarlo: {', '.join(worse) or 'ninguno'}",
             f"Aseguradas por la ropa que contradicen la clave: {', '.join(false) or 'ninguna'}", "",
             "| Clip | Sin ropa | Con ropa | Pareja | Compañeros T1 | Compañeros T2 |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['clip']} | {r['sin']} | {r['con']} | {r['pareja']} | {r['T1']} | {r['T2']} |" for r in rows]
    lines.append("")
    for label, column in (("sin ropa", "sin"), ("con ropa", "con")):
        lines.append(f"{label}: " + ", ".join(f"{k} {sum(r[column] == k for r in rows)}" for k in RESULTS))
    constants = {**CONSTANTS, "torso": TORSO, "pants": PANTS, "floor_gap": FLOOR_GAP, "floor_reach": FLOOR_REACH,
                 "floor_top": FLOOR_TOP, "edge_px": EDGE_PX, "min_pixels": MIN_PIXELS, "log_offset": LOG_OFFSET,
                 "floor_iqr_max": FLOOR_IQR_MAX}
    lines += ["", f"SHA-256 de la clave: {key_sha256}",
              "constantes: " + " ".join(f"{k}={v}" for k, v in constants.items())]
    return "\n".join(lines)


def cmd_clips(a: argparse.Namespace) -> int:
    try:
        calib = CourtCalibration.load(a.calib)
        cols = read_detection_columns(a.detections)
        if cols.embedding.shape[1] != DESCRIPTOR_SIZE or not cols.has_embedding.any():
            print(f"error: las detecciones no traen descriptores de ropa de {DESCRIPTOR_SIZE} valores (padel clothing "
                  "los añade)", file=sys.stderr)
            return 2
        frames = list(prepare(cols.to_frames(), calib, cols.header.image_size).frames)
        view = prepare([], calib, cols.header.image_size).calib
        clips = json.loads(Path(a.clips).read_text(encoding="utf-8"))
        raw_key = Path(a.key).read_bytes()
        key = json.loads(raw_key)
        expected = json.loads(Path(a.expected).read_text(encoding="utf-8"))
        wanted = [(int(e["frame"]), sorted(e["pids"]), bool(e["sure"])) for e in expected]
        tracker = PlayerTracker(view, team_fix=True)
        for fd in frames:
            tracker.update(fd)
        got = [(int(f.frame), sorted(f.pids), bool(f.sure)) for f in tracker.team_fixes]
        if got != wanted:
            print(f"error: las correcciones de team_fix sin ropa no son las esperadas ({len(got)} obtenidas, "
                  f"{len(wanted)} esperadas): no se evalúa", file=sys.stderr)
            return 1
        without = tracker.result()
        with_, decisions = review_clothing(without, frames, tracker.side_change_min_s)
        text = report(judge(without, with_, decisions, clips, key), hashlib.sha256(raw_key).hexdigest())
    except (OSError, ValueError, KeyError, TypeError) as e:  # sin el mensaje: puede llevar rutas
        print(f"error: entrada no válida ({type(e).__name__})", file=sys.stderr)
        return 2
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ orden


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Medidas de T-307")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev", help="semillas 0–19")
    sub.add_parser("reserve", help="semillas 500–519: SÓLO QA, una vez")
    sub.add_parser("descriptor", help="(e) y el vecino que tapa")
    sub.add_parser("cpu", help="coste (g)")
    c = sub.add_parser("clips", help="prueba con clips (h)")
    for name in ("detections", "calib", "clips", "key", "expected"):
        c.add_argument(f"--{name}", required=True)
    a = p.parse_args(argv)
    if a.cmd == "clips":
        return cmd_clips(a)
    if a.cmd == "descriptor":
        return cmd_descriptor()
    if a.cmd == "cpu":
        return cmd_cpu()
    seeds = DEV_SEEDS if a.cmd == "dev" else RESERVE_SEEDS
    ok = _print_measures(measure(seeds), seeds, per_seed=True)
    print(f"\nSC1–SC4: {'PASA' if ok else 'NO PASA'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
