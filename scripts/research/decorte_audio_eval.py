"""Evaluación de golpes por audio en Decorte (T-141): validación cruzada dejando fuera un torneo. Sin red, determinista.

Licencia (ADR-006, T-153): Decorte es `research_only`; el audio, los CSV, la caché, los modelos y cualquier lista por
golpe viven sólo en `datasets/decorte/` (ignorado por git). La salida lleva únicamente agregados y se niega a
escribirse dentro del repo si git no la ignora (código 2).

Etapa 1 (por clip, medida en CPU): `read_audio` -> flujo normalizado, candidatos y rasgos -> caché `.npz` con clave
SHA-256 del MP4 + etiqueta del código. Etapa 2: `padel.audio.protocol` (línea base y método, 11 pliegues), referencia
«centro de la ventana ±50 ms», anchura de las ventanas, diagnósticos y veredicto -> `t141_eval.json` (claves ordenadas,
floats a 4 decimales, sin hora, host ni rutas: dos ejecuciones dan los mismos bytes). El tiempo de CPU (decodificación,
rasgos, inferencia y entrenamiento) va aparte en `t141_cpu.json`, porque cambia entre ejecuciones.

Códigos de salida: 0 bien; 2 datos o parámetros inválidos (nada escrito).

Uso: `python scripts/research/decorte_audio_eval.py [--data datasets/decorte] [--out datasets/decorte/out]`
     `python scripts/research/decorte_audio_eval.py --schema`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from padel.audio.decode import AudioError, read_audio
from padel.audio.hits import ClipCache, build_cache, detect_hits
from padel.audio.protocol import (
    LotoResult,
    RallyData,
    loto_baseline,
    loto_method,
    reference_center,
    summarize,
    to_json,
    verdict,
)
from padel.bench.windows import match_windows

ROOT = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_BAD = 0, 2
TOL_S = 0.05  # TP = detección dentro de la ventana anotada ampliada ±50 ms
EXPECTED_WINDOWS = 2377
EXPECTED_RALLIES = 99
EXPECTED_TOURNAMENTS = {
    "VIGO": 17, "BRUSSEL": 12, "MADRID": 11, "MALAGA": 10, "FINLAND": 10, "AMSTERDAM": 9,
    "MALMO": 7, "DUITSLAND": 7, "VALLADOLID": 6, "MENORCA": 6, "VALENCIA": 4,
}
HITS_HEADER = ["filename", "start", "end", "class", "class_id"]
RALLIES_HEADER = ["filename", "start", "end"]
CLIP_MARGIN_S = 0.5
CLOSE_GAP_S = 0.3
OFFSET_FLAG_S = 0.04
CLIP_NAME = re.compile(r"^\d{8}_([A-Z]+)_\d+\.mp4$")
TIME_MMSS = re.compile(r"^\d+:\d{2}(\.\d+)?$")
_SOURCES = ("decode.py", "onsets.py", "hits.py")


class ParseError(Exception):
    """Los datos no son los esperados: falla cerrado (código 2, nada escrito)."""


def r4(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return round(v, 4) if np.isfinite(v) else None


def cpu_seconds() -> float:
    """CPU de usuario + sistema del proceso y de sus hijos (ffmpeg es hijo); no es tiempo de pared."""
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


# ---------------------------------------------------------------------------------------------------------------
# CSV


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ParseError(f"{path.name}: vacío")
    return rows[0], rows[1:]


def _kind(values: list[str]) -> str:
    def all_ok(fn) -> bool:
        try:
            for v in values:
                fn(v)
        except ValueError:
            return False
        return bool(values)

    if all_ok(int):
        return "int"
    if all_ok(float):
        return "float"
    if values and all(TIME_MMSS.match(v) for v in values):
        return "mm:ss.ff"
    return "str"


def schema(data: Path) -> dict:
    """Cabeceras y tipos de las columnas de los dos CSV, sin valores."""
    out = {}
    for name in ("rallies", "hits"):
        header, rows = _read_csv(data / "metadata" / f"{name}.csv")
        out[name] = {"columns": {h: _kind([r[i] for r in rows]) for i, h in enumerate(header)},
                     "n_rows": len(rows)}
    return out


def tournament_of(filename: str) -> str:
    m = CLIP_NAME.match(filename)
    if not m:
        raise ParseError(f"nombre de clip inesperado: {filename!r}")
    return m.group(1)


def parse_mmss(s: str) -> float:
    if not TIME_MMSS.match(s):
        raise ParseError(f"tiempo mm:ss.ff inválido: {s!r}")
    mm, ss = s.split(":")
    return int(mm) * 60 + float(ss)


def parse_hits_csv(path: Path) -> dict[str, list[tuple[float, float]]]:
    """`hits.csv` -> ventanas por clip (s, tiempo del clip). Falla cerrado si no es lo esperado."""
    header, rows = _read_csv(path)
    if header != HITS_HEADER:
        raise ParseError(f"cabecera de hits.csv desconocida: {header}")
    out: dict[str, list[tuple[float, float]]] = {}
    for line, r in enumerate(rows, start=2):
        if len(r) != len(HITS_HEADER):
            raise ParseError(f"hits.csv línea {line}: {len(r)} columnas")
        try:
            s, e = float(r[1]), float(r[2])
        except ValueError as exc:
            raise ParseError(f"hits.csv línea {line}: tiempo no numérico") from exc
        if not (np.isfinite(s) and np.isfinite(e) and s < e):
            raise ParseError(f"hits.csv línea {line}: se exige inicio < fin")
        if r[3] != "hit":
            raise ParseError(f"hits.csv línea {line}: clase {r[3]!r}")
        out.setdefault(r[0], []).append((s, e))
    n_win = sum(len(v) for v in out.values())
    if n_win != EXPECTED_WINDOWS:
        raise ParseError(f"{n_win} ventanas (se esperan {EXPECTED_WINDOWS})")
    if len(out) != EXPECTED_RALLIES:
        raise ParseError(f"{len(out)} rallies con golpes (se esperan {EXPECTED_RALLIES})")
    per_t = Counter(tournament_of(f) for f in out)
    if dict(per_t) != EXPECTED_TOURNAMENTS:
        raise ParseError(f"recuentos por torneo distintos de los esperados: {dict(sorted(per_t.items()))}")
    return {k: sorted(v) for k, v in sorted(out.items())}


def parse_rallies_csv(path: Path) -> dict[str, list[tuple[float, float]]]:
    """`rallies.csv` (vídeo del torneo sin cortar, no publicado) -> inicio y fin por rally en s."""
    header, rows = _read_csv(path)
    if header != RALLIES_HEADER:
        raise ParseError(f"cabecera de rallies.csv desconocida: {header}")
    out: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        s, e = parse_mmss(r[1]), parse_mmss(r[2])
        if not s < e:
            raise ParseError("rallies.csv: se exige inicio < fin")
        out.setdefault(r[0], []).append((s, e))
    if sum(len(v) for v in out.values()) != EXPECTED_RALLIES:
        raise ParseError("rallies.csv: no hay 99 rallies")
    return out


def check_windows_in_clips(hits: dict[str, list[tuple[float, float]]], durations: dict[str, float]) -> int:
    """Cada ventana dentro de `[-0,5 s, duración + 0,5 s]` en tiempo del clip. Devuelve los clips sin duración."""
    unchecked = 0
    for name, wins in hits.items():
        if name not in durations:
            unchecked += 1
            continue
        lo, hi = -CLIP_MARGIN_S, durations[name] + CLIP_MARGIN_S
        for s, e in wins:
            if s < lo or e > hi:
                raise ParseError(f"{name}: ventana ({s:.3f}, {e:.3f}) fuera del clip [{lo:.2f}, {hi:.2f}]")
    return unchecked


# ---------------------------------------------------------------------------------------------------------------
# Etapa 1: audio -> caché


def code_tag() -> str:
    h = hashlib.sha256()
    for n in _SOURCES:
        h.update((ROOT / "src" / "padel" / "audio" / n).read_bytes())
    return h.hexdigest()[:12]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage1(path: Path, sha: str, cache_dir: Path, tag: str) -> tuple[ClipCache, dict]:
    """Caché del clip (se lee si existe con el SHA del MP4 y la etiqueta del código) y sus datos de medida."""
    f = cache_dir / f"{sha}-{tag}.npz"
    if f.exists():
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        meta = {k: float(d.pop(k)) for k in ("cpu_decode_s", "cpu_feat_s", "native_sr", "channels")}
        return ClipCache.from_npz_dict(d), meta
    a = cpu_seconds()
    clip = read_audio(path)
    b = cpu_seconds()
    cache = build_cache(clip.samples, clip.sr, clip.t0_s)
    c = cpu_seconds()
    meta = {"cpu_decode_s": b - a, "cpu_feat_s": c - b, "native_sr": float(clip.native_sr),
            "channels": float(clip.channels)}
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{sha}-{tag}.tmp.npz"
    np.savez(tmp, **cache.to_npz_dict(), **{k: np.array(v) for k, v in meta.items()})
    os.replace(tmp, f)
    return cache, meta


def _empty_cache() -> ClipCache:
    z = np.zeros(0)
    return ClipCache(48000, 0.0, 0.0025, 0.0, z, z, z, z, np.zeros((0, 15)))


# ---------------------------------------------------------------------------------------------------------------
# Salvaguarda de licencia


def is_git_ignored(path: Path) -> bool:
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(path)], check=False,
                       capture_output=True)
    return r.returncode == 0


def check_out_path(path: Path) -> None:
    """Una ruta dentro del repo debe estar ignorada por git: nada de Decorte acaba versionado por accidente."""
    p = path.resolve()
    try:
        p.relative_to(ROOT)
    except ValueError:
        return
    probe = p if p.exists() else p / "x"
    if not is_git_ignored(probe):
        raise ParseError(f"{path}: dentro del repo y no ignorada por git (ADR-006)")


# ---------------------------------------------------------------------------------------------------------------
# Diagnósticos (agregados, sin listas por golpe)


def _pct(a: list[float], q: float) -> float | None:
    return r4(np.percentile(a, q)) if len(a) else None


def diagnostics(rallies: list[RallyData], res: LotoResult, tol_s: float, meta: dict[str, dict]) -> dict:
    resid: dict[str, list[float]] = {}
    fn_close = fn_total = n_close = n_win = 0
    fp_low = fp_known = fp_total = 0
    for r in rallies:
        det = res.dets[r.rally_id]
        m = match_windows(r.windows, det, tol_s)
        matched_w = {i for i, _ in m.pairs}
        matched_d = {j for _, j in m.pairs}
        for i, j in m.pairs:
            resid.setdefault(r.group, []).append(float(det[j] - (r.windows[i][0] + r.windows[i][1]) / 2))
        w = r.windows
        for i in range(len(w)):
            gaps = []
            if i > 0:
                gaps.append(w[i][0] - w[i - 1][1])
            if i + 1 < len(w):
                gaps.append(w[i + 1][0] - w[i][1])
            close = bool(gaps) and min(gaps) < CLOSE_GAP_S
            n_win += 1
            n_close += close
            if i not in matched_w:
                fn_total += 1
                fn_close += close
        cache = r.cache
        for j in range(len(det)):
            if j in matched_d:
                continue
            fp_total += 1
            if len(cache.cand_t):
                k = int(np.argmin(np.abs(cache.cand_t - det[j])))
                if abs(cache.cand_t[k] - det[j]) < 1e-6 and np.isfinite(cache.feats[k, 5]):
                    fp_known += 1
                    fp_low += bool(np.exp(cache.feats[k, 5]) < 1000.0)
    medians = {g: float(np.median(v)) for g, v in resid.items()}
    spread = (max(medians.values()) - min(medians.values())) if medians else float("nan")
    total_min = sum(r.cache.duration_s for r in rallies) / 60.0
    t0 = [m["t0_s"] for m in meta.values() if "t0_s" in m]
    return {
        "residual_det_minus_center_s": {
            g: {"median": r4(np.median(v)), "p90_abs": _pct(list(np.abs(v)), 90), "n": len(v)}
            for g, v in sorted(resid.items())},
        "residual_median_spread_s": r4(spread),
        "audio_video_offset_flag": bool(np.isfinite(spread) and spread > OFFSET_FLAG_S),
        "t0_s": {"median": r4(np.median(t0)) if t0 else None, "max": r4(np.max(np.abs(t0))) if t0 else None},
        "fp_per_minute": r4(fp_total / total_min) if total_min else None,
        "fn_in_close_windows": {"fn": fn_total, "fn_close": int(fn_close),
                                "fraction_of_fn": r4(fn_close / fn_total) if fn_total else None,
                                "fraction_of_all_windows_close": r4(n_close / n_win) if n_win else None,
                                "close_gap_s": CLOSE_GAP_S},
        "fp_low_centroid": {"fp": fp_total, "with_centroid": fp_known, "centroid_lt_1khz": int(fp_low),
                            "fraction": r4(fp_low / fp_known) if fp_known else None},
        "audio_minutes": r4(total_min),
    }


# ---------------------------------------------------------------------------------------------------------------


def run(data: Path, out_dir: Path, cache_dir: Path, n_boot: int) -> tuple[dict, dict]:
    hits = parse_hits_csv(data / "metadata" / "hits.csv")
    rally_rows = parse_rallies_csv(data / "metadata" / "rallies.csv")
    fetch = {}
    if (data / "fetch.json").exists():
        fetch = {f["name"]: f["sha256"] for f in json.loads((data / "fetch.json").read_text())["files"]}
    tag = code_tag()
    caches: dict[str, ClipCache] = {}
    meta: dict[str, dict] = {}
    failed: list[str] = []
    for name in hits:
        path = data / "rallies" / name
        if not path.exists():
            raise ParseError(f"falta el clip {name}")
        sha = fetch.get(f"rallies/{name}") or file_sha256(path)
        try:
            caches[name], m = stage1(path, sha, cache_dir, tag)
            m["t0_s"] = float(caches[name].t0_s)
            meta[name] = m
        except AudioError:
            caches[name] = _empty_cache()
            failed.append(name)
    durations = {k: c.t0_s + c.duration_s for k, c in caches.items() if k not in failed}
    unchecked = check_windows_in_clips(hits, durations)

    rallies = [RallyData(rally_id=n, group=tournament_of(n), windows=tuple(w), cache=caches[n])
               for n, w in hits.items()]
    t_train0 = cpu_seconds()
    base = loto_baseline(rallies, TOL_S)
    meth = loto_method(rallies, TOL_S)
    cpu_train = cpu_seconds() - t_train0
    t_inf0 = cpu_seconds()
    for r in rallies:  # inferencia de los 99 clips con el modelo de su pliegue
        f = meth.folds[r.group]
        detect_hits(r.cache, meth.models[r.group], f["r_s"], f["tau"])
    cpu_inf = cpu_seconds() - t_inf0

    sb, sm = summarize(rallies, base, n_boot), summarize(rallies, meth, n_boot)
    ref = {}
    for key, res in (("baseline", base), ("method", meth)):
        ref_res = LotoResult(f"{key}_center", res.dets, reference_center(rallies, res.dets, TOL_S), {})
        ref[key] = summarize(rallies, ref_res, n_boot)["total"]
    widths = [e - s for w in hits.values() for s, e in w]
    gf1 = {g: v["f1"] for g, v in sm["per_group"].items()}
    ci = sm["total"]["f1_ci95"]
    label = verdict(sm["total"]["f1"], None if ci is None else ci[0], list(gf1.values()))
    worst = min(sm["per_group"].items(), key=lambda kv: (kv[1]["f1"] if kv[1]["f1"] is not None else -1.0, kv[0]))
    wb = worst[1]
    base_ci = sb["total"]["f1_ci95"]
    result = {
        "schema_version": 1,
        "tol_s": TOL_S,
        "data": {
            "n_windows": sum(len(w) for w in hits.values()), "n_rallies": len(hits),
            "rallies_per_tournament": dict(sorted(Counter(tournament_of(n) for n in hits).items())),
            "window_width_s": {"median": r4(np.median(widths)), "p90": r4(np.percentile(widths, 90))},
            "failed_clips": len(failed), "windows_unchecked_against_clip_length": unchecked,
            "rallies_csv_rows": sum(len(v) for v in rally_rows.values()),
            "native_sr_counts": dict(sorted(Counter(int(m["native_sr"]) for m in meta.values()).items())),
            "channel_counts": dict(sorted(Counter(int(m["channels"]) for m in meta.values()).items())),
            "zone": "clip entero (el vídeo del torneo sin cortar no es público: rallies.csv no sitúa el rally en el clip)",
        },
        "baseline": sb, "method": sm,
        "reference_center_pm50ms": ref,
        "verdict": {
            "label": label, "applies_to": "method",
            "rule": {"f1_min": 0.85, "ci95_lo_min": 0.80, "group_f1_min": 0.70},
            "f1": sm["total"]["f1"], "f1_ci95": ci, "per_group_f1": gf1,
            "worst_group": {"group": worst[0], "f1": wb["f1"], "precision": wb["precision"], "recall": wb["recall"],
                            "dominant_error": "falsos positivos" if (wb["precision"] or 0) < (wb["recall"] or 0)
                            else "falsos negativos"},
            "baseline_label": verdict(sb["total"]["f1"], None if base_ci is None else base_ci[0],
                                      [v["f1"] for v in sb["per_group"].values()]),
        },
        "diagnostics": {"method": diagnostics(rallies, meth, TOL_S, meta),
                        "baseline": diagnostics(rallies, base, TOL_S, meta)},
    }
    cpu_decode = sum(m["cpu_decode_s"] for m in meta.values())
    cpu_feat = sum(m["cpu_feat_s"] for m in meta.values())
    cpu = {
        "note": "CPU usuario+sistema (RUSAGE_SELF+RUSAGE_CHILDREN), no tiempo de pared; cambia entre ejecuciones",
        "audio_minutes": result["diagnostics"]["method"]["audio_minutes"],
        "decode_cpu_s": r4(cpu_decode), "features_cpu_s": r4(cpu_feat), "inference_cpu_s": r4(cpu_inf),
        "train_11_folds_cpu_s": r4(cpu_train),
        "stage1_cpu_s_recorded_when_cache_was_built": True,
    }
    return result, cpu


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "datasets" / "decorte"))
    ap.add_argument("--out", default=None, help="directorio de salida (por defecto <data>/out)")
    ap.add_argument("--cache", default=None, help="directorio de la caché (por defecto <data>/cache)")
    ap.add_argument("--schema", action="store_true", help="imprime cabeceras y tipos de los CSV (sin valores)")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    data = Path(args.data)
    try:
        if args.schema:
            print(json.dumps(schema(data), indent=1, sort_keys=True))
            return EXIT_OK
        out_dir = Path(args.out) if args.out else data / "out"
        cache_dir = Path(args.cache) if args.cache else data / "cache"
        check_out_path(out_dir)
        check_out_path(cache_dir)
        result, cpu = run(data, out_dir, cache_dir, args.boot)
    except (ParseError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return EXIT_BAD
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t141_eval.json").write_text(to_json(result) + "\n", encoding="utf-8")
    (out_dir / "t141_cpu.json").write_text(to_json(cpu) + "\n", encoding="utf-8")
    print(f"verdict: {result['verdict']['label']}  F1 micro (método): {result['method']['total']['f1']}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
