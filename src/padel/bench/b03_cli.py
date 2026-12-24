"""Órdenes `padel bench b03 …` de CPU (T-140): `check-data`, `check-gt` y `score`.

Los nombres de las demás órdenes (`cache`, `probe`, `train`, `predict`, `batch`) las añaden sus módulos. Aquí `score` no abre
vídeo ni importa torch; `check-data` y `check-gt` abren el vídeo con OpenCV (perezoso, dentro de `padel.detection`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import b03, b03_range, b03_report, b03_result, pt100_ball
from padel.bench import env as envm
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.bench import stats as statsm
from padel.detection import ball_models  # numpy; `torch` es perezoso dentro

EXIT_BAD = 2
OUTPUT_ENV = "GPUQ_OUTPUT_DIR"  # carpeta de salida que `gpuq` da a cada trabajo (RP2)


def resolve_out(out: str | None, environ: Any = None) -> str | None:
    """`--out` si se da; si no, `GPUQ_OUTPUT_DIR` (vacío = ausente); si no hay ninguno, `None` (el que llama sale con 2)."""
    import os

    if out:
        return out
    return (os.environ if environ is None else environ).get(OUTPUT_ENV) or None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# --- check-gt ------------------------------------------------------------------------------------------------------
def check_gt(video: Path, gt_path: Path, *, gt_version: str, clip: str, out: Path) -> int:
    """«Las cajas caen sobre la pelota», con control de desfase. Escribe `{out}/gt_check_<clip>_<versión>.json`; 0 si
    pasa, 1 si no. Los umbrales son los de `b03.gt_check_verdict` (fijados en el diseño)."""
    from padel.detection import ball_data as bd  # perezoso: OpenCV sólo al leer el vídeo

    gt = pt100_ball.load_ball(gt_path)
    n = gt.hi + 1
    boxes = {t: (p[0], p[1], *gt.sizes[t]) for t, p in gt.points.items()}
    sample = bd.select_sample(gt.points, n)
    size = pt100_ball.EXPECTED_IMAGE_SIZE
    need = bd.required_patches(boxes, sample, size)
    store = bd.collect_patches(video, need)
    measure = bd.gt_motion_probe(bd.patch_getter(store), boxes, sample, size)
    verdict = b03.gt_check_verdict(measure)
    per_seg = {s: sum(1 for g, _ in sample if g == s) for s in sorted({g for g, _ in sample})}
    doc = {
        "clip": clip, "gt_version": gt_version, "gt_file": gt_path.name, "gt_sha256": gt.sha256,
        "video": video.name, "video_sha256": bd.file_sha256(video), "n_frames_gt": n,
        "sample": {"size": len(sample), "per_segment": {str(k): v for k, v in per_seg.items()},
                   "segments_below_target": [s for s in range(bd.N_SEGMENTS) if per_seg.get(s, 0) < bd.PER_SEGMENT]},
        "thresholds": {"hit0_min": b03.GT_HIT_MIN, "med0_max_px": b03.GT_MED_MAX_PX,
                       "segment_hit0_min": b03.GT_SEG_HIT_MIN, "segment_min_n": b03.GT_SEG_MIN_N},
        "measure": measure, **verdict,
    }
    _write_json(out / f"gt_check_{clip}_{gt_version}.json", doc)
    print(f"check-gt {clip} {gt_version}: {'PASA' if verdict['passed'] else 'NO PASA'}")
    for f in verdict["failures"]:
        print(f"  - {f}")
    return 0 if verdict["passed"] else 1


# --- check-data ----------------------------------------------------------------------------------------------------
def _label_files(src: Path) -> dict[str, dict[str, Any]]:
    """Nombre → bytes y SHA-256 de cada fichero de etiquetas de una carpeta o un zip."""
    out: dict[str, dict[str, Any]] = {}
    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            for i in z.infolist():
                if not i.is_dir():
                    data = z.read(i)
                    out[Path(i.filename).name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        return out
    for p in sorted(src.rglob("*.json")):
        out[p.name] = {"bytes": p.stat().st_size, "sha256": _sha(p)}
    return out


def check_data(
    videos: dict[str, Path], datasets_json: Path, labels_a: Path, labels_b: Path, *, ball_a: dict[str, Path],
    ball_b: dict[str, Path], out: Path, gt_checks: dict[str, dict[str, Any]] | None = None,
) -> int:
    """Vídeos (SHA-256, propiedades, recuento por decodificación completa) y comparación de las dos versiones de
    etiquetas. `ball_a`/`ball_b`: `*_ball.json` por clip de 14653706 y de 17020011. Escribe `{out}/data_check.json`."""
    from padel.detection import ball_data as bd

    inv = json.loads(datasets_json.read_text(encoding="utf-8"))
    ds = next(d for d in inv["datasets"] if d["id"] == "padeltracker100")
    files = {f["name"]: f for f in ds["previous_version"]["files"]}
    expected_frames = {"FinalF_1": 45934, "FinalM_1": 53953}
    vids, errors = {}, []
    for clip, path in videos.items():
        exp = files[f"2022_BCN_{clip}.mp4"]
        r = bd.check_data(path, {"sha256": exp["sha256"], "width": 1920, "height": 1080, "fps": 30.0,
                                 "frames": expected_frames[clip]})
        vids[clip] = r
        errors += [f"{clip}: {e}" for e in r["errors"]]
    la, lb = _label_files(labels_a), _label_files(labels_b)
    pairs = {n: {"a": la[n], "b": lb[n], "identical": la[n]["sha256"] == lb[n]["sha256"]} for n in sorted(set(la) & set(lb))}
    balls = {}
    for clip, path_a in ball_a.items():
        balls[clip] = pt100_ball.diff_ball(pt100_ball.load_ball(path_a), pt100_ball.load_ball(ball_b[clip]))
    chosen = None
    if gt_checks:
        passed = {k: bool(v.get("passed")) for k, v in gt_checks.items()}
        per_clip = {c: pt100_ball.choose_gt(passed.get(f"{c}:17020011", False), passed.get(f"{c}:14653706", False))
                    for c in ball_a}
        chosen = per_clip
        errors += [f"{c}: ninguna GT pasa check-gt" for c, v in per_clip.items() if v is None]
    doc = {"videos": vids, "labels": {"only_in_14653706": sorted(set(la) - set(lb)),
                                      "only_in_17020011": sorted(set(lb) - set(la)), "pairs": pairs},
           "ball_diff": balls, "chosen_gt": chosen, "errors": errors, "passed": not errors}
    _write_json(out / "data_check.json", doc)
    print("check-data:", "OK" if not errors else "; ".join(errors))
    return 0 if not errors else 1


# --- score ---------------------------------------------------------------------------------------------------------
def _split_from(gt: pt100_ball.BallGT, header: dict[str, Any], cands, segments) -> b03_result.Split:
    n = int(header["n_frames"])
    lst, usable = gt.to_list(n)
    return b03_result.Split(gt=lst, usable=usable, cands=cands, segments=[tuple(s) for s in segments],
                            height=int(header["image_size"][1]), cuts=list(header.get("cuts", [])))


def score(a: argparse.Namespace) -> int:
    runs = [Path(d) for d in a.run_dir]
    mdir = Path(a.weights).parent if a.weights else None  # 12d: la carpeta del modelo, sólo para lo que falte
    from_model: list[str] = []

    def find(name: str) -> Path:
        if mdir is not None and not any((r / name).is_file() for r in runs) and (mdir / name).is_file():
            from_model.append(name)
            return mdir / name
        return b03_range.find_in_runs(runs, name)

    status = json.loads(find("train_status.json").read_text(encoding="utf-8"))
    val_h, val_c, val_sha = b03_result.read_candidates(find("candidates_val.jsonl.gz"))
    test_path = find("candidates_test.jsonl.gz")
    test_h, test_c, test_sha = b03_result.read_candidates(test_path)

    def beside(name: str) -> Path | None:
        """`latency.json` y `vram.json`: de la carpeta de los candidatos de test y, si falta, de la del modelo."""
        if (test_path.parent / name).is_file():
            return test_path.parent / name
        if mdir is not None and (mdir / name).is_file():
            from_model.append(name)
            return mdir / name
        return None

    latency_path, vram_path = beside("latency.json"), beside("vram.json")
    if from_model:
        wsha = _sha(Path(a.weights))
        if status.get("weights_sha256") != wsha:
            raise ValueError(f"{', '.join(from_model)} salen de la carpeta de los pesos y train_status declara otros "
                             f"({str(status.get('weights_sha256'))[:12]} ≠ {wsha[:12]}): no se puntúa")
    for h in (val_h, test_h):
        if h.get("weights_sha256") and h["weights_sha256"] != status.get("weights_sha256"):
            raise ValueError(f"los candidatos de {h.get('clip')} son de otros pesos ({h['weights_sha256'][:12]}) que "
                             f"train_status ({str(status.get('weights_sha256'))[:12]})")
    val_gt, test_gt = pt100_ball.load_ball(a.val_gt), pt100_ball.load_ball(a.test_gt)
    gtc_val, gtc_test = Path(a.gt_check_val), Path(a.gt_check_test)
    check_val = json.loads(gtc_val.read_text(encoding="utf-8"))
    check_test = json.loads(gtc_test.read_text(encoding="utf-8"))
    man_bytes = Path(a.manifest).read_bytes()
    man = manm.parse_manifest(man_bytes, a.manifest)
    ruled = b03_range.check_versions(man, hashlib.sha256(man_bytes).hexdigest(),
                                     {"val": (check_val, val_h.get("clip")), "test": (check_test, test_h.get("clip"))})
    b03_result.require_gt_check(check_val, video_sha256=val_h["video_sha256"], gt_sha256=val_gt.sha256)
    b03_result.require_gt_check(check_test, video_sha256=test_h["video_sha256"], gt_sha256=test_gt.sha256)
    n_test = int(test_h["n_frames"])
    full = None
    if ruled:
        if a.dataset != b03_range.manifest_id(man):
            raise ValueError(f"--dataset {a.dataset!r} no es el manifiesto {b03_range.manifest_id(man)}")
        lab_val = b03_range.ruled_range(man, val_h, val_gt)
        lab_test = b03_range.ruled_range(man, test_h, test_gt)
        n_train = lab_val.n_frames
        ones = np.ones(n_train, dtype=bool)
        val_blocks, _, val_idx = b03.train_val_indices(lab_val, window=ones, usable=ones, temporal=False)
        saved = status.get("val_indices_sha256")
        if saved is None:
            raise ValueError("train_status sin `val_indices_sha256`")
        b03.index_fingerprint_verdict(saved, hashlib.sha256(val_idx.astype("<i8").tobytes()).hexdigest(), lab_val)
        test_segments = [(lab_test.start, lab_test.stop)]
        full = _split_from(test_gt, test_h, test_c, [(0, n_test)])
    else:
        n_train = int(status["n_frames_val_clip"])
        _, val_idx = b03.split_indices(n_train)
        if hashlib.sha256(val_idx.astype("<i8").tobytes()).hexdigest() != status["val_indices_sha256"]:
            raise ValueError("los índices de validación de train_status no son los de `validation_blocks`")
        val_blocks, test_segments = status["val_blocks"], [(0, n_test)]
    if test_h["clip"] in {c["id"] for c in status["train_clips"]}:
        raise ValueError(f"el clip de test {test_h['clip']!r} está entre los de entrenamiento")
    val = _split_from(val_gt, val_h, val_c, val_blocks)
    test = _split_from(test_gt, test_h, test_c, test_segments)

    git = resm.git_info()
    env, host, _git, missing = envm.capture(a.host, repo=Path.cwd(), probes=envm.DEFAULT_PROBES)
    weights_bad: list[str] = []
    weights_inc: list[str] = []
    if a.weights:
        wsha = _sha(Path(a.weights))
        if status.get("weights_sha256") != wsha:
            weights_bad.append(f"pesos: train_status declara {str(status.get('weights_sha256'))[:12]}, el fichero es {wsha[:12]}")
    else:
        weights_inc.append("pesos no comprobados frente a su ficha (sin --weights)")
    def measured(path: Path) -> dict[str, Any]:
        """`latency.json` o `vram.json`; si declara otros candidatos que los que se puntúan, no se puntúa (R-c). Sin el
        campo es un fichero anterior."""
        doc = json.loads(path.read_text())
        other = doc.get("candidates_sha256")
        if other is not None and other != test_sha:
            raise ValueError(f"{path.name} se midió con otros candidatos de test ({str(other)[:12]} ≠ {test_sha[:12]}): "
                             "no se puntúa")
        return doc

    latency = latency_scope = vram = None
    if latency_path is not None:
        spec = ball_models.SPECS.get(a.model)
        reps, latency_scope = b03.trim_latency(measured(latency_path)["repetitions_ms"], n_test,
                                               test_h.get("cuts", []), temporal=spec is None or spec.temporal)
        latency = statsm.latency_summary(reps)
    if vram_path is not None:
        vram = measured(vram_path)
    facts = {
        "fold": a.fold, "validation": {"blocks": status["val_blocks"], "indices_sha256": status["val_indices_sha256"]},
        "training": {k: status.get(k) for k in ("epochs_done", "epoch_chosen", "curves", "batch", "effective_batch", "probe_rule", "vram_peak_mb",
                                                 "weights_sha256", "cache_sha256", "train_indices_sha256",
                                                 "mlflow_run_id", "seed", "train_manifest", "commit",
                                                 "wall_minutes", "status", "stop_reason", "host", "device",
                                                 "wall_cap_h", "wall_cap_default_h", "wall_cap_reason", "val_collapse", "ema")},
        "latency_ms": latency, "latency_scope": latency_scope, "vram_inference": vram,
        "gt": {"version": a.gt_version, "test_sha256": test_gt.sha256, "val_sha256": val_gt.sha256,
               "test_counts": test_gt.recount(int(test_h["n_frames"])), "val_counts": val_gt.recount(n_train)},
        "windows": {"test_without_window": int(sum(1 for f in range(int(test_h["n_frames"])) if test_c.get(f) is None)),
                    "cuts": test.cuts},
        "candidates_sha256": test_sha, "candidates_val_sha256": val_sha,
        "video_sha256": test_h["video_sha256"], "gt_check_sha256": _sha(gtc_test),
        "gt_check_val_sha256": _sha(gtc_val),
        "cache_losses": "reescalado a 1 280 px de ancho (720p) y JPEG de calidad 95",
        "label_rule": man.get("label_rule"),
        "score_scope": b03.SCOPE_RANGE if ruled else b03.SCOPE_FULL,
    }
    if ruled:
        facts["validation"]["blocks"] = [list(b) for b in val_blocks]
        facts["labeled_range"] = {"val": {"clip": val_h["clip"], **lab_val.to_dict()},
                                  "test": {"clip": test_h["clip"], **lab_test.to_dict()}}
        facts["decision_note"] = b03.DECISION_NOTE
        facts["latency_host"] = (vram or {}).get("host")
    for sel in b03_result.SELECTIONS:
        scored = b03_result.score_selection(val, test, sel, full=full)
        checks = b03_result.result_checks(
            man, a.spec, a.data_root, a.dataset, git, missing, gt_path=a.test_gt, gt_rel=a.gt_rel,
            trained_on=b03_result.trained_on_entries(status["train_manifest"], status["train_clips"]),
            weights_bad=weights_bad, weights_incomplete=weights_inc)
        res = b03_result.build_row(
            conjunto=a.conjunto, fold=a.fold, selection=sel, model={"name": b03_result.model_name(a.model, sel, status.get("seed")),
                                                                      "weights_sha256": status.get("weights_sha256")},
            scored=scored, dataset=a.dataset, manifest={"path": Path(a.manifest).name, "sha256": _sha(Path(a.manifest))},
            checks=checks, env=env, host=host, git=git, facts=facts)
        print(resm.write_result(a.out, res))
    return 0


# --- registro en la CLI --------------------------------------------------------------------------------------------
def _cmd(fn):
    def run(a: argparse.Namespace) -> int:
        try:
            return fn(a)
        except (ValueError, OverflowError, OSError, KeyError, manm.SpecError) as e:
            print(f"error: {e}", file=sys.stderr)
            return EXIT_BAD

    return run


def _check_gt_cmd(a):
    return check_gt(Path(a.video), Path(a.gt), gt_version=a.gt_version, clip=a.clip, out=Path(a.out))


def _check_data_cmd(a):
    clips = {"FinalF_1": Path(a.video_f), "FinalM_1": Path(a.video_m)}
    gts = {}
    for spec in a.gt_check or []:
        key, path = spec.split("=", 1)
        gts[key] = json.loads(Path(path).read_text(encoding="utf-8"))
    return check_data(
        clips, Path(a.datasets_json), Path(a.labels_a), Path(a.labels_b),
        ball_a={"FinalF_1": Path(a.ball_a_f), "FinalM_1": Path(a.ball_a_m)},
        ball_b={"FinalF_1": Path(a.ball_b_f), "FinalM_1": Path(a.ball_b_m)}, out=Path(a.out), gt_checks=gts or None)


def _gt_check_range_cmd(a):
    return b03_range.gt_check_range(Path(a.gt_check), Path(a.gt), Path(a.manifest), a.clip, Path(a.out))


def _list_candidates_cmd(a):
    return b03_range.list_candidates(Path(a.runs), Path(a.out))


def _list_cards_cmd(a):
    out = resolve_out(a.out)
    if out is None:
        raise ValueError(f"falta --out y no hay {OUTPUT_ENV}")
    return b03_range.list_cards(Path(a.data), Path(out))


def _compare_cmd(a):
    return b03_range.compare([Path(p) for p in a.old], [Path(p) for p in a.new])


def _report_cmd(a):
    return b03_report.report(a.result)


def _batch_cmd(a: argparse.Namespace) -> int:
    from padel.bench import (
        b03_batch,  # stdlib; el código de salida de la tanda se propaga tal cual (0, 1, 2 o 10)
    )

    out = resolve_out(a.out)
    if out is None:
        print(f"error: falta --out y no hay {OUTPUT_ENV}", file=sys.stderr)
        return EXIT_BAD
    return b03_batch.run_batch(a.plan, a.data, out, a.max_minutes)


def _reset_job_cmd(a: argparse.Namespace) -> int:
    from padel.bench import b03_batch  # stdlib + `ball_train` sin torch; 0 o 2

    out = resolve_out(a.out)
    if out is None:
        print(f"error: falta --out y no hay {OUTPUT_ENV}", file=sys.stderr)
        return EXIT_BAD
    return b03_batch.reset_job(a.plan, a.job, a.data, out, a.reason)


def _forecast_cmd(a: argparse.Namespace) -> int:
    """`b03 forecast`: épocas previstas, horas, euros restantes y veredicto (seguir / preguntar / parar) con los segundos de
    la última época completa, dados con `--seconds` o leídos de `--train-status` (la última fila de `curves`)."""
    seconds, done = a.seconds, a.epochs_done
    if a.train_status:
        status = json.loads(Path(a.train_status).read_text(encoding="utf-8"))
        curves = status.get("curves") or []
        seconds = float(curves[-1]["seconds"]) if curves else None
        done = int(status.get("epochs_done", len(curves)))
    elif seconds is None and not a.no_epoch:
        raise ValueError("da --seconds, --train-status o --no-epoch (ninguna época completa)")
    r = b03.forecast(seconds, epochs_done=done, spent_eur=a.spent_eur, rate_eur_h=a.rate, cap_h=a.cap_h)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1, sort_keys=True))
    else:
        print(f"veredicto: {r['verdict']} — {r['reason']}")
        print(f"tope de reloj con el que se calcula: {a.cap_h:g} h")
        if r["epochs_predicted"] is not None:
            print(f"épocas previstas {r['epochs_predicted']} (hasta {r['epochs_predicted_with_overrun']} si el tope se pasa "
                  f"una), {r['hours_remaining']:.2f} h y {r['eur_remaining']:.2f} € por delante; total con lo gastado "
                  f"{r['eur_total']:.2f} €")
            print(f"total con lo gastado si el tope de reloj se pasa en una época: {r['eur_total_with_overrun']:.2f} €")
    return 0


def _pod_setup_cmd(a: argparse.Namespace) -> int:
    from padel.bench import b03_pod  # stdlib; devuelve 0 o 2

    return b03_pod.cmd_pod_setup(a)


def _pod_send_labels_cmd(a: argparse.Namespace) -> int:
    from padel.bench import b03_pod  # stdlib; 0, 1, 2, 3 o 4

    return b03_pod.cmd_pod_send_labels(a)


def _gpu_cmd(module: str, fn: str):
    """Órdenes de GPU: el módulo (`torch`, OpenCV) se importa sólo al ejecutarlas. 10 = tramo parcial (se relanza)."""

    def run(a: argparse.Namespace) -> int:
        import importlib

        try:
            return getattr(importlib.import_module(f"padel.detection.{module}"), fn)(a)
        except (ValueError, OSError, KeyError, ImportError, manm.SpecError) as e:
            print(f"error: {e}", file=sys.stderr)
            return EXIT_BAD

    return run


def _register_gpu(sub: argparse._SubParsersAction) -> None:
    def common(p, *names):
        for n in names:
            p.add_argument(f"--{n}", required=True)
        p.add_argument("--max-minutes", type=float, help="presupuesto que fija la tanda")

    c = sub.add_parser("cache", help="decodifica el clip una vez: JPEG 1 280 px, cortes y fondo mediano (GPU/PC)")
    common(c, "video", "clip", "gt", "gt-check", "data")
    c.add_argument("--out")
    c.add_argument("--resume", action="store_true")
    c.set_defaults(func=_gpu_cmd("ball_train", "cmd_cache"))
    p = sub.add_parser("probe", help="micro-lote de {16, 8, 4, 2}: el mayor que cabe y no es más lento que 1,10 × el mejor")
    common(p, "model", "fold", "data", "out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rule", help="regla de la sonda; sólo `v2` (sin ella, error)")
    p.add_argument("--expect", type=int, help="lote esperado: si sale otro, escribe probe.json y termina con 1")
    p.add_argument("--host", choices=("pc3080", "runpod"),
                   help="dónde se entrena este modelo (`b03.TRAIN_HOST`); sin ella, pc3080")
    p.set_defaults(func=_gpu_cmd("ball_train", "cmd_probe"))
    t = sub.add_parser("train", help="entrena un modelo por tramos (reanudable, código 10 si queda por hacer)")
    common(t, "model", "fold", "clip", "gt", "gt-check", "manifest", "data", "out")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-epochs", type=int, default=30)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--workers", type=int)
    t.add_argument("--host", choices=("pc3080", "runpod"),
                   help="dónde se entrena este modelo (`b03.TRAIN_HOST`); sin ella, pc3080")
    t.add_argument("--resume", action="store_true")
    t.set_defaults(func=_gpu_cmd("ball_train", "cmd_train"))
    r = sub.add_parser("predict", help="candidatos por fotograma de validación o de test, latencia y VRAM")
    common(r, "model", "fold", "clip", "gt", "gt-check", "data", "out")
    r.add_argument("--split", required=True, choices=("val", "test"))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=4)
    r.set_defaults(func=_gpu_cmd("ball_predict", "cmd_predict"))
    cr = sub.add_parser("check-resume", help="¿`predict` de test cortado y reanudado da lo mismo que seguido? (T-292 (g); "
                                              "sólo lee la carpeta del modelo)")
    common(cr, "model", "fold", "clip", "gt", "gt-check", "data", "out")
    cr.add_argument("--seed", type=int, default=0)
    cr.set_defaults(func=_gpu_cmd("ball_resume_check", "cmd_check_resume"))
    dg = sub.add_parser("diagnose", help="T-286: ¿por qué se vacía la validación? seis combinaciones modelo/EMA × FP16/FP32 "
                                         "sobre la validación del partido de entrenamiento (sólo lee)")
    common(dg, "model", "fold", "clip", "gt", "gt-check", "data", "out", "test-clip")
    dg.add_argument("--seed", type=int, default=0)
    dg.add_argument("--workers", type=int)
    dg.add_argument("--job", help="id del trabajo del plan (nombre de `diagnose_<job>.json`); por defecto el de make_plans")
    dg.set_defaults(func=_gpu_cmd("ball_diagnose", "cmd_diagnose"))
    s = sub.add_parser("selftest", help="escenarios SC-GPU1–4 sin pytest (para el PC y el pod)")
    s.add_argument("--out", help=f"carpeta de salida; sin ella, ${OUTPUT_ENV}; sin ninguna, código 2")
    s.add_argument("--data")
    s.add_argument("--device")
    s.add_argument("--only", action="append", help="escenario (SC-GPU1…4); repetible")
    s.add_argument("--kind", action="append", choices=("wasb", "tracknetv2", "yolo"), help="familias de SC-GPU2 y SC-GPU4")
    s.add_argument("--model", action="append", choices=list(ball_models.SPECS), help="candidatos de SC-GPU2; repetible")
    s.add_argument("--diagnose", action="store_true", help="SC-GPU2: añade una tirada de 2 000 pasos que no cuenta")
    s.add_argument("--max-minutes", type=float)
    s.set_defaults(func=_gpu_cmd("ball_selftest", "cmd_selftest"))


def register(bsub: argparse._SubParsersAction) -> None:
    """Añade `padel bench b03 …` al subparser de `bench`."""
    b = bsub.add_parser("b03", help="B-03: detector de pelota (T-140)")
    sub = b.add_subparsers(dest="b03_cmd", required=True)
    g = sub.add_parser("check-gt", help="¿las cajas de la GT caen sobre la pelota? (control de desfase)")
    g.add_argument("--video", required=True)
    g.add_argument("--gt", required=True, help="*_ball.json")
    g.add_argument("--gt-version", required=True, help="versión de Zenodo de la GT (17020011 o 14653706)")
    g.add_argument("--clip", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--max-minutes", type=float, help="presupuesto que fija la tanda (esta orden dura menos)")
    g.set_defaults(func=_cmd(_check_gt_cmd))
    d = sub.add_parser("check-data", help="vídeos (SHA-256, tamaño, fps, recuento) y comparación de etiquetas")
    for opt in ("video-f", "video-m", "datasets-json", "labels-a", "labels-b", "ball-a-f", "ball-a-m", "ball-b-f",
                "ball-b-m", "out"):
        d.add_argument(f"--{opt}", required=True)
    d.add_argument("--gt-check", action="append", help="`<clip>:<versión>=<gt_check.json>` (repetible)")
    d.add_argument("--max-minutes", type=float, help="presupuesto que fija la tanda (esta orden dura menos)")
    d.set_defaults(func=_cmd(_check_data_cmd))
    s = sub.add_parser("score", help="puntúa los candidatos guardados por `predict` (CPU)")
    s.add_argument("--run-dir", required=True, action="append",
                   help="carpeta con lo que dejaron `train` y `predict` (repetible si están en varias ejecuciones)")
    for opt in ("fold", "conjunto", "model", "val-gt", "test-gt", "gt-check-val", "gt-check-test",
                "manifest", "spec", "data-root", "dataset", "gt-version", "gt-rel", "host"):
        s.add_argument(f"--{opt}", required=True)
    s.add_argument("--weights")
    s.add_argument("--out", default="benchmarks/results")
    s.add_argument("--max-minutes", type=float, help="presupuesto que fija la tanda (esta orden dura menos)")
    s.set_defaults(func=_cmd(score))
    gr = sub.add_parser("gt-check-range", help="deriva el gt_check v2 (con rango etiquetado) de uno v1, sin el vídeo")
    gr.add_argument("--gt-check", required=True, help="gt_check v1 aprobado")
    gr.add_argument("--gt", required=True, help="*_ball.json")
    gr.add_argument("--manifest", required=True, help="manifiesto con `label_rule`")
    gr.add_argument("--clip", required=True)
    gr.add_argument("--out", required=True)
    gr.set_defaults(func=_cmd(_gt_check_range_cmd))
    lc = sub.add_parser("list-candidates", help="índice de los candidatos guardados en una carpeta de ejecuciones (CPU)")
    lc.add_argument("--runs", required=True, help="carpeta con `<run_id>/out/<trabajo>/candidates_*.jsonl.gz`")
    lc.add_argument("--out", required=True)
    lc.set_defaults(func=_cmd(_list_candidates_cmd))
    ls = sub.add_parser("list-cards", help="fichas de los pesos de la carpeta de datos (CPU, sólo lee)")
    ls.add_argument("--data", required=True)
    ls.add_argument("--out", help=f"carpeta de salida; sin ella, ${OUTPUT_ENV}; sin ninguna, código 2")
    ls.set_defaults(func=_cmd(_list_cards_cmd))
    cp = sub.add_parser("compare", help="tabla v1 frente a v2 de resultados sobre los mismos candidatos")
    cp.add_argument("--old", required=True, action="append", help="resultado v1 (repetible, por parejas con --new)")
    cp.add_argument("--new", required=True, action="append", help="resultado v2")
    cp.set_defaults(func=_cmd(_compare_cmd))
    rp = sub.add_parser("report", help="tablas del informe en Markdown desde los ficheros de resultado (CPU, sólo lee)")
    rp.add_argument("--result", required=True, action="append", help="fichero de resultado (repetible)")
    rp.set_defaults(func=_cmd(_report_cmd))
    _register_gpu(sub)
    pod = sub.add_parser("pod-setup", help="prepara el volumen de RunPod: comprobaciones y datos de F desde Zenodo (RP3)")
    pod.add_argument("--data", required=True)
    pod.add_argument("--clip", default="FinalF_1", help="sólo FinalF_1 (el partido de entrenamiento de FM)")
    pod.add_argument("--volume", default="/workspace", help="raíz del volumen (para medir lo ocupado)")
    pod.add_argument("--datasets-json", default="research/inventory/datasets.json")
    pod.add_argument("--gt-check", default="benchmarks/b03/gt_check_FinalF_1_17020011.json")
    pod.add_argument("--max-minutes", type=float, help="presupuesto que fija el trabajo (la descarga no es reanudable)")
    pod.set_defaults(func=_pod_setup_cmd)
    send = sub.add_parser("pod-send-labels", help="sube labels.zip (17020011, bajado en el Mac) al volumen del pod (RP3c)")
    send.add_argument("--zip", required=True, help="labels.zip de Zenodo 17020011 en el Mac")
    send.add_argument("--datasets-json", default="research/inventory/datasets.json")
    send.set_defaults(func=_pod_send_labels_cmd)
    fc = sub.add_parser("forecast", help="previsión del entrenamiento en RunPod con los segundos de la última época (Mac, CPU)")
    fc.add_argument("--seconds", type=float, help="segundos de la última época completa")
    fc.add_argument("--train-status", help="train_status.json del ensayo (usa su última época y `epochs_done`)")
    fc.add_argument("--no-epoch", action="store_true", help="ninguna época completa")
    fc.add_argument("--epochs-done", type=int, default=0)
    fc.add_argument("--spent-eur", type=float, required=True,
                    help="lo gastado hasta ahora (ledger.csv; obligatorio: 0 si aún no se ha gastado nada)")
    fc.add_argument("--rate", type=float, default=b03.FORECAST_RATE_EUR_H, help="€/h de la plantilla del pod")
    fc.add_argument("--cap-h", type=float, default=b03.wall_cap_h("FM", "wasb@576x1024"),
                    help="tope de reloj en horas (por defecto el de `b03.WALL_CAP` para wasb@576x1024 de FM)")
    fc.add_argument("--json", action="store_true")
    fc.set_defaults(func=_cmd(_forecast_cmd))
    t = sub.add_parser("batch", help="ejecuta un plan de pasos en serie dentro de un único trabajo (T-140)")
    t.add_argument("--plan", required=True, help="plan JSON versionado (ruta relativa sin ..)")
    t.add_argument("--data", required=True)
    t.add_argument("--out", help=f"carpeta de salida; sin ella, ${OUTPUT_ENV} (la pone `gpuq`); sin ninguna, código 2")
    t.add_argument("--max-minutes", type=float, default=90.0)
    t.set_defaults(func=_batch_cmd)
    rj = sub.add_parser("reset-job", help="T-286: aparta lo entrenado de un trabajo del plan y borra sus marcas `saltado`")
    rj.add_argument("--plan", required=True, help="plan JSON versionado (ruta relativa sin ..)")
    rj.add_argument("--job", required=True)
    rj.add_argument("--data", required=True)
    rj.add_argument("--out", help=f"carpeta de salida; sin ella, ${OUTPUT_ENV}; sin ninguna, código 2")
    rj.add_argument("--reason", required=True)
    rj.add_argument("--max-minutes", type=float, help="presupuesto que fija la tanda (esta orden dura menos)")
    rj.set_defaults(func=_cmd(_reset_job_cmd))
