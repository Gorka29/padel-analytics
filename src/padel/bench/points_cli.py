"""`padel bench points {detections,calib,cut,score}` (T-294).

Con datos `research_only` estas órdenes imprimen sólo recuentos, SHA-256 y errores agregados: nada por punto ni por
fotograma. Códigos: 0 bien; 2 entrada u hoja no válida (no se escribe nada); 3 pose sin alinear o calibración
rechazada.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_CONFIG = "benchmarks/points/t294.json"
SCORE_SCHEMA, CLASSES_SCHEMA = "padel.points_score/1", "padel.points_classes/1"
CLASSES_NAME = "classes.json"


def _detections(a: argparse.Namespace) -> int:
    from padel.bench import points_real as real

    cfg = real.load_config(a.config)
    try:
        stats = real.run_detections(cfg, a.work)
    except real.PoseMisaligned as e:
        print(f"error: pose sin alinear con el vídeo: {e}. No se escribe {real.DETECTIONS_NAME}; detalle en "
              f"{Path(a.work) / real.ALIGN_NAME}", file=sys.stderr)
        return 3
    print(cfg["label"])
    print(f"desfase de pose por tercio (fotogramas): {', '.join(str(k) for k in stats['pose_lags'])}")
    out = Path(a.work) / real.DETECTIONS_NAME
    print(f"registros: {stats['records']}; jugadores: {stats['players']}; fotogramas sin jugadores: "
          f"{stats['frames_without_players']}; fotogramas con pelota: {stats['frames_with_ball']}")
    print(f"{out}: sha256 {real.sha256_file(out)}")
    return 0


def _print_calib(report: dict) -> None:
    print(f"calibración: {report['decision']}")
    for when in ("before", "after"):
        for group, s in (report[when] or {}).items():
            line = f"{when} {group}: {s['n_measured']}/{s['n_segments']} tramos"
            if s["n_measured"]:
                line += (f"; mediana con signo {100 * s['signed_median_m']:+.1f} cm; |error| mediana/p90/máx "
                         f"{s['median_cm']:.1f}/{s['p90_cm']:.1f}/{s['max_cm']:.1f} cm = "
                         f"{s['median_px']:.2f}/{s['p90_px']:.2f}/{s['max_px']:.2f} px")
            print(line)
    for when, value in report["extrapolated_m"].items():
        if value is not None:
            print(f"{when} error extrapolado a las esquinas: {100 * value:.1f} cm (ancho no comprobado)")
    for group, medians in (report["thirds"] or {}).items():
        print(f"tercios {group} (cm): " + ", ".join("-" if m is None else f"{100 * m:+.1f}" for m in medians))
    if report["correction"]:
        c = report["correction"]
        print(f"corrección: s {c['s']:.5f}; b {c['b']:+.4f} m; tx {c['tx']:+.4f} m")


def _calib(a: argparse.Namespace) -> int:
    from padel.bench import points_real as real

    work = Path(a.work)
    try:
        report = real.run_calib(real.load_config(a.config), work, start_path=a.start)
    except real.CalibRejected as e:
        _print_calib(json.loads((work / real.CALIB_REPORT_NAME).read_text(encoding="utf-8")))
        print(f"error: calibración rechazada: {e}. No se escribe {real.CALIB_NAME}; hace falta `padel calib`",
              file=sys.stderr)
        return 3
    _print_calib(report)
    print(f"{work / real.CALIB_NAME}: sha256 {real.sha256_file(work / real.CALIB_NAME)}")
    return 0


def _cut(a: argparse.Namespace) -> int:
    from padel.bench import points_real as real

    cfg = real.load_config(a.config)
    res = real.run_cut(cfg, a.work, config_path=a.config)
    print(cfg["label"])
    print(f"puntos: {res['points']}; cortes: {res['clips']}")
    for name, digest in res["sha256"].items():
        print(f"{Path(a.work) / real.REVIEW_DIR / name}: sha256 {digest}")
    return 0


def _check_out(out: Path, classes: Path) -> None:
    """`--out` sólo puede pisar una salida anterior de `score`: nunca la hoja ni otro fichero. Su carpeta tiene que
    existir: se mira antes de escribir nada."""
    from padel.bench.points_real import InputError

    if out.resolve() == classes.resolve():
        raise InputError(f"--out no puede ser {CLASSES_NAME}")
    if not out.parent.is_dir():
        raise InputError(f"la carpeta de --out no existe: {out.parent}")
    if not out.exists():
        return
    try:
        doc = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = None
    if not isinstance(doc, dict) or doc.get("schema") != SCORE_SCHEMA:
        raise InputError(f"--out {out} ya existe y no es una salida de `points score`: no se pisa")


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _score(a: argparse.Namespace) -> int:
    from padel.bench import points_real as real
    from padel.bench import points_review
    from padel.bench.result import git_info

    review = Path(a.work) / real.REVIEW_DIR
    sheet = points_review.read_sheet(review)
    score = points_review.score_sheet(sheet)
    if a.out:
        _check_out(Path(a.out), review / CLASSES_NAME)
    git = git_info(Path(__file__).resolve().parent)
    common = {
        "label": score["label"], "provenance": sheet.doc.get("provenance"),
        "sheet_sha256": {n: real.sha256_file(review / n) for n in
                         (points_review.POINTS_NAME, points_review.SHEET_NAME, points_review.MISSED_NAME)},
        "git": {"commit": git["sha"], "dirty": git["dirty"]},
    }
    classes = score.pop("classes")
    _write_json(review / CLASSES_NAME, {"schema": CLASSES_SCHEMA, **common, "classes": classes})
    if a.out:
        _write_json(Path(a.out), {"schema": SCORE_SCHEMA, **common, **score})
    print("\n".join(points_review.format_score(score)))
    return 0


def _guarded(func):
    def run(a: argparse.Namespace) -> int:
        from padel.bench.points_real import InputError
        from padel.detection.detect import DetectError
        from padel.video import VideoError

        try:
            return func(a)
        except (InputError, DetectError, VideoError, OSError, ValueError, KeyError) as e:
            # `SheetError` es un `ValueError` y `SheetExistsError` un `OSError`
            print(f"error: {e}", file=sys.stderr)
            return 2

    return run


def register(bsub: argparse._SubParsersAction) -> None:
    p = bsub.add_parser("points", help="puntos en vídeo real: detecciones, calibración, cortes y hoja (T-294)")
    sub = p.add_subparsers(dest="points_cmd", required=True)
    for name, func, text in (
        ("detections", _detections, "detections.jsonl con las etiquetas de pose y las predicciones de pelota"),
        ("calib", _calib, "calib.json comprobado contra las líneas pintadas del vídeo"),
        ("cut", _cut, "un corte por punto del report.json y la hoja de revisión"),
        ("score", _score, "puntúa la hoja de revisión rellena"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("--work", required=True, help="carpeta de trabajo (runs/…)")
        if name == "score":
            s.add_argument("--out", help="además escribe las cifras agregadas en este JSON")
        else:
            s.add_argument("--config", default=DEFAULT_CONFIG, help="valores fijados de la tarea")
        if name == "calib":
            s.add_argument("--start", help="calib.json de `padel calib` (sólo se mide, no se corrige)")
        s.set_defaults(func=_guarded(func))
