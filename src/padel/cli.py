"""CLI `padel`. De momento: `padel analyze` (T-033), `padel bench score` (T-130), `padel bench cvat-gt` (T-121) y
`padel calib` (T-034).

    padel analyze DETECTIONS.jsonl[.gz] --calib calib.json --out DIR                              (T-033)
                  [--points-from {rallies,serves} [--points-params params.json]]                  (T-301)
                  [--play-marks marcas.csv]                                                       (T-305)
    Etapa analyze (CPU, sin vídeo, sin OpenCV ni torch): lee `detections.jsonl` (T-029) y `calib.json` y escribe
    `DIR/report.json` (esquema de T-015), `DIR/report.md` y `DIR/analyze_params.json` (los parámetros de la cadena
    que el esquema no admite, con el SHA-256 de las entradas). La cadena (docs/designs/T-033.md): tracker de
    jugadores, suavizado, pelota y eventos sólo si hay alguna pelota, `side_changes` del tracker y `match_report`;
    con `k1 != 0` quita la distorsión una sola vez (T-270). Misma entrada, mismos bytes. Código: 0 bien (con o sin
    avisos en stderr); 2 error de entrada o del análisis (fichero inexistente, mal formado o cortado, calibración
    ilegible o de otra resolución; no se escribe nada); 1 fallo al escribir (no queda nada de esta ejecución).
    `--points-from` elige de dónde salen los puntos del informe: `rallies` (por defecto) o `serves` (desde los
    saques, T-301), que escribe además `DIR/serve_points.json`. `--points-params` (JSON con `serve_params` y
    `serve_point_params`, las dos opcionales) sólo se admite con `serves`; si no, código 2. Una ejecución sin
    `--points-from serves` que acaba bien BORRA, con aviso, el `serve_points.json` que hubiera en `DIR`, porque no
    corresponde al informe nuevo; si la entrada o el análisis fallan (código 2), sigue ahí.
    `--play-marks` (marcas de puntos del usuario, formato de `padel.bench.serve_marks`, tiempos sobre el `t` de las
    detecciones) define el tiempo de juego del mapa de calor y nada más; un fichero mal formado o sin ninguna marca
    dentro del vídeo es código 2. No se puede detectar que las marcas sean de otro vídeo si caen dentro.
    `--clothing` (T-307; apagada por defecto) enciende `team_fix` y decide quién es quién tras un cruce por el color
    de la ropa que traen las detecciones; descriptores de un tamaño distinto de 6 son código 2.

    padel clothing DETECTIONS.jsonl[.gz] --video V --out O                                        (T-307)
    Añade en CPU el color de la ropa (`embedding`) a unas detecciones ya hechas, sin cambiar nada más. Código: 0
    bien; 2 error de entrada (resolución o fps distintos, fotograma que no está en el vídeo, descriptores ya puestos
    o salida igual a una entrada; no escribe nada).

    padel calib frame VIDEO --t S [--out frame.png] [--points points.json] [--force]
    padel calib fit points.json --frame frame.png [--out calib.json] [--control control.png] [--distortion]
    Calibración sin pantalla: `frame` saca un fotograma y una plantilla con los puntos de referencia;
    se anotan sus píxeles (u, v) y `fit` escribe `calib.json` y una imagen de control. Con `--distortion`
    (≥ 6 puntos, cámaras gran angular) ajusta además el coeficiente radial `k1` y dibuja las líneas como
    curvas (T-269). Los puntos opcionales `height_points` (altura conocida, T-047) ajustan además el punto
    principal, la focal y la pose de la cámara; si no bastan se avisa y no se usan. No se combinan con
    `--distortion`. Código: 0 bien (con o sin avisos); 2 error de entrada (nada escrito).

    padel bench score --gt gt.jsonl --pred pred.jsonl --suite ball@v1 --dataset S0-synthetic@v1 \\
        --model mi-modelo --host pc3080 [--events-gt e.json --events-pred e.json] \\
        [--latency lat.json] [--out benchmarks/results]

    padel bench cvat-gt --cvat export.zip --fps 30 --gt gt.jsonl --events events.json

    padel bench manifest freeze --spec spec.json --root datos/ [--out benchmarks/manifests] [--no-phash]
    padel bench manifest verify --manifest m.json --spec spec.json --root datos/
    padel bench score … [--manifest m.json --spec spec.json --data-root datos/]   (T-131)

    padel bench run --suite S --model REF --host {mac,pc3080,runpod} --data-root R \\
        [--out benchmarks/results] [--keep-work DIR] [--mlflow-uri URI]            (T-137)
    Ejecuta el adaptador REF (padel.bench.adapters) sobre los clips del split de la suite, puntúa y
    escribe `benchmarks/results/<fecha>_<suite>_<modelo>_<host>.json`. Código: 0 `valid`; 1 resultado no
    `valid`; 2 error de entrada (suite, ref, manifiesto ilegible, datos incoherentes), sin resultado.

    padel bench points {detections,calib,cut} --work DIR [--config C] [calib: --start calib.json]    (T-294)
    padel bench points score --work DIR [--out cifras.json]
    Puntos en vídeo real con detector provisional: detecciones, calibración comprobada con las líneas, un corte por
    punto, hoja de revisión y su puntuación. Imprime sólo recuentos, SHA-256 y errores agregados. Código: 0 bien;
    2 entrada u hoja no válida (no escribe nada); 3 pose sin alinear o calibración rechazada.

    padel profile MANIFEST --json OUT --md OUT                                         (T-265)
    Perfil acumulado por jugador a partir de varios informes. Código: 0 bien; 2 error de entrada o
    rutas `--json` y `--md` iguales (no escribe nada).

    padel ranking MANIFEST --json OUT --md OUT [--tz Europe/Madrid] [--min-matches 2]   (T-281)
    Clasificación semanal de metros y winners; el manifiesto lleva la hora de inicio de cada partido (`start`, con
    desfase UTC). Código: 0 bien; 2 error de entrada o rutas `--json` y `--md` iguales (no escribe nada).

    padel clips VIDEO --rallies R.json --out DIR [--before S] [--after S] [--fps F] [--plan-only]   (T-264)
        [--no-audio] [--vcodec C] [--crf N] [--preset P] [--timeout S]
    Un clip ffmpeg por rally (con margen) y `DIR/clips.json`. Código: 0 bien; 1 fallo de ffmpeg o de la
    comprobación posterior (se borra lo escrito); 2 error de entrada (nada escrito); 3 sin ffmpeg/ffprobe
    en el PATH (sólo el plan, con cut=false).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from padel import calibration as calibm
from padel import clips as clipsm
from padel.analytics import profile as profilem
from padel.analytics import profile_md as profile_mdm
from padel.analytics import ranking as rankingm
from padel.analytics import ranking_md as ranking_mdm
from padel.bench import adapters as adaptersm
from padel.bench import b03_cli as b03m
from padel.bench import cvat as cvatm
from padel.bench import env as envm
from padel.bench import manifest as manm
from padel.bench import points_cli as pointsm
from padel.bench import result as resm
from padel.bench import run as runm
from padel.bench import score as scorem
from padel.bench import suite as suitem
from padel.video import VideoError


def _manifest_checks(a: argparse.Namespace) -> dict[str, list[str]]:
    """Estados del manifiesto como en `bench run` (ADR-019) + el GT puntuado es del split congelado."""
    man = manm.parse_manifest(Path(a.manifest).read_bytes(), a.manifest)
    checks = manm.status_checks(man, a.spec, a.data_root, a.dataset)
    if not manm.gt_in_manifest(man, a.split, a.gt):
        checks["invalid_manifest"].append(
            f"el GT {a.gt} no es unas etiquetas de un clip del split {a.split!r} del manifiesto")
    return checks


def _bench_score(a: argparse.Namespace) -> int:
    latency = None
    if a.latency:
        with open(a.latency, encoding="utf-8") as fh:
            latency = json.load(fh)["repetitions_ms"]
    metrics, info = scorem.score(
        a.gt, a.pred, events_gt=a.events_gt, events_pred=a.events_pred, latency_ms=latency,
        warmup_s=a.warmup_s, components=a.components.split(","), seed=a.seed,
    )
    git = resm.git_info()
    checks: dict[str, list[str]] = {}
    for k, v in resm.git_checks(git).items():
        checks.setdefault(k, []).extend(v)
    if a.manifest:
        try:
            mchecks = _manifest_checks(a)
        except (manm.SpecError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        for k, v in mchecks.items():
            checks.setdefault(k, []).extend(v)
    else:
        checks.setdefault("incomplete", []).append(resm.REASON_NO_MANIFEST)
    if a.split != "test":
        checks.setdefault("incomplete", []).append(resm.split_reason(a.split))
    res = resm.build_result(
        suite=a.suite, dataset=a.dataset, split=a.split,
        model={"name": a.model, "weights_sha256": a.weights_sha256, "license": a.license},
        host={"name": a.host}, metrics=metrics, git=git, checks=checks,
        notes=f"alineamiento: {json.dumps(info, ensure_ascii=False)}",
    )
    path = resm.write_result(a.out, res)
    print(path)
    return 0


def _bench_run(a: argparse.Namespace) -> int:
    try:
        suite = suitem.load_suite(suitem.resolve_suite_path(a.suite))
        adapter = adaptersm.resolve(a.model)
        path, res = runm.run_suite(
            suite, adapter, host=a.host, data_root=Path(a.data_root), out_dir=Path(a.out),
            repo=Path.cwd(), work_dir=Path(a.keep_work) if a.keep_work else None,
            mlflow_uri=a.mlflow_uri)
    except (suitem.SuiteError, manm.SpecError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyError as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 2
    print(path)
    return 0 if res["status"] == "valid" else 1


def _bench_env(a: argparse.Namespace) -> int:
    """Entorno del host tal como lo capturaría `bench run` (T-272); 1 si falta algo obligatorio."""
    env, host, git, missing = envm.capture(a.host, repo=Path.cwd(), probes=envm.DEFAULT_PROBES)
    doc = {"host": host, "env": env, "git": git, "missing": missing}
    if a.json:
        print(json.dumps(doc, ensure_ascii=False, sort_keys=True))
    else:
        for k, v in doc.items():
            print(f"{k}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}")
    return 0 if not missing else 1


def _manifest_freeze(a: argparse.Namespace) -> int:
    try:
        spec = manm.load_spec(a.spec, Path(a.root))
        man = manm.freeze(spec, a.root, phash=not a.no_phash)
        path = manm.write_manifest(man, a.out)
    except (manm.SpecError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except manm.ManifestError as e:
        for line in e.problems:
            print(f"error: {line}", file=sys.stderr)
        return 1
    print(path)
    return 0


def _manifest_verify(a: argparse.Namespace) -> int:
    try:
        probs = manm.verify(a.manifest, a.spec, a.root)
        phash = manm.load_manifest(a.manifest).get("phash")
    except (manm.SpecError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for line in probs:
        print(f"error: {line}", file=sys.stderr)
    if probs:
        return 1
    if phash is None:
        print("aviso: el manifiesto no tiene control pHash (no habilita `valid`)", file=sys.stderr)
    return 0


def _bench_cvat_gt(a: argparse.Namespace) -> int:
    try:
        gt, ev = cvatm.convert(a.cvat, a.fps, a.gt, a.events)
    except (cvatm.CvatFormatError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(gt)
    print(ev)
    return 0


def _calib_frame(a: argparse.Namespace) -> int:
    out, points = Path(a.out), Path(a.points)
    if points.exists() and not a.force:
        print(f"error: {points} ya existe (¿plantilla rellenada?); usa --force para sobrescribirla",
              file=sys.stderr)
        return 2
    try:
        k, ts, image = calibm.extract_frame(a.video, a.t)
        h, w, _ = image.shape
        calibm.write_png(out, image)
        points.write_text(json.dumps(calibm.points_template(out.name, (w, h)), indent=2, ensure_ascii=False),
                          encoding="utf-8")
    except (calibm.CalibrationInputError, VideoError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"frame={out} points={points}")
    print(f"k={k} timestamp={ts!r} size={w}x{h}")
    return 0


def _calib_fit(a: argparse.Namespace) -> int:
    out = Path(a.out)
    control = Path(a.control) if a.control else out.with_name(out.stem + "_control.png")
    try:
        image = calibm.read_frame_png(a.frame)
        h, w, _ = image.shape
        points = calibm.load_points(a.points, (w, h))
        height_points = calibm.load_height_points(a.points, (w, h))
        calib, notes = calibm.fit_points(points, (w, h), distortion=a.distortion, height_points=height_points)
        rendered = calibm.render_control(image, calib, points)
        corners = calibm.control_corners(calib)
        tmp_control = control.with_name(control.name + ".tmp")
        tmp_out = out.with_name(out.name + ".tmp")
        try:  # ambas salidas a temporales: si una falla, no queda ninguna
            calibm.write_png(tmp_control, rendered)
            calib.save(tmp_out)
            os.replace(tmp_control, control)
            os.replace(tmp_out, out)
        finally:
            tmp_control.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
    except (calibm.CalibrationInputError, VideoError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for note in notes:
        print(f"AVISO: {note}", file=sys.stderr)
    print(f"points_used={len(points)} image_size={w}x{h}")
    print(f"reprojection_error_m={calib.reprojection_error_m!r}")
    if len(points) == 4:
        print("nota: con exactamente 4 puntos el error de reproyección es ~0 por construcción "
              "(no valida los clics); fíate de ground_error_1px_m y revisa la imagen de control")
    print(f"ground_error_1px_m={calib.ground_error_1px_m!r}")
    rf = calib.radial_fit
    if rf is not None:  # sólo con --distortion
        print(f"k1={calib.k1!r}")
        print(f"k1_fit={rf.k1_fit!r}")
        print(f"reprojection_error_m_plain={rf.reproj_m_plain!r}")
        print(f"reprojection_error_px={rf.reproj_px!r}")
        print(f"reprojection_error_px_plain={rf.reproj_px_plain!r}")
        print(f"loo_error_px={rf.loo_px!r}")
        print(f"loo_error_px_plain={rf.loo_px_plain!r}")
        print(f"distorsión: con corrección {calib.reprojection_error_m * 100:.1f} cm / "
              f"sin corrección {rf.reproj_m_plain * 100:.1f} cm de error de reproyección")
    cf = calib.camera_fit
    if cf is not None:  # sólo si hubo puntos de altura (T-047)
        print(f"camera_fit={'ok' if cf.ok else cf.reason}")
        print(f"height_points_used={cf.n_height}")
        print(f"pp_sigma_px={cf.pp_sigma_px!r}")
        print(f"camera_rms_px={cf.rms_px!r}")
        print(f"pp_loo_sigma_px={cf.pp_loo_sigma_px!r}")
        print(f"pp_shift_px={cf.pp_shift_px!r}")
        if calib.pinhole is not None:
            K = calib.pinhole.K
            print(f"principal_point={float(K[0, 2])!r},{float(K[1, 2])!r}")
            print(f"focal_px={float(K[0, 0])!r}")
    for name, (u, v) in corners.items():
        print(f"corner {name} u={u!r} v={v!r}")
    print(f"≈ {calib.ground_error_1px_m * 100:.1f} cm con 1 px de error en los clics")
    if calib.k1 != 0.0:
        print("nota: k1≠0: el análisis debe pasar las detecciones por padel.tracking.lens_input.prepare (T-270)", file=sys.stderr)
    print(f"calib={out} control={control}")
    return 0


def _write_pair(out_json: Path, out_md: Path, text_json: str, text_md: str) -> None:
    """Escribe las dos salidas a temporales y las renombra: si una falla, no queda ninguna nueva (`OSError`)."""
    tmp_json = out_json.with_name(out_json.name + ".tmp")
    tmp_md = out_md.with_name(out_md.name + ".tmp")
    json_existed = out_json.exists()
    try:
        tmp_json.write_text(text_json, encoding="utf-8")
        tmp_md.write_text(text_md, encoding="utf-8")
        os.replace(tmp_json, out_json)
        try:
            os.replace(tmp_md, out_md)
        except OSError:
            if not json_existed:
                out_json.unlink(missing_ok=True)
            raise
    finally:
        tmp_json.unlink(missing_ok=True)
        tmp_md.unlink(missing_ok=True)


def _profile(a: argparse.Namespace) -> int:
    out_json, out_md = Path(a.json), Path(a.md)
    if out_json.resolve() == out_md.resolve():
        print("error: --json y --md deben ser rutas distintas", file=sys.stderr)
        return 2
    try:
        profile = profilem.player_profiles(profilem.load_manifest(a.manifest))
        text_json = profilem.profile_json(profile)
        text_md = profile_mdm.profile_markdown(profile)
        _write_pair(out_json, out_md, text_json, text_md)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"matches={len(profile['matches'])} players={len(profile['players'])}")
    print(f"json={out_json} md={out_md}")
    return 0


def _ranking(a: argparse.Namespace) -> int:
    out_json, out_md = Path(a.json), Path(a.md)
    if out_json.resolve() == out_md.resolve():
        print("error: --json y --md deben ser rutas distintas", file=sys.stderr)
        return 2
    try:
        matches = rankingm.load_ranking_manifest(a.manifest)
        ranking = rankingm.weekly_ranking(matches, tz=a.tz, min_matches=a.min_matches)
        _write_pair(out_json, out_md, rankingm.ranking_json(ranking), ranking_mdm.ranking_markdown(ranking))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"matches={len(matches)} weeks={len(ranking['weeks'])} players={len(ranking['players'])}")
    print(f"json={out_json} md={out_md}")
    return 0


def _clips(a: argparse.Namespace) -> int:
    def fail(msg: str, code: int = 2) -> int:
        print(f"error: {msg}", file=sys.stderr)
        return code

    out = Path(a.out)
    try:
        fps_arg = clipsm.parse_fps(a.fps) if a.fps is not None else None
        for name, v in (("--before", a.before), ("--after", a.after)):
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{name} debe ser un número finito >= 0 (s): {v!r}")
        if not 0 <= a.crf <= 51:
            raise ValueError(f"--crf fuera de rango (0-51): {a.crf}")
        if not (math.isfinite(a.timeout) and a.timeout > 0):
            raise ValueError(f"--timeout debe ser > 0: {a.timeout!r}")
        for name, v in (("--vcodec", a.vcodec), ("--preset", a.preset)):
            if not v or v.startswith("-"):
                raise ValueError(f"{name} no válido: {v!r}")
        rallies = clipsm.load_rallies(a.rallies)
        if not Path(a.video).is_file():
            raise ValueError(f"No such file: {a.video}")
        if out.exists() and not (out.is_dir() and not any(out.iterdir())):
            raise ValueError(f"--out {out} debe ser un directorio vacío o no existir")
        ffprobe = shutil.which("ffprobe")
        ffmpeg = shutil.which("ffmpeg")
        fps, n, avg, warnings = clipsm.video_facts(a.video, fps_arg, ffprobe=ffprobe)
        plan = clipsm.plan_clips(
            rallies, fps, n, a.before, a.after, a.video,
            {"vcodec": a.vcodec, "crf": a.crf, "preset": a.preset, "audio": not a.no_audio}, avg_fps=avg,
        )
    except (ValueError, OSError) as e:
        return fail(str(e))
    for w in warnings:
        print(f"AVISO: {w}", file=sys.stderr)
    try:
        if a.plan_only:
            clipsm.write_index(plan, out)
            print(f"# desde {out}")
            for c in plan["clips"]:
                print(shlex.join(c["command"]))
            return 0
        if not (ffmpeg and ffprobe):
            index = clipsm.write_index(plan, out)
            return fail(
                "ffmpeg/ffprobe no están en el PATH: no se ha cortado ningún clip; "
                f"el plan con las órdenes está en {index}", 3,
            )
        clipsm.cut_clips(plan, out, ffmpeg=ffmpeg, ffprobe=ffprobe, timeout_s=a.timeout)
    except clipsm.ClipError as e:
        return fail(str(e), 1)
    except (OSError, ValueError) as e:
        return fail(str(e), 1)
    print(f"clips={len(plan['clips'])} out={out}")
    return 0


def _write_analysis(out: Path, texts: dict[str, str], retire: str | None = None) -> bool:
    """Escribe los ficheros de `texts` en `out` de forma atómica (`*.tmp` y `os.replace`). Si algo falla borra los
    temporales, los ficheros de esta ejecución que no existían antes y el directorio si lo creó; relanza `OSError`.

    `retire` es el nombre exacto de un fichero de una ejecución anterior que ya no corresponde al informe nuevo: se
    borra lo último, así que ante un fallo sigue en su sitio. Devuelve si se ha borrado."""
    retired = False
    missing_dirs = [d for d in (out, *out.parents) if not d.exists()]
    existed = {name: (out / name).exists() for name in texts}
    tmps = {name: out / (name + ".tmp") for name in texts}
    replaced: list[str] = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            tmps[name].write_bytes(text.encode("utf-8"))
        for name in texts:
            os.replace(tmps[name], out / name)
            replaced.append(name)
        # por nombre listado (no por `exists`, que en un disco sin mayúsculas casaría otro) y nunca una carpeta
        if retire is not None and retire in os.listdir(out) and not (out / retire).is_dir():
            (out / retire).unlink()
            retired = True
    except OSError:
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)
        for name in replaced:
            if not existed[name]:
                (out / name).unlink(missing_ok=True)
        for d in missing_dirs:  # del más profundo al más alto; sólo los que creó esta ejecución y quedan vacíos
            try:
                d.rmdir()
            except OSError:
                break
        raise
    return retired


def _analyze(a: argparse.Namespace) -> int:
    from padel import analyze as analyzem  # perezoso: la cadena trae el tracker y la pelota

    out = Path(a.out)
    if out.exists() and not out.is_dir():
        print(f"error: {out}: --out existe y no es un directorio", file=sys.stderr)
        return 2
    try:
        res = analyzem.analyze_files(a.detections, a.calib, points_from=a.points_from, points_params=a.points_params,
                                     play_marks=a.play_marks, names=a.names, clothing=a.clothing)
    except analyzem.AnalyzeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in res.warnings:
        print(f"AVISO: {w}", file=sys.stderr)
    texts = {"report.json": res.report_json, "report.md": res.report_md, "analyze_params.json": res.params_json}
    if res.serve_points_json is not None:
        texts["serve_points.json"] = res.serve_points_json
    try:
        retired = _write_analysis(out, texts, "serve_points.json" if res.serve_points_json is None else None)
    except OSError as e:
        print(f"error: {out}: no se pudo escribir ({e.strerror or e})", file=sys.stderr)
        return 1
    if retired:
        print(f"AVISO: borrado {out / 'serve_points.json'}: era de una ejecución con --points-from serves y no "
              "corresponde a este informe", file=sys.stderr)
    extra = "" if res.serve_points_json is None else f" serve_points={out / 'serve_points.json'}"
    print(f"frames={res.n_frames} ball_frames={res.n_ball_frames} report={out / 'report.json'} "
          f"md={out / 'report.md'} params={out / 'analyze_params.json'}{extra}")
    return 0


def _clothing(a: argparse.Namespace) -> int:
    from padel.detection.clothing import add_clothing  # perezoso

    try:
        n = add_clothing(a.detections, a.video, a.out)
    except (ValueError, VideoError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"frames={n} detections={a.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="padel")
    sub = p.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("bench", help="benchmarks (protocolo común)")
    bsub = bench.add_subparsers(dest="bench_cmd", required=True)
    s = bsub.add_parser("score", help="puntúa una predicción frente al GT")
    s.add_argument("--gt", required=True)
    s.add_argument("--pred", required=True)
    s.add_argument("--suite", required=True)
    s.add_argument("--dataset", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--model", required=True)
    s.add_argument("--weights-sha256", default=None)
    s.add_argument("--license", default=None)
    s.add_argument("--host", required=True)
    s.add_argument("--events-gt")
    s.add_argument("--events-pred")
    s.add_argument("--latency", help='JSON {"repetitions_ms": [[...], ...]}')
    s.add_argument("--warmup-s", type=float, default=30.0)
    s.add_argument("--components", default="ball,tracking,events,latency")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="benchmarks/results")
    s.add_argument("--manifest", help="manifiesto congelado (habilita `valid` si `verify` lo acepta)")
    s.add_argument("--spec", help="spec del conjunto (obligatoria con --manifest)")
    s.add_argument("--data-root", help="raíz de los datos (obligatoria con --manifest)")
    s.set_defaults(func=_bench_score)
    r = bsub.add_parser("run", help="ejecuta un adaptador sobre una suite y puntúa (T-137)")
    r.add_argument("--suite", required=True, help="ruta de la suite o `<name>@<vN>` en benchmarks/suites/")
    r.add_argument("--model", required=True, help=f"ref de adaptador: {', '.join(sorted(adaptersm.ADAPTERS))}")
    r.add_argument("--host", required=True, choices=("mac", "pc3080", "runpod"))
    r.add_argument("--data-root", required=True)
    r.add_argument("--out", default="benchmarks/results")
    r.add_argument("--keep-work", help="directorio donde conservar gt.jsonl y pred.jsonl fusionados")
    r.add_argument("--mlflow-uri", help="URI de tracking (si no, MLFLOW_TRACKING_URI; sin ninguna no se registra)")
    r.set_defaults(func=_bench_run)
    e = bsub.add_parser("env", help="entorno del host (GPU, CUDA, dependencias, git) sin ejecutar nada (T-272)")
    e.add_argument("--host", required=True, choices=envm.KNOWN_HOSTS)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=_bench_env)
    b03m.register(bsub)
    pointsm.register(bsub)
    c = bsub.add_parser("cvat-gt", help="convierte una exportación de CVAT (video 1.1) en GT")
    c.add_argument("--cvat", required=True, help="ZIP de exportación o annotations.xml")
    c.add_argument("--fps", required=True, type=float, help="fps del clip (el XML no lo guarda)")
    c.add_argument("--gt", required=True, help="salida detections.jsonl")
    c.add_argument("--events", required=True, help="salida JSON de eventos")
    c.set_defaults(func=_bench_cvat_gt)
    m = bsub.add_parser("manifest", help="manifiestos congelados de los splits (T-131)")
    msub = m.add_subparsers(dest="manifest_cmd", required=True)
    f = msub.add_parser("freeze", help="congela el conjunto descrito por la spec")
    f.add_argument("--spec", required=True)
    f.add_argument("--root", required=True)
    f.add_argument("--out", default="benchmarks/manifests")
    f.add_argument("--no-phash", action="store_true", help="sin control pHash (no habilita `valid`)")
    f.set_defaults(func=_manifest_freeze)
    v = msub.add_parser("verify", help="comprueba que el conjunto coincide con el manifiesto")
    v.add_argument("--manifest", required=True)
    v.add_argument("--spec", required=True)
    v.add_argument("--root", required=True)
    v.set_defaults(func=_manifest_verify)
    cal = sub.add_parser("calib", help="calibración de la cámara sin pantalla (T-034)")
    csub = cal.add_subparsers(dest="calib_cmd", required=True)
    cf = csub.add_parser("frame", help="saca un fotograma y una plantilla de puntos")
    cf.add_argument("video")
    cf.add_argument("--t", required=True, type=float, help="instante en s")
    cf.add_argument("--out", default="frame.png")
    cf.add_argument("--points", default="points.json")
    cf.add_argument("--force", action="store_true", help="sobrescribe la plantilla si ya existe")
    cf.set_defaults(func=_calib_frame)
    ct = csub.add_parser("fit", help="ajusta la calibración con los puntos anotados")
    ct.add_argument("points", help="JSON con los puntos (plantilla rellenada)")
    ct.add_argument("--frame", required=True, help="PNG del fotograma")
    ct.add_argument("--out", default="calib.json")
    ct.add_argument("--control", help="imagen de control (por defecto <out>_control.png)")
    ct.add_argument("--distortion", action="store_true",
                    help="ajusta también la distorsión radial de la lente (k1; ≥ 6 puntos) y la guarda "
                         "sólo si la validación dejando uno fuera mejora (T-269); no se combina con puntos de altura")
    ct.set_defaults(func=_calib_fit)
    pf = sub.add_parser("profile", help="perfil acumulado por jugador a partir de varios informes (T-265)")
    pf.add_argument("manifest", help='JSON {"matches": [{"label", "report", "players"}]} (rutas relativas a él)')
    pf.add_argument("--json", required=True, help="salida JSON del perfil")
    pf.add_argument("--md", required=True, help="salida Markdown del perfil")
    pf.set_defaults(func=_profile)
    rk = sub.add_parser("ranking", help="clasificación semanal de jugadores a partir de varios informes (T-281)")
    rk.add_argument("manifest",
                    help='JSON {"matches": [{"label", "start", "report", "players"}]} (rutas relativas a él)')
    rk.add_argument("--json", required=True, help="salida JSON de la clasificación")
    rk.add_argument("--md", required=True, help="salida Markdown de la clasificación")
    rk.add_argument("--tz", default=rankingm.DEFAULT_TZ, help="zona IANA de la semana")
    rk.add_argument("--min-matches", type=int, default=rankingm.DEFAULT_MIN_MATCHES,
                    help="partidos con dato para entrar en las tablas de ritmo")
    rk.set_defaults(func=_ranking)
    cl = sub.add_parser("clips", help="un clip de vídeo por rally con ffmpeg (T-264)")
    cl.add_argument("video")
    cl.add_argument("--rallies", required=True, help="informe de partido o salida de rallies (JSON)")
    cl.add_argument("--out", required=True, help="directorio de salida (inexistente o vacío)")
    cl.add_argument("--before", type=float, default=clipsm.DEFAULT_BEFORE_S, help="margen antes (s)")
    cl.add_argument("--after", type=float, default=clipsm.DEFAULT_AFTER_S, help="margen después (s)")
    cl.add_argument("--fps", help="fps exacto (25, 30000/1001); obligatorio sin ffprobe")
    cl.add_argument("--plan-only", action="store_true", help="sólo el plan: clips.json y las órdenes")
    cl.add_argument("--no-audio", action="store_true")
    cl.add_argument("--vcodec", default=clipsm.DEFAULT_VCODEC)
    cl.add_argument("--crf", type=int, default=clipsm.DEFAULT_CRF)
    cl.add_argument("--preset", default=clipsm.DEFAULT_PRESET)
    cl.add_argument("--timeout", type=float, default=clipsm.DEFAULT_TIMEOUT_S, help="s por clip")
    cl.set_defaults(func=_clips)
    an = sub.add_parser("analyze", help="detections.jsonl + calib.json -> informe del partido (T-033)")
    an.add_argument("detections", help="detections.jsonl[.gz] (salida de la etapa detect)")
    an.add_argument("--calib", required=True, help="calib.json (padel calib fit)")
    an.add_argument("--out", required=True, help="directorio de salida (se crea si falta)")
    an.add_argument("--points-from", choices=("rallies", "serves"), default="rallies",
                    help="puntos desde los rallies (por defecto) o desde los saques (T-301; añade serve_points.json). "
                         "Sin serves, borra el serve_points.json que hubiera en --out")
    an.add_argument("--points-params", help='sólo con serves: JSON {"serve_params": …, "serve_point_params": …}')
    an.add_argument("--play-marks", help="marcas de puntos (n;inicio;fin;ganador;motivo;golpe;nota) que definen el "
                                         "tiempo de juego del mapa de calor; tiempos sobre el t de las detecciones (si "
                                         "son de otro vídeo y caen dentro no se puede detectar)")
    an.add_argument("--names", nargs=4, metavar=("P1", "P2", "P3", "P4"),
                    help="nombres de los cuatro jugadores: en el primer fotograma con los cuatro localizados (dos en "
                         "cada mitad), P1 y P2 son los de la mitad cercana y P3 y P4 los de la lejana, de izquierda a "
                         "derecha")
    an.add_argument("--clothing", action="store_true",
                    help="decide quién es quién tras un cambio de lado por el color de la ropa (T-307; enciende "
                         "team_fix; necesita los descriptores de `detect` o de `padel clothing`)")
    an.set_defaults(func=_analyze)
    cg = sub.add_parser("clothing", help="añade el color de la ropa a unas detecciones ya hechas (T-307)")
    cg.add_argument("detections", help="detections.jsonl[.gz] sin descriptores")
    cg.add_argument("--video", required=True, help="el vídeo de esas detecciones")
    cg.add_argument("--out", required=True, help="detections.jsonl[.gz] de salida")
    cg.set_defaults(func=_clothing)
    a = p.parse_args(argv)
    if a.cmd == "bench" and a.bench_cmd == "score" and a.manifest and not (a.spec and a.data_root):
        s.error("--manifest requiere --spec y --data-root")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
