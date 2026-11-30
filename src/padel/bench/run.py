"""`padel bench run`: ejecuta un adaptador sobre los clips del split de una suite y puntúa (T-137, ADR-017).

Orquestador fino: estado del conjunto (`manifest.verify`/`check_leaks`), métricas (`score.score`) y
latencia (`stats.latency_summary`). Aquí sólo hay suite, adaptador, entorno, cronometraje y MLflow.
Las métricas se calculan con `score.score` sobre los `detections.jsonl` ESCRITOS (la escritura redondea
coordenadas: puntuar objetos en memoria daría diferencias con `bench score`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from padel import model_card
from padel.bench import env as envm
from padel.bench import manifest as manm
from padel.bench import result as resm
from padel.bench import score as scorem
from padel.bench import stats
from padel.bench.adapters import Adapter, ClipInput, gt_label
from padel.bench.suite import REPETITIONS, Suite, SuiteError
from padel.detections_io import DetectionsHeader, frame_to_dict, read_detections, write_detections
from padel.types import BallDetection, FrameDetections, PlayerDetection

ID_SPAN = 1_000_000
NO_MLFLOW = "MLflow no instalado (extra mlops): run no registrado"
NO_URI = "MLflow sin URI (--mlflow-uri o MLFLOW_TRACKING_URI): run no registrado"


def mlflow_metric_name(name: str) -> str:
    """MLflow no admite `@`, `[` ni `]` en los nombres de métrica."""
    return name.replace("@", "_at_").replace("[", "_").replace("]", "_")


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Métricas del resultado → {nombre MLflow: valor}. Los `null` no se registran."""
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if not isinstance(v, dict):
            continue
        if "value" in v:
            items = {k: v["value"]}
        else:  # bloque anidado (latency_ms): `latency_ms.p50`
            items = {f"{k}.{sub}": x for sub, x in v.items()}
        for name, x in items.items():
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                out[mlflow_metric_name(name)] = float(x)
    return out


def _mlflow_start(uri: str, suite: Suite, run_name: str) -> Any:
    """Abre el run (import perezoso). Devuelve el módulo `mlflow` o lanza ImportError/Exception."""
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(suite.id)
    run = mlflow.start_run(run_name=run_name)
    return mlflow, run


def log_mlflow(mlflow: Any, res: dict[str, Any], path: Path) -> None:
    """Parámetros, etiquetas, métricas y el JSON como artefacto en el run abierto; cierra el run."""
    try:
        mlflow.log_params({
            "suite": res["suite"], "dataset": res["dataset"], "split": res["split"],
            "model": res["model"]["name"], "host": res["host"]["name"],
            "weights_sha256": res["model"]["weights_sha256"], "deps_sha256": res["env"]["deps"]["sha256"],
            "manifest_sha256": res["manifest"]["sha256"], "seed": res["env"]["seeds"]["suite"],
            "status": res["status"]})
        mlflow.set_tags({"mlflow.source.git.commit": res["git"]["sha"] or "",
                         "git_dirty": str(res["git"]["dirty"])})
        mlflow.log_metrics(flatten_metrics(res["metrics"]))
        mlflow.log_artifact(str(path))
        mlflow.end_run()
    except Exception:
        mlflow.end_run(status="FAILED")
        raise


@dataclass
class _Merged:
    header: DetectionsHeader
    frames: list[FrameDetections]
    dropped: int = 0


def _clip_inputs(man: dict[str, Any], suite: Suite, data_root: Path) -> list[ClipInput]:
    clips = sorted((c for c in man["clips"] if c["split"] == suite.split), key=lambda c: c["id"])
    if not clips:
        raise SuiteError(f"el manifiesto no tiene clips en el split {suite.split!r}")
    out = []
    for c in clips:
        out.append(ClipInput(
            id=c["id"], video=manm.check_rel_path(c["video"]["path"], data_root, f"clip {c['id']}"),
            labels=tuple(manm.check_rel_path(e["path"], data_root, f"clip {c['id']}")
                         for e in c["labels"]),
            frames=(int(c["frames"][0]), int(c["frames"][1])), seed=suite.seed))
    return out


def _gid(i: int, tid: int | None) -> int | None:
    if tid is None:
        return None
    if not 0 <= tid < ID_SPAN:
        raise ValueError(f"track_id {tid} fuera de [0, {ID_SPAN})")
    return (i + 1) * ID_SPAN + tid


def _remap(fd: FrameDetections, i: int, new_frame: int, fps: float) -> FrameDetections:
    players = [PlayerDetection(p.bbox, p.conf, p.keypoints, p.embedding, _gid(i, p.track_id))
               for p in fd.players]
    ball = BallDetection(fd.ball.u, fd.ball.v, fd.ball.conf) if fd.ball is not None else None
    return FrameDetections(new_frame, new_frame / fps, players, ball)


def _merge(per_clip: list[tuple[ClipInput, DetectionsHeader, list[FrameDetections]]],
           rallies: bool) -> _Merged:
    """Une los clips en un solo flujo: fotogramas contiguos y `track_id` espaciados por clip."""
    head0 = per_clip[0][1]
    frames: list[FrameDetections] = []
    rl: list[list[int]] = []
    offset, dropped = 0, 0
    for i, (clip, header, fds) in enumerate(per_clip):
        if tuple(header.image_size) != tuple(head0.image_size) or header.fps != head0.fps:
            raise ValueError(f"clip {clip.id}: fps/image_size ({header.fps}, {header.image_size}) "
                             f"distintos de los del primer clip ({head0.fps}, {head0.image_size})")
        a, b = clip.frames
        for fd in fds:
            if a <= fd.frame <= b:
                frames.append(_remap(fd, i, offset + fd.frame - a, head0.fps))
            else:
                dropped += 1
        if rallies:
            gr = header.meta.get("rallies")
            if gr:
                rl += [[offset + max(int(r[0]), a) - a, offset + min(int(r[1]), b) - a]
                       for r in gr if max(int(r[0]), a) <= min(int(r[1]), b)]
            else:  # un clip sin rallies es un rally entero (unidad de bootstrap por clip)
                rl.append([offset, offset + b - a])
        offset += b - a + 1
    meta = {"rallies": rl} if rallies else {}
    return _Merged(DetectionsHeader(head0.fps, head0.image_size, meta), frames, dropped)


def _check_header(clip: ClipInput, gt: DetectionsHeader, pred: DetectionsHeader) -> None:
    if tuple(pred.image_size) != tuple(gt.image_size) or abs(pred.fps - gt.fps) > 1e-6 * gt.fps:
        raise ValueError(f"clip {clip.id}: la predicción ({pred.fps} fps, {pred.image_size}) no "
                         f"coincide con el GT ({gt.fps} fps, {gt.image_size})")


def _check_adapter(adapter: Adapter) -> None:
    kind = getattr(adapter, "kind", None)
    if kind not in ("reference", "model"):
        raise ValueError(f"adaptador {adapter.name!r}: `kind` debe ser 'reference' o 'model', no {kind!r}")
    t = adapter.trained_on
    if not isinstance(t, (tuple, list)) or not all(isinstance(x, str) for x in t):
        raise ValueError(f"adaptador {adapter.name!r}: `trained_on` debe ser una tupla o lista de str, "
                         f"no {t!r}")
    if adapter.name.startswith("sim-reference") and kind != "reference":
        raise ValueError(f"adaptador {adapter.name!r}: un nombre `sim-reference*` exige kind 'reference'")


def _check_finite(clip: ClipInput, fd: FrameDetections) -> None:
    """Coordenadas y confianzas finitas; un hueco correcto es `ball=None`, nunca NaN (invariante «NaN y huecos»)."""
    fields: list[tuple[str, Any]] = []
    if fd.ball is not None:
        fields += [("ball.u", fd.ball.u), ("ball.v", fd.ball.v), ("ball.conf", fd.ball.conf)]
    for j, p in enumerate(fd.players):
        fields += [(f"players[{j}].bbox[{k}]", x) for k, x in enumerate(p.bbox)]
        fields.append((f"players[{j}].conf", p.conf))
    for name, v in fields:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"clip {clip.id}, fotograma {fd.frame}: {name} no finito ({v!r})")


def _weights_checks(adapter: Adapter) -> tuple[str | None, list[str], list[str]]:
    """(sha medido, motivos `invalid_environment`, motivos `incomplete`) de los pesos frente a su ficha."""
    wpath = adapter.weights_path
    if wpath is None:
        return None, [], ["falta model.weights_path (el adaptador declara pesos)"]
    wpath = Path(wpath)
    if not wpath.is_file():
        return None, [], [f"no existe el fichero de pesos {wpath}"]
    file_sha, _ = manm.hash_file(wpath)
    bad: list[str] = []
    declared = adapter.weights_sha256()
    if declared is not None and declared != file_sha:
        bad.append(f"pesos: el adaptador declara {declared[:12]}, el fichero es {file_sha[:12]}")
    try:
        card = model_card.read_card(model_card.card_path(wpath))
    except model_card.ModelCardError as e:
        return file_sha, bad, [f"pesos sin ficha válida: {e}"]
    if card.weights_sha256 != file_sha:
        bad.append(f"pesos: la ficha {card.weights_sha256[:12]} declara otro SHA que el fichero "
                   f"{file_sha[:12]}")
    return file_sha, bad, []


def _git_reasons(git: dict[str, Any]) -> list[str]:
    return ["árbol de git con cambios sin commit"] if git.get("dirty") else []


def run_suite(suite: Suite, adapter: Adapter, *, host: str, data_root: Path, out_dir: Path,
              repo: Path | None = None, work_dir: Path | None = None,
              clock: Callable[[], int] = time.perf_counter_ns,
              probes: envm.EnvProbes = envm.DEFAULT_PROBES, mlflow_uri: str | None = None,
              day: date | None = None) -> tuple[Path, dict[str, Any]]:
    data_root = Path(data_root)
    _check_adapter(adapter)
    # 1. manifiesto (una sola lectura: el SHA y el análisis son de los mismos bytes)
    try:
        man_bytes = Path(suite.manifest).read_bytes()
    except OSError as e:
        raise manm.SpecError(f"manifiesto: no se puede leer {suite.manifest}: {e}") from e
    man_sha = hashlib.sha256(man_bytes).hexdigest()
    man = manm.parse_manifest(man_bytes, suite.manifest)
    leaks = manm.check_leaks(man)
    mprobs = [p for p in manm.verify_loaded(man, suite.spec, data_root) if p not in leaks]
    leaks = leaks + manm.trained_on_leaks(adapter.trained_on, man, suite.split)
    if suite.dataset != f"{man['set']}@{man['version']}":
        mprobs.append(f"dataset {suite.dataset!r} ≠ manifiesto {man['set']}@{man['version']}")
    clips = _clip_inputs(man, suite, data_root)
    # 2. entorno
    seeds = {"suite": suite.seed, "bootstrap": suite.seed, "adapter": suite.seed}
    env, host_info, git, missing = envm.capture(host, repo, probes, seeds)
    wsha = adapter.weights_sha256()
    env_bad: list[str] = []
    weights_incomplete: list[str] = []
    if adapter.has_weights:
        measured, env_bad, weights_incomplete = _weights_checks(adapter)
        wsha = measured or wsha  # el SHA guardado es el medido, no el declarado
        if not wsha:
            missing.append("model.weights_sha256")
    # 3. inferencia con latencia
    lat_reps: list[list[float]] = []
    first: list[tuple[ClipInput, DetectionsHeader, list[FrameDetections]]] = []
    ref_dump: list[Any] = []
    nondeterministic = False
    gts: list[tuple[ClipInput, DetectionsHeader, list[FrameDetections]]] = []
    for ci in clips:
        gh, gfr = read_detections(gt_label(ci))
        gts.append((ci, gh, gfr))
    for rep in range(REPETITIONS):
        lat: list[float] = []
        dump: list[Any] = []
        for k, ci in enumerate(clips):
            header, it = adapter.open(ci)
            _check_header(ci, gts[k][1], header)
            fds: list[FrameDetections] = []
            while True:
                t0 = clock()
                try:
                    fd = next(it)
                except StopIteration:
                    break
                t1 = clock()
                _check_finite(ci, fd)
                lat.append((t1 - t0) / 1e6)
                fds.append(fd)
            dump.append([frame_to_dict(f) for f in fds])
            if rep == 0:
                first.append((ci, header, fds))
        lat_reps.append(lat)
        if rep == 0:
            ref_dump = dump
        elif dump != ref_dump:
            nondeterministic = True
    # 4. fusión y escritura
    comps = [c for c in suite.components if c != "latency"]
    gt_m = _merge(gts, rallies=True)
    pr_m = _merge(first, rallies=False)
    tmp = None
    if work_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="padel-bench-")
        work = Path(tmp.name)
    else:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
    try:
        write_detections(work / "gt.jsonl", gt_m.header, gt_m.frames)
        write_detections(work / "pred.jsonl", pr_m.header, pr_m.frames)
        # 5. métricas
        metrics, info = scorem.score(work / "gt.jsonl", work / "pred.jsonl", components=comps,
                                     seed=suite.seed)
    finally:
        if tmp is not None:
            tmp.cleanup()
    if "events" in comps:
        info["skipped"].append("events: el adaptador no predice eventos")
    if "latency" in suite.components:
        metrics["latency_ms"] = stats.latency_summary(lat_reps, warmup_s=suite.warmup_s)
    # 6. estado y resultado
    notes = [f"alineamiento: {json.dumps(info, ensure_ascii=False)}"]
    if gt_m.dropped or pr_m.dropped:
        notes.append(f"fotogramas fuera del rango del clip descartados: GT {gt_m.dropped}, "
                     f"predicción {pr_m.dropped}")
    if nondeterministic:
        notes.append("aviso: adaptador no determinista entre repeticiones")
    incomplete = [f"falta {m} (campo de entorno obligatorio)" for m in missing]
    if host in envm.GPU_HOSTS and "host.gpu" in missing:
        incomplete.append(f"--host {host} declara GPU y nvidia-smi no detecta ninguna")
    if host not in envm.KNOWN_HOSTS:
        incomplete.append(f"--host {host!r} no reconocido (conocidos: {', '.join(envm.KNOWN_HOSTS)})")
    if adapter.kind == "model" and not any(x.strip() for x in adapter.trained_on):
        incomplete.append("model.trained_on vacío: sin procedencia declarada no se puede descartar fuga")
    if suite.split != "test":
        incomplete.append(f"split {suite.split!r}: un resultado válido sólo se mide sobre test")
    incomplete += weights_incomplete
    if man.get("phash") is None:
        incomplete.append("manifiesto sin control pHash")
    checks = {"invalid_leak": leaks, "invalid_manifest": mprobs,
              "invalid_environment": _git_reasons(git) + env_bad, "incomplete": incomplete}
    res = resm.build_result(
        suite=suite.id, dataset=suite.dataset, split=suite.split,
        model={"name": adapter.name, "weights_sha256": wsha, "license": adapter.license,
               "trained_on": list(adapter.trained_on), "kind": adapter.kind},
        host=host_info, metrics=metrics, git=git, notes="; ".join(notes), checks=checks,
        extra={"checks": {"baseline_eligible": False, "deterministic": not nondeterministic},
               "manifest": {"path": suite.manifest_rel, "sha256": man_sha}, "env": env,
               "mlflow": None})
    res["checks"]["baseline_eligible"] = res["status"] == "valid" and adapter.kind == "model"
    resm.validate_result(res)
    # 7. MLflow (perezoso, sólo con URI explícita; el JSON es la fuente de verdad)
    uri = mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
    ml = None
    if not uri:
        res["notes"] = "; ".join([res["notes"], NO_URI])
    else:
        try:
            ml, run = _mlflow_start(uri, suite, resm.result_path(out_dir, res, day).stem)
            res["mlflow"] = {"run_id": run.info.run_id, "experiment": suite.id}
        except ImportError:
            res["notes"] = "; ".join([res["notes"], NO_MLFLOW])
        except Exception as e:  # noqa: BLE001 - un fallo de MLflow no impide escribir el resultado
            res["notes"] = "; ".join([res["notes"], f"MLflow no disponible ({e}): run no registrado"])
    try:
        path = resm.write_result(out_dir, res, day)
    except BaseException:
        if ml is not None:  # no dejar el run en RUNNING si no se puede escribir el resultado
            with contextlib.suppress(Exception):
                ml.end_run(status="FAILED")
        raise
    if ml is not None:
        try:
            log_mlflow(ml, res, path)
        except Exception as e:  # noqa: BLE001
            print(f"aviso: fallo al registrar en MLflow ({e}); el resultado ya está en {path}",
                  file=sys.stderr)
    return path, res
