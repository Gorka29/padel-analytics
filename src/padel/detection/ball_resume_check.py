"""`padel bench b03 check-resume` (T-292 (g)): ¿una pasada de test cortada y reanudada da lo mismo que otra seguida?

Cinco procesos `spawn`, uno detrás de otro: dos pasadas seguidas (`seq1`, `seq2`) y una tercera en tres (`cut1` a
`cut3`), cortada en los fotogramas `CUTS`. Usan el mismo tramo reanudable que `predict` (`ball_predict.resumable_pass`) y
escriben en una carpeta temporal que se borra al terminar: la carpeta del modelo sólo se lee. El proceso padre no importa
`torch` ni toca CUDA. `resume_check.json` lleva el entorno, las huellas y recuentos, nunca candidatos por fotograma.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from padel.bench import b03, b03_result, pt100_ball
from padel.detection import ball_loop, ball_models, st_io

CUTS = (300, 27_000)
CHUNK = ball_loop.CHUNK
MIN_WITH_CANDIDATES = 10_000  # contra una prueba vacía


def _pass_task(task: dict[str, Any]) -> dict[str, Any]:
    """Un proceso: carga los pesos y sigue la pasada de `task["part"]` hasta el final o hasta `stop_after`."""
    from padel.detection import ball_predict as bp

    spec = task["spec"]
    device = bp.pick_device()
    cache = bp.Cache.load(task["data"], task["clip"])
    net = ball_models.build_net(spec)
    if bp.load_weights_into(net, task["weights"]) != task["header"]["weights_sha256"]:
        raise ValueError("los pesos han cambiado durante la prueba")
    net.to(device).eval()
    window = b03.windows_ok(cache.n_frames, cache.cuts) if spec.temporal else np.ones(cache.n_frames, dtype=bool)
    header = bp.part_header_of(task["header"], cache, device)
    deadline = None if task["seconds"] is None else time.monotonic() + task["seconds"]
    res = bp.resumable_pass(spec, net, cache, window, device=device, amp=device.type == "cuda", part_header=header,
                            part=Path(task["part"]), deadline=deadline, stop_after=task["stop_after"],
                            chunk=task["chunk"])
    return {"status": res.status, "loaded": len(res.cands) - res.inferred, "inferred": res.inferred, "header": header}


def _spawn(task: dict[str, Any]) -> dict[str, Any]:
    """`_pass_task` en un proceso nuevo."""
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(_pass_task, task).result()


def _resumed(passes: list[dict[str, Any]], n: int) -> bool:
    """¿Cada pasada hizo lo que tenía que hacer? Las seguidas, enteras; la cortada, cortada en `CUTS` y reanudada sin
    volver a inferir lo que ya traía (un `.part` descartado daría lo mismo que la seguida sin probar nada)."""
    got = [(p["status"], p["loaded"], p["loaded"] + p["inferred"]) for p in passes]
    first, second = CUTS
    return got == [("complete", 0, n), ("complete", 0, n), ("partial", 0, first), ("partial", first, second),
                   ("complete", second, n)]


def cmd_check_resume(a) -> int:
    from padel.detection import ball_predict as bp
    from padel.detection import ball_train as bt

    spec = bt.get_spec(a.model)
    gt = pt100_ball.load_ball(a.gt)
    cache = bp.Cache.load(a.data, a.clip)
    check = json.loads(Path(a.gt_check).read_text(encoding="utf-8"))
    b03_result.require_gt_check(check, video_sha256=cache.index["video_sha256"], gt_sha256=gt.sha256)
    weights = bt.model_dir(a.data, a.fold, spec, a.seed) / bt.WEIGHTS
    n = cache.n_frames
    header = {"clip": a.clip, "n_frames": n, "image_size": list(cache.src_size),
              "video_sha256": cache.index["video_sha256"], "cuts": cache.cuts, "split": "test", "model": spec.name,
              "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    doc: dict[str, Any] = {
        "test": "check-resume/v1", "commit": bt.git_commit(), "model": spec.name, "fold": a.fold, "seed": a.seed,
        "clip": a.clip, "n_frames": n, "cuts": list(CUTS), "weights_sha256": header["weights_sha256"],
        "min_with_candidates": MIN_WITH_CANDIDATES, "passes": [], "ok": False}
    deadline = None if a.max_minutes is None else time.monotonic() + float(a.max_minutes) * 60.0
    tmp = Path(tempfile.mkdtemp(prefix="resume-check-", dir=Path(a.data) / "b03"))
    plan = (("seq1", "seq1", None), ("seq2", "seq2", None), ("cut1", "cut", CUTS[0]),
            ("cut2", "cut", CUTS[1] - CUTS[0]), ("cut3", "cut", None))  # `stop_after` cuenta lo inferido en el proceso
    try:
        for name, part, stop_after in plan:
            res = _spawn({"name": name, "spec": spec, "data": str(a.data), "clip": a.clip, "weights": str(weights),
                          "header": header, "part": str(tmp / f"{part}.jsonl.gz"), "stop_after": stop_after,
                          "chunk": CHUNK,
                          "seconds": None if deadline is None else max(0.0, deadline - time.monotonic())})
            used = res.pop("header")
            if name == "seq1":
                doc.update(code_sha256=used["code_sha256"], cache_sha256=used["cache_sha256"],
                           environment={k: used[k] for k in ("device", "torch", "cuda")})
            doc["passes"].append({"name": name, **res})
            print(f"check-resume {name}: {res['status']} ({res['loaded']} cargados, {res['inferred']} inferidos)",
                  flush=True)
        seq1, seq2, cut = ((tmp / f"{p}.jsonl.gz").read_bytes() for p in ("seq1", "seq2", "cut"))
        doc["compare"] = {"cut": b03_result.compare_candidates(seq1, cut, n),
                          "repeat": b03_result.compare_candidates(seq1, seq2, n)}  # cuánto varían dos seguidas
        doc["with_candidates"] = sum(bool(c) for c in b03_result.parse_candidates(seq1)[1].values())
        doc["resumed"] = _resumed(doc["passes"], n)
        doc["ok"] = bool(doc["compare"]["cut"]["ok"] and doc["resumed"]
                         and doc["with_candidates"] >= MIN_WITH_CANDIDATES)
    except Exception as e:  # noqa: BLE001  (el fallo se mide y se escribe: nada se oculta)
        doc["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    st_io.write_atomic(Path(a.out) / "resume_check.json",
                       (json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    print(f"check-resume {spec.name}: {'OK' if doc['ok'] else 'FALLA'}")
    return 0 if doc["ok"] else 1
