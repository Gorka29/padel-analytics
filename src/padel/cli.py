"""CLI `padel`. De momento: `padel bench score` (T-130) y `padel bench cvat-gt` (T-121).

    padel bench score --gt gt.jsonl --pred pred.jsonl --suite ball@v1 --dataset S0-synthetic@v1 \\
        --model mi-modelo --host pc3080 [--events-gt e.json --events-pred e.json] \\
        [--latency lat.json] [--out benchmarks/results]

    padel bench cvat-gt --cvat export.zip --fps 30 --gt gt.jsonl --events events.json

`bench run` (suites versionadas, adaptadores de modelo y captura del entorno) es T-137.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from padel.bench import cvat as cvatm
from padel.bench import result as resm
from padel.bench import score as scorem


def _bench_score(a: argparse.Namespace) -> int:
    latency = None
    if a.latency:
        with open(a.latency, encoding="utf-8") as fh:
            latency = json.load(fh)["repetitions_ms"]
    metrics, info = scorem.score(
        a.gt, a.pred, events_gt=a.events_gt, events_pred=a.events_pred, latency_ms=latency,
        warmup_s=a.warmup_s, components=a.components.split(","), seed=a.seed,
    )
    res = resm.build_result(
        suite=a.suite, dataset=a.dataset, split=a.split,
        model={"name": a.model, "weights_sha256": a.weights_sha256, "license": a.license},
        host={"name": a.host}, metrics=metrics, manifest_verified=False,
        notes=f"alineamiento: {json.dumps(info, ensure_ascii=False)}",
    )
    path = resm.write_result(a.out, res)
    print(path)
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
    s.set_defaults(func=_bench_score)
    c = bsub.add_parser("cvat-gt", help="convierte una exportación de CVAT (video 1.1) en GT")
    c.add_argument("--cvat", required=True, help="ZIP de exportación o annotations.xml")
    c.add_argument("--fps", required=True, type=float, help="fps del clip (el XML no lo guarda)")
    c.add_argument("--gt", required=True, help="salida detections.jsonl")
    c.add_argument("--events", required=True, help="salida JSON de eventos")
    c.set_defaults(func=_bench_cvat_gt)
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
