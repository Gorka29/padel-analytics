"""CLI `padel`. De momento: `padel bench score` (T-130).

    padel bench score --gt gt.jsonl --pred pred.jsonl --suite ball@v1 --dataset S0-synthetic@v1 \\
        --model mi-modelo --host pc3080 [--events-gt e.json --events-pred e.json] \\
        [--latency lat.json] [--out benchmarks/results]

`bench run` (suites versionadas, adaptadores de modelo y captura del entorno) es T-137.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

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
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
