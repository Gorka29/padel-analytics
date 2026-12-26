"""Medida real del detector de saques (T-300): `prepare | fit | measure | diagnose` (de `padel.bench.serves_real`).

Uso: python scripts/experiments/serves_real.py prepare
La salida son recuentos, cifras agregadas y SHA-256 (PT100 es `research_only`: nada por punto).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from padel.bench import serves_real as sr
from padel.bench.points_real import InputError
from padel.bench.serve_marks import MarksError

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("prepare", "fit", "measure", "diagnose"))
    ap.add_argument("--config", type=Path, default=ROOT / "benchmarks/serves/t300.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        out = getattr(sr, args.command)(args.config, ROOT)
    except (sr.RealError, MarksError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except InputError:  # el mensaje puede llevar valores del informe (`research_only`): no se muestra
        print("error: el informe de T-294 no es válido", file=sys.stderr)
        return 1
    print(json.dumps(out, sort_keys=True, ensure_ascii=False, indent=2))
    print(f"{args.command}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
