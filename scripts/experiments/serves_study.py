"""Estudio de los fallos del detector de saques en vídeo real (T-302): `study` (de `padel.bench.serves_study`).

Uso: python scripts/experiments/serves_study.py [study] --root <copia con runs/T-300 y runs/T-294>
La salida es sólo el agregado (PT100 es `research_only`: el detalle por caso queda en `runs/T-302/`).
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
from padel.bench.serves_study import study

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", nargs="?", choices=("study",), default="study")
    ap.add_argument("--root", type=Path, default=ROOT, help="copia con los datos (`runs/`)")
    ap.add_argument("--config", type=Path, default=ROOT / "benchmarks/serves/t300.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        out = study(args.config, args.root, ROOT)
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
