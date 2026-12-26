"""T-301 (b, c): `fit | measure | cut` de los puntos desde saques sobre el vídeo real (diseño D5–D7).

Imprime sólo recuentos, cifras agregadas y SHA-256. Una negativa sale con código 2 y sin escribir nada.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from padel.bench import serve_points_real as spr
from padel.bench.points_real import InputError
from padel.bench.serve_marks import MarksError

ROOT = Path(__file__).resolve().parents[2]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("order", choices=("fit", "measure", "cut"))
    p.add_argument("--config", default=ROOT / "benchmarks/serves/t301.json")
    p.add_argument("--root", default=ROOT)
    a = p.parse_args(argv)
    try:
        out = {"fit": spr.fit, "measure": spr.measure, "cut": spr.cut}[a.order](a.config, a.root)
    except (spr.RealError, InputError, MarksError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
