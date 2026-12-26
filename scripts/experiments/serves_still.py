"""Medida real de las reglas de quietud (T-303): órdenes de `padel.bench.serves_still`.

Uso, una orden por llamada y en este orden, con commit tras cada una que escriba en el repo:
    python scripts/experiments/serves_still.py detections|calib|prepare|measure-m|measure-f --root <copia con datos>
    python scripts/experiments/serves_still.py profile
Sólo imprime agregados y SHA-256 (PT100 es `research_only`: el detalle por caso queda en `runs/T-303/`).
Códigos: 0 bien; 1 negativa; 2 entrada no válida; 3 pose sin alinear o calibración rechazada.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from padel.bench import points_cli, points_real
from padel.bench import serves_real as sr
from padel.bench import serves_still as ss
from padel.detection.detect import DetectError
from padel.video import VideoError

ROOT = Path(__file__).resolve().parents[2]
COMMANDS = ("detections", "calib", "prepare", "measure-m", "measure-f", "profile")


def _run(args: argparse.Namespace, code_root: Path) -> None:
    where = (args.config, args.root, code_root)
    if args.command == "detections":
        out = ss.detections(*where)
        print(f"desfase de pose por tercio (fotogramas): {', '.join(str(k) for k in out['pose_lags'])}")
        print(f"registros: {out['records']}; jugadores: {out['players']}; fotogramas sin jugadores: "
              f"{out['frames_without_players']}; fotogramas con pelota: {out['frames_with_ball']}")
        print(f"detections.jsonl: sha256 {out['sha256']}")
    elif args.command == "calib":
        report, digest = ss.calib(*where, start=args.start)
        points_cli._print_calib(report)
        print(f"calib.json: sha256 {digest}")
    elif args.command == "prepare":
        print(json.dumps(ss.prepare(*where), sort_keys=True, indent=2))
    elif args.command == "profile":
        path = ss.profile(args.config, code_root)
        print(f"{path.name}: sha256 {ss.sha256_file(path)}")
    else:
        measure = ss.measure_m if args.command == "measure-m" else ss.measure_f
        print(json.dumps(measure(*where), sort_keys=True, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None, code_root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--root", type=Path, default=ROOT, help="copia con los datos (`runs/`, `datasets/`)")
    ap.add_argument("--config", type=Path, default=ROOT / "benchmarks/serves/t303_config.json")
    ap.add_argument("--start", type=Path, help="calib: `calib.json` de `padel calib` (sólo se mide)")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        _run(args, code_root)
    except points_real.PoseMisaligned as e:
        print(f"error: pose sin alinear con el vídeo: {e}", file=sys.stderr)
        return 3
    except points_real.CalibRejected as e:
        report = args.root / ss.load_config(args.config)["work"] / points_real.CALIB_REPORT_NAME
        points_cli._print_calib(json.loads(report.read_text(encoding="utf-8")))
        print(f"error: calibración rechazada: {e}", file=sys.stderr)
        return 3
    except sr.RealError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (points_real.InputError, DetectError, VideoError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)  # `MarksError` nunca lleva el valor de una celda
        return 2
    print(f"{args.command}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
