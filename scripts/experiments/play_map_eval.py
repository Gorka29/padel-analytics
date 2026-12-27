"""Comprobaciones del mapa de juego (T-305, diseño `docs/designs/T-305.md`).

    python scripts/experiments/play_map_eval.py dump --out DIR [--src DIR]   # SC9: informes de los partidos 0–4
    python scripts/experiments/play_map_eval.py compare ANTES DESPUES        # SC9: nada de lo de antes cambia

`dump` usa el paquete `padel` de `--src` (por defecto el `src/` de este repo), así que la referencia se genera con una
copia del código de `origin/main` en la misma máquina.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
DUMP_MATCHES = range(5)


def _paths(src: Path) -> None:
    sys.path[:0] = [str(src), str(TESTS)]


def dump(out: Path, src: Path) -> int:
    _paths(src)
    from rally_scenarios import SIDES_SIM, build_match
    from report_scenarios import smoothed_of

    import padel
    from padel.analytics.report import match_report, report_json
    from padel.analytics.report_md import report_markdown

    print(f"padel desde {Path(padel.__file__).parent}")
    out.mkdir(parents=True, exist_ok=True)
    for m in DUMP_MATCHES:
        mt = build_match(m)
        rep = match_report(smoothed_of(mt), events=mt.events, ball_seen=mt.seen, sides=SIDES_SIM)
        (out / f"m{m}.report.json").write_text(report_json(rep), encoding="utf-8")
        (out / f"m{m}.report.md").write_text(report_markdown(rep), encoding="utf-8")
        print(f"partido {m}: esquema {rep['schema_version']}")
    return 0


def _is_new(path: str) -> bool:
    parts = path.split("/")[1:]
    return (parts[0] == "play" or parts[:3] == ["meta", "params", "play"]
            or (parts[0] == "players" and len(parts) > 2 and parts[2] == "play"))


def _strip(rep: dict) -> str:
    """El informe sin las rutas nuevas, sus entradas de `missing` ni la versión, como texto canónico."""
    rep.pop("schema_version")
    rep.pop("play", None)
    rep["meta"]["params"].pop("play", None)
    for p in rep["players"].values():
        p.pop("play", None)
    rep["missing"] = [e for e in rep["missing"] if not _is_new(e["path"])]
    return json.dumps(rep, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _lost_lines(before: str, after: str) -> list[str]:
    """Líneas de `before` que no aparecen en `after`, en orden (la que lleva la versión no cuenta)."""
    rest = iter(after.split("\n"))
    return [ln for ln in before.split("\n") if not ln.startswith("Esquema ") and ln not in rest]


def compare(before: Path, after: Path) -> int:
    same = 0
    for m in DUMP_MATCHES:
        a = json.loads((before / f"m{m}.report.json").read_text(encoding="utf-8"))
        b = json.loads((after / f"m{m}.report.json").read_text(encoding="utf-8"))
        versions = (a["schema_version"], b["schema_version"])
        json_ok = _strip(a) == _strip(b)
        lost = _lost_lines((before / f"m{m}.report.md").read_text(encoding="utf-8"),
                           (after / f"m{m}.report.md").read_text(encoding="utf-8"))
        same += json_ok and not lost
        print(f"partido {m}: esquema {versions[0]} -> {versions[1]}; JSON {'idéntico' if json_ok else 'DISTINTO'}; "
              f"líneas de Markdown perdidas: {len(lost)}")
    print(f"{same}/{len(DUMP_MATCHES)} idénticos")
    return 0 if same == len(DUMP_MATCHES) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--src", type=Path, default=ROOT / "src")
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "dump":
        return dump(a.out, a.src.resolve())
    return compare(a.before, a.after)


if __name__ == "__main__":
    sys.exit(main())
