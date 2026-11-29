#!/usr/bin/env python3
"""Lee docs/ROADMAP.md y responde qué tarea toca.

  backlog.py next [--allow gpu,data]   -> ID de la siguiente tarea elegible (o nada)
  backlog.py show T-003                -> bloque completo de la tarea
  backlog.py summary                   -> recuento por estado y fase
"""
import argparse
import re
import sys
from pathlib import Path

ROADMAP = Path(__file__).resolve().parents[2] / "docs" / "ROADMAP.md"
TASK = re.compile(r"^- \[(?P<st>[ x~])\] (?P<id>T-\d{3}) — (?P<title>.*?)(?: \(deps: (?P<deps>[^)]*)\))?(?P<tags>(?: #\w+)*)\s*$")
BLOCKING_TAGS = {"gpu", "data", "human", "hold"}


def parse(text=None):
    """Tareas de ROADMAP.md (o de `text`, p. ej. el ROADMAP de otra rama leído con git show)."""
    tasks, phase, cur = [], None, None
    for line in (ROADMAP.read_text() if text is None else text).splitlines():
        if line.startswith("## "):
            phase = line[3:].strip()
            continue
        m = TASK.match(line)
        if m:
            deps = [d.strip() for d in (m["deps"] or "").split(",") if d.strip().startswith("T-")]
            tags = set(re.findall(r"#(\w+)", m["tags"] or ""))
            cur = {"id": m["id"], "status": m["st"], "title": m["title"], "deps": deps,
                   "tags": tags, "phase": phase, "body": [line]}
            tasks.append(cur)
        elif cur is not None and line.startswith("  "):
            cur["body"].append(line)
        else:
            cur = None
    return tasks


def eligible(tasks, allow):
    done = {t["id"] for t in tasks if t["status"] == "x"}
    for t in tasks:
        if t["status"] != " ":
            continue
        if (t["tags"] & BLOCKING_TAGS) - allow:
            continue
        if all(d in done for d in t["deps"]):
            yield t


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("next")
    n.add_argument("--allow", default="", help="etiquetas bloqueantes permitidas, p.ej. gpu,data")
    s = sub.add_parser("show")
    s.add_argument("id")
    sub.add_parser("summary")
    a = ap.parse_args()
    tasks = parse()
    if a.cmd == "next":
        t = next(eligible(tasks, set(filter(None, a.allow.split(",")))), None)
        if t is None:
            return 1
        print(t["id"])
    elif a.cmd == "show":
        t = next((t for t in tasks if t["id"] == a.id), None)
        if t is None:
            print(f"{a.id} no existe", file=sys.stderr)
            return 1
        print("\n".join(t["body"]))
    else:
        from collections import Counter
        c = Counter(t["status"] for t in tasks)
        print(f"hechas={c['x']} pendientes={c[' ']} bloqueadas={c['~']} total={len(tasks)}")
        for t in eligible(tasks, set()):
            print(f"  elegible: {t['id']} — {t['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
