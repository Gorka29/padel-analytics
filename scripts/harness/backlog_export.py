#!/usr/bin/env python3
"""Exporta docs/ROADMAP.md a un formato neutro listo para Jira (determinista, sin red).

  backlog_export.py json  > .harness/jira_plan.json   # épicas + issues + enlaces "blocks"
  backlog_export.py csv   > .harness/jira_import.csv  # importador CSV de Jira (alternativa sin MCP)

El sincronizador (sesión con el conector Atlassian MCP) consume el JSON. La correspondencia
T-XXX ↔ clave de Jira se guarda en .harness/jira_map.json para que la sincronización sea idempotente.
"""

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backlog  # noqa: E402

STATUS = {" ": "To Do", "x": "Done", "~": "Blocked"}
LABEL_PREFIX = "padel-"


def plan() -> dict:
    tasks = backlog.parse()
    epics, issues = [], []
    for phase in dict.fromkeys(t["phase"] for t in tasks):
        epics.append({"key_hint": re.sub(r"\W+", "-", phase.split("—")[0].strip()).strip("-"),
                      "summary": phase})
    for t in tasks:
        body = [ln.strip() for ln in t["body"][1:]]
        issues.append({
            "id": t["id"],
            "summary": f"{t['id']} {re.sub(r'`', '', t['title'])}",
            "description": "\n".join(body) or "(sin criterio escrito)",
            "status": STATUS[t["status"]],
            "epic": t["phase"],
            "labels": sorted(LABEL_PREFIX + tag for tag in t["tags"]),
            "blocked_by": t["deps"],
        })
    return {"schema": "padel-jira-plan/v1", "source": "docs/ROADMAP.md", "epics": epics,
            "issues": issues}


def main() -> int:
    fmt = sys.argv[1] if len(sys.argv) > 1 else "json"
    p = plan()
    if fmt == "json":
        json.dump(p, sys.stdout, indent=1, ensure_ascii=False)
    elif fmt == "csv":
        w = csv.writer(sys.stdout)
        w.writerow(["Issue Id", "Summary", "Description", "Issue Type", "Status", "Labels",
                    "Epic Name", "Parent", "Blocked By"])
        epic_ids = {}
        for i, e in enumerate(p["epics"], start=1):
            epic_ids[e["summary"]] = f"E{i}"
            w.writerow([f"E{i}", e["summary"], "", "Epic", "To Do", "", e["summary"], "", ""])
        for it in p["issues"]:
            w.writerow([it["id"], it["summary"], it["description"], "Task", it["status"],
                        " ".join(it["labels"]), "", epic_ids[it["epic"]],
                        " ".join(it["blocked_by"])])
    else:
        print("formato: json | csv", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
