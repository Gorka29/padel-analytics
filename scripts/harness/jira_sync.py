#!/usr/bin/env python3
"""Sincronización determinista ROADMAP.md → Jira (el agente sólo ejecuta el plan con el conector MCP).

  jira_sync.py plan [--jira-state estado.json] [--in-progress T-XXX ...]
      Imprime en JSON las acciones necesarias: crear épicas/tareas que falten, transiciones de
      estado, cambios de etiquetas y enlaces "Blocks" de las tareas nuevas.
      estado.json = {"SCRUM-12": {"status": "Finalizado", "labels": ["padel-human"]}, ...}
      (lo obtiene el agente con una sola búsqueda JQL `project = SCRUM`).
  jira_sync.py record T-XXX SCRUM-NN      Registra una tarea recién creada en jira_map.json.
  jira_sync.py record-epic "<fase>" SCRUM-NN

Fuente de verdad: docs/ROADMAP.md. Jira es una vista: nunca se lee Jira para cambiar el ROADMAP.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backlog

MAP_PATH = HERE.parents[1] / "docs" / "harness" / "jira_map.json"

TODO, IN_PROGRESS, REVIEW, DONE = "Por hacer", "En curso", "En revisión", "Finalizado"
ACTIVE = {IN_PROGRESS, REVIEW}
BLOCKED_LABEL = "padel-blocked"
LABEL_PREFIX = "padel-"


def desired_labels(task: dict) -> set[str]:
    labels = {LABEL_PREFIX + t for t in task["tags"]}
    if task["status"] == "~":
        labels.add(BLOCKED_LABEL)
    return labels


def desired_status(task: dict, current: str | None, in_progress: set[str]) -> str:
    if task["status"] == "x":
        return DONE
    if task["id"] in in_progress:
        return IN_PROGRESS
    # No retroceder trabajo que un humano o el agente ya movió a En curso / En revisión.
    if current in ACTIVE and task["status"] == " ":
        return current
    return TODO


def plan(tasks: list[dict], jmap: dict, state: dict | None, in_progress: set[str]) -> dict:
    state = state or {}
    epics = jmap.get("epics", {})
    keys = jmap.get("tasks", {})
    actions: list[dict] = []

    for phase in dict.fromkeys(t["phase"] for t in tasks):
        if phase not in epics:
            actions.append({"op": "create_epic", "summary": phase})

    for t in tasks:
        key = keys.get(t["id"])
        if key is None:
            actions.append({
                "op": "create_task",
                "task": t["id"],
                "summary": f"{t['id']} {t['title'].replace('`', '')}",
                "description": "\n".join(ln.strip() for ln in t["body"][1:])
                + ("\n\n" if len(t["body"]) > 1 else "")
                + (f"Depende de: {', '.join(t['deps'])}. " if t["deps"] else "")
                + "Origen: `docs/ROADMAP.md`",
                "epic": epics.get(t["phase"], f"<nueva épica: {t['phase']}>"),
                "labels": sorted(desired_labels(t)),
                "status": desired_status(t, None, in_progress),
            })
            for dep in t["deps"]:
                actions.append({"op": "link_blocks", "inward": keys.get(dep, dep),
                                "outward": f"<{t['id']}>"})
            continue
        cur = state.get(key)
        if cur is None:
            continue  # sin estado de Jira no se puede comparar: el agente debe pasarlo
        want = desired_status(t, cur.get("status"), in_progress)
        if cur.get("status") != want:
            actions.append({"op": "transition", "key": key, "task": t["id"],
                            "from": cur.get("status"), "to": want})
        have = set(cur.get("labels", []))
        managed = {lb for lb in have if lb.startswith(LABEL_PREFIX)}
        want_labels = desired_labels(t)
        if managed != want_labels:
            actions.append({"op": "set_labels", "key": key, "task": t["id"],
                            "labels": sorted((have - managed) | want_labels)})

    orphans = sorted(set(keys) - {t["id"] for t in tasks})
    for tid in orphans:
        actions.append({"op": "orphan", "task": tid, "key": keys[tid],
                        "note": "Ya no está en ROADMAP.md: revisar a mano (no se borra nada)."})
    missing_state = [k for t, k in keys.items() if k not in state] if state else []
    return {"schema": "padel-jira-plan/v2", "actions": actions,
            "needs_state_for": missing_state if state else "todas (pasa --jira-state)"}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--jira-state")
    p.add_argument("--in-progress", nargs="*", default=[])
    r = sub.add_parser("record")
    r.add_argument("task")
    r.add_argument("key")
    e = sub.add_parser("record-epic")
    e.add_argument("phase")
    e.add_argument("key")
    a = ap.parse_args()

    jmap = json.loads(MAP_PATH.read_text())
    if a.cmd == "plan":
        state = json.loads(Path(a.jira_state).read_text()) if a.jira_state else None
        json.dump(plan(backlog.parse(), jmap, state, set(a.in_progress)), sys.stdout,
                  indent=1, ensure_ascii=False)
        print()
        return 0
    section = "tasks" if a.cmd == "record" else "epics"
    name = a.task if a.cmd == "record" else a.phase
    jmap.setdefault(section, {})[name] = a.key
    MAP_PATH.write_text(json.dumps(jmap, indent=1, ensure_ascii=False) + "\n")
    print(f"registrado {name} -> {a.key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
