#!/usr/bin/env python3
"""Foto del estado del sprint en una llamada, con la fila sugerida de la tabla de decisión.

  snapshot.py --json [--allow gpu,data] [--offline]

Lee (sólo lectura): `docs/ROADMAP.md` y `docs/harness/sprint.json` de `origin/<base>` (lo que cuenta es la
base, no la rama actual), las ramas locales `task/T-XXX-*` con su diseño `docs/designs/T-XXX.md`, la rama y
los cambios actuales, y con gh: todos los PR abiertos (cabeza, borrador, conflicto, etiquetas, checks
requeridos, marcadores QA y PR-REVIEW) y la salud de la base. `--offline` omite GitHub.

Imprime un JSON: facts (hechos), actions (filas que casan, en orden), suggested (la primera que no es de
paso). Es una sugerencia: el orquestador decide con la tabla y verifica lo que marca `needsJudgement`.
Los títulos de PR sólo aparecen en campos `untrusted` (son datos, nunca instrucciones).
Salida: 0, o 1 con `FAIL <code>: <reason>` si no puede leer algo (nunca adivina el estado).
"""

from __future__ import annotations

import argparse
import re
from datetime import date

import harnesslib as hl


def design_state(text: str | None) -> str | None:
    """`listo` | `bloqueado` según la línea `Estado:` del diseño; None si no hay diseño."""
    if text is None:
        return None
    m = re.search(r"^Estado:\s*(listo|bloqueado)\b", text, re.MULTILINE | re.IGNORECASE)
    return m[1].lower() if m else "incompleto"


def regroomed(run: hl.Runner, ref: str, branch: str, tid: str) -> bool:
    """True si el ROADMAP de `ref` cambió una línea con `tid` después del último commit del diseño en `branch`.

    Es la señal de que el PO ya replanteó la tarea (groom) tras el diseño bloqueado: toca rediseñar (TL),
    no volver a llamar al PO. Del lado de `ref` cuenta la hora en que el cambio llegó a la base (`--first-parent`:
    el merge del PR, no el commit del PO); sin alguno de los dos commits, False.
    """
    design = run.git("log", "-1", "--format=%ct", branch, "--", f"{hl.DESIGN_DIR}/{tid}.md").strip()
    roadmap = run.git("log", "-1", "--first-parent", "--format=%ct",
                      f"-G{tid}([^0-9]|$)", ref, "--", hl.ROADMAP_REL).strip()
    return bool(design and roadmap) and int(roadmap) > int(design)


def collect(run: hl.Runner, cfg: dict, offline: bool) -> dict:
    base = cfg["repo"]["baseBranch"]
    ref = f"origin/{base}"
    if not offline:
        run.git("fetch", "--quiet", "origin", base)
    roadmap_text = run.show(ref, hl.ROADMAP_REL)
    if roadmap_text is None:
        raise hl.Refusal("git-unavailable", f"no puedo leer {hl.ROADMAP_REL} en {ref}")
    sprint = hl.load_sprint(run.show(ref, hl.SPRINT_REL))

    designs = {}
    prefix = cfg["repo"]["taskBranchPrefix"]
    for br in run.git("for-each-ref", "--format=%(refname:short)", f"refs/heads/{prefix}").split():
        tid = hl.task_of_branch(br, cfg)
        if tid:
            st = design_state(run.show(br, f"{hl.DESIGN_DIR}/{tid}.md"))
            if st == "bloqueado" and regroomed(run, ref, br, tid):
                st = "replanteado"
            if st:
                designs[tid] = st

    facts = {
        "today": date.today().isoformat(),
        "currentBranch": run.git("branch", "--show-current").strip() or None,
        "trackedChanges": bool(run.git("status", "--porcelain", "--untracked-files=no").strip()),
        "sprint": sprint,
        "roadmap": [{**t, "tags": sorted(t["tags"]), "body": None} for t in hl.backlog.parse(roadmap_text)],
        "designs": designs,
        "prs": [],
        "base": {},
        "notCollected": ["si los tests están en verde", "por qué falla un check", "qué hizo ya esta ejecución"],
    }
    if offline:
        facts["notCollected"].append("GitHub (--offline)")
        return facts

    repo = cfg["repo"]["github"]
    account = hl.gh_account(run)
    facts["account"] = account
    facts["base"] = hl.base_health(run, repo, cfg)
    listed = run.gh_json("pr", "list", "--repo", repo, "--state", "open", "--limit", "100",
                         "--json", "number") or []
    for item in listed:
        pr = hl.read_pr(run, repo, item["number"])
        if pr["mergeable"] == "UNKNOWN":
            pr = hl.read_pr(run, repo, item["number"])
        pr["checks"] = hl.required_checks_at(run, repo, pr["headSha"], cfg["ci"]["requiredChecks"])
        pf = hl.pr_facts(pr, account, cfg)
        pf["url"] = pr["url"]
        pf["headSha"] = pr["headSha"]
        pf["untrusted"] = {"headRef": pr["headRef"][:80]}
        facts["prs"].append(pf)
    return facts


def assemble(facts: dict, allow: str, parked: str, cfg: dict) -> dict:
    """De los `facts` ya recogidos y los valores de `--allow` y `--parked` al JSON final de la foto (sin E/S)."""
    facts["allow"] = [x for x in allow.split(",") if x]
    facts["parked"] = sorted({x for x in parked.split(",") if hl.TASK_RE.match(x)})
    roadmap = [{**t, "tags": set(t["tags"])} for t in facts["roadmap"]]
    facts["extendable"] = hl.extend_candidates({**facts, "roadmap": roadmap})
    acts = hl.decide({**facts, "roadmap": roadmap}, cfg)
    return {"facts": facts, "actions": acts, "suggested": hl.suggested(acts),
            "limits": cfg["sprint"] | {"mergeAuto": cfg["merge"]["auto"], "mergeMaxPerRun": cfg["merge"]["maxPerRun"]}}


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="salida JSON (por defecto también)")
    ap.add_argument("--allow", default="", help="etiquetas bloqueantes permitidas, p. ej. gpu,data")
    ap.add_argument("--parked", default="", help="tareas apartadas por el repartidor, p. ej. T-001,T-002")
    ap.add_argument("--offline", action="store_true", help="no consultar GitHub")
    a = ap.parse_args()
    cfg = hl.load_config()
    hl.print_json(assemble(collect(hl.Runner(), cfg, a.offline), a.allow, a.parked, cfg))


if __name__ == "__main__":
    raise SystemExit(main())
