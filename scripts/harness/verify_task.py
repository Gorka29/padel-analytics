#!/usr/bin/env python3
"""Comprobaciones mecánicas después de que un rol trabaja en una tarea (no te fíes del informe: verifica).

  verify_task.py dev T-XXX       en la rama de la tarea, sólo con git
  verify_task.py qa T-XXX        después de QA (necesita gh)
  verify_task.py review T-XXX    después del revisor de PR (necesita gh)

dev: rama `task/T-XXX-…`/`fix/T-XXX-…`; árbol limpio; cada commit no-merge empieza por `T-XXX:`; diseño
`docs/designs/T-XXX.md` con `Estado: listo`; la tarea está [x] o [~] en el ROADMAP de HEAD; su diario
`docs/progress/T-XXX.md` existe, se tocó en la rama y menciona T-XXX; el histórico `docs/PROGRESS.md` no se toca
(cada tarea escribe en su fichero para que los PR no choquen); no se borra ningún test; no se añade ningún skip/xfail; no se tocan las guardas
(`.claude/settings.json`, `scripts/harness/hooks/`), que sólo cambia un humano.
qa: el PR está listo (no borrador), tiene `QA-PASS` en su cabeza, los checks requeridos en verde y no quedan
cambios rastreados locales. review: el último PR-REVIEW nombra la cabeza y la etiqueta coincide con él.

Imprime JSON {ok, checks: [{id, ok, detail}]}; `ok` de un check puede ser null (no aplica o no se puede
saber). Si los tests prueban de verdad la tarea NO se comprueba aquí: eso es juicio del rol.
Salida: 0 si ningún check es false; 1 si alguno lo es o hay negativa.
"""

from __future__ import annotations

import argparse
import re

import harnesslib as hl

GUARDED = (".claude/settings.json", "scripts/harness/hooks/")
SKIP_RE = re.compile(r"pytest\.mark\.(skip|skipif|xfail)|pytest\.(skip|xfail)\(|@unittest\.skip")


def verify_dev(info: dict, task: str, cfg: dict) -> list[dict]:
    """info: branch, dirty, commits [{sha, subject, merge}], changed [(status, path)], designText,
    roadmapText, progressText (docs/progress/T-XXX.md en HEAD o None), testsAdded (texto)."""
    checks = []

    def c(cid, ok, detail=""):
        checks.append({"id": cid, "ok": ok, "detail": detail})

    c("branch", hl.task_of_branch(info["branch"] or "", cfg) == task, info["branch"] or "HEAD separado")
    c("clean-tree", not info["dirty"], "hay cambios rastreados sin confirmar" if info["dirty"] else "")
    own = [x for x in info["commits"] if not x["merge"]]
    bad = [x["sha"][:10] for x in own if not x["subject"].startswith(f"{task}:")]
    c("commits", bool(own) and not bad,
      "sin commits" if not own else (f"sin prefijo '{task}:': {', '.join(bad)}" if bad else f"{len(own)} commits"))
    d = info["designText"]
    st = None
    if d is not None:
        m = re.search(r"^Estado:\s*(\w+)", d, re.MULTILINE)
        st = m[1].lower() if m else None
    c("design", st == "listo", f"docs/designs/{task}.md: " + ("no existe" if d is None else f"Estado: {st}"))
    rs = hl.roadmap_status(info["roadmapText"], task)
    c("roadmap", rs in ("x", "~"), f"estado en ROADMAP: {rs!r}")
    prog_rel = f"{hl.PROGRESS_DIR}/{task}.md"
    touched = any(p == prog_rel for _, p in info["changed"])
    text = info["progressText"]
    prog_ok = text is not None and touched and task in text
    c("progress", prog_ok, "" if prog_ok else
      f"{prog_rel}: " + ("no existe" if text is None else "no se tocó en la rama" if not touched
                         else f"no menciona {task}"))
    legacy = [p for _, p in info["changed"] if p == hl.LEGACY_PROGRESS_REL]
    c("legacy-progress-untouched", not legacy,
      f"{hl.LEGACY_PROGRESS_REL} es histórico: la entrada va en {prog_rel}" if legacy else "")
    deleted = [p for s, p in info["changed"] if s.startswith("D") and p.startswith("tests/")]
    c("tests-kept", not deleted, f"tests borrados: {', '.join(deleted)}" if deleted else "")
    skips = SKIP_RE.findall(info["testsAdded"])
    c("no-new-skips", not skips, "se añaden skip/xfail" if skips else "")
    guarded = [p for _, p in info["changed"] if p.startswith(GUARDED)]
    c("guards-untouched", not guarded, f"guardas modificadas (sólo humano): {', '.join(guarded)}" if guarded else "")
    return checks


def collect_dev(run: hl.Runner, cfg: dict, task: str) -> dict:
    base = f"origin/{cfg['repo']['baseBranch']}"
    mb = run.git("merge-base", base, "HEAD").strip()
    commits = []
    for line in run.git("log", "--format=%H%x09%P%x09%s", f"{mb}..HEAD").splitlines():
        sha, parents, subject = line.split("\t", 2)
        commits.append({"sha": sha, "subject": subject, "merge": len(parents.split()) > 1})
    changed = [tuple(ln.split("\t")[:2]) for ln in run.git("diff", "--name-status", "--no-renames",
                                                         f"{mb}..HEAD").splitlines() if ln]
    tdiff = run.git("diff", "--unified=0", f"{mb}..HEAD", "--", "tests/")
    tests_added = "\n".join(ln for ln in tdiff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    return {
        "branch": run.git("branch", "--show-current").strip() or None,
        "dirty": bool(run.git("status", "--porcelain", "--untracked-files=no").strip()),
        "commits": commits,
        "changed": changed,
        "designText": run.show("HEAD", f"{hl.DESIGN_DIR}/{task}.md"),
        "roadmapText": run.show("HEAD", hl.ROADMAP_REL),
        "progressText": run.show("HEAD", f"{hl.PROGRESS_DIR}/{task}.md"),
        "testsAdded": tests_added,
    }


def verify_pr(pr: dict, mode: str, account: str, cfg: dict, dirty: bool) -> list[dict]:
    sha = pr["headSha"]
    checks = []

    def c(cid, ok, detail=""):
        checks.append({"id": cid, "ok": ok, "detail": detail})

    if mode == "qa":
        state, names = hl.checks_state(pr["checks"], cfg["ci"]["requiredChecks"])
        c("pr-ready", pr["draft"] is False, "sigue en borrador" if pr["draft"] else "")
        c("qa-pass-at-head", hl.qa_pass_at(pr["comments"], sha, account), f"cabeza {sha[:12]}")
        c("checks", state == "green", f"{state} {names}" if names else state)
        c("no-local-changes", not dirty, "QA no debe dejar cambios rastreados" if dirty else "")
        c("not-qa-failed", "qa-failed" not in pr["labels"], "conserva la etiqueta qa-failed"
          if "qa-failed" in pr["labels"] else "")
    else:
        verdict = hl.review_verdict_at(pr["comments"], sha, account)
        c("verdict-at-head", verdict is not None, f"veredicto: {verdict}")
        want = {"APPROVED": "pr-approved", "CHANGES-REQUESTED": "pr-changes"}.get(verdict)
        c("label-matches", want in pr["labels"] if want else None, f"esperada {want}")
        c("no-local-changes", not dirty, "el revisor no debe dejar cambios" if dirty else "")
    return checks


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["dev", "qa", "review"])
    ap.add_argument("task")
    a = ap.parse_args()
    if not hl.TASK_RE.match(a.task):
        raise hl.Refusal("task-id", f"{a.task!r} no es T-XXX")
    cfg = hl.load_config()
    run = hl.Runner()
    if a.mode == "dev":
        checks = verify_dev(collect_dev(run, cfg, a.task), a.task, cfg)
    else:
        repo = cfg["repo"]["github"]
        found = [p for p in run.gh_json("pr", "list", "--repo", repo, "--state", "open", "--limit", "100",
                                        "--json", "number,headRefName") or []
                 if hl.task_of_branch(p["headRefName"], cfg) == a.task]
        if len(found) != 1:
            raise hl.Refusal("pr", f"esperaba un PR abierto de {a.task}, hay {len(found)}")
        pr = hl.read_pr(run, repo, found[0]["number"])
        pr["checks"] = hl.required_checks_at(run, repo, pr["headSha"], cfg["ci"]["requiredChecks"])
        dirty = bool(run.git("status", "--porcelain", "--untracked-files=no").strip())
        checks = verify_pr(pr, a.mode, hl.gh_account(run), cfg, dirty)
    ok = not any(c["ok"] is False for c in checks)
    hl.print_json({"ok": ok, "mode": a.mode, "task": a.task, "checks": checks})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
