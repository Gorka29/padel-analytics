#!/usr/bin/env python3
"""El único camino de push del equipo: sube la rama de la tarea y abre (o actualiza) su PR en borrador.

  ship_pr.py T-XXX "T-XXX: título" [--body-file F] [--dry-run]
  ship_pr.py --docs "docs: título" [--body-file F] [--dry-run]     (ramas docs/…, p. ej. del PO)

Se niega (falla cerrado) si: el ID no es T-XXX; la rama no es `task/T-XXX-…` / `fix/T-XXX-…` (o `docs/…`
con --docs); estás en la base, en main/master o con HEAD separado; hay cambios rastreados sin confirmar; no hay
commits por delante de `origin/<base>`; o el gate (`commands.unitTest` y `commands.lint`) no está en verde.
Este último punto es el que evita que un commit con el gate en rojo llegue a GitHub.

Hace push de `HEAD:refs/heads/<rama>` (nunca forzado) y abre un PR en borrador contra la base, o sólo
sube si ya hay uno abierto. La última línea de la salida es la URL del PR. Salida: 0 bien; 1 negativa.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

import harnesslib as hl


def check_branch(branch: str | None, task: str | None, cfg: dict) -> None:
    base = cfg["repo"]["baseBranch"]
    if not branch:
        raise hl.Refusal("detached", "HEAD separado: cámbiate a la rama de la tarea")
    if branch in (base, "main", "master"):
        raise hl.Refusal("base-branch", f"nunca se entrega desde {branch}")
    if task is None:
        if not branch.startswith(cfg["repo"]["docsBranchPrefix"]):
            raise hl.Refusal("branch", f"un PR de documentación sale de una rama {cfg['repo']['docsBranchPrefix']}…")
        return
    if not hl.TASK_RE.match(task):
        raise hl.Refusal("task-id", f"{task!r} no es un ID T-XXX")
    if hl.task_of_branch(branch, cfg) != task:
        raise hl.Refusal("branch", f"la rama {branch} no es {cfg['repo']['taskBranchPrefix']}{task}-… ni fix/{task}-…")


def run_gate(cfg: dict, root: Path) -> None:
    # T-304: con `PADEL_SHARD` heredado el gate correría sólo un trozo; la entrega exige la suite entera
    env = {k: v for k, v in os.environ.items() if k != "PADEL_SHARD"}
    for key in ("unitTest", "lint"):
        cmd = cfg["commands"][key]
        r = subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True, check=False)
        if r.returncode not in (0, 5 if key == "unitTest" else 0):
            tail = (r.stdout + r.stderr).strip().splitlines()[-15:]
            raise hl.Refusal("gate", f"{' '.join(cmd)} en rojo:\n" + "\n".join(tail))


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", nargs="?", help="T-XXX (omitir con --docs)")
    ap.add_argument("title")
    ap.add_argument("--docs", action="store_true", help="PR de documentación desde una rama docs/…")
    ap.add_argument("--body-file")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.docs == bool(a.task):
        raise hl.Refusal("usage", "indica T-XXX o --docs, no ambos")
    cfg = hl.load_config()
    run = hl.Runner()
    repo, base = cfg["repo"]["github"], cfg["repo"]["baseBranch"]

    branch = run.git("branch", "--show-current").strip() or None
    check_branch(branch, a.task, cfg)
    if a.task and not a.title.startswith(f"{a.task}:"):
        raise hl.Refusal("title", f"el título empieza por '{a.task}: '")
    if run.git("status", "--porcelain", "--untracked-files=no").strip():
        raise hl.Refusal("dirty", "hay cambios rastreados sin confirmar")
    run.git("fetch", "--quiet", "origin", base)
    ahead = int(run.git("rev-list", "--count", f"origin/{base}..HEAD").strip() or 0)
    if ahead == 0:
        raise hl.Refusal("no-commits", f"no hay commits por delante de origin/{base}")
    if a.body_file and not Path(a.body_file).is_file():
        raise hl.Refusal("body-file", "el fichero del cuerpo no existe")

    run_gate(cfg, run.root)
    if a.dry_run:
        print(f"ship_pr: dry-run correcto ({ahead} commits, gate en verde); no se sube nada")
        return 0

    run.git("push", "origin", f"HEAD:refs/heads/{branch}")
    existing = run.gh_json("pr", "list", "--repo", repo, "--head", branch, "--state", "open",
                           "--json", "number,url") or []
    if existing:
        print(f"ship_pr: rama actualizada; PR #{existing[0]['number']} ya abierto")
        print(existing[0]["url"])
        return 0
    body = ["--body-file", a.body_file] if a.body_file else ["--body", (f"Tarea {a.task or 'docs'}. "
            "Ver docs/designs/ y docs/progress/.")]
    out = run.run(["gh", "pr", "create", "--repo", repo, "--draft", "--base", base, "--head", branch,
                   "--title", a.title, *body])
    url = next((ln for ln in out.splitlines() if re.match(r"https://github\.com/.+/pull/\d+", ln)), "")
    if not url:
        raise hl.Refusal("pr-create", "gh no devolvió la URL del PR")
    print(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
