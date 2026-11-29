#!/usr/bin/env python3
"""El único camino de merge: comprueba todos los gates en el SHA de cabeza y, si pasan, mergea ese SHA.

  merge_pr.py <número> [--dry-run]

Gates (todos fallan cerrados; cada fallo se imprime como `FAIL <gate>: …` para que el sprint enrute):
state, base, draft, same-repo, mergeable, head-sha, verify (checks requeridos en verde en ese SHA),
pr-review (el último PR-REVIEW del PR, de esta cuenta, aprueba ese SHA), qa (QA-PASS de esta cuenta en ese
SHA, o PR exento por qaExemptPaths), labels (ninguna etiqueta bloqueante), task (la tarea está [x] o [~] en
el ROADMAP de la cabeza; un PR de docs debe dejar el ROADMAP legible) y main-healthy (último CI de la base
en verde). Detalle en docs/harness/METHODOLOGY.md.

El merge usa `--match-head-commit <sha>` (el SHA que leyeron los gates), nunca `--admin` ni auto-merge, y se
confirma releyendo el PR. Con `merge.auto` false se niega a mergear aunque todo pase (el dry-run informa).
Salida: 0 mergeado (o dry-run sin fallos); 1 si algún gate falla o el merge no se confirma.
"""

from __future__ import annotations

import argparse
import time

import harnesslib as hl


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("number", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = hl.load_config()
    run = hl.Runner()
    repo = cfg["repo"]["github"]
    account = hl.gh_account(run)

    pr = hl.read_pr(run, repo, a.number)
    for _ in range(4):
        if pr["mergeable"] != "UNKNOWN":
            break
        time.sleep(5)
        pr = hl.read_pr(run, repo, a.number)
    sha = pr["headSha"] or ""
    if hl.SHA_RE.match(sha):
        pr["checks"] = hl.required_checks_at(run, repo, sha, cfg["ci"]["requiredChecks"])
        run.git("fetch", "--quiet", "origin", f"refs/pull/{a.number}/head")
        pr["roadmapAtHead"] = run.show(sha, hl.ROADMAP_REL)
    base = hl.base_health(run, repo, cfg)

    gates = hl.evaluate_merge_gates(pr, base, account, cfg)
    failed = [g for g in gates if not g["ok"]]
    for g in gates:
        print(f"merge_pr: {'PASS' if g['ok'] else 'FAIL'} {g['gate']}" + (f": {g['detail']}" if g["detail"] else ""))
    if failed:
        print(f"merge_pr: {len(failed)} gate(s) en rojo; no se mergea el PR #{a.number}")
        return 1
    if a.dry_run:
        print(f"merge_pr: dry-run: todos los gates pasan en {sha}")
        return 0
    if not cfg["merge"]["auto"]:
        print("merge_pr: FAIL merge-auto: merge.auto es false; lo mergea un humano")
        return 1

    run.run(["gh", "pr", "merge", str(a.number), "--repo", repo, f"--{cfg['repo']['mergeMethod']}",
             "--match-head-commit", sha])
    after = run.gh_json("pr", "view", str(a.number), "--repo", repo, "--json", "state,headRefOid") or {}
    if after.get("state") != "MERGED" or after.get("headRefOid") != sha:
        raise hl.Refusal("merge-unconfirmed", f"el PR #{a.number} no consta como MERGED en {sha}")
    print(f"merge_pr: MERGED {sha}")
    print(pr["url"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
