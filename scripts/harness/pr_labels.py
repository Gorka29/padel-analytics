#!/usr/bin/env python3
"""Pone o quita las etiquetas canónicas del flujo en un PR (y sólo esas).

  pr_labels.py <número> [--add etiqueta ...] [--remove etiqueta ...] [--ready]

Etiquetas: dev-done, qa-failed, pr-changes, pr-approved, needs-human, infra (ver harnesslib.LABELS).
`--ready` saca el PR de borrador (lo hacen QA al aprobar o el orquestador en la fila 13b).
Crea la etiqueta en el repo si no existe. Salida: 0 bien; 1 negativa.
"""

from __future__ import annotations

import argparse

import harnesslib as hl


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("number", type=int)
    ap.add_argument("--add", nargs="*", default=[])
    ap.add_argument("--remove", nargs="*", default=[])
    ap.add_argument("--ready", action="store_true")
    a = ap.parse_args()
    unknown = sorted(set(a.add + a.remove) - set(hl.LABELS))
    if unknown:
        raise hl.Refusal("label", f"etiquetas fuera del flujo: {', '.join(unknown)}")
    if not (a.add or a.remove or a.ready):
        raise hl.Refusal("usage", "nada que hacer")
    cfg = hl.load_config()
    run, repo = hl.Runner(), cfg["repo"]["github"]
    existing = {lb["name"] for lb in run.gh_json("label", "list", "--repo", repo, "--limit", "200",
                                                 "--json", "name") or []}
    for name in a.add:
        if name not in existing:
            run.run(["gh", "label", "create", name, "--repo", repo, "--description", hl.LABELS[name]])
    args = ["gh", "pr", "edit", str(a.number), "--repo", repo]
    for name in a.add:
        args += ["--add-label", name]
    for name in a.remove:
        args += ["--remove-label", name]
    if a.add or a.remove:
        run.run(args)
    if a.ready:
        run.run(["gh", "pr", "ready", str(a.number), "--repo", repo])
    print(f"pr_labels: #{a.number} +{a.add} -{a.remove}" + (" ready" if a.ready else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
