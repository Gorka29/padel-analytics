#!/usr/bin/env python3
"""Única vía para comentar en un PR (el guard bloquea `gh pr comment` y `gh pr review` en crudo).

  post_pr_comment.py <rol> <número> <fichero-cuerpo>

Roles: qa, pr-review, dev, tl, po, infra, sprint. La primera línea puede ser un marcador:
  QA-PASS <sha40> | QA-FAIL <sha40>                     sólo el rol qa
  PR-REVIEW <sha40> APPROVED|CHANGES-REQUESTED          sólo el rol pr-review
El marcador debe nombrar la cabeza ACTUAL del PR (se relee justo antes de publicar) y ninguna otra línea
puede parecer un marcador. El rol se declara a sí mismo: esto evita que un rol confundido (o con texto
inyectado) publique un marcador por accidente; no es un control de identidad entre roles.

El cuerpo debe ser un fichero regular bajo `.harness/tmp/` o el directorio temporal del sistema, y sólo se
publica en `repo.github`. Salida: 0 publicado; 1 negativa (`FAIL <code>: …`).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import harnesslib as hl


def allowed_body_path(path: Path) -> bool:
    try:
        real = path.resolve(strict=True)
    except OSError:
        return False
    roots = [(hl.ROOT / ".harness" / "tmp").resolve(), Path(tempfile.gettempdir()).resolve()]
    return real.is_file() and not path.is_symlink() and any(real.is_relative_to(r) for r in roots)


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("role")
    ap.add_argument("number", type=int)
    ap.add_argument("body_file")
    a = ap.parse_args()
    cfg = hl.load_config()
    path = Path(a.body_file)
    if not allowed_body_path(path):
        raise hl.Refusal("body-file", "el cuerpo debe ser un fichero regular en .harness/tmp/ o en el tmp del sistema")
    body = path.read_text()
    run = hl.Runner()
    repo = cfg["repo"]["github"]
    head = (run.gh_json("pr", "view", str(a.number), "--repo", repo, "--json", "headRefOid") or {}).get("headRefOid")
    hl.validate_comment(a.role, body, head or "")
    run.run(["gh", "pr", "comment", str(a.number), "--repo", repo, "--body-file", str(path)])
    print(f"post_pr_comment: publicado en #{a.number} como {a.role} (cabeza {head[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
