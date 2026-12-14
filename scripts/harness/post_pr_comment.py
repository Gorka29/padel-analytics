#!/usr/bin/env python3
"""Única vía para comentar en un PR (el guard bloquea `gh pr comment` y `gh pr review` en crudo).

  post_pr_comment.py <rol> <número> <fichero-cuerpo>

Roles: qa, pr-review, dev, tl, po, infra, sprint. La primera línea puede ser un marcador:
  QA-PASS <sha40> | QA-FAIL <sha40>                     sólo el rol qa
  PR-REVIEW <sha40> APPROVED|CHANGES-REQUESTED          sólo el rol pr-review
El marcador debe nombrar la cabeza ACTUAL del PR (se relee justo antes de publicar) y ninguna otra línea
puede parecer un marcador. El rol se declara a sí mismo: esto evita que un rol confundido (o con texto
inyectado) publique un marcador por accidente; no es un control de identidad entre roles.

A un `PR-REVIEW` el script le añade al final la línea `pr-meta-sha256: <huella>` del título y cuerpo del PR en
ese momento (la foto relanza la revisión si cambian con la misma cabeza); el cuerpo se publica por stdin y
`validate_comment` rechaza esa línea escrita a mano. A todo comentario le añade `harness-role: <rol>` (penúltima
línea en un `PR-REVIEW`) y rechaza `HUMAN-DECISION`: esa decisión sólo la publica una persona (T-260).

El cuerpo debe ser un fichero regular bajo `.harness/tmp/` o el directorio temporal del sistema, y sólo se
publica en `repo.github`. Salida: 0 publicado; 1 negativa (`FAIL <code>: …`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import harnesslib as hl


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("role")
    ap.add_argument("number", type=int)
    ap.add_argument("body_file")
    a = ap.parse_args()
    cfg = hl.load_config()
    path = Path(a.body_file)
    if not hl.allowed_body_path(path):
        raise hl.Refusal("body-file", "el cuerpo debe ser un fichero regular en .harness/tmp/ o en el tmp del sistema")
    body = path.read_text()
    run = hl.Runner()
    repo = cfg["repo"]["github"]
    pr = run.gh_json("pr", "view", str(a.number), "--repo", repo, "--json", "headRefOid,title,body") or {}
    head = pr.get("headRefOid")
    hl.validate_comment(a.role, body, head or "")
    # Huella del título y cuerpo que el revisor vio (T-252) y línea `harness-role` (T-260): las añade el
    # script, nunca el autor del cuerpo.
    digest = (hl.meta_digest(pr.get("title"), pr.get("body"))
              if a.role == "pr-review" and hl.parse_marker(body) is not None else None)
    body = hl.compose_comment(a.role, body, digest)
    run.run(["gh", "pr", "comment", str(a.number), "--repo", repo, "--body-file", "-"], input=body)
    print(f"post_pr_comment: publicado en #{a.number} como {a.role} (cabeza {head[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
