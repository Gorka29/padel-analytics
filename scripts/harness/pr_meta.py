"""Cambia el título y/o el cuerpo de un PR abierto de este repo (y sólo eso).

  pr_meta.py <número> [--title TÍTULO] [--body-file FICHERO]

El cuerpo debe ser un fichero regular bajo `.harness/tmp/` o el temporal del sistema. Un PR de tarea o de
arreglo (`task/T-XXX-…`, `fix/T-XXX-…`) conserva el prefijo `T-XXX:` en el título (como `ship_pr.py`).
No toca etiquetas, borrador ni base: quitar `pr-changes` sigue siendo de `pr_labels.py`. Tras editar, la foto
(`snapshot.py`) vuelve a pedir la revisión si el último veredicto es de la misma cabeza (T-252).
Salida: 0 hecho; 1 negativa (`FAIL <code>: …`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import harnesslib as hl

MAX_TITLE = 256
MAX_BODY = 65_536


@hl.main_guard
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("number", type=int)
    ap.add_argument("--title")
    ap.add_argument("--body-file")
    a = ap.parse_args()
    if a.title is None and a.body_file is None:
        raise hl.Refusal("usage", "nada que hacer: falta --title o --body-file")
    title = None
    if a.title is not None:
        title = a.title.strip()
        if not title or len(title.splitlines()) != 1 or len(title) > MAX_TITLE:
            raise hl.Refusal("title", f"el título debe ser una sola línea no vacía de ≤ {MAX_TITLE} caracteres")
    if a.body_file is not None:
        path = Path(a.body_file)
        if not hl.allowed_body_path(path):
            raise hl.Refusal("body-file", "el cuerpo debe ser un fichero regular en .harness/tmp/ o en el tmp "
                             "del sistema")
        text = path.read_text()
        if not text.strip() or len(text) > MAX_BODY:
            raise hl.Refusal("body-file", f"el cuerpo debe tener contenido y ≤ {MAX_BODY} caracteres")
    cfg = hl.load_config()
    run, repo = hl.Runner(), cfg["repo"]["github"]
    info = run.gh_json("pr", "view", str(a.number), "--repo", repo, "--json",
                       "number,state,headRefName,isCrossRepository") or {}
    if info.get("state") != "OPEN":
        raise hl.Refusal("pr-state", f"el PR #{a.number} no está abierto")
    if info.get("isCrossRepository") is not False:
        raise hl.Refusal("same-repo", f"el PR #{a.number} no es de una rama de este repo")
    task = hl.task_of_branch(info.get("headRefName") or "", cfg)
    if title is not None and task and not title.startswith(f"{task}:"):
        raise hl.Refusal("title", f"el título de un PR de {task} empieza por '{task}:'")
    args = ["gh", "pr", "edit", str(a.number), "--repo", repo]
    if title is not None:
        args += ["--title", title]
    if a.body_file is not None:
        args += ["--body-file", a.body_file]
    run.run(args)
    what = "/".join(w for w, v in (("título", title), ("cuerpo", a.body_file)) if v is not None)
    print(f"pr_meta: #{a.number} {what} actualizado")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
