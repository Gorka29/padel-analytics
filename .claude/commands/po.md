---
description: Ejecuta al Product Owner - plan, groom, review o ampliación (extend) del sprint, o arreglo de su PR de documentación
argument-hint: "plan | groom [T-XXX …] | review | extend T-XXX,… | pr-fix <PR> [--allow gpu,data]"
---
Orquestas; el agente `product-owner` decide. Petición: `$ARGUMENTS`.

1. Lanza `product-owner` con el modo, las tareas y las etiquetas permitidas. Pásale la lista de tareas elegibles
   (`scripts/harness/backlog.py summary`) y el resumen de la última foto (`snapshot.py --json --offline`).
2. Verifica en la rama del PO: el PR de docs existe (`gh pr list --search "docs:"`), `doctor.py --offline` no
   da FAIL en `sprint` ni en `roadmap`, `.venv/bin/pytest tests/test_harness_backlog.py -q` pasa y ningún
   `#human` o `#hold` se ha quitado sin una decisión del usuario (`git diff origin/main -- docs/ROADMAP.md`).
3. En `pr-fix`, si sólo cambian el título o la descripción del PR: `.venv/bin/python scripts/harness/pr_meta.py
   <PR> --title "docs: …" --body-file .harness/tmp/<fichero>.md` (nunca `gh pr edit`), sin commit, y después
   `pr_labels.py <PR> --remove pr-changes pr-approved`.
4. Informe: modo, PR, tareas del sprint y decisiones para el usuario.
