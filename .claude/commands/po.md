---
description: Ejecuta al Product Owner - plan, groom o review del sprint, o arreglo de su PR de documentación
argument-hint: "plan | groom [T-XXX …] | review | pr-fix <PR> [--allow gpu,data]"
---
Orquestas; el agente `product-owner` decide. Petición: `$ARGUMENTS`.

1. Lanza `product-owner` con el modo, las tareas y las etiquetas permitidas. Pásale la lista de tareas elegibles
   (`scripts/harness/backlog.py summary`) y el resumen de la última foto (`snapshot.py --json --offline`).
2. Verifica en la rama del PO: el PR de docs existe (`gh pr list --search "docs:"`), `doctor.py --offline` no
   da FAIL en `sprint` ni en `roadmap`, `.venv/bin/pytest tests/test_harness_backlog.py -q` pasa y ningún
   `#human` o `#hold` se ha quitado sin una decisión del usuario (`git diff origin/main -- docs/ROADMAP.md`).
3. Informe: modo, PR, tareas del sprint y decisiones para el usuario.
