---
description: Ejecuta al revisor de PR (último gate antes del merge) con los especialistas que correspondan
argument-hint: "<número de PR>"
---
Orquestas; el agente `pr-reviewer` decide. PR: `$ARGUMENTS`.

1. Ficheros del PR (`gh pr view <PR> --json files,headRefOid,headRefName`). Lanza en paralelo y en primer plano
   (`run_in_background: false`), de sólo lectura,
   cada especialista de `.claude/harness.json` (`specialists`) cuyas `paths` casen, con el diff y su nota `when`.
2. Lanza `pr-reviewer` con el PR, la cabeza y los hallazgos de los especialistas (marcados con su origen).
3. Verifica: `.venv/bin/python scripts/harness/verify_task.py review T-XXX` (PR de tarea) o, en PR de docs, que el
   último comentario empieza por `PR-REVIEW <cabeza>` y la etiqueta coincide.
4. Informe: PR, SHA, veredicto y hallazgos principales.
