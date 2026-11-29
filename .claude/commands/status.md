---
description: Estado del proyecto (sprint, PR en vuelo, backlog, últimas iteraciones y salud del harness)
---
Sólo lectura. Ejecuta `.venv/bin/python scripts/harness/snapshot.py --json` (o con `--offline` si no hay gh),
`scripts/harness/backlog.py summary`, lee las 3 últimas entradas de `docs/PROGRESS.md`, `git log --oneline -10` y
`.venv/bin/python scripts/harness/doctor.py --offline`.
Resume en español en ≤15 líneas: objetivo y fecha del sprint, estado de cada tarea del sprint (diseño, PR,
QA, revisión), qué espera al usuario (`needs-human`, `[~]`, guardas pendientes) y la siguiente fila que tocaría.
