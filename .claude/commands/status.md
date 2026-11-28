---
description: Estado del proyecto (backlog, últimas iteraciones y salud del gate)
---
Ejecuta `scripts/harness/backlog.py summary`, lee las 3 últimas entradas de
`docs/PROGRESS.md`, `git log --oneline -10` y `.venv/bin/pytest -m "not gpu and not e2e" -q`.
Resume en español en ≤15 líneas: qué se ha hecho, qué está bloqueado y por qué, y qué
viene después.
