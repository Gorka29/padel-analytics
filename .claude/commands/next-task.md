---
description: Implementa la siguiente tarea elegible del backlog (una sola) con tests y commit
argument-hint: "[T-XXX opcional] [--allow gpu,data]"
---
Eres una iteración del harness de desarrollo autónomo. Sigue `CLAUDE.md` al pie de la letra.

1. Decide la tarea:
   - Si `$ARGUMENTS` contiene un ID `T-XXX`, usa esa.
   - Si no, ejecuta `scripts/harness/backlog.py next` (añade `--allow ...` si viene en
     `$ARGUMENTS`). Si no devuelve nada, responde exactamente `NO_TASKS` y termina.
   - Lee la tarea con `scripts/harness/backlog.py show T-XXX`.
   - Si el conector Atlassian está disponible, ejecuta `/sync-jira --in-progress T-XXX` para
     mover la tarea a "En curso" en Jira (si no lo está, sigue sin Jira).
2. Lee el código implicado, `docs/architecture/ARCHITECTURE.md` y las últimas entradas de `docs/PROGRESS.md`.
3. Para tareas de algoritmo, pide antes al subagente `cv-engineer` un plan breve si el
   enfoque no es obvio. Implementa con tests contra `padel.sim` (ground truth).
4. Ejecuta `.venv/bin/pytest -m "not gpu and not e2e" -q` y `.venv/bin/ruff check src tests`
   hasta que estén en verde. Comprueba explícitamente el criterio de aceptación de la tarea
   y anota los números reales obtenidos.
5. Pide al subagente `reviewer` que revise `git diff`. Aplica lo que sea un fallo real.
6. Actualiza el backlog: `[x]` si se cumple el criterio; `[~]` + motivo si estás bloqueado.
   Añade tareas nuevas que hayas descubierto (ID siguiente libre, con deps y criterio).
7. Añade una entrada al final de `docs/PROGRESS.md`:
   `## <fecha> — T-XXX <título>` + qué se hizo, métricas reales, problemas, siguiente paso.
8. Ejecuta `/sync-jira` (estado final y tareas nuevas en Jira; si no hay conector, se salta).
9. `git add -A && git commit -m "T-XXX: <resumen>"` (incluye `docs/harness/jira_map.json` si cambió).
10. Termina con una línea `RESULT: T-XXX done|blocked — <resumen de una frase>`.
