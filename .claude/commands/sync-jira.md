---
description: Sincroniza docs/ROADMAP.md con el tablero Jira (proyecto SCRUM) usando el plan determinista
argument-hint: "[--in-progress T-XXX ...]"
---
Sincroniza Jira con el backlog. ROADMAP.md es la fuente de verdad; Jira es sólo la vista.
Si las herramientas `mcp__Atlassian_MCP__*` no están disponibles, responde
`JIRA_SKIPPED: conector Atlassian no disponible` y termina sin error.

1. Lee `docs/harness/jira_map.json` (site, proyecto, cloudId = el `site`).
2. Obtén el estado actual con UNA búsqueda JQL `project = SCRUM` (campos `status`, `labels`,
   paginando hasta el final) y guárdalo como `{"SCRUM-NN": {"status": "...", "labels": [...]}}` en
   `.harness/jira_state.json`.
3. Ejecuta `scripts/harness/jira_sync.py plan --jira-state .harness/jira_state.json $ARGUMENTS`.
4. Aplica EXACTAMENTE las acciones del plan, sin añadir otras:
   - `create_epic` → createJiraIssue (Epic) y `jira_sync.py record-epic "<fase>" SCRUM-NN`.
   - `create_task` → createJiraIssue (Task, parent = épica, labels, descripción) y
     `jira_sync.py record T-XXX SCRUM-NN`. Si la tarea es de la Fase 0 y elegible, al sprint activo.
   - `link_blocks` → createJiraIssueLink (linkType "Blocks", inward bloquea a outward); sustituye
     `<T-XXX>` por la clave recién creada.
   - `transition` → transitionJiraIssue con `transitionName` = estado destino.
   - `set_labels` → editJiraIssue con la lista completa de etiquetas.
   - `orphan` → NO borres nada: sólo infórmalo.
5. Vuelve a ejecutar el paso 2 y 3: el plan debe quedar sin acciones (salvo `orphan`).
6. Si `jira_map.json` cambió, inclúyelo en el commit de la tarea en curso.
Termina con `JIRA_SYNC: <n> acciones aplicadas, <m> huérfanas`.
