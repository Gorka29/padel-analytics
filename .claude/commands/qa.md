---
description: Ejecuta a QA sobre una tarea entregada (pasada completa), una recomprobación tras cambiar la cabeza, o un PR concreto
argument-hint: "T-XXX | recheck T-XXX"
---
Orquestas; el agente `qa-engineer` prueba. Petición: `$ARGUMENTS`.

1. Encuentra el PR de la tarea (`gh pr list --search T-XXX --state open --json number,headRefName`) y pásale a
   `qa-engineer`: PR, tarea, modo (completo o recheck), ruta del diseño en la rama y, en recheck, el último SHA
   con QA-PASS.
2. Verifica: `.venv/bin/python scripts/harness/verify_task.py qa T-XXX` si el veredicto fue PASS; si fue FAIL,
   que el PR tiene `qa-failed` y un comentario `QA-FAIL <cabeza>`. Asegúrate de que QA ha vuelto a una rama y
   no ha dejado cambios.
3. Informe: veredicto, SHA probado, casos y cifras medidas.
