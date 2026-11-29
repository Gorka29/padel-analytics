---
description: Revisa la salud del harness (config, venv, agentes, comandos, hooks, guardas pendientes, gh y checks requeridos)
argument-hint: "[--offline]"
---
Ejecuta `.venv/bin/python scripts/harness/doctor.py $ARGUMENTS` (no escribe nada).

1. Muestra la lista agrupada (FAIL primero), en español.
2. Para cada FAIL y WARN, el arreglo concreto en una línea (p. ej. "crea el venv: …", "aplica las guardas
   propuestas: lo ejecuta una persona, `scripts/harness/apply_guard_update.sh`", "el check `test (3.11)` nunca ha
   corrido en main: revisa `ci.requiredChecks`").
3. No arregles nada salvo que el usuario lo pida. Las guardas (`.claude/settings.json`, hooks) sólo las cambia
   una persona.
