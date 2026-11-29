---
description: Ejecuta a infra - diagnostica checks de CI en rojo y arregla la configuración de CI, Docker o herramientas
argument-hint: "diagnose <PR> [<PR> …] | fix <PR|T-XXX>"
---
Orquestas; el agente `infra-engineer` diagnostica y arregla. Petición: `$ARGUMENTS`.

1. Lanza `infra-engineer` con el modo y los PR o la tarea.
2. diagnose: devuelve por PR la clasificación (código / config) con la línea del log. Código → `/dev T-XXX`
   (ronda CI). fix: comprueba el gate en local y entrega con `ship_pr.py` en la rama correspondiente.
3. Si propone cambiar `ci.requiredChecks` o relajar un check, no lo apliques: es una decisión del usuario.
