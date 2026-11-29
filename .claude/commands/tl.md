---
description: Ejecuta al Tech Lead - diseños técnicos de tareas del sprint o respuesta a una pregunta de un desarrollador
argument-hint: "design T-XXX [T-YYY …] | question T-XXX <pregunta>"
---
Orquestas; el agente `tech-lead` diseña. Petición: `$ARGUMENTS`.

- **design**: para cada tarea, en orden: si es de algoritmo (visión, tracking, geometría, eventos de pelota) y
  el enfoque no es obvio, pide antes un plan breve al especialista `cv-engineer` y pásaselo al TL. Lanza
  `tech-lead` en modo `design T-XXX` (con el plan si lo hay). Verifica: existe la rama `task/T-XXX-*`, tiene un
  commit `T-XXX: diseño` y `docs/designs/T-XXX.md` empieza por `Estado: listo` o `Estado: bloqueado — …`.
- **question**: lanza `tech-lead` en modo `question` con la pregunta literal y devuelve la respuesta.

Informe: por tarea, estado del diseño y rama; los bloqueos con su motivo.
