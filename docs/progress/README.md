# Diario del harness

Un fichero por tarea y uno por sprint. Sustituye al histórico `docs/PROGRESS.md` (congelado el 2026-11-30): como
cada tarea escribe en su propio fichero, dos PR en vuelo ya no chocan al entrar en `main`.

| Fichero | Lo escribe | Contenido |
|---|---|---|
| `T-XXX.md` | El desarrollador, en la rama de la tarea | `# T-XXX — <título>` y una sección `## <fecha> — <qué>` por ronda: qué se hizo, métricas reales (con la orden que las produce), problemas y siguiente paso |
| `sprint-N.md` | El PO, al cerrar el sprint | Objetivo, hecho, no hecho y por qué, métricas citadas de los `T-XXX.md` |

Reglas:

- Sólo se añade al final; nunca se reescribe una sección anterior.
- Una tarea bloqueada (`[~]`) explica aquí el bloqueo, además de en el ROADMAP.
- `verify_task.py dev T-XXX` comprueba que `T-XXX.md` existe, se tocó en la rama y menciona la tarea, y que el
  histórico `docs/PROGRESS.md` no se ha tocado.
- Para ver lo último: `ls -t docs/progress | head`.
