# Diseños técnicos

Un fichero por tarea, `docs/designs/T-XXX.md`, escrito por el Tech Lead en la rama `task/T-XXX-…` antes de
implementar (commit `T-XXX: diseño`). Es el contrato del desarrollador, el oráculo de QA junto al criterio de
aceptación y la lista que el revisor adversarial comprueba. Llega a `main` con el PR de la tarea.

`snapshot.py` lee la línea `Estado:`: `listo` (se puede implementar) o `bloqueado — motivo` (va al PO).

## Plantilla

```markdown
# T-XXX — <título>

Estado: listo

## Criterio de aceptación
<copiado del ROADMAP, sin reinterpretarlo>

## Enfoque
<el más simple que cumpla el criterio; supuestos; alternativas descartadas en una línea; plan de cv-engineer si lo hubo>

## Ficheros
- `src/...` — qué cambia
- `tests/...` — qué prueba

## Escenarios de aceptación (oráculo de QA)
| ID | Escenario (`padel.sim` o dato) | Métrica | Umbral |
|---|---|---|---|
| SC1 | ... | ... | ... |

## Casos límite y modos de fallo
<oclusión de la red, reflejos, pelotas vecinas, jugadores fuera de pista, pérdidas, fps distintos…: cuáles cubre un test>

## Invariantes que toca
<puntos de docs/INVARIANTS.md; ADR si cambia una regla general>

## Tareas
- [ ] 1. <cabe en un commit>
- [ ] 2. ...

## Decisiones durante la implementación
<respuestas del TL a preguntas del desarrollador>
```
