# Diseño del harness

El harness es el sistema que permite a Claude Code investigar, implementar, evaluar y corregir este proyecto de
forma autónoma, **con suscripción Max y sin perder el control humano**.

## Principio rector: deterministas primero

**Un agente decide; un script ejecuta.** Si una tarea tiene una respuesta correcta que un programa puede
calcular, la hace un script y el agente sólo interpreta su salida.

| Tarea | La hace | Ejemplo existente |
|---|---|---|
| Clonar candidatos, extraer SHA, licencias, tests y pesos | Script | `scripts/research/fetch_repos.sh`, `audit_repos.py` |
| Detectar código copiado entre repos | Script (hash git) | Comparación de blobs (ver `REPOSITORY_AUDIT.md`) |
| Elegir el siguiente paso del sprint | Script (sugiere) + orquestador (decide) | `scripts/harness/snapshot.py --json` |
| Verificar lo que dice un rol | Script | `scripts/harness/verify_task.py` |
| Entregar y mergear | Script con gates que fallan cerrados | `ship_pr.py`, `merge_pr.py` |
| Ejecutar benchmarks y calcular métricas | Script | `padel bench` (T-130) |
| Encolar y vigilar trabajos de GPU | Script | `gpuq` (T-161) |
| Comprobar licencias de dependencias nuevas | Script (`pip-licenses`) + tabla de reglas | T-151 |
| Leer código ajeno y juzgar calidad o reutilización | Agente | `researcher` |
| Diseñar un algoritmo o elegir el siguiente experimento | Agente | `cv-engineer`, `benchmark-analyst` |
| Revisar un diff | Agentes independientes | `adversarial-reviewer` (antes del PR), `pr-reviewer` (último gate) |
| Decidir si una tarea está hecha | Agente independiente del autor | `qa-engineer` |

## Capas

```
┌ Humano ─────────────────────────────────────────────────────────────────────┐
│ Decide: tareas #human, autorizaciones (instalaciones, GPU cloud, red, push) │
└───────────────┬─────────────────────────────────────────────────────────────┘
                │ docs/ROADMAP.md (backlog)   docs/progress/ (diario)    
┌ Orquestación ─▼─────────────────────────────────────────────────────────────┐
│ dev_loop.sh (headless) · /sprint (tabla de decisión) · sesión interactiva   │
│ 1 iteración = 1 paso de un rol · 1 tarea = 1 PR · merge por gates           │
├ Skills / comandos ──────────────────────────────────────────────────────────┤
│ /sprint /po /tl /dev /qa /pr-review /infra /doctor /status /run-match …     │
├ Subagentes ─────────────────────────────────────────────────────────────────┤
│ product-owner · tech-lead · developer · adversarial-reviewer · qa-engineer ·│
│ pr-reviewer · infra-engineer + especialistas (ver docs/harness/AGENTS.md)   │
├ Herramientas deterministas ─────────────────────────────────────────────────┤
│ snapshot · verify_task · ship_pr · merge_pr · backlog · padel bench · pytest│
├ Guardas ────────────────────────────────────────────────────────────────────┤
│ settings.json (allow/ask/deny) · hooks PreToolUse/Stop · CI · gate de bench │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Quality gates

| Gate | Cuándo | Qué bloquea | Estado |
|---|---|---|---|
| `stop_gate.sh` (hook Stop) | Al terminar cada turno con cambios | pytest o ruff en rojo | ✅ Existe y está probado |
| `guard_bash.py` (hook PreToolUse) | Cada orden Bash | `--no-verify`, push, borrar o deseleccionar tests, tocar la API key, leer secretos | ✅ Existe. **Bloqueó un push real** en T-001 |
| Revisión adversarial + especialistas | Antes de entregar el PR | Fallos que el autor no ve; invariantes | ✅ `adversarial-reviewer` (sustituye a `reviewer`, que en T-001 encontró 2 fallos reales) |
| Gate de entrega `ship_pr.py` | Antes de cada push | pytest o ruff en rojo, rama o árbol incorrectos | ✅ T-193 |
| QA en el SHA de cabeza | Antes de revisión y merge | Criterio de aceptación no cumplido | ✅ `QA-PASS <sha>` (T-195) |
| Gates de `merge_pr.py` | Antes de cada merge | 12 gates: CI, QA, revisión, etiquetas, ROADMAP, base sana… | ✅ T-193 |
| Guard de git reforzado | Cada orden Bash | `git -C x push`, `-c`, `bash -c`, `gh pr merge` en crudo… | ⏳ preparado; lo aplica una persona (T-197) |
| CI (GitHub Actions) | Push / PR | Igual que el gate local | ✅ Definido |
| Gate de benchmark | PR que toque `detection/`, `tracking/` o modelos | Regresión mayor que el umbral de la suite | ⏳ T-133 |
| Gate de licencias | Al cambiar dependencias o pesos | Licencias AGPL, NC, sin licencia o PML en el camino de producción | ⏳ T-151 |
| Gate de código externo | Cada orden Bash | Ejecutar código de los clones de investigación o cargar pickles de terceros fuera del sandbox | ⏳ T-152 (`#human`: los hooks están protegidos contra el propio agente) |

> Los hooks y `.claude/settings.json` están en la lista `deny` de edición para el agente. **Es intencionado**:
> el agente no puede desactivar sus propias guardas. Los cambios en guardas los aplica un humano (tareas `#human`).

## Seguimiento de experimentos

- **MLflow en el Mac mini**: el PC registra por HTTP sobre Tailscale.
- Cada run guarda:
  - commit y estado `dirty`;
  - manifiestos de datos con su hash;
  - licencias de los datos;
  - hiperparámetros y entorno (CUDA, TensorRT, driver);
  - métricas del protocolo;
  - artefactos: pesos en ONNX o safetensors y la ficha del modelo.
- **Registro de modelos:** al estilo del `model_registry` de padel_analyzer (idea, no código). Un modelo sólo
  pasa a `production_candidate` con un resultado de benchmark válido enlazado y sus limitaciones escritas.

## Worktrees

- **Experimentos paralelos de código:** cada uno en su worktree (`isolation: worktree` en subagentes, o
  `git worktree add`), para que dos agentes no se pisen.
- **Trabajos de GPU:** se ejecutan siempre sobre un worktree del SHA exacto en el PC (`GPU_EXECUTION.md`), nunca
  sobre la copia de trabajo.

## Presupuestos

### Tokens (suscripción Max)

Con suscripción no hay coste por token, pero sí **ventanas de uso**. Controles:

| Control | Dónde | Valor por defecto |
|---|---|---|
| Iteraciones por ejecución | `MAX_ITERS` | 10 |
| Tiempo por iteración | `ITER_TIMEOUT` | 3 600 s |
| Fallos seguidos antes de parar | `MAX_FAILS` | 2 |
| Espera al agotar la ventana | `LIMIT_SLEEP` o la hora de reinicio que devuelve la API | automática |
| Registro de consumo | `.harness/ledger.csv` (`scripts/harness/ledger.py`): una fila por paso con fecha, paso, veredicto (`ok\|waiting\|blocked\|idle\|locked\|limit\|failed\|budget`), `num_turns`, `duration_ms` y tokens de entrada/salida/caché del último evento `result`; campo ausente = celda vacía. Un paso sin `result` (timeout/caída) no aporta turnos: el presupuesto se subestima | hecho (T-170) |
| Presupuesto semanal | `WEEKLY_TURN_BUDGET`: si los turnos de los últimos 7 días del ledger lo alcanzan, el bucle no arranca otro paso y sale con código 3 (0 normal, 1 error, 2 fallos seguidos) | sin límite (hecho, T-170) |
| No usar agentes para lo determinista | Regla de este documento + revisión | — |
| Subagentes con modelo adecuado | Revisión y resumen con un modelo más pequeño si es suficiente; diseño con el principal | `AGENTS.md` |

### GPU

| Control | Dónde |
|---|---|
| Un trabajo a la vez | `flock` de `gpuq` |
| Límite por trabajo | `max_gpu_minutes` en `job.json` |
| Límite semanal | `ledger.csv` de `gpuq`; los trabajos nuevos quedan pendientes |
| Cloud | Prohibida sin autorización explícita; presupuesto en € por trabajo |

## Documentación persistente

| Fichero | Propósito | Quién escribe |
|---|---|---|
| `CLAUDE.md` | Reglas para cualquier sesión | Humano (el agente propone cambios) |
| `docs/ROADMAP.md` | Backlog: fuente de verdad | Agente y humano |
| `docs/progress/T-XXX.md`, `sprint-N.md` | Diario por tarea y por sprint, sólo se añade | Agente |
| `docs/PROGRESS.md` | Histórico hasta el 2026-11-30, congelado | — |
| `docs/architecture/DECISIONS.md` | ADR con evidencia | Agente propone, humano acepta |
| `docs/research/*`, `research/inventory/*.json` | Conocimiento verificado | Scripts y agente `researcher` |
| `docs/benchmarks/*`, `benchmarks/results/*` | Resultados reproducibles | `padel bench` |

## Lecciones de la puesta en marcha (2026-11-29)

1. **El bucle anidado (`claude -p`) en un contenedor cloud** ignora `.claude/settings.json` y los hooks si la
   carpeta no está marcada como de confianza. **El agente no puede marcarla él mismo**, por diseño. En la máquina
   del usuario basta con abrir `claude` una vez en la carpeta y aceptar.
2. **El guard funciona:** bloqueó un `git push` incluido en una orden compuesta, y la orden entera no se ejecutó.
   Conviene separar siempre el commit del push.
3. **La red del entorno cloud es restrictiva por defecto:** las fuentes de investigación se añadieron con un
   entorno propio (`padel-analytics`). Reddit y la web de CVZone siguen sin ser accesibles.
