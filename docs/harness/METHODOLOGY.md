# Metodología del equipo de agentes

Cómo trabaja el harness desde T-190: un equipo de agentes con roles y derechos de decisión, orquestado sprint a
sprint, en el que cada traspaso deja evidencia en el repo o en el PR y las dos acciones irreversibles (push y
merge) pasan por scripts que fallan cerrados.

Inspirada en [team-harness](https://github.com/nuriaromerodev/team-harness) (Nuria Romero, v0.18.0, licencia
`UNLICENSED`): se ha portado **la forma de trabajar**, no el código. Todo lo de aquí está reimplementado en
Python y adaptado a un proyecto de visión artificial (sin navegador, con `padel.sim` como oráculo) y a
`docs/ROADMAP.md` como fuente de verdad en vez de Jira.

## Roles y derechos de decisión

| Rol | Agente (modelo) | Decide | Nunca |
|---|---|---|---|
| Orquestador | `/sprint`, sesión principal | Quién actúa (tabla de decisión) y cuándo mergear (por los gates) | Hacer el trabajo de un rol; editar código o guardas |
| Product Owner | `product-owner` (opus) | Prioridades, alcance, criterios de aceptación, sprints | Código; decisiones `#human` |
| Tech Lead | `tech-lead` (opus) | Cómo: diseño `docs/designs/T-XXX.md`, invariantes, ADRs | Código de producto; cambios radicales sin el usuario |
| Desarrollador | `developer` (sonnet) | La implementación dentro del diseño, con TDD | Push, merge, rediseñar, guardas |
| Revisor adversarial | `adversarial-reviewer` (sonnet) | Hallazgos sobre el rango de commits | Escribir nada |
| Especialistas | `cv-engineer`, `license-auditor`, `benchmark-analyst` (según rutas, en `.claude/harness.json`) | Hallazgos de su dominio | Escribir nada |
| QA | `qa-engineer` (sonnet) | Si la tarea está hecha; publica `QA-PASS`/`QA-FAIL` | Código, commits, merge |
| Revisor de PR | `pr-reviewer` (opus) | El veredicto del PR; publica `PR-REVIEW` | Código, merge |
| Infra | `infra-engineer` (sonnet) | Arreglos de CI/Docker/herramientas en sus rutas | Código de producto, secretos, ajustes del repo |

Los especialistas de siempre siguen: `researcher` (auditorías con evidencia) y `pipeline-operator` (GPU remota)
los usan los roles cuando la tarea lo pide. Los subagentes no lanzan agentes: todos los comandos que orquestan
(`/sprint`, `/po`, `/tl`, `/dev`, `/qa`, `/pr-review`, `/infra`) corren en la sesión principal.

## El flujo

```
PO plan (docs/harness/sprint.json, PR de docs) ──> TL design (docs/designs/T-XXX.md en task/T-XXX-…, Estado: listo)
  ──> developer (TDD contra padel.sim, commits T-XXX, ROADMAP [x]/[~] y su diario docs/progress/T-XXX.md)
  ──> verify_task.py dev ──> revisor adversarial + especialistas (CRITICAL/HIGH se arreglan una vez; si queda HIGH: needs-human)
  ──> ship_pr.py (gate en verde, push sin forzar, PR en borrador) ──> etiqueta dev-done
  ──> QA en el SHA de cabeza: PASS → QA-PASS <sha>, PR listo │ FAIL → QA-FAIL <sha> + qa-failed → dev (ronda QA) → QA
  ──> revisor de PR (+ especialistas): PR-REVIEW <sha> APPROVED │ CHANGES-REQUESTED → pr-changes → dev → QA recheck → revisión
  ──> merge_pr.py (12 gates) ──> merge en main ──> el [x] de la tarea ya cuenta
  ──> PO review al terminar el sprint: docs/progress/sprint-N.md y siguiente sprint
```

Cualquier commit nuevo en el PR (también un merge de `main`) cambia el SHA de cabeza e invalida los dos
marcadores: el PR vuelve a `qa recheck` y `pr-review`. Un PR sin conflictos nunca se actualiza desde la base.

## Dónde vive el estado

| Estado | Dónde | Lo escribe |
|---|---|---|
| Pendiente / bloqueada / hecha | `docs/ROADMAP.md` **en `main`** (`[ ]`, `[~]`, `[x]`) | El `[x]`/`[~]` viaja en el PR de la tarea y sólo cuenta al mergearse |
| Sprint (objetivo, fechas, tareas) | `docs/harness/sprint.json` en `main` | PO, por PR de docs |
| Diseñada (`tech-ready`) | `docs/designs/T-XXX.md` con `Estado: listo` en la rama `task/T-XXX-…` | TL |
| En vuelo (`dev-done`, `qa-failed`, `pr-changes`, `pr-approved`, `needs-human`, `infra`) | Etiquetas del PR en GitHub | Cada rol con `pr_labels.py` |
| QA y revisión | Marcadores en comentarios del PR, ligados al SHA | QA y revisor con `post_pr_comment.py` |
| Bloqueo de ejecución, temporales | `.harness/` (ignorado por git) | `sprint_lock.py`, los roles |

`snapshot.py --json` lo lee todo en una llamada y sugiere la fila de la tabla (ver `/sprint`).

## Máquina de estados de una tarea

```
[ ] en ROADMAP ──(TL)──> diseño listo en task/T-XXX ──(dev + ship_pr)──> PR borrador + dev-done
PR + dev-done ──(QA PASS)──> PR listo + QA-PASS <sha>        (QA es el único que da una tarea por buena)
PR + dev-done ──(QA FAIL)──> qa-failed + QA-FAIL <sha> ──(dev)──> dev-done ──> QA
PR listo ──(revisión)──> pr-approved │ pr-changes ──(dev, qa recheck)──> revisión otra vez
pr-approved + gates ──(merge_pr.py)──> merged: [x] en main
cualquiera ──(fila 4)──> + needs-human (todas las filas lo saltan hasta que el usuario lo quite)
```

## Marcadores

Comentarios del PR cuya **primera línea** es el marcador. Sólo cuentan los de la cuenta que ejecuta
`merge_pr.py` (la del equipo). Se publican siempre con `post_pr_comment.py <rol> <PR> <fichero>`, que acepta
`QA-PASS`/`QA-FAIL` sólo del rol `qa` y `PR-REVIEW` sólo del rol `pr-review`, exactamente formados y ligados a la
cabeza actual, y rechaza un marcador en cualquier otra línea. El guard bloquea `gh pr comment` y `gh pr review`.

**`harness-role` y `HUMAN-DECISION` (T-260, ADR-026).** `post_pr_comment.py` añade a todo comentario la línea
`harness-role: <rol>` (penúltima en un `PR-REVIEW`, para que `pr-meta-sha256:` siga siendo la última), y
`validate_comment` rechaza `HUMAN-DECISION` en cualquier línea (`FAIL marker-human`) y una línea `harness-role:`
escrita a mano (`FAIL role-line`). Así un comentario de un rol nunca es una decisión humana, aunque equipo y dueño
sean la misma cuenta. La decisión es un comentario del PR cuya primera línea es exactamente
`HUMAN-DECISION <sha de 40>` (la cabeza que la persona ha mirado; el resto, el motivo), de una cuenta de
`repo.humanAccounts` (`.claude/harness.json`; ausente o vacía: ninguna vale) y sin línea `harness-role:`. La escribe la
persona sólo desde la web de GitHub o una terminal fuera de Claude Code (T-261), y después quita `needs-human` ella misma (la
decisión sólo evita que la fila 4 vuelva a ponerla). Reinicia la cuenta de `QA-FAIL` y de rondas de revisión: cuentan
sólo los marcadores publicados después de la última decisión válida. No aprueba nada: `qaFailAtHead`,
`verdictAtHead` y los gates de `merge_pr.py` no cambian.
El rol se declara a sí mismo: esto evita que un rol confundido o con texto inyectado publique un marcador por
accidente; no es un control de identidad entre roles.
La guarda de Bash (borrador de T-261, `check_gh_write`) cierra el camino directo: deniega toda escritura con `gh api`
(REST con método distinto de GET/HEAD o con `-f/-F/--input`, y toda mutación GraphQL), `gh issue comment` y los alias
de `gh`, y las órdenes con `gh` que no puede analizar. Su límite: no cierra los caminos por código (un script propio
que llame a `gh` o a la API, `curl` con el token). La garantía fuerte pide una firma o una credencial que el agente no
tenga (propuesta al PO en `docs/progress/T-261.md`).

- `QA-PASS <sha de 40>` / `QA-FAIL <sha de 40>`: QA tras probar exactamente ese SHA.
- `PR-REVIEW <sha de 40> APPROVED|CHANGES-REQUESTED`: el **último** PR-REVIEW del PR debe aprobar la cabeza.

## Gates de `merge_pr.py`

Todos fallan cerrados (un dato que falta es un fallo) y cada fallo se imprime como `FAIL <gate>:`.

| Gate | Pasa cuando | Si falla |
|---|---|---|
| `state` | El PR está abierto | Omitir |
| `base` | La base es `main` | Omitir |
| `draft` | No es borrador | Omitir (QA lo saca de borrador) |
| `same-repo` | No viene de un fork | Omitir |
| `mergeable` | `MERGEABLE` (UNKNOWN se reintenta 4 veces) | `/dev` (merge) o `/po pr-fix` |
| `head-sha` | SHA de 40 caracteres | Omitir |
| `verify` | Cada check de `ci.requiredChecks` en verde en ese SHA (un run por cabeza de PR: `push` sólo corre en `main`; `test (3.x)` aparece cuando acaban los trozos de `suite` y, mientras falte, cuenta como pendiente) | infra o dev según la causa; esperar si está pendiente |
| `pr-review` | El último PR-REVIEW es `APPROVED` para ese SHA y de esta cuenta | `/pr-review` |
| `qa` | `QA-PASS <sha>` de esta cuenta, o todos los ficheros en `repo.qaExemptPaths` | `/qa recheck` |
| `labels` | Ninguna de `merge.blockingLabels` | La fila de esa etiqueta, o esperar al usuario |
| `task` | PR de tarea: la tarea está `[x]` o `[~]` en el ROADMAP de la cabeza. PR de docs: el ROADMAP sigue legible | `/dev` |
| `main-healthy` | El último CI completo de `main` está en verde, o en rojo y el PR es el arreglo (`fix/`) | Arreglar la base primero |

El merge usa `--match-head-commit <sha>` (el SHA que leyeron los gates), nunca `--admin` ni auto-merge, y se
confirma releyendo el PR. Con `merge.auto: false` se niega aunque todo pase. **Este proyecto tiene
`merge.auto: true`** (decisión del usuario, 2026-11-29): un PR aprobado entra en main sin que lo mire nadie,
y por eso la decisión vive en código y no en un prompt.

## Camino de push: `ship_pr.py`

Se niega con: ID que no es T-XXX, rama que no es `task/T-XXX-…`/`fix/T-XXX-…` (o `docs/…` con `--docs`), base o
HEAD separado, cambios rastreados sin confirmar, ningún commit por delante de `origin/main`, o **el gate en rojo**
(pytest y ruff). Sube `HEAD:refs/heads/<rama>` sin forzar y abre el PR en borrador (o sólo sube si ya existe).
Es el único camino: el guard propuesto bloquea `git push` en crudo salvo con `HARNESS_ALLOW_PUSH=1` (sesiones en
la nube), y aun así nunca forzado ni a main.

## Límites y escalado

- `sprint.maxReviewRounds` (3) pares cabeza + título/cuerpo distintos con CHANGES-REQUESTED, o `sprint.maxQaFailures` (3) QA-FAIL:
  `needs-human` (con un `HUMAN-DECISION` válido sólo cuentan los marcadores posteriores a él). Al ponerlo, la
  fila 4 deja un comentario del rol `sprint` en el PR con el motivo y cómo seguir (registro visible en GitHub).
- HIGH tras una ronda de arreglo adversarial: el PR se entrega con `needs-human`.
- `merge.maxPerRun` (3) merges por ejecución, esperando el CI de la base entre uno y otro.
- `sprint.stepBudget` (12) pasos por `/sprint run`; `dev_loop.sh` hace un paso por sesión (`/sprint next`).
- `WEEKLY_TURN_BUDGET=N` (opcional): `dev_loop.sh` suma los turnos de `.harness/ledger.csv` de los últimos 7 días y,
  al llegar a N, no arranca más pasos y sale con código 3.
- Una tarea nunca para el bucle: sólo lo paran un fallo de herramienta, el presupuesto, un límite de uso, nada
  accionable o, en modo atendido, el fin de sprint.
- `CONTINUOUS=1 scripts/harness/dev_loop.sh`: sin límite de pasos y sin salir por bloqueos. Si `STALL_STEPS` (2)
  pasos seguidos no cambian el estado (huella de `snapshot.py` y ramas), si no hay nada accionable o si se encadenan
  `MAX_FAILS` fallos, el bucle se aparca: notifica (macOS; `NTFY_TOPIC` para ntfy.sh), escribe `.harness/BLOCKED.md`
  y comprueba cada `PARK_SLEEP` (900 s) si el usuario ha cambiado algo; en cuanto cambia, sigue solo.

## Carriles paralelos (`scripts/harness/lanes.py`)

Alternativa en paralelo a `dev_loop.sh`: reparte pasos de `/sprint next --item X --row R` entre varios worktrees
(«carriles») para que tareas independientes avancen a la vez.

- Configuración (`.claude/harness.json`): `"lanes": {"count": 3, "poll": 60, "stallRounds": 2, "root": ""}`. Los
  carriles viven en `<padre>/<repo>-lanes/lane-K` (o en `lanes.root` si no está vacío), cada uno con su `.venv`.
- Órdenes (todas aceptan `--root`):
  - `lanes.py setup [--count N] [--skip-install]`: crea o repara los carriles; nunca borra nada (un carril sucio se
    aparca en el stash, una rama abierta se suelta con `git switch --detach origin/main`, los commits sin rama se guardan en `rescue/lane-K-<fecha>`).
    El venv del carril se crea con el mismo intérprete que ejecuta `lanes.py` (no con el `python3` del PATH) y sólo
    se da por bueno si su python importa `padel` y `pytest` y `padel` sale de `<carril>/src`; si no, se rehace.
  - `lanes.py status`: una línea por carril.
  - `lanes.py run [--count N] [--allow TAGS]`: el repartidor. Al arrancar comprueba el venv de cada uno de los N
    carriles con esa misma validación; si alguno falla, se niega (sale con 1) y pide `lanes.py setup --count N`.
    Después separa la carpeta principal en el `origin/main` recién traído (sin cambios rastreados ni commits sin
    rama; si no, se niega), para que la foto use el mismo código que los carriles.
- Cómo decide: toma la foto de la carpeta principal y asigna a cada carril libre una fila de `actions` con su
  elemento; cada carril ejecuta `claude -p` con `/sprint next --item X --row R`. Las filas barrera (PO: 3, 5, 22,
  22b, 22c) sin elementos se lanzan con `--row R` y sin `--item`; si traen varios (y el lote del TL, fila 20), llegan con `--item` y los elementos unidos por comas.
- **Fila 22c, «po extend» (T-260).** Si todas las tareas abiertas del sprint esperan a personas (apartadas por el
  repartidor, con PR en `needs-human` o que la fila 4 escala en esa foto, `#human`/`#hold`/`#gpu`/`#data` sin
  `--allow`, o con diseño `listo` y dependencias que ninguna tarea abierta no bloqueada va a avanzar), no hay PR de
  docs abierto y hay candidatas, la foto sugiere `po extend` con hasta 3 tareas del backlog (`[ ]`, dependencias
  `[x]`, nunca `#human`/`#hold`, sin PR, sin diseño bloqueado, no apartadas). El PO las añade a `sprint.tasks` sin
  pedir permiso al usuario (decisión delegada, ADR-026) y lo anota en `goal`. Sin candidatas, casa la 22b
  (`po groom`) y, si el PO tampoco puede, el repartidor se aparca con aviso. El repartidor pasa sus tareas apartadas
  a la foto y al carril con `--parked T-XXX,…` (como `--allow`); un `/sprint next` a mano no las conoce.
- **Avisos que una persona ve sin abrir el log (T-260).** Al aparcarse: notificación y `.harness/BLOCKED.md`, que
  ahora lista «PR que esperan a una persona» (con URL) y «Tareas del sprint bloqueadas». Un PR en `needs-human`:
  notificación por PR y cabeza, y un comentario del rol `sprint` en el PR con el motivo y el formato de la
  `HUMAN-DECISION` (un fallo se anota en `lanes.log` y no para el bucle).
- Bloqueo: el repartidor toma `.harness/sprint.lock` de la carpeta principal y cada carril el suyo. No deben correr a
  la vez `dev_loop.sh` y `lanes.py run` sobre la misma carpeta. `dev_loop.sh` no toma el bloqueo él mismo (lo toma la
  sesión `/sprint` en el paso 0): si va segundo, su paso termina con `RESULT: locked` y el bucle se corta; si va
  segundo `lanes.py run`, sale con 6. El repartidor tiene cada carril en exclusiva, así que borra siempre el
  `sprint.lock` del carril al terminar cada paso y antes de lanzar el siguiente, sin mirar su `pid` (es el del
  `sprint_lock.py acquire` de la sesión, que ya salió).
- Tras un merge lanzado por el repartidor, éste frena nuevos lanzamientos hasta que el CI de la base termina para el
  nuevo head de `origin/main`; si `git fetch` falla, el freno sigue puesto. Si el freno dura más de `HOLD_MAX`
  segundos (por defecto 2 × `ITER_TIMEOUT`) desde que acabó el merge (fetch que falla siempre, Actions apagado,
  workflow mal configurado), el repartidor se aparca con aviso y `.harness/BLOCKED.md` lleva el motivo (el último
  error de fetch o el `headSha` que da la foto); al reanudar, el plazo vuelve a contar.
- Una tarea se aparta («aparcada») tras `MAX_FAILS` fallos seguidos (veredicto blocked, failed, idle o locked) con la
  misma huella de su elemento, o tras `MAX_FAILS` `stale` seguidos con la misma huella (la foto de la carpeta
  principal la sigue pidiendo y el carril no: se relanzaría sin fin); cada racha es propia y la otra clase de
  veredicto, `ok` o `waiting` la cortan. Una barrera con elementos apartados no se lanza y no frena el resto.
  `stallRounds` nunca aparta una tarea: sólo aparca al repartidor entero (ver abajo). Un lote del TL (fila 20) llega
  con `--item` y sus elementos unidos por comas; la foto deja fuera del lote a las apartadas, y la que vuelve entra en
  el lote siguiente. La fila 2 (base en rojo) convive con las filas de elemento.
- **Cuándo vuelve una apartada (T-322).** Vuelve sola, sin reiniciar, cuando su huella es distinta de la guardada al
  apartarla; vuelve con sus contadores a cero y las demás siguen apartadas.
  - *Cuándo.* Sin PR abierto, el repartidor compara las huellas en cada foto, aunque la foto no la ofrezca: la
    suelta en la primera vuelta (foto y reparto) que ve el cambio y la lanza en la siguiente, si la foto la pide
    (volver al reparto no es lanzarse: con `#hold` recién puesto vuelve, pero no se ofrece). La vuelta que suelta no
    lanza las barreras 22b y 22c. Aparcado, la ve en su siguiente comprobación (`PARK_SLEEP`). Con PR, la compara
    sólo cuando una fila la ofrece: un `mergeable` que pasa a `UNKNOWN` tras un merge y vuelve no gasta sesiones
    mientras ninguna fila ofrezca ese PR en `UNKNOWN`; si alguna lo ofrece entonces, la huella cuenta como cambiada
    y vuelve al reparto. Con el freno del merge o la pausa por límite puestos, espera como el resto.
  - *Qué entra en la huella.* De su PR: cabeza, etiquetas, checks, `mergeable`, veredicto, `QA-PASS`/`QA-FAIL` y
    `HUMAN-DECISION`. De su entrada del ROADMAP: estado, título, dependencias y etiquetas, más el estado de cada
    dependencia. El estado de su diseño y el SHA de su rama local `task/T-XXX-*`. El **cuerpo** de la tarea en el ROADMAP
    **no entra**: reescribir sólo el texto no la devuelve.
  - *Qué no puede saber.* Que se ha dado un permiso, que ha cambiado un fichero que git ignora, o un cambio que una
    persona hizo durante el último paso fallido: la huella se guarda en la foto que aparta la tarea, así que ese
    cambio queda dentro (a propósito: la propia sesión suele hacer commits y, con la huella del lanzamiento, se
    relanzaría).
  - *Qué hacer entonces.* Cambiar algo que sí entre en la huella (un commit en su rama local) o reiniciar el repartidor,
    que olvida todas las apartadas.
  - Las apartadas no se guardan entre reinicios. Una huella desconocida, una foto fallida o un git que no puede leer
    las ramas no sueltan nada (con ese git, la vuelta tampoco aparta ni lanza). Excepción: si falla el `git show` que
    lee el diseño dentro de la foto, el diseño desaparece de ella, la huella cambia y la apartada puede soltarse
    (`MAX_FAILS` sesiones como mucho si todas fallan igual).
- Plazo de un paso (T-246, ADR-023): en el repartidor `ITER_TIMEOUT` es el plazo **sin progreso**, no un tope
  absoluto (en `dev_loop.sh` sigue siendo absoluto). Hay progreso si el log del paso crece o cambia el estado
  git del carril (HEAD o `git status --porcelain`, muestreado con `--no-optional-locks`); cada progreso renueva
  el plazo. `STEP_MAX` (por defecto 4 × `ITER_TIMEOUT`, siempre >= `ITER_TIMEOUT`) es el tope absoluto, haya
  progreso o no. Un corte cuya rama `task/T-XXX-*` ha avanzado durante el paso («progreso comprometido») no
  cuenta como fallo ni entra en «2 fallos con la misma huella»: lleva su racha propia y con `MAX_CUTS` (6)
  cortes seguidos la tarea se aparta con aviso. El siguiente paso retoma la rama y sigue por la primera tarea
  del diseño sin hacer; el repartidor nunca toca `refs/heads/task/*` ni sube nada (el push es de `ship_pr.py`).
  Un paso colgado (sin commits ni salida) se corta igual que antes, a `ITER_TIMEOUT` de su última salida.
- Si pasan `stallRounds` vueltas sin nada que lanzar y sin cambios en el estado, el repartidor se aparca como
  `dev_loop.sh`: avisa, escribe `.harness/BLOCKED.md` y vuelve a mirar cada `PARK_SLEEP` (900 s). Si existe
  `.harness/STOP`, no lanza nada más, espera a los carriles en curso y sale con 0. Una foto que falla o trae basura
  (acciones sin `row`/`items`, PR sin `number`…) cuenta como foto fallida, nunca rompe el bucle, y su último error va
  en el motivo del aviso.
- Variables de entorno (las compartidas con `dev_loop.sh` significan lo mismo): `LANES`, `POLL`, `STALL_ROUNDS`,
  `PARK_SLEEP`, `PARK_MAX_CHECKS` (0 = sin límite), `LIMIT_SLEEP` (1800), `ITER_TIMEOUT` (3600; plazo sin progreso), `STEP_MAX` (4 × `ITER_TIMEOUT`),
  `MAX_CUTS` (6), `MAX_FAILS` (2),
  `WEEKLY_TURN_BUDGET`, `PERMISSION_MODE` (acceptEdits), `MODEL`, `NOTIFY_CMD`, `NTFY_TOPIC`, `ALLOW_TAGS`,
  `AUTH_PROBE_CMD` (`claude auth status`), `SNAPSHOT_CMD` (orden que imprime la foto JSON), `CLAUDE_BIN` y
  `KILL_GRACE` (10 s entre el INT y el KILL de un paso que vence `ITER_TIMEOUT` o se corta al salir) y `HOLD_MAX`
  (2 × `ITER_TIMEOUT`, ver el freno del merge). `POLL` y `lanes.poll` deben ser >= 0.01. En `dev_loop.sh`, cada
  sonda `AUTH_PROBE_CMD` tiene un plazo de `AUTH_PROBE_TIMEOUT` (60 s).
- Códigos de salida: 0 STOP; 1 error de arranque; 3 presupuesto semanal; 4 aparcado sin cambios tras
  `PARK_MAX_CHECKS`; 6 bloqueo ocupado o perdido; 128 + señal al cortarlo (130 SIGINT, 143 SIGTERM, 129 SIGHUP).
- Logs: `.harness/lanes.log` (el del repartidor), `.harness/logs/<fecha>-lane<k>-<fila>-<item>.jsonl` (uno por
  paso) y `.harness/ledger.csv` (turnos, el que lee `WEEKLY_TURN_BUDGET`).

## Lo mecánico lo decide un script

| Script | Qué resuelve | Qué queda para el modelo |
|---|---|---|
| `snapshot.py --json` | Hechos del sprint y de cada PR, y la fila que casa | La decisión y las filas `needsJudgement` |
| `verify_task.py dev\|qa\|review` | Rama, commits `T-XXX:`, diseño listo, ROADMAP, diario `docs/progress/T-XXX.md` (y el histórico sin tocar), ningún test borrado ni skip nuevo, guardas intactas, marcadores y etiquetas | Si los tests prueban de verdad el criterio |
| `ship_pr.py` | Precondiciones de entrega y el gate | El contenido del PR |
| `merge_pr.py` | Los 12 gates y el merge del SHA exacto | Nada: una negativa se enruta, no se discute |
| `post_pr_comment.py`, `pr_labels.py` | Forma y rol de los marcadores; etiquetas canónicas; la huella `pr-meta-sha256` del título y cuerpo que se añade al veredicto | El veredicto |
| `pr_meta.py` | Título y cuerpo de un PR (una sola orden `gh pr edit`, sin tocar etiquetas); la foto relanza la revisión si cambian con la misma cabeza | El texto |
| `sprint_lock.py` | Una ejecución a la vez; recuperar las cortadas | — |
| `doctor.py` | Salud del harness (PASS/WARN/FAIL) | El arreglo, que hace una persona si toca guardas |

Un script nunca adivina: lo que no puede decidir sale como `null`/`needsJudgement`. Un `FAIL <code>` se informa
tal cual; nunca se rodea, ni se edita un fichero de estado para "arreglarlo".

## Qué NO se ha portado (y por qué)

- **Jira como fuente de verdad** y sus etiquetas de estado: aquí manda `ROADMAP.md` (decisión del usuario); Jira
  sigue siendo una vista con `/sync-jira`.
- **Capas con propietario de ficheros** y un desarrollador por capa: es un solo paquete Python.
- **QA con navegador real**: QA prueba con `padel.sim`, benchmarks y la pasada de `QA_REGRESSION.md`.
- **UX, investigación de producto, SEO, GEO, rank, redes sociales, informe a clientes, email diario y cola de
  acciones del dueño**: no aplican en la fase de uso personal; se pueden retomar en la fase SaaS.
- **OpenSpec**: el diseño es un markdown por tarea (`docs/designs/`).
- **"Sin atribución de IA" en los commits**: aquí se mantiene la atribución que pide el entorno.

## Guardas (las cambia una persona)

`.claude/settings.json` y `scripts/harness/hooks/` están en `deny` para el agente. Las guardas nuevas de esta
metodología (guard de git analizado con shlex, bloqueo de `gh pr merge|comment|review`, reglas de permisos de
los scripts) están preparadas en `scripts/harness/proposed/` y las aplica una persona con
`scripts/harness/apply_guard_update.sh` (tarea T-197, `#human`). Hasta entonces `doctor.py` lo avisa con WARN.

El borrador `scripts/harness/guard_drafts/guard_bash.py` reúne T-152 (regla de investigación) y T-261 (escritura en
GitHub con `gh api`): es el mismo fichero y lo promueve una persona en un solo paso. Hasta entonces ninguna de las
dos reglas está activa.
