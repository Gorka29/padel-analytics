# Carriles paralelos para el bucle del harness

Fecha: 2026-12-06. Estado: borrador para aprobación del usuario.

## Por qué

El usuario quiere que las tareas lleguen antes a `main` **con el mismo resultado**: la misma revisión adversarial,
el mismo QA, la misma revisión de PR y los mismos gates de `merge_pr.py`. Hoy el bucle (`dev_loop.sh`) hace un paso
cada vez en una sola carpeta, cambiando de rama, así que el trabajo de tareas independientes espera en serie.

Ejemplo real (noche del 2026-12-05): unas 3 h en serie. Desarrollar T-226 mientras se hacía QA de T-223 habría
ahorrado alrededor de una hora.

## Objetivos

- Trabajar en paralelo las acciones de **tareas distintas** (dev, QA, rondas, revisión de PR), cada una en su propio
  worktree.
- Cada paso sigue siendo **un rol sobre un elemento**, con el mismo comando `/sprint next` y la misma tabla. Sólo
  cambia quién elige qué se hace y dónde.
- Mantener lo que ya da `CONTINUOUS=1`: sin límite de pasos, aparca y notifica cuando no puede avanzar, y reanuda
  solo.

## No objetivos

- Cambiar los modelos de los roles (Fable u otros): es una decisión aparte.
- Paralelizar el trabajo dentro de una misma tarea.
- Cambiar los gates, los marcadores o `merge_pr.py`.

## Anti-objetivos (sería un fracaso aunque funcione)

- Dos carriles actuando a la vez sobre la misma tarea o el mismo PR.
- Dos merges solapados, o un merge mientras el CI de la base de otro merge sigue en curso.
- Un carril que pruebe el código de otra carpeta (por ejemplo, la instalación editable apunta a `src/` de la
  carpeta principal).
- Romper el modo de un solo carril: `dev_loop.sh` sigue funcionando igual que hoy.

## Restricciones encontradas

- `decide()` (`scripts/harness/harnesslib.py:427`) ya devuelve todas las filas que casan, con sus elementos. La fila
  21 recorta a `ready[:1]` («una a la vez»), y la fila 20 agrupa varias tareas en un solo paso del TL.
- Los elementos mezclan IDs de tarea y números de PR. `facts.prs[*].task` da la correspondencia.
- `sprint_lock.py` guarda el bloqueo en `hl.ROOT/.harness/sprint.lock`. En un worktree, `hl.ROOT` es ese worktree,
  así que cada carril tendría su propio bloqueo sin cambiar nada.
- `.venv` usa `pip install -e .`, con un `.pth` que apunta a la `src/` de la carpeta principal. Un carril que
  reutilizara ese `.venv` probaría el código equivocado. Cada carril necesita su propio `.venv`.
- Git no deja tener la misma rama abierta en dos worktrees. La carpeta principal debe estar en HEAD separado
  (detached).
- macOS trae bash 3.2, sin `wait -n`. Llevar N procesos a la vez en bash es frágil, así que el repartidor va en
  Python.
- `claude -p` en modo `acceptEdits` deniega las órdenes compuestas (regla 11 de CLAUDE.md, ya en `main`).
- Caducidad de la sesión (2026-12-06): `Failed to authenticate: this login reached its time limit`. Un bucle
  aparcado por esto nunca se reanuda, porque iniciar sesión no cambia la huella del estado.

## Enfoques considerados

- **A. Varios `dev_loop.sh` que se reparten el trabajo con un bloqueo por tarea.** Es fácil de arrancar, pero dos
  IA deciden a la vez sobre la misma foto. Las carreras quedan en manos de los bloqueos y son difíciles de dejar
  finas.
- **B. Un solo bucle que lanza varias acciones por paso como subagentes en worktrees.** No toca los bloqueos, pero
  el paso dura lo que la acción más lenta, y una sola sesión lleva varios flujos a la vez. Se le llena el contexto y
  comete más errores, lo que va contra «el mismo resultado».
- **C. Un repartidor determinista con N carriles (elegido por el usuario).** Un script toma la foto, asigna a cada
  carril libre una acción de un elemento distinto y lanza `claude -p "/sprint next --item … --row …"` en el worktree
  de ese carril. Las acciones globales sólo se lanzan cuando ningún otro carril tiene una global en curso. Lo elige
  un script, sin carreras, y cada paso queda igual que hoy.

## Diseño (enfoque C)

### Piezas

1. **`scripts/harness/lanes.py`**: el repartidor, en Python, con estas órdenes:
   - `lanes.py run`: el bucle.
   - `lanes.py setup`: crea o repara los carriles.
   - `lanes.py status`: qué hace cada carril.

   `dev_loop.sh` no cambia. Para usar carriles se lanza `scripts/harness/lanes.py run`, o `LANES=N` con un envoltorio
   fino si hace falta.
2. **Carriles persistentes**: `<carpeta padre>/<repo>-lanes/lane-K` (K = 1..N), fuera del repo para que pytest y
   ruff no los recorran. Cada uno es un `git worktree` en HEAD separado, con su propio `.venv`
   (`python3 -m venv` + `pip install -e ".[dev]"`, una sola vez en `setup`). Se reutilizan entre pasos.
3. **`snapshot.py`**: añade `facts.readyTasks` (todas las tareas de la fila 21, no sólo la primera) y un mapa
   `prTask` {PR → tarea}. La salida actual no cambia; sólo se añaden campos.
4. **`/sprint next --item <elemento> --row <fila>`**: el orquestador toma su propia foto y comprueba que la fila
   pedida sigue aplicando a ese elemento.
   - Si aplica, ejecuta exactamente esa acción.
   - Si no, termina con `RESULT: <fila> <acción> <elemento> — stale — la foto ya no la pide`, sin hacer nada.
   - Sin `--item`, se comporta igual que hoy.

### Clases de acción

- **Por elemento** (paralelizables entre elementos distintos):
  - 7/11 (en sus versiones de dev e infra sobre un PR)
  - 9
  - 12
  - 12b
  - 13
  - 14
  - 19
  - 21 (una tarea por carril)
- **Globales** (como mucho una en curso, y nunca junto a otra global):
  - 1, 2 y 15 (merge)
  - las del PO: 3, 5, 22 y 22b
  - 20 (el TL, porque agrupa tareas)
- **De paso** (`fallThrough`):
  - 4 y 13b. Las ejecuta el propio repartidor con la orden del script (`pr_labels.py`), sin lanzar una sesión.
  - 23 (esperar a los checks) y 24 (idle) tampoco lanzan sesión.

### Cómo conviven las globales con los carriles (decisión de Claude)

- **PO (3, 5, 22, 22b): barrera.**
  - El repartidor deja de lanzar trabajo nuevo y espera a que se vacíen los carriles.
  - Lanza el PO solo y no lanza nada más hasta que termine.
  - Motivo: el PO reescribe el ROADMAP y `sprint.json`, y puede cerrar el sprint. No debe hacerlo con un dev o un QA
    a medias sobre una tarea de ese sprint.
- **TL (20): convive.** Deja ocupadas todas las tareas que diseña, porque crea sus ramas `task/T-XXX`.
- **Merge (15): convive con los carriles en curso.** Tras el merge no se lanza nada nuevo hasta que termine el CI
  de la base. Un dev en curso en otra tarea puede necesitar luego una ronda de conflicto, igual que hoy.
- **Base en rojo (2): convive.** Bloquea los merges, que ya los bloquea la tabla, pero no el resto del trabajo.
- **`merge.maxPerRun`:** con `dev_loop.sh` cada paso es su propio `/sprint next`, así que hoy ya limita a un merge
  por sesión. Con carriles queda igual. El espaciado real lo da «nada nuevo hasta que el CI de la base termine», y
  sólo hay un merge en curso a la vez. No se cambia ningún gate.

### Exclusión con `dev_loop.sh` y `/sprint` manual (decisión de Claude)

- Mientras corre, `lanes.py run` toma el bloqueo de la carpeta principal (`sprint_lock.py acquire`) y lo mantiene
  con latido. Un `dev_loop.sh` o un `/sprint` lanzado en la carpeta principal recibe `locked` y no actúa.
- Las sesiones de cada carril usan el bloqueo de su propio worktree.
- `lanes.py run` se niega a arrancar si no puede tomar ese bloqueo.

### Huellas (decisión de Claude)

- **Global**, la misma que la de `CONTINUOUS=1`: sólo para aparcar o reanudar el repartidor entero.
- **Por elemento**, para apartar un elemento atascado y para devolverlo al reparto. Se compone de:
  - de su PR, si lo tiene: SHA de cabeza, etiquetas, checks, `mergeable`, veredicto y QA en la cabeza;
  - su estado en el ROADMAP y su estado de diseño;
  - el SHA de su rama `task/T-XXX`, si existe.

  Un elemento apartado sólo vuelve al reparto cuando cambia **su** huella, aunque cambie la global.
- **Al acabar cada paso**, el carril vuelve a `switch --detach origin/main` para no dejar abierta la rama de la
  tarea. Así otro carril, o la carpeta principal, podrá abrirla.

### Bucle del repartidor

Cada `POLL` s (60 por defecto), o cuando termina un carril:

1. Si existe `.harness/STOP`, no lanza nada nuevo, espera a que terminen los carriles en curso y sale.
2. Toma la foto (`snapshot.py --json`) desde la carpeta principal.
3. Ejecuta las acciones de paso.
4. Calcula los elementos ocupados: los de cada carril en curso, convertidos a tarea mediante `prTask`.
5. Recorre las acciones en el orden de la tabla y asigna a carriles libres:
   - nunca un elemento ocupado;
   - como mucho una global en curso;
   - nada nuevo mientras haya un merge en curso o el CI de la base esté en marcha tras un merge (la fila 23 de la
     base).
6. Para cada asignación, en el worktree del carril:
   - `git switch --detach origin/main` (el rol cambia a su rama);
   - `claude -p "/sprint next --item X --row R"`, con los mismos argumentos y el mismo `ITER_TIMEOUT` que hoy;
   - log en `.harness/logs/<fecha>-lane<K>-<fila>-<elemento>.jsonl`.
7. Al terminar un carril:
   - clasifica con la misma lógica que `dev_loop.sh` (`classify_result`, `summary_line`, `ledger.py`, el stash de
     restos rastreados dentro de ese worktree);
   - la fila del ledger gana la columna `lane`.

### Atascos, avisos y reanudación

- **Aparca** si no hay ningún carril en curso, no queda ninguna acción asignable (sólo 23 o 24, o todo ocupado por
  elementos `blocked`) y la huella del estado no ha cambiado durante `STALL_ROUNDS` vueltas (2). Al aparcar:
  - notifica (osascript, `NOTIFY_CMD`, `NTFY_TOPIC`), igual que `CONTINUOUS=1`;
  - escribe `.harness/BLOCKED.md` con lo que espera cada elemento (el `RESULT` de su último paso);
  - comprueba la huella cada `PARK_SLEEP` y reanuda cuando cambia.
- **Elemento atascado**: si un mismo elemento acaba `blocked` o `failed` `MAX_FAILS` veces seguidas sin que cambie la
  huella, el repartidor lo aparta.
  - No se le asigna otra vez hasta que la huella cambie.
  - Se notifica una vez, con su `RESULT`.
  - El resto de carriles sigue trabajando. Una tarea nunca para a las demás.
- **Límite de uso**: si un carril choca con el límite, no se lanza nada nuevo en ningún carril hasta el reinicio. Se
  usa la misma espera que hoy (`limit:<epoch>` + 60 s, o `LIMIT_SLEEP`). Los carriles en curso terminan por su
  cuenta.
- **Sesión caducada** («Failed to authenticate» o «Run `claude auth login`»):
  - para todo y notifica «inicia sesión o define `CLAUDE_CODE_OAUTH_TOKEN`»;
  - comprueba cada `PARK_SLEEP` con `claude auth status`, o con un `claude -p` mínimo si eso no basta, y reanuda en
    cuanto vuelve a funcionar;
  - el mismo arreglo se aplica a `dev_loop.sh`.

### Configuración

En `.claude/harness.json`, bloque nuevo `lanes`:

- `count` (3)
- `poll` (60)
- `stallRounds` (2)
- `root` (vacío = `<padre>/<repo>-lanes`)

Las variables de entorno los sobrescriben: `LANES`, `POLL`. `MAX_FAILS`, `PARK_SLEEP`, `ITER_TIMEOUT`,
`LIMIT_SLEEP` y `WEEKLY_TURN_BUDGET` se comparten con `dev_loop.sh`.

### Pruebas (con `claude` y `gh` falsos, como `tests/harness_fakes.py`)

- **Dos tareas listas**: dos carriles a la vez, cada uno en su worktree, con `--item` distinto.
- **No solapar**:
  - nunca dos carriles con la misma tarea, aunque una venga como número de PR y otra como ID;
  - nunca dos globales;
  - nada nuevo con un merge en curso.
- **Acción caducada**: `stale` no cuenta como fallo ni como atasco.
- **Elemento atascado**: queda apartado, se notifica una vez y los otros carriles siguen.
- **Aparcar y reanudar**: aparca con todo esperando y reanuda al cambiar la huella.
- **Límites**: el límite de uso pausa los lanzamientos; la sesión caducada aparca y reanuda cuando `claude auth
  status` vuelve a funcionar.
- **Restos y venv**: el stash de restos va al worktree del carril, no a la carpeta principal; cada carril importa
  `padel` desde su propia `src/`.
- **Sin regresión**: `dev_loop.sh` mantiene todas sus pruebas actuales.

## Lo que queda para quien lo construya

- La forma exacta de detectar la caducidad de la sesión: el texto, y si `claude auth status` es fiable sin red.
- Cómo pasar `--item` y `--row` a `/sprint` sin romper el `next` actual (parseo en `sprint.md`).
- Si `setup` debe recrear un carril cuyo worktree esté roto o con cambios sin confirmar: stash con nombre y
  `switch --detach`, nunca borrar.

## Decisiones tomadas por Claude (el usuario puede cambiarlas)

- **3 carriles por defecto.** Con sprints de 3 tareas, más carriles no tendrían en qué trabajar.
- **Repartidor en Python** y no en bash, por bash 3.2 y para poder probarlo.
- **Carriles persistentes fuera del repo, con `.venv` propio.** Pagar la instalación una vez es mejor que probar
  código equivocado.
- **El TL (fila 20) como global**, porque agrupa tareas. Partirlo por tarea queda para más adelante.
- **El merge sigue de uno en uno** y frena los lanzamientos hasta que el CI de la base termina.
- **Entrega:** PR desde la rama `harness/carriles-paralelos`, mergeado a mano por el usuario, como el #57.
