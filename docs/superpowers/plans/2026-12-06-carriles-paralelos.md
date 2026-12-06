# Carriles paralelos: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** un repartidor determinista (`scripts/harness/lanes.py`) que ejecuta en paralelo, en N worktrees, los pasos de
`/sprint next` de tareas distintas, sin cambiar lo que hace cada paso.

**Architecture:** la lógica pura (expandir acciones, clasificar filas, asignar, huellas y clasificar el resultado de
una sesión) vive en `lanes_core.py`, sin procesos ni E/S de git, y se prueba con tests unitarios. `lanes.py` hace
la E/S:
- crea los carriles (worktrees con su `.venv`);
- en el bucle, toma la foto (`snapshot.py`) y lanza `claude -p "/sprint next --item X --row R"` en cada carril;
- aparca, notifica y reanuda.

`dev_loop.sh` sigue igual, salvo la detección de sesión caducada.

**Tech Stack:** Python ≥3.11 (stdlib: `subprocess`, `json`, `pathlib`, `signal`), git worktrees, bash 3.2 (sólo
`dev_loop.sh`), pytest. El `claude` y el `gh` falsos son los de `tests/harness_fakes.py` y
`tests/fakes/fake_claude.py`.

**Spec:** `docs/superpowers/specs/2026-12-06-carriles-paralelos-design.md`

## Global Constraints

- Ningún paso del repartidor cambia lo que hace un rol: cada sesión es `/sprint next` con un rol y un elemento, la
  misma tabla y los mismos gates.
- Nunca dos carriles con la misma tarea. Un PR cuenta como su tarea (`facts.prs[*].task`); un PR de docs cuenta
  como `PR-<número>`.
- Barreras (filas 3, 5, 22 y 22b, el PO): sólo arrancan con todos los carriles vacíos, y mientras corren no se
  lanza nada más.
- Globales (filas 2, 15 y 20): como mucho una en curso.
  - El TL (20) ocupa todas sus tareas.
  - Tras un merge (15) no se lanza nada nuevo mientras `facts.base.inProgress` sea verdadero.
- De paso (filas 1, 4 y 13b): las hace el repartidor sin sesión. Las filas 23 y 24 no lanzan nada.
- `lanes.py run` mantiene el bloqueo de la carpeta principal (`sprint_lock.py`) con latido durante toda la
  ejecución y se niega a arrancar sin él.
- Los carriles viven en `<padre>/<repo>-lanes/lane-K`, cada uno con su `.venv` propio. Al acabar cada paso, el
  carril vuelve a `git switch --detach origin/main`.
- Nunca se borra trabajo: los restos rastreados van a un stash con nombre dentro del carril, y lo no rastreado no
  se toca.
- `.claude/harness.json` gana `"lanes": {"count": 3, "poll": 60, "stallRounds": 2, "root": ""}`. Todo es
  opcional y los valores por defecto viven en código.
- Las variables de entorno sobrescriben: `LANES`, `POLL`, `MAX_FAILS` (2), `PARK_SLEEP` (900), `ITER_TIMEOUT`
  (3600), `LIMIT_SLEEP` (1800), `WEEKLY_TURN_BUDGET`, `NOTIFY_CMD`, `NTFY_TOPIC`, `PERMISSION_MODE` (acceptEdits),
  `MODEL`, `ALLOW_TAGS`.
- Docstrings y textos en español; identificadores en inglés. Una orden simple por llamada (regla 11 de
  `CLAUDE.md`).
- Cada commit lleva al final `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **`snapshot.py` falla** (gh caído o sin red): el repartidor no cae. No lanza nada en esa vuelta, lo anota y
   reintenta en la siguiente. Una vuelta así cuenta como «sin avance» para aparcar. Test en la tarea 7
   (`test_snapshot_failure_does_not_crash`).
2. **Ctrl-C (SIGINT) sobre `lanes.py run`:**
   - reenvía INT a los `claude` en curso, espera hasta 10 s y luego KILL;
   - libera el bloqueo de la carpeta principal;
   - deja los worktrees intactos.

   Test en la tarea 7 (`test_sigint_forwards_and_releases_lock`).
3. **Un carril cuelga más de `ITER_TIMEOUT`:** se mata, el paso cuenta como `failed`, el carril queda libre y sus
   restos van a stash. Test en la tarea 7 (`test_timeout_frees_lane`).
4. **Un carril heredado sucio o con una rama abierta** (ejecución anterior cortada): antes de usarlo, el
   repartidor hace stash con nombre y `switch --detach origin/main`. Test en la tarea 6
   (`test_setup_repairs_dirty_lane`).
5. **La carpeta principal tiene abierta la rama de una tarea** (`task/T-XXX`): un carril que la necesite fallaría
   al cambiar a ella. Al arrancar, `run` deja la carpeta principal en `--detach` si no hay cambios rastreados, y se
   niega a arrancar si los hay. Test en la tarea 7 (`test_run_detaches_main_folder`).

---

### Task 1: `decide()` expone todas las tareas listas y la configuración de carriles

**Files:**
- Modify: `scripts/harness/harnesslib.py:536-539`: en la fila 21, añadir `allItems`. Junto a `load_config`, una
  función `lanes_config`.
- Modify: `.claude/harness.json`: añadir el bloque `lanes`.
- Test: `tests/test_harness_team.py`, en la sección «tabla de decisión».

**Interfaces:**
- Produces:
  - `act()` acepta `**extra` y lo fusiona en el dict de la acción. La fila 21 lleva
    `"allItems": ready` (lista completa, en orden del sprint); `items` sigue siendo `ready[:1]`.
  - `hl.lanes_config(cfg: dict) -> dict` devuelve `{"count": int, "poll": float, "stallRounds": int, "root": str}`,
    con valores por defecto 3, 60, 2 y "", sobrescritos por `cfg.get("lanes", {})`.

- [ ] **Step 1: Write the failing tests**

```python
def test_row21_exposes_all_ready_tasks():
    designs = {"T-002": "listo", "T-003": "listo"}
    acts = hl.decide(facts(designs=designs), CFG)
    a21 = next(a for a in acts if a["row"] == "21")
    assert a21["items"] == ["T-002"]
    assert a21["allItems"] == ["T-002", "T-003"]


def test_lanes_config_defaults_and_override():
    assert hl.lanes_config({}) == {"count": 3, "poll": 60.0, "stallRounds": 2, "root": ""}
    assert hl.lanes_config({"lanes": {"count": 2}})["count"] == 2
```

Ajusta el ROADMAP de prueba si T-003 no está `[ ]` o tiene dependencias sin hacer; la aserción debe ver dos
tareas listas.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_harness_team.py -k "row21_exposes or lanes_config" -q`
Expected: FAIL (`KeyError: 'allItems'` y `AttributeError: lanes_config`).

- [ ] **Step 3: Implement** `act(..., **extra)`, `allItems` en la fila 21, `lanes_config`, y el bloque `lanes` en
  `.claude/harness.json`.

- [ ] **Step 4: Run the gate**

Run: `.venv/bin/pytest -m "not gpu and not e2e" -q` and `.venv/bin/ruff check src tests scripts/harness`
Expected: all pass. El doctor sigue sin FAIL: `.venv/bin/python scripts/harness/doctor.py --offline`.

- [ ] **Step 5: Commit**: `harness: decide expone allItems en la fila 21 y lanes_config`

---

### Task 2: `lanes_core.py`, expandir, clasificar y asignar

**Files:**
- Create: `scripts/harness/lanes_core.py`
- Test: `tests/test_harness_lanes_core.py`

**Interfaces:**
- Consumes: la salida de `snapshot.py --json` (`facts`, `actions`); `allItems` de la tarea 1.
- Produces (todo puro, sin E/S):
  - `ROW_KIND: dict[str, str]`:
    - `"barrier"`: 3, 5, 22 y 22b;
    - `"global"`: 2, 15 y 20;
    - `"item"`: 7/11, 9, 12, 12b, 13, 14, 19 y 21;
    - `"inline"`: 1, 4 y 13b;
    - `"none"`: 23 y 24.
  - `@dataclass(frozen=True) Candidate(row: str, action: str, item: str, keys: frozenset[str])`. `item` es lo que
    se pasa a `--item` (`"T-223"` o `"59"`). `keys` son las tareas que ocupa.
  - `task_key(item: str | int, prs: list[dict]) -> str`: un número de PR se convierte en la tarea de ese PR o, si
    no tiene tarea, en `"PR-<n>"`. Un ID de tarea se queda igual.
  - `expand(actions: list[dict], facts: dict) -> list[Candidate]`, en el orden de `actions`:
    - la fila 21 da un candidato por cada elemento de `allItems`;
    - la fila 20 da un candidato con todas sus tareas en `keys` e `item` = las tareas unidas por comas;
    - el resto da un candidato por elemento (las barreras sin elementos usan `item=""` y `keys=frozenset()`);
    - se omiten las filas de tipo `inline` y `none`.
  - `@dataclass DispatchState(running: dict[int, Candidate], parked: dict[str, str], hold: bool = False,
    paused_until: float = 0.0)`. `parked` es tarea → huella con la que se apartó.
  - `assign(cands: list[Candidate], st: DispatchState, free_lanes: list[int], item_fps: dict[str, str], now: float)
    -> list[tuple[int, Candidate]]`.

- [ ] **Step 1: Write the failing tests** (un test por regla de las Global Constraints)

```python
def test_two_ready_tasks_go_to_two_lanes()          # 21 con allItems [T-1, T-2], carriles [1, 2] -> dos asignaciones
def test_same_task_never_twice()                    # 19 sobre "T-1" y 14 sobre PR 7 (tarea T-1) -> sólo una
def test_busy_task_skipped()                        # running {1: cand de T-1} -> T-1 no se asigna
def test_barrier_waits_for_empty_lanes()            # running no vacío + fila 22 -> no asigna la 22 ni nada después de ella
def test_barrier_alone_when_empty()                 # sin running, [22, 21] -> sólo la 22
def test_running_barrier_blocks_everything()        # running {1: cand fila 3} -> []
def test_one_global_at_a_time()                     # [15 sobre 56, 20 sobre T-3] -> sólo la 15; con una 15 en curso, la 20 no
def test_tl_occupies_all_its_tasks()                # 20 [T-3, T-4] en curso -> 21 de T-4 no se asigna
def test_hold_blocks_new_launches()                 # st.hold=True -> []
def test_pause_until_blocks_new_launches()          # paused_until > now -> []
def test_parked_item_skipped_until_fp_changes()     # parked {"T-1": "a"}, item_fps {"T-1": "a"} -> no; "b" -> sí
def test_free_lanes_limit()                         # 3 candidatos, 1 carril libre -> 1 asignación (el primero en orden)
def test_task_key_maps_pr_and_docs()                # PR 7 con task "T-1" -> "T-1"; PR 9 sin tarea -> "PR-9"
```

Cada test arma `actions` y `facts["prs"]` mínimos a mano y comprueba la lista exacta `[(lane, Candidate)]`.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_harness_lanes_core.py -q`
Expected: FAIL (`ModuleNotFoundError: lanes_core`).

- [ ] **Step 3: Implement** `ROW_KIND`, `Candidate`, `task_key`, `expand`, `DispatchState` y `assign` en
  `scripts/harness/lanes_core.py`. `assign` recorre los candidatos en orden y se para en la primera barrera que no
  pueda arrancar, para que nada se le cuele por detrás.

- [ ] **Step 4: Run tests**: el mismo comando; expected: PASS. Después pasa el gate completo.

- [ ] **Step 5: Commit**: `harness: lanes_core con la asignación de carriles`

---

### Task 3: `lanes_core.py`, huellas y resultado de una sesión

**Files:**
- Modify: `scripts/harness/lanes_core.py`
- Test: `tests/test_harness_lanes_core.py`

**Interfaces:**
- Produces:
  - `global_fingerprint(snapshot: dict, refs: str) -> str`: sha256 de los mismos campos que usa `fingerprint()` en
    `dev_loop.sh` (sprint, designs, prs, base, trackedChanges, los pares `(id, status)` del ROADMAP y `suggested`)
    más el texto de `refs`.
  - `item_fingerprints(facts: dict, branch_shas: dict[str, str]) -> dict[str, str]`: tarea → sha256 de
    - su PR (headSha, labels, checks, mergeable, verdictAtHead, qaPassAtHead, qaFailAtHead);
    - su estado en el ROADMAP;
    - su diseño;
    - `branch_shas.get(tarea)`.
  - `@dataclass Outcome(verdict: str, line: str, reset: int | None, turns: int, minutes: float)`. `verdict` es uno
    de `ok`, `waiting`, `blocked`, `idle`, `locked`, `stale`, `failed`, `limit` o `auth`.
  - `classify_log(path: Path) -> Outcome`: lleva a Python el `classify_result` y el `summary_line` de
    `dev_loop.sh`.
    - Toma la última línea `RESULT:` de todos los eventos `result` y la convierte en veredicto por `— <palabra>`.
    - `limit` usa la misma regex que `dev_loop.sh`, y `reset` se lee de `usage limit reached|<epoch>`.
    - `auth` se detecta con la regex `Failed to authenticate|claude auth login|setup-token`, buscada en el texto de
      `result` y también en las líneas que no son JSON.
    - Si no hay evento `result`, el veredicto es `failed`.

- [ ] **Step 1: Write the failing tests**

```python
def test_item_fp_changes_only_with_its_pr()    # cambiar headSha del PR de T-2 no cambia el fp de T-1
def test_global_fp_ignores_today_and_branch()  # mismo estado con otro today/currentBranch -> mismo fp
def test_classify_ok_waiting_blocked_idle_locked_stale()   # una línea RESULT por veredicto -> verdict esperado
def test_classify_last_result_among_several_events()       # como test_dl8 de dev_loop
def test_classify_limit_with_reset()           # "Claude AI usage limit reached|1765000000" -> limit, reset 1765000000
def test_classify_auth_expired()               # result is_error con "Failed to authenticate: this login reached its time limit" -> auth
def test_classify_no_result_is_failed()
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_harness_lanes_core.py -q -k "fp or classify"`
Expected: FAIL.

- [ ] **Step 3: Implement** las cuatro piezas.

- [ ] **Step 4: Run tests**; expected: PASS. Después pasa el gate completo.

- [ ] **Step 5: Commit**: `harness: huellas por elemento y clasificación de sesiones en lanes_core`

---

### Task 4: `dev_loop.sh` aparca y reanuda ante la sesión caducada

**Files:**
- Modify: `scripts/harness/dev_loop.sh`:
  - `classify_result` devuelve `auth:` con la regex de la tarea 3, antes de mirar `is_error`;
  - el `case` del bucle principal lo trata.
- Test: `tests/test_harness_dev_loop.py`

**Interfaces:**
- Produces: la variable `AUTH_PROBE_CMD`, por defecto `claude auth status`: una orden que sale con 0 si la sesión
  vale.
  - Con `CONTINUOUS=1` y veredicto `auth`:
    - escribe `.harness/BLOCKED.md`;
    - notifica «Harness parado: inicia sesión» con el texto «claude auth login o CLAUDE_CODE_OAUTH_TOKEN»;
    - cada `PARK_SLEEP` ejecuta `AUTH_PROBE_CMD` y, cuando sale con 0, notifica «Harness reanudado» y repite el
      paso (`i--`). El contador de fallos no se toca.
  - Sin `CONTINUOUS`: escribe en el log «Sesión de Claude caducada…» y sale con 5.

- [ ] **Step 1: Write the failing tests**

```python
def test_c9_auth_expired_parks_and_resumes_when_probe_ok(tmp_path):
    expired = {"result": "Failed to authenticate: this login reached its time limit", "is_error": True}
    probe = tmp_path / "probe.sh"   # sale 1 la primera vez y 0 la segunda (contador en un fichero)
    p, calls, sleeps = _cont(tmp_path, [expired, _res("idle")], AUTH_PROBE_CMD=str(probe), PARK_MAX_CHECKS="1")
    assert len(calls) == 2
    assert sleeps[:2] == ["13", "13"]
    titles = [n.split("|")[0] for n in _notes(tmp_path)]
    assert titles[:2] == ["Harness parado: inicia sesión", "Harness reanudado"]
    assert "fallos seguidos" not in _log(tmp_path)


def test_dl10_auth_expired_without_continuous_exits_5(tmp_path):
    expired = {"result": "Failed to authenticate: this login reached its time limit", "is_error": True}
    p, calls, _ = run_dev_loop(tmp_path, [expired, _res("idle")])
    assert p.returncode == 5 and len(calls) == 1
```

`PARK_MAX_CHECKS` cuenta por aparcamiento: el aparcamiento por `auth` tiene su propio contador.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/pytest tests/test_harness_dev_loop.py -q -k "auth"`
Expected: FAIL.

- [ ] **Step 3: Implement** en `dev_loop.sh` la función `park_auth()`, junto a `park()`. Ojo con bash 3.2:
  `${var}` delante de caracteres no ASCII (lo vigila un test que ya existe).

- [ ] **Step 4: Run** todo `tests/test_harness_dev_loop.py` y el gate completo; expected: PASS.

- [ ] **Step 5: Commit**: `harness: dev_loop aparca ante la sesión caducada y reanuda al volver a valer`

---

### Task 5: `claude` falso con guion por elemento y duración

**Files:**
- Modify: `tests/fakes/fake_claude.py`
- Test: `tests/test_harness_lanes.py` (sólo el test del simulador)

**Interfaces:**
- Produces:
  - si el JSON de `FAKE_CLAUDE_SCENARIO` es un **dict**, la clave es el valor que sigue a `--item` dentro del
    prompt (`argv` tras `-p`, con el formato `/sprint next --item X --row R`), y cada clave tiene su propia lista
    con su propio contador (`counter-<clave>`). Si es una lista, se comporta como hoy;
  - un campo nuevo, `sleep_s` (float), que hace `time.sleep` antes de emitir el `result`. Simula una sesión larga
    para ver el solape entre carriles;
  - `calls.jsonl` añade `start` y `end` (`time.time()`) en cada llamada.

- [ ] **Step 1: Write the failing test** `test_fake_claude_keyed_scenario`: dos invocaciones con `--item T-1` y
  `--item T-2` consumen cada una su propia lista; `sleep_s=0.2` hace que `end - start >= 0.2`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_harness_lanes.py -q -k fake`; expected: FAIL.
- [ ] **Step 3: Implement**. Las pruebas existentes de `dev_loop.sh` no deben cambiar.
- [ ] **Step 4: Run** `tests/test_harness_dev_loop.py` y `tests/test_harness_lanes.py`; expected: PASS.
- [ ] **Step 5: Commit**: `harness: claude simulado con guion por elemento y duración`

---

### Task 6: `lanes.py setup` y `status`, los carriles

**Files:**
- Create: `scripts/harness/lanes.py` (CLI con subcomandos `setup`, `status` y `run`; `run` llega en la tarea 7)
- Test: `tests/test_harness_lanes.py`

**Interfaces:**
- Consumes: `hl.lanes_config`, `hl.load_config`, `hl.ROOT`.
- Produces:
  - `lanes_root(root: Path, cfg: dict) -> Path`: `cfg.lanes.root` o, si está vacío,
    `root.parent / f"{root.name}-lanes"`.
  - `lane_path(root: Path, cfg: dict, k: int) -> Path`: `lanes_root(...) / f"lane-{k}"`.
  - `venv_commands(lane: Path) -> list[list[str]]`:
    `[["python3", "-m", "venv", str(lane/".venv")], [str(lane/".venv/bin/pip"), "install", "-q", "-e", ".[dev]"]]`,
    ejecutadas con `cwd=lane`.
  - `ensure_lane(root: Path, lane: Path, install: bool) -> str`:
    - si no existe, `git worktree add --detach <lane> origin/main` y, con `install`, `venv_commands`;
    - si existe y tiene cambios rastreados, `git stash push -m "harness: carril <nombre> sucio <fecha>"`;
    - después, `git fetch -q origin main` y `git switch --detach origin/main`;
    - devuelve `"created"`, `"repaired"` u `"ok"`.
  - CLI:
    - `lanes.py setup [--count N] [--skip-install]`;
    - `lanes.py status`: una línea por carril con su HEAD, su rama y si está sucio.

- [ ] **Step 1: Write the failing tests** (repo temporal con un origen bare; reutiliza `init_repo` y `git` de
  `harness_fakes`):

```python
def test_setup_creates_detached_lanes_outside_repo(tmp_path)   # 2 carriles en <tmp>/repo-lanes/lane-1..2, HEAD = origin/main y detached
def test_setup_repairs_dirty_lane(tmp_path)                    # carril con cambio rastreado y rama task/T-1 -> stash "carril lane-1 sucio", detached
def test_setup_never_touches_untracked(tmp_path)               # fichero no rastreado sigue ahí
def test_venv_commands_use_lane_paths(tmp_path)                # las rutas de pip y del venv están bajo el carril; cwd=lane
def test_lanes_root_from_config(tmp_path)                      # root vacío -> <padre>/<nombre>-lanes; root dado -> ese
```

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_harness_lanes.py -q -k "setup or venv or root"`; expected:
  FAIL.
- [ ] **Step 3: Implement** con `subprocess.run(check=True)` y `git -C <ruta>`, sin `cd`.
- [ ] **Step 4: Run** los tests y el gate completo; expected: PASS.
- [ ] **Step 5: Commit**: `harness: lanes.py setup/status con worktrees y venv por carril`

---

### Task 7: `lanes.py run`, el repartidor

**Files:**
- Modify: `scripts/harness/lanes.py`
- Test: `tests/test_harness_lanes.py`

**Interfaces:**
- Consumes:
  - de `lanes_core`: `expand`, `assign`, `DispatchState`, `item_fingerprints`, `global_fingerprint` y
    `classify_log`;
  - de la tarea 6: `ensure_lane` y `lane_path`;
  - `sprint_lock.acquire`, `sprint_lock.heartbeat` y `sprint_lock.release`, con `LOCK` de la carpeta principal;
  - `ledger.append_row(path, step, verdict, log_path)`, con `step = f"L{k}:{n}"`.
- Produces: `lanes.py run [--count N] [--allow TAGS]`, con dos ganchos de prueba:
  - `SNAPSHOT_CMD`: orden que imprime el JSON de la foto; por defecto `.venv/bin/python scripts/harness/snapshot.py
    --json [--allow …]`;
  - `AUTH_PROBE_CMD`: como en la tarea 4.

  Códigos de salida:

  | Código | Cuándo |
  |---|---|
  | 0 | STOP |
  | 1 | error de arranque |
  | 3 | presupuesto semanal |
  | 4 | `PARK_MAX_CHECKS` agotado |
  | 6 | bloqueo ocupado |

**Bucle** (cada `POLL` s, o antes si termina un carril; usa `Popen.poll()`):

1. Si existe `.harness/STOP`: deja de lanzar, espera a los carriles en curso, libera el bloqueo y sale con 0.
2. Latido del bloqueo. Si devuelve `not-owner`, sale con 6 sin liberar.
3. Recoge los carriles que hayan terminado:
   - pasa `classify_log`;
   - apunta la fila en el ledger;
   - stash de restos en el carril y `ensure_lane(..., install=False)`;
   - escribe en el log `L<k> RESULT: …`.
   - Según el veredicto:
     - `limit`: `st.paused_until = reset + 60`, o `now + LIMIT_SLEEP`.
     - `auth`: aparcamiento de sesión, que espera a que `AUTH_PROBE_CMD` salga con 0.
     - `blocked` o `failed`: suma 1 al contador de la tarea.
       - Al llegar a `MAX_FAILS` sin que cambie su huella, se aparta: `st.parked[tarea] = fp`.
       - Se notifica una vez, con el `RESULT`.
     - `ok`, `waiting` o `stale`: el contador vuelve a 0.
     - Si el paso fue un merge, `st.hold = True`.
4. Toma la foto con `SNAPSHOT_CMD`. Si falla, lo anota, no asigna nada en esta vuelta y la cuenta como sin avance.
   - Las de paso (1, 4 y 13b) se ejecutan con su script (`pr_labels.py`) en la carpeta principal.
   - `st.hold = facts.base.inProgress`.
5. Asigna con `assign(...)`. Para cada asignación:
   - `ensure_lane(install=False)`;
   - `Popen(["claude", "-p", f"/sprint next --item {item} --row {row}" + allow, "--permission-mode", …,
     "--output-format", "stream-json", "--verbose"] + model, cwd=lane, stdout=log)`;
   - el log va en `.harness/logs/<AAAAmmdd-HHMMSS>-lane<k>-<fila>-<item>.jsonl`.
6. Comprueba si hay que aparcar todo: sin carriles en curso y sin nada asignado durante `stallRounds` vueltas
   seguidas con la misma huella global.
   - Aparca escribiendo `.harness/BLOCKED.md` con, por cada tarea, su último `RESULT` y si está apartada.
   - Lo notifica.
   - Cada `PARK_SLEEP` vuelve a tomar la foto y reanuda cuando cambia la huella.
7. Matar carriles colgados: un `Popen` que pase de `ITER_TIMEOUT` recibe INT, KILL a los 10 s, y el paso cuenta
   como `failed`.

**Notificación:** la misma lógica que `notify()` de `dev_loop.sh` (`NOTIFY_CMD`, `osascript` y `NTFY_TOPIC`). Un
fallo al notificar se anota y nunca para el bucle.

- [ ] **Step 1: Write the failing tests.** Cada uno usa un repo temporal con origen, carriles creados con
  `--skip-install`, `SNAPSHOT_CMD` con una secuencia de fotos en un fichero (el índice avanza en cada llamada y
  se queda en la última), el `claude` falso de la tarea 5 con guion por elemento, y `POLL=0.05`, `PARK_SLEEP=0.05`
  y `PARK_MAX_CHECKS=1`:

```python
def test_two_tasks_run_in_parallel(tmp_path)          # dos 21 con sleep_s=0.5: los intervalos [start, end] de calls.jsonl se solapan; cwd distintos
def test_prompt_carries_item_and_row(tmp_path)        # argv tiene "/sprint next --item T-1 --row 21"
def test_barrier_waits_for_running_lane(tmp_path)     # foto con 19 sobre T-1 en curso y después 22: la 22 empieza después del end de T-1
def test_merge_holds_new_launches_while_base_ci(tmp_path)  # tras 15, fotos con base.inProgress=True: no se lanza nada hasta inProgress=False
def test_stuck_item_parked_others_continue(tmp_path)  # T-1 blocked x2 con la misma huella -> 1 aviso, T-1 no vuelve a lanzarse; T-2 sigue
def test_all_waiting_parks_and_resumes(tmp_path)      # fotos sólo con 23 -> aparca con aviso; foto nueva con 21 -> "reanudado" y lanza
def test_usage_limit_pauses_launches(tmp_path)        # limit en T-1 -> no se lanza nada hasta paused_until (fake time no; LIMIT_SLEEP=0.2 y sleep real corto)
def test_auth_expired_parks_until_probe_ok(tmp_path)  # como test_c9, con lanes
def test_lock_held_refuses_to_start(tmp_path)         # sprint.lock vivo en la carpeta principal -> exit 6, sin llamadas a claude
def test_snapshot_failure_does_not_crash(tmp_path)    # SNAPSHOT_CMD sale con 1 dos veces y luego da una foto válida -> sigue y lanza
def test_sigint_forwards_and_releases_lock(tmp_path)  # INT con un carril en curso (sleep_s=5) -> el hijo muere, el lock desaparece, exit 130 o 0, el worktree sigue
def test_timeout_frees_lane(tmp_path)                 # ITER_TIMEOUT=1 y sleep_s=5 -> failed, el carril vuelve a quedar libre
def test_run_detaches_main_folder(tmp_path)           # carpeta principal en task/T-1 sin cambios -> detached al arrancar; con cambios -> exit 1
def test_lane_back_to_detached_after_step(tmp_path)   # el simulado hace git switch -c task/T-1 en su cwd; al acabar, el carril está detached
def test_ledger_rows_per_lane_step(tmp_path)          # step "L1:1", "L2:1"…, veredictos correctos
```

  Para `test_lane_back_to_detached_after_step`, `fake_claude` gana un campo `run`: una lista de órdenes que se
  ejecutan en `cwd`. Añádelo en esta tarea.

- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_harness_lanes.py -q`; expected: FAIL.
- [ ] **Step 3: Implement** `run` en `lanes.py` siguiendo el bucle de arriba. El control de procesos va en una
  clase `LaneProc(k, cand, popen, started, log)`. La señal SIGINT tiene un manejador que marca la salida y reenvía
  INT a los hijos.
- [ ] **Step 4: Run** los tests (deben tardar menos de 60 s en total) y el gate completo; expected: PASS.
- [ ] **Step 5: Commit**: `harness: lanes.py run, repartidor de carriles paralelos`

---

### Task 8: `/sprint next --item --row` y documentación

**Files:**
- Modify: `.claude/commands/sprint.md`:
  - el `argument-hint` gana `next [--item X --row R]`;
  - el paso 0 y la «Foto» ganan una sección «Con `--item`».
- Modify: `docs/harness/METHODOLOGY.md`, en la sección de límites o del bucle, y `CLAUDE.md`, en la tabla de
  comandos: cómo lanzar los carriles.

**Contenido exacto de la sección «Con `--item`» en `sprint.md`:**

> Con `--item X --row R` (lo usa `scripts/harness/lanes.py`): toma la foto y busca en `actions` la fila `R` cuyos
> `items` (o `allItems` en la 21) contengan `X`. Si está, ejecuta exactamente esa acción sobre `X` y nada más. Si
> no está, porque la foto ya no la pide, termina sin hacer nada con
> `RESULT: R <acción> X — stale — la foto ya no la pide`. Nunca elijas otra fila ni otro elemento. El bloqueo del
> paso 0 es el de tu carpeta (el carril).

**En `CLAUDE.md`**, una línea nueva en el bloque de comandos:
`.venv/bin/python scripts/harness/lanes.py setup` y `.venv/bin/python scripts/harness/lanes.py run`.

- [ ] **Step 1: Edit** los tres ficheros.
- [ ] **Step 2: Verify**: `.venv/bin/python scripts/harness/doctor.py --offline` sin FAIL (comprueba las rutas de
  CLAUDE.md y los comandos), y el gate completo en verde.
- [ ] **Step 3: Commit**: `harness: /sprint acepta --item/--row y docs de carriles`

---

## Entrega

PR de `harness/carriles-paralelos` contra `main`, con la spec y este plan. Lo mergea el usuario a mano, como el
#57. El usuario hace el push y crea el PR con `gh pr create` (`ship_pr.py` sólo acepta ramas de tarea o de docs).
Después:

```bash
.venv/bin/python scripts/harness/lanes.py setup
```

```bash
.venv/bin/python scripts/harness/lanes.py run
```
