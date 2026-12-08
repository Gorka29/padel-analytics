# Sprint 15 — cierre

## 2026-12-08 — Cierre (PO)

- **Fechas:** 2026-12-07 → 2026-12-14. Se cierra el 2026-12-08, antes de tiempo, porque ya no le queda ninguna tarea
  abierta: T-230 está `[x]` en `main` (PR #71, merge 78bee9d el 2026-12-08, cabeza 637eb91).
- **Objetivo:** comprobar con `padel.sim` que el suelo `burst_cap_min_valid` de T-219 no anula datos reales en tramos
  cortos (16–32 válidas), con un tope duro si hacía falta. **Cumplido por la rama (b):** el suelo no empeora ninguna de
  las tres cifras en el escenario del criterio, así que no hizo falta el tope. Todas las cifras son de `padel.sim`;
  ninguna sale de vídeo real.
- **Hecho:**
  - **T-230** (PR #71). Contiene el escenario `short_run_case` (`tests/ball_scenarios.py`), el script
    `scripts/experiments/ball_events_burst_short.py` y dos tests del gate (SC3 y SC4). `src/` no cambia
    (`git diff aa51a94 -- src` vacío). Cifras de `docs/progress/T-230.md`, con 200 tramos y 325 golpes, `n_valid`
    16–32, 600 outliers inyectados y 486 eventos reales:

    | Configuración | Buenas anuladas | Perdidos (botes+paredes) | De más | Cajas |
    |---|---|---|---|---|
    | `burst_cap_min_valid=0` | 0 | 139 (58+81) | 64 | 1 |
    | Por defecto (suelo 48) | 0 | 139 (58+81) | 64 | 1 |

    - Ningún tramo cambia. Dos ejecuciones (`--jobs 4` y `--jobs 2`) dan la misma salida (`cmp` sin diferencias).
    - El test SC4 es un alfiler de regresión: el tramo `i=59` (27 válidas) tiene la caja (22, 24], que pasa la
      selección con las dos configuraciones. También pasa en `main`, porque no hay cambio de comportamiento.
  - **Fuera del sprint:** el harness ya espera el CI de un PR en lugar de aparcarse (PR #72, 079d81e).
- **No hecho:** nada del sprint. T-228 no entró porque, por diseño del plan, sólo entraba al cerrarse T-230. Entra en
  el sprint 16.
- **Límite de la medida (lo dice el propio diario):** con 3 outliers por tramo, `_find_bursts` propone 1 caja en 200
  tramos, así que el suelo casi no tiene ocasión de actuar. «Iguales» no prueba nada más allá de este escenario. En la
  sensibilidad informativa (SC6), con `--outliers 2 --n-runs 300` sí hay un caso en que el suelo empeora las tres
  cifras: el tramo `i=278` (31 válidas, caja (22, 30] con 7 buenas). Con `burst_cap_min_valid=0` frente a los valores
  por defecto: buenas anuladas 5 / 12, perdidos 161 / 163 y eventos de más 94 / 97. Según el diario, un tope por cuentas no lo arregla sin romper
  (f1) de T-219. Se recoge en T-229 (ver abajo).
- **CI:** `main` en verde en 78bee9d (base del repartidor).
- **Lecciones:**
  - Fijar «(b) si no empeora, se cierra con la medida» evitó escribir código que no hacía falta. A cambio, el oráculo
    tiene que ejercitar el mecanismo: aquí lo ejercitó poco, y la sensibilidad lo sacó a la luz.
  - Meter una sola tarea en el sprint y la siguiente al cerrarse esa respetó la dependencia en `ball_events.py` sin
    choques de PR.

## Sprint 16 — plan

- **Fechas:** 2026-12-08 → 2026-12-15.
- **Objetivo:** grado 3 en `_find_bursts` (T-228, mecanismo A del diseño de T-219, interruptor `burst_cubic_guard`).
  Quita las cajas falsas del cúbico y recupera potencia con huecos sin deshacer T-219, T-223, T-224 ni T-230.
  «Antes» = `main` en 78bee9d. Cuando T-228 se cierre (`[x]` o `[~]`), el PO mete T-229 en el sprint, porque depende
  de ella. Sin GPU ni datos.
- **Tareas:** T-228. Es la única elegible: T-229 depende de T-228, y el resto del backlog lleva etiquetas bloqueantes
  o depende de tareas que las llevan. No se ha permitido ninguna con `--allow`.
- **Precisiones al criterio** (en el ROADMAP):
  - T-228 fija su «antes» en 78bee9d y añade (g): no empeorar las cifras de T-230 en tramos cortos.
  - T-229 añade (g): medir y no empeorar el caso `--outliers 2` (`i=278`) que destapó T-230.

## Para el usuario

Nada nuevo bloquea este sprint. Siguen abiertas las mismas acciones del cierre del sprint 14:

- Descongelar `#hold` (T-010, T-020, T-027, T-029, T-034, T-038) o permitirlo con `--allow hold`. Sin eso, al acabar
  T-228 y T-229 no queda trabajo autónomo.
- T-227 (pod al Network Volume), las evidencias de T-162, la prueba de T-221 pasadas 12 h, y grabar partidos
  (T-204 y T-120; T-120 reabre T-224).
- Confirmar que SCRUM-123 corresponde a T-231.
