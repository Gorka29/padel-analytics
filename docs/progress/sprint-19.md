# Sprint 19 — cierre

## 2026-12-10 — Cierre (PO)

- **Fechas:** 2026-12-09 → 2026-12-16. Se cierra el 2026-12-10, antes de tiempo, porque no queda ninguna tarea abierta.
  Las siete están en `main` (cinco `[x]` y dos `[~]`). El último merge es 221fc67 (PR #102), con `main` en verde.
- **Objetivo:** el primer B-02 de tracking con datos reales (T-132) y la asociación por apariencia probada en
  `padel.sim` (T-009). Mientras las dos esperaban al usuario, el sprint siguió con trabajo que no necesitaba a nadie
  (groom 2): T-236, T-237, T-239 y T-238.
  **Cumplido en parte.** El B-02 está medido, pero su control no llega por un problema de los datos, y lo cierra T-240.
  La apariencia está implementada y apagada por defecto. Todo el trabajo sin humano entró.
- **Hecho** (cifras de `docs/progress/T-XXX.md`):
  - **T-242** `[x]` (PR #98). El CI de `main` estaba en rojo por `test_two_tasks_run_in_parallel`. La causa era la
    fijación del test (una foto que no cambiaba tras recoger un paso), no el repartidor. Con la fijación vieja el test
    nuevo falla 5/5. Con el arreglo, 50/50 en reposo y 50/50 con 4 procesos al 100 %.
  - **T-239** `[x]` (PR #96). `stop_group` ya no aborta con `EPERM` y no da por parado un grupo vivo. Contra el código
    viejo fallan los 5 tests SC2–SC6. El fallo original no se reprodujo en 800 ejecuciones (400 con 10 y 400 con 20
    procesos ocupando CPU), y así se declara.
  - **T-238** `[x]` (PR #95). El tope de SC14 tiene ahora margen. Con la fijación antigua el test pasa 0/5 (5/5
    `failed`/`budget`). Con la nueva, 50/50 con 0, 4 y 10 procesos ocupando CPU. El margen es de 103× con 4 procesos
    (umbral ≥ 10×).
  - **T-236** `[x]` (PR #97). La guarda de coherencia queda encendida por defecto, y `neigh`/`mirror` L=3 siguen igual
    que en `main` (A/B neigh 33/4 y 33/4; mirror 36/3 y 26/34).

    | Medida | Antes | Después | Umbral |
    |---|---|---|---|
    | `--false 20 8-23 outliers=3` (falsas / buenas anuladas) | 19 / 132 | 5 / 60 | ≤ 5 / ≤ 60 |
    | `burst_short --outliers 2 --n-runs 300` | 17/163/97 | 7/159/92 | ≤ 7/159/92 |
    | `burst_short` (3 outliers) | 7/139/64 | 7/139/64 | ≤ 7/139/64 |
    | `power` (c) / reserva | 28/42/50 / 19/29/33 | igual | ≥ 28/42/50 / ≥ 19/29/33 |
    | CPU (`20 0 2 5 7` / `20 7 outliers=3`) | — | 1,01× / 0,97× | ≤ 1,05× |

    Las 15 salidas de `burst_eval` salen idénticas a `main`.
  - **T-237** `[x]` (PR #102). `_peaks` desempata de forma estable (`kind="stable"`). SC2 y SC3 dan las mismas cifras
    en macOS y en el CI de Linux (Python 3.11 con numpy 2.4.6, y 3.13 con 2.5.5), así que el resultado ya no depende
    de la plataforma.

    | Medida | Antes | Después | Umbral (groom 2) |
    |---|---|---|---|
    | `power` 100–103 / 104–107 | 28/42/50 / 19/29/33 | 28/40/50 / 18/29/34 | ≥ 28/40/48 / ≥ 17/27/31 |
    | Suma L5+L7+L10, semillas 100–111 | 302 | 295 | ≥ 293 |
    | `burst_eval` (total de las 15 salidas): aciertos / de más | 4193 / 2478 | 4185 / 2457 (0,998× / 0,992×) | ≥ 0,99× / ≤ 1,01× |
    | CPU `20 0 2 5 7` | 0,141 s/golpe | 0,150 s/golpe | 1,064× ≤ 1,08× |
    | `burst_short` 3 / 2 outliers | 7/139/64 / 7/159/92 | 6/138/62 / 7/158/92 | no peor |

    En cada salida de `burst_eval`, la que más pierde es mirror 36-47 (−10 aciertos) y la que más eventos de más suma es
    neigh 36-47 (+11). Las dos quedan dentro de ±12.
  - **Efecto en T-229:** pasa de `[~]` a `[x]` en este PR. Su `[~]` esperaba a que T-236 cumpliera (a) y (g2) con la
    guarda encendida por defecto, y los cumple: 5/60 ≤ 10/114 y 7/159/92 ≤ 12/163/97.
- **No hecho y por qué:**
  - **T-132** `[~]` (PR #99, c52858d; el PR #89 se cerró sin merge). El B-02 sobre PT100 está medido:
    - Manifiesto congelado (sin pHash, porque no hay vídeo).
    - Nuestro tracker y trackers-ByteTrack (`trackers==2.7.1` en el venv aislado) en 3 niveles y 2 clips: 14 JSON
      generados con el árbol limpio, y dos `score` dan los 14 idénticos byte a byte.
    - IDF1 con todos los fotogramas y `b_y` = 20 (cero / medio / fuerte):

      | Tracker | FinalF_1 | FinalM_1 |
      |---|---|---|
      | Nuestro tracker | 0,340 / 0,315 / 0,292 | 0,344 / 0,346 / 0,310 |
      | trackers-ByteTrack | 0,050 / 0,045 / 0,020 | 0,080 / 0,053 / 0,024 |

    El control (f), IDF1 `[excl15]` a nivel cero ≥ 0,95, no se cumple: da 0,341 en F y 0,344 en M. La causa está en
    los datos. La GT tiene saltos de más de 1,5 m/f (77 en F y 98 en M) y con ellos la identidad global es arbitraria.
    Medido por tramos continuos, da 0,989 en F y 0,987 en M. Por eso estas cifras **no miden la calidad del tracker ni
    sirven para ordenar trackers**, y así lo avisa `BASELINE_RESULTS.md`. El usuario decidió mergear `[~]`, y el `[x]`
    llega con T-240.
  - **T-009** `[~]` (PR #100, 91fdd1e). La apariencia está implementada y queda apagada (`appearance=False`):
    - (c): en `cruce_ocluido` 2 px, los casos con error real (`origen`) pasan de 1/20 a 0/20.
    - (d): en «coinciden» 2 px, `origen` pasa de 16/20 a 0/20.
    - SC1: el descriptor suelto acierta el 81,4 % de las veces.
    - CPU: 1,30× (umbral ≤ 2×).

    El control (e), con descriptores engañosos, no se cumple: `cruce_ocluido` 2 px sube de 5/20 a 6/20 casos. Ningún
    peso probado (1,0 / 1,5 / 2,0 / 3,0) cumple (c) y (e) a la vez. Las revisiones dejaron dos tareas nuevas: T-244
    (un descriptor simulado más realista, que decide si la apariencia merece la pena) y T-243 (modos de fallo, con
    `#hold`). **Ninguna de las dos tiene casilla** porque les falta la clave de Jira.
- **CI:** `main` en verde en 221fc67.
- **Lecciones:**
  - Un umbral por celda sobre 15 salidas de 10 celdas cada una (150 comparaciones) falla por ruido. Pasó en SC7 de
    T-237, que se rehízo con un umbral agregado más una tolerancia por salida. Desde ahora esa es la regla para «no
    peor que `main`» en `burst_eval` (se aplica ya a T-233).
  - Cuando una tarea se cierra `[~]` con su `[x]` condicionado a otra, quien depende de ella no puede llevarla en
    `deps`. Hay que escribir la dependencia sobre la tarea que trae el código: se hizo con T-229 → T-236 y hoy con
    T-009 → T-243/T-244.
  - Cada tarea que entra cambia la base de las siguientes. T-237 bajó (c) de 28/42/50 a 28/40/50, y el criterio de T-233
    ya no se podía cumplir tal como estaba escrito. Al planificar hay que comprobar los umbrales contra las cifras de
    `main`.

## Sprint 20 — plan

- **Fechas:** 2026-12-10 → 2026-12-17.
- **Objetivo:** cerrar el B-02 de tracking con datos reales y devolver los datos buenos que la limpieza de pelota anula
  en tramos cortos.
- **Tareas**, en orden. Son independientes (ficheros distintos), así que pueden ir en carriles paralelos:
  1. **T-240.** IDF1/HOTA/IDsw con biyección por tramo continuo de la GT, con IC95 por bootstrap por bloques de 900 f,
     para los 2 trackers × 3 niveles × 2 clips. El control es IDF1 por tramos `[excl15]` a nivel cero ≥ 0,95 por clip.
     Los FP simulados caen también dentro de pista. Todo en CPU, sin vídeo y sin tocar `src/padel/tracking/`. Al
     cerrarse, marca también T-132 `[x]`. La precisión de esta fecha en el ROADMAP confirma que la condición de entrada
     se cumple (el código de T-132 está en `main` por el PR #99), dice qué hacer con los datos (si no hay red: `[~]`
     con `#data`) y añade un control negativo de la métrica por tramos.
  2. **T-233.** Las buenas anuladas de `burst_short` tienen que bajar de las de `main` al partir: 6 con 3 outliers y 7
     con 2 outliers en 221fc67. A la vez, perdidos y eventos de más no pueden subir, y no puede empeorar nada frente a
     `main`: `power` celda a celda, `--false`, (b) y (f2) de T-228, las 15 salidas de `burst_eval` con la regla
     agregada de T-237, y la CPU (≤ 1,05×). Los umbrales se han reescrito sobre la base actual, porque los del alta ya
     no se podían cumplir.
- **Por qué sólo dos** (el mínimo habitual es tres): son las únicas elegibles. `backlog.py summary`, con este PR (T-229 ya `[x]`),
  da hechas=70, pendientes=50, bloqueadas=6 y sólo estas dos elegibles. Todo lo demás:
  - **T-244 y T-243:** sin casilla porque les falta la clave de Jira. Además, T-243 lleva `#hold`.
  - **T-241:** depende de T-134 (`#gpu`). Llevaba también T-009, que se queda `[~]`; con este PR su línea pasa a
    `deps: T-002, T-134` (ver su precisión en el ROADMAP), así que sólo la frena T-134.
  - **T-039:** `#data`, espera al mocap de PadelVic.
  - **T-047:** depende de T-100 (`[~]`, `#human`).
  - **T-216 y T-224:** esperan vídeo real.
  - **El resto:** lleva `#human`, `#hold`, `#gpu` o `#data`.

  No se ha permitido ninguna etiqueta con `--allow`. Si llega la clave de T-244, el PO la mete en este sprint en un
  groom, detrás de T-240 (toca `tests/player_scenarios.py` y el barrido de jugadores, sin solaparse con T-233).

## Para el usuario

- **Claves de Jira para T-244 y T-243** (`/sync-jira` o a mano, y luego en `docs/harness/jira_map.json`). Con la de
  T-244 entra en el sprint 20 una tercera tarea sin humano. Es la que dirá si vale la pena encender la apariencia de
  T-009. Sus líneas llevarán `deps: T-002` (ver la precisión en el ROADMAP).
- **PadelVic:** descargar el mocap Xsens (BVH) o autorizar que lo descargue el equipo. Desbloquea T-039, y con T-134
  (GPU) también T-241 (su línea ya no lleva T-009 en `deps`: se cambió por T-002 en este PR).
- Siguen abiertas las acciones de los sprints 16 a 18:
  - descongelar `#hold` o permitirlo con `--allow hold` (la mayor parte de la fase de estadísticas está congelada);
  - T-227 y las evidencias de T-162 (GPU);
  - grabar partidos (T-204 y T-120);
  - confirmar que SCRUM-123 es T-231.
