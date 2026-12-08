# Sprint 16 — cierre

## 2026-12-08 — Cierre (PO)

- **Fechas:** 2026-12-08 → 2026-12-15. Se cierra el 2026-12-08, antes de tiempo, porque ya no le queda ninguna tarea
  abierta: T-228 está `[x]` en `main` (PR #77, merge bbba509, cabeza c4c93ee/6571394).
- **Objetivo:** grado 3 en `_find_bursts` (T-228, mecanismo A de T-219, interruptor `burst_cubic_guard`). Debía quitar
  las cajas falsas del cúbico y recuperar potencia con huecos sin deshacer T-219, T-223, T-224 ni T-230. «Antes» =
  78bee9d. **Cumplido**, con dos cifras en el límite (ver abajo). Todas las cifras son de `padel.sim`; ninguna sale de
  vídeo real.
- **Hecho:**
  - **T-228** (PR #77). Contiene `EventParams.burst_cubic_guard` (por defecto activo), `burst_subframe_min_frames=6` y
    `burst_sigma_tol=1.5`, la guarda en `_find_bursts` (σ local, σ_b y control de dos contactos con fracciones de
    fotograma), `--false` en `ball_events_burst_count.py`, `--seeds` en `ball_events_burst_power.py` y los tests SC2,
    SC10, SC11 y SC12. Cifras de `docs/progress/T-228.md`:

    | Criterio | Antes (78bee9d) | Después (c4c93ee) | Umbral |
    |---|---|---|---|
    | (a) falsas, nominal 16–99 | 3 (d383107: 2) | 1 | ≤ 2 |
    | (a) falsas, `noise_px=0.3` / `friction=(0.7,0.9)` 8–39 | 3 / 1 | 0 / 0 | 0 / 0 |
    | (a) `outliers=3` 8–23, cajas / falsas / buenas anuladas | 58 / 19 / 114 | 72 / 19 / 132 | falsas ≤ 19 |
    | (b) falsas, nominal 0–15 | 0 | 0 | 0 |
    | (c) potencia L=5/7/10 (semillas 100–103) | 16/30/40 | 28/42/50 | ≥ 27/42/48 |
    | (c) reserva 104–107 | 15/20/24 | 19/29/33 | ≥ `main` |
    | (f2) `trim` 32/34 f, `--drop 0.1` y 0 | 13/26, 41/34, 12/34, L7 59 | 79/79 en las cuatro | ≥ 30/42, 46/55, 57/59, 73 |
    | (g) 3 outliers: buenas anuladas / perdidos / de más | 0 / 139 / 64 | 7 / 139 / 64 | ≤ 7 / 139 / 64 |
    | (g) 2 outliers, 300 tramos | 12 / 163 / 97 | 17 / 163 / 97 | ≤ 17 / 163 / 97 |
    | (e) CPU por golpe, `20 0 2 5 7` / `20 7 outliers=3` | 0,142 / 1,005 s | 0,140 / 0,911 s | ≤ 1,05× |

    - (d): ninguna de las 15 salidas de `ball_events_burst_eval.py` baja de aciertos ni sube de eventos de más; ocho
      celdas mejoran (p. ej. A L=5 en 0–11: eventos de más 4 → 0). `ball_events_eval.py` sale idéntico en botes,
      paredes y FP (`bounce_recall` 0,974, `wall_recall` 0,962).
    - Los topes de (g) se subieron en el groom del sprint 16 (opción 1 del diseño: entregar la V2 sin ajustar a la vista
      de (g)) y su devolución pasa a T-229.
  - **Fuera del sprint:** alta de T-232 (PR #74 y #76), un test de `gpuq` que falló una vez en el gate.
- **No hecho:** nada del sprint. T-229 no entró porque, por diseño del plan, sólo entraba al cerrarse T-228. Entra en
  el sprint 17.
- **Límites de la medida (los dice el propio diario):**
  - (c) L=7 (42) y (g) buenas anuladas (7 y 17) están exactamente en el umbral, porque el umbral es la precriba. Cualquier
    caja nueva entre outliers los rompe.
  - `burst_sigma_tol=1,5` se eligió viendo (c). La reserva 104–107 no distingue 1,5 de 2,0, así que no hay evidencia
    independiente.
  - La CPU es del equipo de desarrollo, no de CI.
  - En `outliers=3` 8–23 las falsas no bajan (19 = 19) y hay 18 buenas anuladas más. Es la familia de T-229.
- **CI:** `main` en verde en bbba509.
- **Lecciones:**
  - Fijar el «antes» en un SHA (78bee9d) y medirlo cargando el módulo de ese SHA evitó que la referencia se moviera
    entre tareas encadenadas.
  - Subir un tope en el groom para no bloquear una mejora clara obliga a escribir la deuda en la tarea siguiente con
    cifras; se ha hecho en T-229.

## Sprint 17 — plan

- **Fechas:** 2026-12-08 → 2026-12-15.
- **Objetivo:** quitar las cajas de 3 f entre outliers aislados (T-229) y devolver los datos buenos que T-228 anula en
  tramos cortos, sin perder (b), (c), (d) ni (f2) de T-228. En paralelo, estabilizar el test intermitente
  `test_sc7b_filas_de_ayer_no_cuentan` de `gpuq` (T-232) para que el gate sea fiable. Sin GPU ni datos.
- **Tareas, en orden:**
  1. **T-229.** Prioridad del producto: cierra la deuda que dejó T-228 en (g).
  2. **T-232.** Independiente: toca `gpuq` y sus tests, no `ball_events.py`, así que puede ir en otro carril sin
     choques de PR.
- Son las dos únicas elegibles. El resto del backlog lleva etiquetas bloqueantes o depende de tareas que las llevan. No
  se ha permitido ninguna con `--allow`.
- **Precisiones al criterio** (en el ROADMAP): T-229 lleva ahora los umbrales en cifras, sacados de
  `docs/progress/T-228.md`. En (a), falsas ≤ d383107 medida en el diario (precriba 10) y buenas anuladas ≤ 114. (b),
  (c), (f2), (d) y la CPU se comparan con bbba509. (g) sigue con «antes» 78bee9d. T-232 ya era medible y no cambia.

## Para el usuario

Nada bloquea este sprint. Siguen abiertas las mismas acciones del cierre del sprint 14:

- Descongelar `#hold` (T-010, T-020, T-027, T-029, T-034, T-038) o permitirlo con `--allow hold`. Sin eso, cuando
  terminen T-229 y T-232 no queda trabajo autónomo.
- T-227 (pod al Network Volume), las evidencias de T-162, la prueba de T-221 pasadas 12 h, y grabar partidos
  (T-204 y T-120; T-120 reabre T-224).
- Confirmar que SCRUM-123 corresponde a T-231.
