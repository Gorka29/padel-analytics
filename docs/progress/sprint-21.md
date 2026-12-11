# Sprint 21 — cierre

## 2026-12-11 — Cierre (PO)

- **Fechas:** 2026-12-10 → 2026-12-17. Se cierra el 2026-12-11, antes de tiempo, porque su única tarea está en `main`
  con `[x]`: T-244 por el PR #108 (merge 472087b). `main` está en verde (CI de 0565ce3, merge del PR #110).
- **Objetivo:** decidir con un descriptor simulado realista si la asociación por apariencia de T-009 merece la pena.
  **Cumplido.** La regla (b2), medida por QA en la reserva 20–59 (la que vale por (d1)), dice **«merece la pena»**.
- **Hecho** (cifras de `docs/progress/T-244.md`):
  - **T-244** `[x]` (PR #108). Modo `contaminado` de los descriptores simulados: radio de vecino 0,7 m, peso de
    mezcla 0,35, rachas de 0,3 s con hueco de 0,1 s y componente común por pareja rho = 0,6.
    - (a1) Control de identidad: con peso 0 y rho 0 da `==` lo mismo que `ruidosos`. Dos ejecuciones del barrido son
      idénticas byte a byte, y `ruidosos` coincide con `main` d1a073d (`diff` vacío).
    - (a2) Acierto del descriptor suelto: **62,5 %** con vecino a < 0,7 m frente a **76,3 %** en el resto. La diferencia
      es de **13,8 puntos** (umbral ≥ 10).
    - (d) Recalibración: ninguna combinación de la rejilla cumple (b2) en 0–19. Se elige `appearance_sep_lo` = 0,2 y
      `swap_min_mean` = 0,2, la mejor que pasa el control de no informativos. La suma de casos con `origen` baja de
      4,375 a 3,500, y la de fotogramas de 177,8 a 83,5. Los valores por defecto del código no cambian.
    - (b2) en 0–19 con la elegida: «no merece la pena» (`coinciden` 0 px: media 0,375 frente a 0 de la geometría).
      Es un dato optimista, porque la elección se hizo mirando esas mismas semillas.
    - (b2) en la reserva 20–59, medida por QA: **«merece la pena»**.

      | Celda | Geometría | Media con apariencia | Máximo | ≤ geometría |
      |---|---|---|---|---|
      | `coinciden` 0 px | 3 | 2,500 | 6 | 7/8 |
      | `coinciden` 1 px | 27 | 2,625 | 5 | 8/8 |
      | `coinciden` 2 px | 26 | 3,750 | 7 | 8/8 |
      | `cruce_ocluido` 2 px | 2 | 1,125 | 2 | 8/8 |
      | El resto (8 celdas) | 0 | 0 | 0 | 8/8 |

    - (g) CPU: un rally de 60 s pasa de 0,412 s a 0,537 s con `contaminado`, un cociente de **1,31** (umbral ≤ 2,0).
    - (e) La suite de T-002 pasa con `appearance=True` (58 tests verdes, fichero nuevo). (e1) `appearance` sigue en
      `False` por defecto.
- **No hecho:** nada. La única tarea del sprint entró.
- **Fuera del plan:**
  - PR #109: alta de T-246 (SCRUM-140), pedida por el usuario.
  - PR #110: el usuario quitó el `#hold` de T-243 con la salida de T-244. Además, el aviso de QA entra en el alcance
    de T-243.
- **CI:** `main` en verde en 0565ce3.
- **Lecciones:**
  - **La reserva cambió la decisión.** En 0–19 salió «no merece la pena» y en 20–59 «merece la pena». Fijar la regla y
    la reserva antes de medir (lección del sprint 20) es lo que permitió decidir sin discutir.
  - **La regla (b2) mide `origen`, no los casos con error de identidad.** En la columna de casos con error, la
    apariencia empeora mucho en `coinciden`: 19,1/20 frente a 3/20 a 0 px en 0–19, y 39,75–40/40 en la reserva. Antes
    de encender la apariencia hay que explicarlo o arreglarlo. Ahora es un punto con umbral dentro de T-243.
  - **El tope de una hora del repartidor no da para las mediciones largas.** T-244 lo agotó en el paso de desarrollo
    (la recalibración tardó más de media hora con `--jobs 9`) y hubo que entregarla a mano. Esto es T-246.

## Sprint 22 — plan

- **Fechas:** 2026-12-11 → 2026-12-18.
- **Objetivo:** que las tareas con mediciones largas lleguen a PR solas, y cubrir los modos de fallo del tracker con
  apariencia antes de encenderla.
- **Tareas, en orden:**
  1. **T-246.** Va primero porque T-243 también tiene barridos largos (8 realizaciones, 0–19 y 20–59), y sin T-246
     volvería a agotar `ITER_TIMEOUT`. El criterio (a)–(e) ya es medible y no lo toco. Toca `scripts/harness/` y
     `tests/test_harness_*.py`, así que puede ir en paralelo con T-243.
  2. **T-243.** Le he añadido una «Precisión (PO, cierre del sprint 21)» para que QA lo compruebe sin preguntar:
     - (13) Para el aviso de `coinciden` hay umbral y orden exactos.
     - «Sin empeorar» se mide en las 12 celdas del barrido de T-244, además de las 9 de T-009.
     - La regla (b2) tiene que seguir en «merece la pena» en la reserva 20–59.
     - Si no se cubren todos los puntos, la tarea queda en `[~]` con la tabla.
- **Por qué sólo dos** (el mínimo habitual es tres): son las dos únicas elegibles. `backlog.py summary` da hechas=74,
  pendientes=50, bloqueadas=5. Lo demás está parado:
  - **T-245:** sin clave de Jira, así que todavía no tiene casilla.
  - **T-241:** depende de T-134 (`#gpu`).
  - **T-039:** lleva `#data`.
  - **T-047:** depende de T-100 (`#human`).
  - **T-216 y T-224:** esperan vídeo real.
  - **El resto:** lleva `#human`, `#hold`, `#gpu` o `#data`.

  No se ha permitido ninguna etiqueta con `--allow`.

## Para el usuario

- **Clave de Jira para T-245.** Sigue pendiente desde el sprint 20. Con ella entra una tercera tarea en el sprint 22,
  que es todo CPU y va en paralelo con las otras dos.
- **Descongelar `#hold` o permitirlo con `--allow hold`.** La fase de estadísticas (T-010 a T-015, T-020 a T-027)
  sigue congelada. Con dos elegibles, el equipo se queda sin trabajo sin humano en cuanto cierre este sprint.
- **PadelVic:** descargar el mocap Xsens (BVH) o autorizar que lo descargue el equipo. Desbloquea T-039, y con T-134
  (GPU) también T-241.
- Siguen abiertas las acciones de sprints anteriores:
  - T-227 y las evidencias de T-162 (GPU);
  - grabar partidos (T-204 y T-120);
  - confirmar que SCRUM-123 es T-231.
