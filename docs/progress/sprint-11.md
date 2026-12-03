# Sprint 11 — cierre

## 2026-12-03 — Cierre (PO)

- **Fechas:** 2026-12-03 → 2026-12-10 (cerrado el mismo 2026-12-03: sus tres tareas están mergeadas).
- **Objetivo:** que el pod sirva para trabajo real sin cortes ni fugas evitables y medir los fallos de los eventos de
  pelota antes de tocar el algoritmo. **Código y medición hechos; nada de T-217 ni T-218 se ha probado en un pod real.**
- **Hecho (3/3)**, con las cifras de sus diarios:
  - **T-217** (PR #50, cabeza f31a27c, merge eaf6f71): subidas y detecciones cuentan como actividad en la parada
    automática; caducidad de 120 min por defecto (estimación, no medida). Gate 1215 passed, 3 skipped. Una ronda de
    CHANGES-REQUESTED (aviso de envío duplicado), resuelta.
  - **T-218** (PR #52, cabeza 8b4d6e4, merge b5b4d9e): el worker y los trabajos no heredan los secretos, `fetch` con
    `--safe-links`, redirecciones HTTP rechazadas (10 de 10 casos; con el código de f9f613e fallan 8) y acciones de CI
    por SHA. Gate en el Mac 1254 passed, 3 skipped (antes del test unitario de la ronda de CI); CI de ubuntu sobre ffc4547, 1259 passed, 1 skipped en 3.11 y 3.13.
    Una ronda roja de CI (fallo del test, no del script) y una de CHANGES-REQUESTED (sólo diario), resueltas.
  - **T-222** (PR #54, cabeza 4cdf691, merge 0233147): scripts y tabla «antes» de 360 celdas; `src/` sin cambios.
    - HIGH-1 y HIGH-2 de T-216 reproducidos exactos sobre fd95113: 32 tramos, aciertos 99→86 de 109, de más 21→33,
      buenas anuladas 40→182; cajas mayoritariamente reales, inicio 3→35, 8→41, 6→39 y final 5→24, 7→25, 7→28
      (L = 14, 16, 20).
    - «Antes» de `main`: HIGH-1 2518 de 2707 aciertos, 391 de más, 408 buenas anuladas. `static` A+B con L ≥ 5: 137
      (0–11) y 134 (12–23) de 216; `displaced` A+B: 215 y 212 de 216. En A+B el fallo está en la posición fija, no en la
      ráfaga desplazada interior. De más en `displaced` `edge` + `edge_end` con L ≥ 5: 136 y 125.
    - `neigh` A+B con L ≥ 5: 52 y 40 (−12), 59 y 54 (12); `mirror`: 92 y 91, todas de 216. Son peores que `static`, y
      T-223 y T-224 sólo exigen que no empeoren: no hay tarea que los mejore.
- **No hecho:** nada del sprint. **Sin verificar:** el pod real (T-162), `padel detect` contra el pod (no existe, T-033),
  el control negativo de SC1 en Linux (T-218), y cualquier cifra de T-222 sobre vídeo real.
- **CI:** b5b4d9e, `success` (run 47152404253); 0233147, en curso al redactar este cierre (run 47162178185).
- **Consecuencias para el plan:**
  - T-223 y T-224 llevan ya el «antes» medido en su criterio. Las celdas `*` de `neigh`/`mirror` miden un hueco: no son
    evidencia de mejora. Las salidas se comparan sin la cabecera, que lleva el SHA.
  - T-222 midió los interruptores de fd95113 sólo los dos a la vez. Los controles negativos con uno solo (i=57, i=612)
    siguen siendo los de la revisión de T-216: T-223 y T-224 deben medirlos. Dependen de fd95113, que sólo existe en la
    rama local `task/T-216-bordes-estaticas` de este equipo (ni se borra ni se pierde el stash).
- **Lecciones:** `.harness/ledger.csv`: 35 pasos desde las 11:40 del 2026-12-03, 402,6 min; el más largo, 51,6 min (límite 60);
  uno `failed` (paso 20, 46,0 min) y dos `waiting`. El margen es corto: se mantiene un
  mecanismo por tarea.
- **Propuestas sin alta** (notas LOW): `ball_events_burst_control.py:55` da traza con un valor mal escrito; `test_sc3_*`
  y `_group_alive` de `test_start_secrets.py`. Siguen pendientes las del sprint 9.

## Sprint 12 (2026-12-03 → 2026-12-10)

**Objetivo:** que la parada del pod deje rastro, que el paso al Network Volume quede listo para el usuario, y corregir
las ráfagas en posición fija sin anular datos buenos. Sin GPU ni datos.

Orden:
1. T-225 (constancia de la parada): pequeña; quita un falso fallo del runbook. Criterio afinado: el rastro sobrevive a
   que un `autostop` nuevo arranque sobre la misma cola.
2. T-226 (huella SSH, `fscheck`, runbook): desbloquea T-227 (del usuario). No se diseña hasta que T-225 esté mergeada
   (coinciden en `cli.py` y `GPU_EXECUTION.md`). Riesgo: tres piezas; el TL pide dividirla si no cabe en un paso.
3. T-223 (posición fija): independiente de las otras dos, puede adelantarse si se bloquean. Si (a) y (b) no se alcanzan
   a la vez, `[~]` con la tabla.

Fuera, con motivo:
- T-224: espera a T-223 (orden del usuario). T-216: `[~]`, se cierra cuando se resuelvan las tres.
- T-219: elegible, pero junta dos mecanismos (hay que dividirla) y cambia `ball_events.py`, lo que invalidaría el
  «antes» de T-223 y T-224: después de T-224.
- `#human`, `#data`, `#gpu`, `#hold` y las `[~]`: sin cambios de etiquetas.

## Para el usuario

T-162 y T-221 siguen `[~]` con lo que falta en `docs/progress/T-162.md` (incluye probar una imagen con T-218). Conviene
relanzar `gpu-image` una sola vez, cuando T-225 y T-226 estén mergeadas, salvo que la necesite antes.
