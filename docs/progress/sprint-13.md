# Sprint 13 — cierre

## 2026-12-07 — Cierre (PO)

- **Fechas:** 2026-12-06 → 2026-12-13. Se cierra el 2026-12-07 porque no le queda trabajo accionable: dos tareas
  mergeadas y una bloqueada.
- **Objetivo:** terminar los eventos de pelota que quedan sin datos reales. Eran dos piezas: las ráfagas pegadas al
  borde del tramo (T-224, que cerraba T-216) y el tope de anulados en tramos cortos (T-219, mecanismo B; el grado 3
  pasó a T-228, pendiente de alta). **Cumplido a medias:** el tope sí; el borde no. Todas las cifras son de
  `padel.sim`, ninguna de vídeo real.
- **Hecho (2/3):**
  - **T-231** (PR #64, merge 46194fc, añadida al sprint porque la base estaba en rojo):
    - Qué cambia: `sprint_lock` hace `acquire`, `heartbeat` y `release` dentro de un `flock` sobre
      `sprint.lock.flock`, y escribe de forma atómica (temporal + `os.replace`).
    - Control negativo contra 113b04c: SC1, SC2 y SC4 fallan con `wrote_in_window` y SC5 falla por falta del
      `.flock`.
    - Después del cambio: SC1–SC5 pasan 5/5, y el test que fallaba de forma intermitente pasa 50/50 seguidas.
    - Pendiente: confirmar que la clave SCRUM-123 corresponde a T-231. No consta de dónde salió (`docs/progress/T-231.md`).
  - **T-219** (PR #66, merge 74a2499): suelo `burst_cap_min_valid = 48` en el tope de anulados de `_select_bursts`.
    Cifras de `docs/progress/T-219.md`, «antes» b65b924, «después» db8c162:
    - (f1) `trim --frames 40`: L10 37 → **69**/80 y L12 1 → **65**/80. `--frames 32`: L10 1 → **26**/80 y
      L12 0 → **27**/80. `bad` = 0 en todas. Umbrales: 64/60 y 21/22.
    - (d) `burst_eval` `displaced` A,B, `edge`, `edge_end` y `static` A,B en 0–11 y 12–23 quedan idénticos celda a
      celda. FP de `ball_events_eval` sin cambios en las cuatro órdenes.
    - HIGH-1: 0 tramos cambian (408 buenas anuladas antes y después). HIGH-2: idéntico.
    - CPU: 1,00× y 1,003× (límite 1,05×).
    - En la revisión se añadió un test que mide el suelo contra `padel.sim`: un tramo corto de 36 f, semilla 2. Da la
      caja con el suelo y `[]` sin él.
    - SC11 (reserva de QA, `burst_eval` con las semillas 36–47 en 3 órdenes): salidas **idénticas** antes y después,
      PASS. La cifra no está en el diario de la tarea sino en el comentario de QA del PR #66 (QA-PASS sobre 4b1a4e0).
- **No hecho:**
  - **T-224** (`[~]` desde el 2026-12-06, mecanismo revertido; código en `cf3740b`). (a) se cumplía con V1: los
    eventos de más con L ≥ 5 en `edge` + `edge_end` bajaban de **136 → 58** (−57 %, 0–11) y de **125 → 82** (−34 %,
    12–23), sin que bajara ningún acierto. Pero (c) HIGH-2 subía en las seis celdas (por ejemplo, inicio L=16:
    8 → 12 cajas mayoritariamente reales) y (b) HIGH-1 empeoraba con V1 en los golpes i=245, 392 y 612.
    - **Causa:** cuando hay contactos reales dentro de la ráfaga larga o a 1–4 f de su salida, el escalón local se
      contamina. El error es de 7–18 px frente a una tolerancia de 6–9 px.
    - **Guardas probadas en la ronda 2:** H2a rechaza sólo 7 de 22 casos. H2b y H2c rechazan 20, pero también
      eliminan E1/E2 y las 43 semicajas de SC1.
    - **Por qué no se avanzó:** el bloqueo es técnico, no de GPU ni de datos. La tarea de seguimiento que proponía el
      diario necesitaba una incidencia de Jira nueva para entrar en el ROADMAP.
  - **T-216** sigue `[~]`: se cierra cuando se resuelva T-224.
- **Sin verificar:** no hay en el repo cifras de T-224 sobre la reserva 36–47, porque no se llegó a entregar.
- **CI:** `main` en 74a2499, en verde según la foto del 2026-12-07.
- **Lecciones:**
  - Una regla de parada escrita en el diseño antes de medir funcionó: T-224 se paró en la precriba sin gastar
    máquina en SC1/SC4 de variantes que ya no podían pasar.
  - Partir una tarea cuando el diseño dice que no cabe (T-219 → mecanismo B solo) dejó entregar la mitad que cabía
    en un sprint.
  - Exigir una incidencia de Jira por tarea frena el trabajo autónomo. Tres altas siguen esperando: T-228, T-229 y
    T-230 (control negativo del suelo de T-219 en tramos cortos, propuesta de la revisión del PR #66). Las tres
    tienen texto y criterio en «Pendientes de alta» del ROADMAP.

## Sprint 14 (2026-12-07 → 2026-12-14)

**Objetivo:** ronda 3 de T-224. Se busca una guarda HIGH-2 que deje entregar las semicajas de borde: −30 % de eventos
de más con L ≥ 5 en `edge` + `edge_end`, sin bajar aciertos y sin que la semicaja anule datos reales junto a una
ráfaga larga. Sin GPU ni datos.

- **T-224 reabierta** (`[~]` → `[ ]`) con el criterio de la ronda 3 en el ROADMAP. Es la única tarea que el equipo
  puede hacer sola:
  - el TL escribe un diseño nuevo, con como mucho 3 guardas fijadas de antemano;
  - hay una precriba con umbrales (conservar E1/E2, rechazar ≥ 20 de 22 casos HIGH-2, perder ≤ 21 de 43 semicajas
    de SC1);
  - después vienen (a)–(f) sin cambios;
  - parada definitiva si ninguna guarda cumple: vuelve a `[~]` y sólo se retoma con vídeo real (T-120).
- **Ojo para el orquestador:** la rama local `task/T-224-semicajas-borde` tiene el diseño de las rondas 1–2 con
  `Estado: listo`, así que la foto puede sugerir un paso de desarrollo. El primer paso es del TL (diseño de la
  ronda 3), no del desarrollador.
- **Por qué sólo una tarea:** `backlog.py next` no devuelve ninguna elegible. El resto del backlog lleva `#human`,
  `#gpu`, `#data` o `#hold`, o depende de tareas que los llevan, y no se ha permitido ninguna etiqueta. Las altas
  T-228, T-229 y T-230 esperan su incidencia de Jira.

## Para el usuario

- **Jira:** hacen falta incidencias para T-228 (grado 3), T-229 (cajas de 3 f entre outliers) y T-230 (control
  negativo del suelo de T-219 en tramos cortos). Su texto está en «Pendientes de alta», bajo T-219 en el ROADMAP. La otra opción es decidir que `test_real_map_matches_roadmap` deje
  de exigirlas. Además, hay que confirmar que SCRUM-123 corresponde a T-231.
- **T-227:** mover el pod al Network Volume con el runbook de T-226. Con eso se verifican T-225 y T-226 en un pod
  real.
- **Trabajo autónomo:** después de T-224 no queda nada sin etiquetas. Para seguir hace falta dar de alta T-228/T-229/T-230,
  hacer T-227/T-162, grabar partidos (T-204, T-120) o permitir etiquetas con `--allow`.
