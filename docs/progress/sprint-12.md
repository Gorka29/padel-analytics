# Sprint 12 — cierre

## 2026-12-06 — Cierre (PO)

- **Fechas:** 2026-12-03 → 2026-12-10. Se cierra el 2026-12-06 porque sus tres tareas están mergeadas.
- **Objetivo:** que la parada del pod deje rastro, que el paso al Network Volume quede listo para el usuario (T-225,
  T-226) y corregir las ráfagas en posición fija sin anular datos buenos (T-223), sin GPU ni datos. **Cumplido en
  código y en `padel.sim`. Nada de T-225 ni de T-226 se ha probado en un pod real, y ninguna cifra de T-223 viene de
  vídeo real.**
- **Hecho (3/3)**, con las cifras de los diarios y de QA:
  - **T-225** (PR #56, cabeza 5670054, merge c5664bf): `autostop` escribe `stop_requested_at`, el motivo e
    `idle_minutes` antes del `POST`, de forma atómica. Un rearranque conserva esos datos y `gpuq status` (y
    `remote status`) muestra la última parada. Los tests nuevos SC1–SC5 fallan sin el cambio (15 fallos medidos). Hubo
    una ronda de revisión: `idle_minutes` no finito se omite. Runbook corregido según `T-162.md`.
  - **T-226** (PR #58, cabeza a1902cc, merge 9c5c70b): `runpod_start.sh` reutiliza las claves de host guardadas en el
    volumen (privadas con modo 600, nunca impresas). Se añade `gpuq fscheck` (`flock` entre dos procesos, `rename`,
    `replace`; OK/FALLO por prueba) y la sección «Pod sobre Network Volume (T-227)» del runbook. Gate: 1340 pasan y
    3 se saltan; 21 tests nuevos (20 en la primera ronda y 1 en la de revisión). Hubo una ronda de revisión: un `UnicodeDecodeError` daba Traceback y ahora sale como
    FALLO.
  - **T-223** (PR #59, cabeza e6d84c3, merge 3806d63): `burst_static` (H1s: cúbico sin pico libre fuera de la caja y
    posición constante dentro) se adopta sólo si se cumplen sus cuatro condiciones a la vez. Cifras medidas por QA en
    748abd0, que coinciden con el diario:
    - (a) `static` A+B, L ≥ 5: **137→212** (0–11), **134→216** (12–23) y **139→214** en la reserva 36–47 (SC11, que
      sólo midió QA). Ninguna celda baja.
    - (b) HIGH-1: 2518 aciertos, 391 de más y 408 buenas anuladas, igual que «antes», con 0 tramos cambiados.
    - (c) `neigh` ±12 y `mirror`: ninguna celda baja; `mirror` L=3 mejora.
    - (d) `displaced` idéntico; FP 0; CPU 1,00× y 1,03× (límite 1,2×); 0 cajas en nominal y en ruido.
    - Hubo una ronda roja de CI y una de CHANGES-REQUESTED: dos tests fijaban resultados de la ruta de `main` que no
      son portables entre plataformas.
- **No hecho:** nada del sprint.
- **Sin verificar:**
  - La escritura de `autostop` en MooseFS antes de que muera el contenedor (T-225).
  - Las claves de host con el SSH de Tailscale, el Stop/Start y `flock`/`rename` en MooseFS (T-226). Las tres son de
    T-227, que hace el usuario.
  - SC9 de T-223 sobre fd95113 y la mutación «`A0` en `A1s`» (las midió el desarrollador, no QA).
- **CI:** `main` en 3806d63, en verde según la foto del 2026-12-06.
- **Lecciones:**
  - **Un test no puede usar como oráculo una huella de bits de coma flotante ni un empate de la ruta antigua:** cambian
    entre macOS y Linux, y con Python 3.11 y 3.13. La equivalencia con `main` se prueba en el mismo proceso (con el
    interruptor activo y sin adoptar la rama nueva, frente a apagado) y comprobando que la rama nueva no se ejecuta.
    Esto se aplica ya al criterio (e) de T-224.
  - Que QA reserve un bloque de semillas que el desarrollador no ha visto (36–47) confirmó que no había
    sobreajuste. Se mantiene para T-224 y T-219.
- **Consecuencias para el plan:**
  - T-223 cambió `src/padel/tracking/ball_events.py`, así que el «antes» de T-222 ya no vale para T-224: se vuelve a
    medir sobre `main` (3806d63) antes de tocar código.
  - T-216 sigue `[~]` hasta que se resuelva T-224.
- **Altas pendientes por Jira:** `test_real_map_matches_roadmap` exige una incidencia de Jira en `jira_map.json`
  por cada tarea del ROADMAP. Mientras no haya Jira, el PO no puede dar de alta tareas nuevas, y eso afecta a:
  - la división de T-219;
  - las propuestas LOW de los sprints 9 y 11;
  - de la revisión de T-223 (PR #59): la búsqueda global de `main` da resultados distintos según la plataforma con
    datos corruptos ((0, 5) en macOS y (3, 3) en Linux);
  - de la misma revisión: escenarios nuevos (ráfagas `static` con geometría variada en `random_shot`, un caso con 3+3
    puntos exteriores y una ráfaga estática junto a un golpe).

## Sprint 13 (2026-12-06 → 2026-12-13)

**Objetivo:** terminar los eventos de pelota que quedan sin datos reales. Primero las ráfagas pegadas al borde del
tramo sin anular datos buenos (T-224, y con ella se cierra T-216); después, las cajas falsas del cúbico y la potencia
perdida con huecos y con el tope (T-219). Sin GPU ni datos.

Orden (las dos cambian `ball_events.py`, así que van en serie):
1. **T-224** (borde, `burst_edge`). Su «antes» se vuelve a medir sobre 3806d63. El criterio (e) pasa a equivalencia en
   el mismo proceso, por la lección de T-223. Si (a) a (c) no se alcanzan a la vez: `[~]` con la tabla de variantes y
   se sigue con T-219.
2. **T-219** (grado 3 y tope). No se diseña hasta que T-224 esté mergeada o `[~]`, y lleva `deps: T-224` para que
   el harness lo respete (si T-224 queda `[~]`, el PO quita la dependencia). Junta dos mecanismos:
   - grado 3: criterios (a), (b), (c) y (f2);
   - tope: criterio (f1).

   El TL los diseña como dos cambios separables, cada uno con su interruptor y sus cifras. Si no caben en un paso de
   60 min, lo dice en el diseño y la tarea se divide en cuanto haya incidencias de Jira para los nuevos ID.

Sólo hay dos tareas elegibles. El resto del backlog lleva `#human`, `#gpu`, `#data` o `#hold`, o depende de tareas
que los llevan, y no se ha permitido ninguna de esas etiquetas.

Fuera, con motivo:
- T-227 (`#human #gpu`): la hace el usuario con el runbook de T-226.
- T-162 y T-221 (`[~]`): dependen del pod real.
- `#human`, `#data`, `#gpu` y `#hold`: sin cambios de etiquetas.

## Para el usuario

- **T-227:** mover el pod al Network Volume con el runbook de T-226, cuando US-IL-1 tenga una RTX 4090 o una A5000
  libre. Así se verifican a la vez T-225 (`stop_requested_at` en una parada real) y T-226 (huella SSH tras Stop/Start
  y `gpuq fscheck`). Antes conviene relanzar `gpu-image` una vez, ya que T-225 y T-226 están mergeadas.
- **Jira:** hacen falta incidencias para las tareas nuevas, empezando por dividir T-219 en T-228 (grado 3) y T-229
  (tope). La otra opción es decidir que `test_real_map_matches_roadmap` deje de exigirlas.
- **Trabajo autónomo:** tras T-224 y T-219 no queda trabajo autónomo sin etiquetas. Para seguir, hace falta que el
  usuario haga T-227 o T-162, o que permita etiquetas con `--allow`.
