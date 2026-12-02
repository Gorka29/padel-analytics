# Sprint 8 — cierre

## 2026-12-02 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo, el 2026-12-02: las tres tareas mergeadas).
- **Objetivo:** sin GPU ni datos, cerrar los flecos de T-205 en los eventos de pelota: robustos a ráfagas de
  outliers, sin rechazar puntos buenos cerca de los contactos y con su coste de CPU de vuelta a lo de antes de
  T-205. **Cumplido en lo medido en `padel.sim`**, con dos salvedades: el coste con `outliers=3` sigue por encima
  de antes de T-205 (1,54×; se cumplió por la segunda rama del criterio) y la mejora de ráfagas no vale para una
  ráfaga clavada en una posición fija de la imagen (pasa a T-216).
- **Hecho (3/3, mergeadas en `main`):**
  - T-211 (PR #40, ráfagas correladas de outliers): `_find_bursts` anula cajas desplazadas antes de segmentar
    (`burst_k=0` desactiva). Cifras de `docs/progress/T-211.md` (12 semillas, `ball_events_burst_eval.py`):
    suma de aciertos con L ≥ 5 en A+B **133 → 212** (criterio ≥ +6); A L=10 21 → 36/36, B L=10 13 → 36/36;
    ninguna celda baja. Semillas 12–23 (informativo): 137 → 215. Tras mezclar T-213, eventos de más con L ≥ 5 en
    A+B: 14. CPU +7,6 % (0,157 → 0,169 s/golpe, criterio ≤ +20 %). T-205 (b) `20 7 outliers=3`: paredes
    0,923 → 0,962.
  - T-213 (PR #41, contactos gemelos): la causa del FP de la semilla 1 no era el rechazo de outliers sino dos botes
    gemelos; reparación con `twin_repair_frames=5`. Cifras de `docs/progress/T-213.md`: `noise_px=3.0 drop=0.25`
    0–7 FP totales 5 → 4, semilla 1 FP 1 → 0, botes y paredes iguales en todas las semillas; nominal `20 0-7` FP
    1 → 0; CPU 0,159 → 0,158 s/golpe (mediana). Puntos buenos rechazados (SC10): idénticos antes y después
    (6 en el nominal 0–7, 3 de ellos a ≤ 2 f de un contacto).
  - T-212 (PR #42, CPU): memoria exacta de costes y `_fit_cost` sin objetos; eventos idénticos (735 eventos,
    0 diferencias contra 3f73169). Cifras de `docs/progress/T-212.md`, s CPU/golpe, mediana de 5:
    nominal 0,149 (antes de T-205) → 0,127 (0,85×); rozamiento 0,656 → 0,684 (1,04×); `outliers=3` 0,574 → 0,884
    (1,54× antes de T-205, 0,63× la partida). Remedido con T-211 dentro: outliers 1,471 → 0,942 (0,64×),
    rozamiento 1,197 → 0,696 (0,58×). Gate +0 a +1 s. Memoria de costes ≈ 39 MB por tramo en el peor caso medido.
- **No hecho / no verificado, y por qué:**
  - Coste con `outliers=3` aún 1,54× el de antes de T-205: no se pudo bajar sin cambiar eventos. Quedan palancas
    exactas (`_plausible`, `minimize_scalar`, `local_cost`; diario de T-212); no se abre tarea: el resto de
    escenarios ya está en ≤ 1,04× y los criterios de CPU de T-215/T-216 vigilan que no suba.
  - 1 caja falsa de `_find_bursts` en 320 tiros nominales (seed 0, tiro 16), sin efecto medido en eventos; el
    diseño de T-211 decía 0. Y falta un tope de anulados por tramo. Pasa a T-215 (criterio afinado).
  - Ráfagas en el borde del tramo (12–31 eventos de más por celda, sin cambios), reflejos, pelota vecina y ráfaga a
    posición fija de la imagen (L=5 30/36 frente a 27/36, medido por el cv-engineer). Pasa a T-216.
  - Nada se ha comprobado con datos reales: todo es `padel.sim`.
  - Decisión del PO sobre la pregunta del diario de T-213 (proteger los puntos buenos a ≤ 2 f de un contacto): no
    se abre tarea; son pocos puntos y el rechazo ayuda en `shots(20, seed=7)[15]`.
  - La propuesta del sprint 7 sobre `bench score` con los motivos de entorno de `bench run` sigue **sin alta** en el
    ROADMAP: el ID T-214 que se le reservó lo ocupa ya `gpuq` remoto, y dar de alta una tarea exige su clave de
    Jira (`test_real_map_matches_roadmap`). Se dará de alta con `/sync-jira` en el siguiente paso que tenga el
    conector, con ID nuevo.
- **Lecciones:** las tres tareas en el mismo módulo y en serie obligaron a remedir (T-212 midió primero sin T-211);
  fijar en el criterio el commit «antes» exacto lo evita. Los barridos en scripts versionados
  (`ball_events_burst_eval.py`, `ball_events_dump.py`) hicieron que QA y revisión reprodujeran las cifras.

## Sprint 9 (2026-12-02 → 2026-12-09)

**Objetivo:** sin GPU ni datos, dejar listo el código de `gpuq` remoto en RunPod para que el usuario despliegue el
pod (T-162) y cerrar los casos que T-211 dejó abiertos en los eventos de pelota.

Orden:
1. T-214 (`gpuq` remoto: transporte, worker, parada por inactividad, retención, imagen): la de más valor, está en el
   camino crítico (T-162 → T-134, T-135, T-140). Independiente de las otras dos (`src/padel/gpuq/`, `docker/`):
   puede ir en paralelo.
2. T-215 (cajas falsas y tope de anulados): criterio afinado, «antes» = d383107.
3. T-216 (borde, pelota vecina, reflejos, posición fija): después de T-215, mismo módulo; criterio afinado.

Fuera, con motivo (no hay más tareas elegibles):
- T-162 (`#human #gpu`): desplegar el pod y gastar GPU es del usuario; espera a T-214.
- T-132, T-141, T-039 (`#data`), T-009 y T-047: necesitan datos o la cámara.
- T-134, T-135, T-140 (`#gpu`): dependen de T-162.
- F1–F3 y F5 con `#hold`: congeladas hasta la baseline técnica (quitar `#hold` es del usuario).
- Del usuario: T-136, T-133, T-152, T-201, T-120, T-204, T-100 (`[~]`), T-101/T-102, T-106/T-107, T-198, T-036,
  T-180 (ADR-011), T-060/T-061.
