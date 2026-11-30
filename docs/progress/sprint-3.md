# Sprint 3 — cierre

## 2026-11-30 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo: todo el alcance mergeado el primer día).
- **Objetivo:** sin GPU ni datos, todo lo previo al primer modelo: eventos de pelota que cumplen el criterio de
  T-003 en todas las semillas, especificación y conversor de etiquetado CVAT a GT del benchmark, y cola `gpuq`
  probada en local.
- **Hecho (3/3, todas mergeadas en `main`):**
  - T-181 (PR #23): pares de contactos en `insert_missing`. Con `ball_events_eval.py 20 0-7` (1 px, 10 % de
    pérdidas) las semillas 0–7 cumplen el criterio de T-003 (botes ≥ 95 %): botes ≥ 0,975 salvo la semilla 7,
    justo en el límite (0,95, 38/40; antes 37/40), paredes ≥ 0,90, posición media del bote 0,014–0,028 m, error
    temporal máx. 0,54 f; FP totales 8 → 4 y ninguna semilla empeora. CPU +11 % (0,133 → 0,148 s/golpe). Fuera de condiciones nominales hay regresiones medidas (semilla
    3 con 2 px y 20 % de pérdidas: error temporal máx. 0,705 → 2,496 f, por encima de los 2 f de T-003). Diario:
    `docs/progress/T-181.md`.
  - T-121 (PR #24): `padel.bench.cvat` y `padel bench cvat-gt`, especificación `CVAT_LABELING_SPEC.md`. En el
    escenario S-CVAT (semilla 7, 361 fotogramas, 17 eventos) exportación → conversión → `bench score` da
    `ball_f1@4px` = 1,0, `track_IDF1` = 1,0, `track_HOTA` = 1,0 y `event_f1[all]` = 1,0; 42 tests. Riesgo abierto:
    el formato real de CVAT no se ha validado (llega con la primera exportación real, T-120). Diario:
    `docs/progress/T-121.md`.
  - T-161 (PR #25): `padel.gpuq` (sólo stdlib): un trabajo a la vez, cancelación con gracia, reanudación por
    checkpoints, presupuesto en € con fallo cerrado, clasificación de errores, monitor `nvidia-smi` y `gpuq top`.
    112 tests de gpuq en 9,9 s; gate completo ~42 s (< 90 s del criterio). Probado sólo en macOS; el contenedor
    del pod lo verifica T-162. Diario: `docs/progress/T-161.md`.
- **No hecho del alcance:** nada. La semilla 7 cumple sin margen (38/40 botes); sus golpes 4, 13 y 15 no son
  recuperables con el modelo de contactos actual (quedan para T-027).
- **Trabajo nuevo aparecido:**
  - T-206 (alta en el ROADMAP en el PR de T-161, SCRUM-100): identidad del proceso antes de señalar huérfanos y
    los tres LOW de la revisión. Entra en el sprint 4.
  - **Pendiente de alta** (propuesta en `docs/progress/T-181.md`, «ronda de revisión»), como T-205, el mismo ID
    que le da ese diario (está libre): reducir las regresiones de T-181 con ruido, pérdidas y outliers. No se da
    de alta en este PR porque toda tarea nueva exige su clave de Jira en `docs/harness/jira_map.json`
    (`test_real_map_matches_roadmap`) y el conector de Jira no está disponible en este paso. Texto listo
    para el ROADMAP (detrás de T-181):

    > - [ ] T-205 — Eventos de pelota: reducir las regresiones de T-181 con ruido, pérdidas y outliers (deps: T-181)
    >   Medido en T-181 (`ball_events_eval.py`, `main` 19ee475 → cabeza): `20 3 noise_px=2.0 drop=0.2` error temporal
    >   máx. 0,705 → 2,496 f, FP 1 → 3; `20 7 outliers=3` FP de bote 1 → 3; ruido 3 px y 25 % de pérdidas, semilla 2:
    >   paredes 0,923 → 0,885 (medido por QA, no reproducido en T-181). Criterio: en esas tres configuraciones,
    >   error temporal máx. ≤ 2 f, FP de bote y aciertos de pared no peores que en `main` 19ee475; las semillas
    >   0–7 nominales siguen como en T-181 (`ball_events_eval.py 20 0-7`);
    >   CPU ≤ +20 % sobre `main` 19ee475 (`ball_events_cpu.py`).

  - Sigue pendiente de alta, desde el sprint 2, el «gate de licencias en el CI» (deps: T-151), por el mismo motivo.
- **Lecciones:** las tres tareas tocaban ficheros distintos y entraron en paralelo sin conflictos gracias a un
  diario por tarea. Las tareas nuevas que aparecen en revisión se quedan atascadas por el alta en Jira: conviene
  que el orquestador ejecute `/sync-jira` (que tiene el conector) al dar de alta las propuestas.

## Sprint 4 (2026-11-30 → 2026-12-07)

**Objetivo:** sin GPU ni datos, dejar listo lo que falta antes del pod y de los benchmarks: la cola `gpuq` no
señala procesos ajenos ni se pasa del presupuesto por la gracia, y la herramienta de manifiestos congelados con
pHash permite que un resultado de benchmark sea `valid`.

1. T-206 (`gpuq`: identidad del proceso): T-162 (desplegar en RunPod) depende de ella; en el pod `/workspace`
   persiste y los pgid se reutilizan, así que sin ella el worker puede matar un proceso ajeno y cobrarlo.
   Criterio afinado con cinco casos medibles (a–e) en el ROADMAP.
2. T-131 (manifiestos y pHash): hoy todo resultado de `padel bench` queda `incomplete` por «manifiesto no
   verificado (T-131)». Alcance reducido a la herramienta, probada con un conjunto sintético (5 mutaciones
   detectadas, fuga por partido, pHash con umbral Hamming ≤ 6, integración con `bench score`); congelar los
   manifiestos reales pasa a T-132 (PT100) y T-134 (PadelVic).

Tocan ficheros distintos (`src/padel/gpuq/` y `src/padel/bench/`) y pueden ir en paralelo. Sprint de dos tareas:
son las únicas elegibles. Si se da de alta T-205 (arriba) durante el sprint, entra por groom.

Fuera, con motivo:
- T-039 (altura de tobillo con datos reales): marcada `#data`; necesita PT100 y el mocap de PadelVic.
- T-132 (B-02 sobre PT100): marcada `#data`; necesita PT100 descargado.
- Del usuario: T-162 (pod RunPod, `#human #gpu`), T-153 (ADR-006, licencias), T-201 (ancla de confianza), T-120 y
  T-204 (grabaciones propias), T-100 (cámara IP, `[~]`), T-101/T-102, T-198 (primer sprint atendido).
