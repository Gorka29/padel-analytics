# Sprint 2 — cierre

## 2026-11-30 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo: todo el alcance mergeado el primer día).
- **Objetivo:** listos para el primer modelo: cumplimiento de pesos cerrado (lista de licencias con fuente única,
  sólo formatos seguros en producción, licencia de los pesos base en la ficha) y entrada de vídeo del pipeline
  (lector FFmpeg).
- **Hecho (4/4, todas mergeadas en `main`):**
  - T-203 (PR #16): lista `allowed-licenses` en `LICENSE_AUDIT.md` sincronizada por test con
    `padel.model_card.ALLOWED_LICENSES`; `tests/test_license_audit_sync.py` 15 tests; gate 497 passed (26,4 s);
    mutación SC7 (quitar `CC0-1.0`) hace fallar el test. Diario en el histórico `docs/PROGRESS.md`.
  - T-202 (PR #17): `SAFE_WEIGHT_SUFFIXES = {.onnx, .safetensors}` y causa `unsafe_format` (producción rechaza
    antes de leer el fichero); `tests/test_safe_formats.py` 30 tests; gate 513 passed (26,4 s). Diario en el
    histórico.
  - T-200 (PR #18): `BaseWeights` y causa `base_weights_license`; `tests/test_base_weights.py` (SC1–SC10);
    gate 528 passed (26,5 s). Diario en el histórico.
  - T-032 (PR #19): `padel.video` (`probe`, `VideoReader`, fichero y RTSP) por subprocess; `tests/test_video.py`
    16 tests en ~2 s; desfase de fotograma d(k) = 0,0 en los 8 casos y 0,39–0,49 en los vecinos; gate 577 passed
    (28,6 s). Diario en `docs/progress/T-032.md`.
  - Fuera del alcance, mergeado también: T-196 (PR #20), un diario por tarea en `docs/progress/` para que los PR
    no choquen en `PROGRESS.md` (`docs/progress/T-196.md`).
- **No hecho:** nada del alcance. Riesgos que siguen abiertos: la ficha de modelo sin ancla de confianza (T-201,
  `#human`); la ausencia de `base_weights` se lee como «desde cero» (hacerlo obligatorio exige esquema v2); el
  lector de vídeo no se ha probado con vídeo rotado ni VFR; el gate de licencias sigue sin correr en el CI.
- **Lecciones:** las tres tareas de `model_card.py` en serie no chocaron más que en una línea de `REASONS`; el
  choque real fue `docs/PROGRESS.md`, resuelto con T-196.
- **Backlog:** sigue sin darse de alta la tarea «gate de licencias en el CI» (deps: T-151): una tarea nueva exige
  su clave de Jira en `docs/harness/jira_map.json` (lo comprueba `test_real_map_matches_roadmap`) y el conector
  de Jira no está disponible en este paso.

## Sprint 3 (2026-11-30 → 2026-12-07)

**Objetivo:** cerrar lo que el equipo puede hacer sin GPU ni datos antes del primer modelo: eventos de pelota que
cumplen el criterio de T-003 en todas las semillas, la especificación y el conversor de etiquetado CVAT → GT del
benchmark, y la cola `gpuq` probada en local.

1. T-181 (eventos de pelota, semilla 7): deuda de calidad del núcleo medible con `padel.sim`; una semilla que no
   cumple el criterio de T-003 invalida el barrido del benchmark.
2. T-121 (especificación y conversor CVAT): desbloquea etiquetar nuestros partidos (T-120) y el benchmark de
   pelota en nuestra cámara; se prueba entero con una exportación sintética.
3. T-161 (`gpuq` local): requisito de T-162 y de todos los benchmarks `#gpu`; se prueba con trabajos simulados.

Las tres tocan ficheros distintos y pueden ir en paralelo.

Fuera, con motivo:
- T-131 (manifiestos de splits): congelar los manifiestos exige tener PadelTracker100/PadelVic descargados y
  ADR-008 sigue en «propuesta»; mejor tras la decisión de datos del usuario.
- T-039 (altura de tobillo con datos reales): necesita PadelTracker100 y el mocap de PadelVic (datos reales).
- Del usuario: T-201 (ancla de confianza, `#human`), T-153 (ADR-006), T-160/T-162 (PC con GPU), T-120 (grabar
  partidos), T-198 (primer sprint atendido).
