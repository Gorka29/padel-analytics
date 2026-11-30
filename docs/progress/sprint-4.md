# Sprint 4 — cierre

## 2026-11-30 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo: todo el alcance mergeado el primer día).
- **Objetivo:** sin GPU ni datos, dejar listo lo que falta antes del pod y de los benchmarks: la cola `gpuq` no
  señala procesos ajenos ni se pasa del presupuesto por la gracia, y la herramienta de manifiestos congelados con
  pHash permite que un resultado de benchmark sea `valid`. **Cumplido**, con la salvedad del backend Linux (abajo).
- **Hecho (2/2, mergeadas en `main`):**
  - T-206 (PR #27, merge 3f909dc): `padel.gpuq.procid` (identidad del proceso: hora de arranque + `boot_id` en
    Linux), lanzador con compuerta (el trabajo y `nvidia-smi` no arrancan hasta escribir `proc.json`; fallo
    cerrado si no se lee la identidad), `_recover_orphans` sólo señala con `match` y deja `orphan_check` en
    `result.json`, y la admisión reserva tope + sondeo + gracia (`reserved_minutes`). Cifras del diario (macOS,
    backend `ps`): gate 757 passed, 3 skipped, 54,4 s; `tests/test_gpuq_identity.py` 16 passed, 3 skipped,
    11,6 s. Diario: `docs/progress/T-206.md`.
  - T-131 (PR #28, merge 98139a0): `padel.bench.phash` y `padel.bench.manifest`, `padel bench manifest
    freeze|verify` y `--manifest/--spec/--data-root` en `bench score` (`valid` sólo con manifiesto verificado).
    Cifras del diario: 5/5 mutaciones detectadas; 60 fotogramas distintos train/test → 0 pares a Hamming ≤ 6
    (mínimo observado 14); 20/20 copias degradadas a Hamming ≤ 2; tras dos rondas de revisión, gate 800 passed
    y `ruff` limpio (en la primera entrega, 781 tests en 45,5 s). Diario: `docs/progress/T-131.md`.
- **No hecho / no verificado, y por qué:**
  - T-206: el backend `proc` (Linux) no se ha ejecutado en local; sus 3 tests sólo corren en el CI Linux, y la
    recuperación de huérfanos en el pod real queda para T-162 (`#human #gpu`). Además, el fichero de tests de
    identidad tarda 11,6 s frente a los 10 s del diseño (resolución de 1 s de `lstart`); no afecta al gate.
  - T-131: sin material real, los falsos positivos del pHash con pistas vacías o highlights y el coste de
    decodificar vídeos grandes no se han medido: se miden al congelar PT100 (T-132, `#data`) y PadelVic (T-134,
    `#gpu`). Ningún manifiesto real está congelado todavía.
- **Trabajo nuevo aparecido (en los diarios, sin alta propia):**
  - De T-131: anclar el `sha256` del manifiesto en el resultado (entra en el criterio de T-137); `verify` frente a
    clips con 0 fotogramas hasheados y la memoria de `hamming_matrix` (len(a)×len(b)) con material real (se
    vigilan en T-132/T-134).
  - Siguen pendientes de alta, por la misma causa que en el sprint 3 (toda tarea nueva necesita su clave en
    `docs/harness/jira_map.json`, `test_real_map_matches_roadmap`, y este paso no tiene el conector de Jira):
    T-205 (regresiones de T-181 con ruido, pérdidas y outliers; texto listo en `docs/progress/sprint-3.md`) y el
    «gate de licencias en el CI» (deps: T-151), desde el sprint 2.
- **Lecciones:** igual que en el sprint 3, las tareas en ficheros distintos entran en paralelo sin choques. El
  backlog elegible sin GPU, datos ni decisión del usuario se ha agotado casi por completo: tras este sprint sólo
  queda T-137.

## Sprint 5 (2026-11-30 → 2026-12-07)

**Objetivo:** sin GPU ni datos, cerrar la cadena de benchmarks de punta a punta: `padel bench run` ejecuta una
suite versionada sobre un manifiesto congelado, registra el entorno y la latencia y deja un resultado `valid` (o
`invalid_*` con motivo) y su run de MLflow, de forma que el primer benchmark real (T-132/T-134) sólo tenga que
aportar datos y adaptador.

1. T-137 (`padel bench run`): la única tarea elegible (deps T-130 y T-131 en `[x]`, sin etiquetas). Desbloquea
   B-01..B-05 en cuanto haya datos o pod. Criterio afinado en el ROADMAP: alcance con manifiesto sintético y
   adaptador de referencia sobre `padel.sim`, estados `valid`/`invalid_*`/`incomplete` con un test por caso,
   entorno con `null` explícito sin GPU, latencia exacta con reloj falso y MLflow en `file:` store.

Sprint de una tarea: es lo único que el equipo puede hacer sin GPU, datos ni decisión del usuario. Si durante el
sprint se dan de alta T-205 o el gate de licencias en el CI (con `/sync-jira`), entran por groom.

Fuera, con motivo:
- T-132 y T-141 (`#data`), T-039 (`#data`): necesitan PT100, PadelVic o audio etiquetado.
- T-134, T-135, T-140 (`#gpu`): dependen de T-162.
- Del usuario: T-162 (pod RunPod, `#human #gpu`), T-136 (instalar TrackEval, `#human`), T-201 (ancla de confianza), T-120 y T-204 (grabaciones propias), T-100 (cámara IP, `[~]`),
  T-101/T-102, T-198 (primer sprint atendido), T-180 (ADR-011).
