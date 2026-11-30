# Sprint 5 — cierre

## 2026-11-30 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo: el único alcance se mergeó el primer día).
- **Objetivo:** sin GPU ni datos, cerrar la cadena de benchmarks de punta a punta con `padel bench run` (suite
  versionada sobre manifiesto congelado, entorno, latencia, resultado `valid`/`invalid_*` y run de MLflow).
  **Cumplido** con un adaptador de referencia sobre `padel.sim`; la revisión destapó huecos en la validez de un
  resultado frente a adaptadores reales, que pasan a T-207.
- **Hecho (1/1, mergeada en `main`):**
  - T-137 (PR #30, merge 2026-11-30T14:50:39Z): `padel.bench.suite` (`padel-bench-suite/v1`), `padel.bench.env` y
    `padel.detection.runtime` (sin GPU, `gpu/driver/cuda/cudnn/trt` = `null`), adaptadores `sim-reference` y
    `sim-reference-noisy`, `padel.bench.run` con 3 repeticiones y reloj inyectable, MLflow perezoso y CLI
    `padel bench run`. Cifras del diario: `sim-reference` ⇒ `ball_f1@4px` = 1,0, `track_IDF1` = 1,0, `valid`;
    `sim-reference-noisy` (2 clips × 60 fotogramas) ⇒ `ball_f1@4px` = 0,7437 (IC95 0,684–0,821), `@8px` = 0,9045,
    `@15px` = 0,9146, `track_IDF1` = 1,0, igual que `bench score` a 1e-9; latencia con reloj falso (101 fotogramas,
    3 repeticiones) p50/p95/p99 = 61/106/110 ms exactos; 52 tests nuevos ≈ 6,8 s; tras la ronda de revisión 1, gate
    878 passed, 3 skipped y `ruff` limpio. Diario: `docs/progress/T-137.md`.
- **No hecho / no verificado, y por qué:**
  - Ninguna suite real versionada ni adaptador de modelo real: no hay manifiesto real (T-132 `#data`, T-134 `#gpu`).
  - Eventos (`events`): ningún adaptador los predice; `bench run` los anota en `skipped`.
  - `bench score` sigue dando `incomplete` con árbol sucio (alinearlo con ADR-017 queda fuera de T-137).
  - Un resultado aún puede salir `valid` sin serlo con adaptadores reales (cruce de `trained_on`, host sin GPU,
    splits train/val, pesos frente a `model_card`, NaN): dado de alta como T-207 (SCRUM-101), bloquea
    T-134/T-135/T-140.
- **Trabajo nuevo aparecido:**
  - T-207, ya en el backlog y en Jira.
  - Posible test frágil ajeno a T-137: `tests/test_gpuq_spec.py::test_job_json_ilegible_en_huerfano_y_spec_invalida_al_reclamar`
    falló una vez y pasó solo y al repetir el gate. Sin alta propia todavía (toda tarea nueva necesita su clave en
    `docs/harness/jira_map.json` y este paso no tiene el conector de Jira); igual que T-205 y el «gate de licencias
    en el CI» (deps: T-151), pendientes desde los sprints 2–3. Se dan de alta con `/sync-jira` y entran por groom.
- **Lecciones:** el backlog hacible sin GPU, datos ni decisión del usuario se reduce a lo que generan las
  revisiones. Las altas pendientes de Jira (T-205, gate de licencias, test frágil) son ahora el principal freno a
  tener sprints de más de una tarea.

## Sprint 6 (2026-11-30 → 2026-12-07)

**Objetivo:** sin GPU ni datos, que `padel bench run` no pueda dar por `valid` un resultado que no lo es (fugas por
`trained_on`, adaptadores de referencia, host sin GPU, splits train/val, pesos que no casan con su `model_card`,
NaN), para que los benchmarks reales T-134/T-135/T-140 arranquen sobre resultados fiables.

1. T-207: única tarea elegible (dep T-137 en `[x]`, sin etiquetas). Criterio afinado en el ROADMAP: un test por
   punto (a)–(e) y por cada nota LOW, con umbrales y estados concretos; como no existe herramienta de baselines, el
   punto (b) se mide con `model.kind` y `checks.baseline_eligible` en el resultado.

Groom valorado: partir T-207 en varias tareas permitiría paralelizar, pero cada ID nuevo exige su clave en
`jira_map.json` (`test_real_map_matches_roadmap`) y este paso no tiene el conector; además todo el cambio cae en
`src/padel/bench/run.py` y `env.py`, así que en paralelo chocaría. Se mantiene como una tarea.

Fuera, con motivo:
- T-132, T-141, T-039 (`#data`) y T-009 (deps T-132): necesitan PT100, PadelVic o audio etiquetado.
- T-134, T-135, T-140 (`#gpu`): dependen de T-162 y de T-207.
- T-047 (deps T-100, `[~]`): necesita la cámara IP del club.
- Del usuario: T-162 (pod RunPod, `#human #gpu`), T-136 (instalar TrackEval, `#human`), T-201 (ancla de
  confianza), T-120 y T-204 (grabaciones propias), T-100 (cámara IP, `[~]`), T-101/T-102, T-198 (primer sprint
  atendido), T-180 (ADR-011).
