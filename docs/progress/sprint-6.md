# Sprint 6 — cierre

## 2026-11-30 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo: el único alcance se mergeó el primer día).
- **Objetivo:** sin GPU ni datos, que `padel bench run` no pueda dar por `valid` un resultado que no lo es (fugas
  por `trained_on`, adaptadores de referencia, host sin GPU, splits train/val, pesos frente a `model_card`, NaN).
  **Cumplido.**
- **Hecho (1/1, mergeada en `main`):**
  - T-207 (PR #32, merge 17b192c): fuga por `trained_on` ⇒ `invalid_leak`; `model.kind` y
    `checks.baseline_eligible` (las referencias nunca son elegibles y `validate_result` lo rechaza); `--host
    pc3080|runpod` sin GPU y `--host` fuera de `KNOWN_HOSTS` ⇒ `incomplete`; split distinto de `test` ⇒
    `incomplete`; SHA de pesos distinto del adaptador o de su ficha ⇒ `invalid_environment`; coordenadas o
    confianzas no finitas o no numéricas ⇒ código 2 sin resultado; cuDNN normalizado a `M.m.p` (90100 ⇒ `9.1.0`,
    no interpretable ⇒ `null`); manifiesto leído una sola vez. ADR-018. Cifras del diario
    (`docs/progress/T-207.md`): `tests/test_bench_run.py` 80 passed (52 de T-137 + 28 casos nuevos de SC1–SC12),
    nuevos ≈ 3 s (cada uno < 0,3 s); tras las rondas de revisión, más casos (`trained_on` vacío o mal tipado, host
    desconocido, valores no numéricos, frontera de cuDNN); gate verde en 74,6–77 s de reloj y `ruff` limpio.
- **No hecho / no verificado, y por qué:**
  - Ningún adaptador real ni herramienta de baselines: `checks.baseline_eligible` aún no lo lee nadie. T-134,
    T-135 y T-140 ya no dependen de nada del equipo, pero siguen bloqueadas por T-162 (pod RunPod, `#human #gpu`)
    y T-140 también por datos (`#data`).
  - Eventos (`events`) siguen sin adaptador que los prediga.
- **Trabajo nuevo:** se dan de alta en el ROADMAP, con criterio medible, las cuatro propuestas que llevaban
  sprints sin entrar por falta de clave de Jira: T-205 (regresiones de T-181, desde el sprint 3), T-208 (gate de
  licencias y lint de `scripts/harness` en el CI, desde el sprint 2; añade el desfase de lint visto ahora: el CI
  hace `ruff check src tests` y el gate local también `scripts/harness`), T-209 (test frágil de `gpuq`, sprint 5)
  y T-210 (`bench score` frente a ADR-017, sprint 5).
- **Lecciones:** sin GPU, datos ni decisiones del usuario, el backlog hacible lo generan las revisiones, y el alta
  en Jira es el cuello de botella: las propuestas deben darse de alta con `/sync-jira` en el mismo paso.

## Sprint 7 (2026-11-30 → 2026-12-07)

**Objetivo:** sin GPU ni datos, que el gate y los benchmarks digan siempre la verdad: sin tests frágiles, con el
gate de licencias y el lint completo en el CI, mismos estados en `bench score` y `bench run`, y eventos de pelota
sin las regresiones de T-181 con ruido, pérdidas y outliers.

Orden (de más a menos urgente; tocan ficheros distintos y pueden ir en paralelo):
1. T-209 (test frágil de `gpuq`): un gate que falla al azar entorpece todos los PR del sprint.
2. T-208 (CI: gate de licencias + lint de `scripts/harness`): cierra un hueco de cumplimiento (ADR-006) que lleva
   abierto desde el sprint 2. Toca `.github/workflows/ci.yml` (infra); sin cambiar `ci.requiredChecks`.
3. T-210 (`bench score` frente a ADR-017): pequeña y en `src/padel/bench/result.py`, que T-207 acaba de tocar.
4. T-205 (eventos de pelota): la más grande; si no se alcanza sin T-027 se cierra `[~]` con cifras.

Fuera, con motivo:
- T-132, T-141, T-039 (`#data`), T-009 (deps T-132) y T-047 (deps T-100 `[~]`): necesitan datos o la cámara.
- T-134, T-135, T-140 (`#gpu`): dependen de T-162.
- Todas las de F1–F3 y F5 con `#hold`: congeladas hasta la baseline técnica (quitar `#hold` es del usuario).
- Del usuario: T-162 (pod RunPod, `#human #gpu`), T-136 (TrackEval), T-133 (gate de regresión), T-152 (hook de
  clones), T-201 (ancla de confianza), T-120 y T-204 (grabaciones), T-100 (cámara IP, `[~]`), T-101/T-102,
  T-106/T-107, T-198 (primer sprint atendido), T-036, T-180 (ADR-011), T-060/T-061.
