# Sprint 7 — cierre

## 2026-11-30 — Cierre (PO)

- **Fechas:** 2026-11-30 → 2026-12-07 (cerrado antes de plazo: las cuatro tareas se mergearon el primer día).
- **Objetivo:** sin GPU ni datos, que el gate y los benchmarks digan siempre la verdad: sin tests frágiles, con el
  gate de licencias y el lint completo en el CI, mismos estados en `bench score` y `bench run`, y eventos de pelota
  sin las regresiones de T-181 con ruido, pérdidas y outliers. **Cumplido**, con una limitación conocida (ráfagas
  correladas de outliers, T-211).
- **Hecho (4/4, mergeadas en `main`):**
  - T-209 (test frágil de `gpuq`): causa raíz en el test, no en `padel.gpuq` (tope de 0,1 s de pared del mismo
    orden que la duración real). Reproducción determinista con 0,3 s de latencia inyectada (antes 2/2 fallos);
    tope a 100 min simulados. Cifras (`docs/progress/T-209.md`): test original ×300 y con latencia ×300, 0 fallos;
    fichero completo ×50, 0 fallos; bajo carga (12 procesos `yes`, 15 iteraciones) 13/15 fallos antes, 0/15 después.
  - T-208 (CI): paso `Licencias (gate T-151)` y `ruff check src tests scripts/harness` en `ci.yml`, vigilados por
    `tests/test_ci_workflow.py` (14 mutaciones de `ci.yml` y 1 de `harness.json`). Criterio (d) cumplido en el CI:
    ejecución 46477688450, `test (3.11)` y `test (3.13)` en `success`, el gate de licencias sale 0 (producción OK;
    AVISO de ADR-006 sólo en `ultralytics`, extra `gpu`). `requiredChecks` sin cambios.
  - T-210 (PR #36): `bench score` pasa por `decide_status` como `bench run`: árbol sucio ⇒ `invalid_environment`,
    manifiesto ilegible ⇒ código 2 sin resultado, fuga ⇒ `invalid_leak`, split ≠ `test` o sin `--manifest` ⇒
    `incomplete`. SC1–SC8 en tests; `benchmarks/results/` no existe, no hay resultados que reclasificar. Gate verde.
  - T-205 (PR #37): pares de contactos en segunda pasada y rechazo de outliers por residuo. Antes → después
    (`docs/progress/T-205.md`): (a) `20 3 noise_px=2.0 drop=0.2` t. máx. 2,496 → 0,557 f, FP 3 → 1; (b) `20 7
    outliers=3` botes 0,923 → 0,974, paredes 0,808 → 0,923, FP de bote 3 → 0; (c) `20 2 noise_px=3.0 drop=0.25`
    paredes 0,885 → 0,923; (d) nominal 0–7 FP totales 4 → 1, todas las semillas cumplen T-181; (e) CPU 0,148 →
    0,157 s/golpe (+6 %). Con `outliers=3` en 0–7, FP totales 128 → 65.
- **No hecho / no verificado, y por qué:**
  - Ráfagas correladas (L ≥ 5 fotogramas seguidos) degradan los eventos igual antes y después de T-205 (L=10:
    21/36); el revisor reportó una regresión con L=7/10 que el desarrollador no reprodujo. Pasa a T-211.
  - Coste de CPU fuera de lo medido en (e): +62 % con `friction=(0.7,0.9)` y ≈ 2× con outliers (cifras del
    revisor, no remedidas). Pasa a T-212.
  - SC9 de T-205: `noise_px=3.0 drop=0.25` semilla 1 sube 0 → 1 FP. Pasa a T-213.
  - `bench score` aún no aplica los motivos de entorno de `bench run` (`deps.sha256`, host desconocido, host de
    GPU sin GPU). Propuesta del diario de T-210: queda redactada abajo como T-214, pero sin alta en el ROADMAP
    porque este paso no tiene el conector de Jira y `test_real_map_matches_roadmap` exige la clave SCRUM (alta con
    `/sync-jira` en el siguiente paso que lo tenga, y entonces entra al sprint 8).
- **Lecciones:** dar de alta en el mismo paso las tareas que salen de la revisión (T-205 lo hizo con `/sync-jira`)
  evita que se pierdan; y un criterio sin escenario exacto (como el de T-211 original) deja una regresión del
  revisor sin poder reproducirse: los barridos deben vivir en un script versionado.

## Sprint 8 (2026-11-30 → 2026-12-07)

**Objetivo:** sin GPU ni datos, cerrar los flecos que dejó T-205 en los eventos de pelota: robustos a ráfagas
de outliers, sin rechazar puntos buenos cerca de los contactos y con su coste de CPU de vuelta a lo de antes de T-205.

Orden (las tres tocan `src/padel/tracking/ball_events.py`: van en serie; criterios afinados en el ROADMAP):
1. T-211 (ráfagas correladas): la de más valor; fija el barrido en un script versionado.
2. T-213 (puntos buenos cerca de contactos, FP de la semilla 1).
3. T-212 (CPU): la última, porque exige no cambiar los eventos y éstos cambian en T-211 y T-213.
4. T-214 (propuesta, abajo): entra en cuanto tenga alta en Jira; independiente, en `src/padel/bench/`, puede ir
   en paralelo.

Propuesta de tarea (texto para el ROADMAP, tras la línea de T-213):

```
- [ ] T-214 — `bench score`: aplicar los mismos motivos de entorno que `bench run` (deps: T-210)
  Propuesta del diario de T-210: `bench score` no aplica `falta deps.sha256`, `--host` fuera de `KNOWN_HOSTS` ni
  «`--host` de GPU sin GPU detectada», que `bench run` sí lleva a `incomplete` (`run.py`, T-207). Criterio (PO,
  sprint 8), con `pytest` sin GPU ni datos y sondas de entorno falsas: (a) `--host foo` ⇒ `incomplete` en los dos
  comandos con el mismo texto en `notes`; (b) sin `deps.sha256` ⇒ mismo estado y motivo en los dos; (c) `--host
  pc3080` y `--host runpod` sin `nvidia-smi` ⇒ `incomplete` en los dos; `--host mac` sin GPU sigue `valid`;
  (d) árbol limpio, manifiesto verificado, entorno completo y `--host mac` ⇒ `bench score` sigue `valid` y sus
  métricas no cambian (a 1e-9) frente a `main`; (e) los motivos salen de una sola función compartida (no copiada);
  (f) los asertos existentes con hosts libres se pasan a hosts conocidos sin relajar ninguna aserción y se listan
  en `docs/progress/T-214.md`; `validate_result` sigue aceptando lo versionado en `benchmarks/results/` (si existe).
```

Fuera, con motivo: igual que en el sprint 7 (no hay más tareas elegibles):
- T-132, T-141, T-039 (`#data`), T-009 (deps T-132) y T-047 (deps T-100 `[~]`): necesitan datos o la cámara.
- T-134, T-135, T-140 (`#gpu`): dependen de T-162.
- F1–F3 y F5 con `#hold`: congeladas hasta la baseline técnica (quitar `#hold` es del usuario).
- Del usuario: T-162 (pod RunPod, `#human #gpu`), T-136, T-133, T-152, T-201, T-120, T-204, T-100 (`[~]`),
  T-101/T-102, T-106/T-107, T-198, T-036, T-180 (ADR-011), T-060/T-061.
